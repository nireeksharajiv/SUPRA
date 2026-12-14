"""Hardware-free tests for the shared SUPRA runtime."""

import asyncio
import csv
from datetime import datetime, timezone
import json
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from websockets.asyncio.client import connect

from src.markers.aruco_detector import DetectionResult, MarkerDetection
from src.video.stream_reader import FramePacket, StreamState
from supra_core.integration.runtime import SupraRuntime
from supra_core.integration.state import IntegrationState
from supra_core.telemetry.imu_service import IMUTelemetryService
from tests.test_imu_receiver import _sample_packet


def _jpeg_frame():
    ok, encoded = cv2.imencode(".jpg", np.full((720, 1280, 3), 255, np.uint8))
    assert ok
    return encoded.tobytes()


class FakeReader:
    def __init__(self, _url, seq=5):
        now = time.perf_counter()
        self.packet = FramePacket(_jpeg_frame(), seq, time.time(), now,
                                  len(_jpeg_frame()), part_index=seq)
        self._state = StreamState.IDLE
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True
        self._state = StreamState.CONNECTED
        return self

    def stop(self, timeout=None):
        self.stopped = True
        self._state = StreamState.STOPPED
        return True

    def get_latest(self, newer_than=0, timeout=None):
        if self.packet and self.packet.seq > newer_than:
            packet, self.packet = self.packet, None
            return packet
        if timeout:
            time.sleep(min(timeout, 0.02))
        return None

    @property
    def is_connected(self):
        return self._state == StreamState.CONNECTED

    @property
    def state(self):
        return self._state

    def stats(self):
        return {"frames_received": 5, "last_error": None, "buffer_peak_bytes": 1024}

    def arrival_history(self):
        return []


class FakeDetector:
    def __init__(self, allowed_ids=None, markers=None):
        self.markers = markers or []

    def detect(self, _frame):
        return DetectionResult(self.markers, [], (1280, 720), 1.25)


class FakePoseEstimator:
    def __init__(self, poses=None, error=None):
        self.poses, self.error = poses or [], error

    def estimate(self, _result):
        if self.error:
            raise self.error
        return self.poses


def _fake_model(_path, allow_provisional=False):
    return SimpleNamespace(quality_status="PASS", accepted=True)


def _runtime(*, markers=None, poses=None, pose_error=None, seq=5, **kwargs):
    return SupraRuntime(
        enable_imu=False,
        enable_camera=True,
        stream_config=Path(__file__).resolve().parents[1] / "config" / "stream_config.json",
        camera_url="http://example.invalid/video",
        calibration_path="camera.json",
        reader_factory=lambda url: FakeReader(url, seq=seq),
        detector_factory=lambda **opts: FakeDetector(markers=markers),
        camera_model_factory=_fake_model,
        pose_estimator_factory=lambda model, **opts: FakePoseEstimator(poses, pose_error),
        **kwargs,
    )


class IntegrationStateTests(unittest.TestCase):
    def test_camera_starts_disconnected_without_fabricated_frame_data(self):
        camera = IntegrationState().get_system_snapshot()["camera"]
        self.assertFalse(camera["connected"])
        self.assertEqual(camera["frames_received"], 0)
        self.assertIsNone(camera["last_frame_arrival_utc"])

    def test_snapshot_is_defensive_and_thread_safe(self):
        state = IntegrationState()
        state.update_camera({"received_fps": 12.0})
        snapshot = state.get_system_snapshot()
        snapshot["camera"]["received_fps"] = -1
        self.assertEqual(state.get_system_snapshot()["camera"]["received_fps"], 12.0)

        errors = []
        def writer():
            try:
                for index in range(250):
                    state.update_camera({"frames_received": index})
                    state.get_system_snapshot()
            except Exception as exc:  # pragma: no cover - failure capture
                errors.append(exc)
        threads = [threading.Thread(target=writer) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])


class RuntimeTests(unittest.TestCase):
    def test_shared_imu_instance_is_injected_into_receiver(self):
        captured = []

        async def fake_serve(service, host, port, stop_event):
            captured.append((service, host, port))
            await stop_event.wait()

        runtime = SupraRuntime(enable_imu=True, enable_camera=False, imu_port=0)
        with patch("tools.imu_receiver.serve_receiver", side_effect=fake_serve):
            async def flow():
                await runtime.start()
                await asyncio.sleep(0)
                self.assertIs(runtime.imu_service, captured[0][0])
                self.assertEqual(captured[0][2], 0)
                await runtime.stop()
            asyncio.run(flow())

    def test_integrated_websocket_updates_shared_snapshot_and_csv(self):
        from tools import imu_receiver

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "imu.csv"
            file = path.open("w", newline="", encoding="utf-8")
            writer = csv.DictWriter(file, fieldnames=imu_receiver.CSV_COLUMNS)
            writer.writeheader()
            runtime = SupraRuntime(enable_imu=True, enable_camera=False,
                                   imu_host="127.0.0.1", imu_port=port)

            async def flow():
                with patch.object(imu_receiver, "create_csv_logger", return_value=(file, writer)):
                    await runtime.start()
                    try:
                        # Let websockets bind before connecting.
                        await asyncio.sleep(0.05)
                        async with connect(f"ws://127.0.0.1:{port}") as websocket:
                            await websocket.send(json.dumps(_sample_packet()))
                            for _ in range(100):
                                if runtime.get_system_snapshot()["imu"]["telemetry"] is not None:
                                    break
                                await asyncio.sleep(0.01)
                            snapshot = runtime.get_system_snapshot()
                            self.assertEqual(snapshot["imu"]["telemetry"]["packet_sequence"], 1)
                            self.assertTrue(snapshot["imu"]["connected"])
                    finally:
                        await runtime.stop()
                file.close()

            asyncio.run(flow())
            with path.open("r", newline="", encoding="utf-8") as csv_file:
                rows = list(csv.DictReader(csv_file))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["packet_sequence"], "1")
            self.assertEqual(rows[0]["mag_x"], "-35.7")

    def test_camera_connected_and_no_marker_frame(self):
        runtime = _runtime(markers=[], poses=[])
        asyncio.run(runtime.start())
        try:
            self._wait_for(lambda: runtime.get_system_snapshot()["aruco"]["last_frame_seq"] == 5)
            snapshot = runtime.get_system_snapshot()
            self.assertTrue(snapshot["camera"]["connected"])
            self.assertFalse(snapshot["aruco"]["detected"])
            self.assertEqual(snapshot["aruco"]["markers"], [])
            self.assertTrue(snapshot["pose"]["available"])
            self.assertEqual(snapshot["pose"]["markers"], [])
            self.assertEqual(snapshot["camera"]["frame_arrival_timestamp_kind"],
                             "laptop_read_completion")
        finally:
            asyncio.run(runtime.stop())
        self.assertTrue(runtime.reader.stopped)

    def test_valid_and_invalid_pose_results_are_preserved(self):
        marker = MarkerDetection(2, np.array([[10, 10], [50, 10], [50, 50], [10, 50]], np.float32))
        poses = [
            SimpleNamespace(marker_id=2, valid=True, status="ok", detail="",
                            calibration_accepted=True, tvec_m=np.array([0.0, 0.0, 1.0]),
                            rvec=np.zeros(3), distance_m=1.0, reprojection_rms_px=0.1,
                            reprojection_max_px=0.2, ambiguity_ratio=2.0),
            SimpleNamespace(marker_id=3, valid=False, status="high_reprojection_error",
                            detail="RMS too high", calibration_accepted=True,
                            tvec_m=np.array([0.0, 0.0, 1.0]), rvec=np.zeros(3),
                            distance_m=1.0, reprojection_rms_px=3.0,
                            reprojection_max_px=4.0, ambiguity_ratio=None),
        ]
        runtime = _runtime(markers=[marker], poses=poses)
        asyncio.run(runtime.start())
        try:
            self._wait_for(lambda: runtime.get_latest_pose()["processed_at_utc"] is not None)
            pose_snapshot = runtime.get_latest_pose()
            self.assertEqual([p["valid"] for p in pose_snapshot["markers"]], [True, False])
            self.assertTrue(pose_snapshot["calibration_accepted"])
            self.assertEqual(runtime.get_latest_detections()["markers"][0]["marker_id"], 2)
        finally:
            asyncio.run(runtime.stop())

    def test_frame_size_mismatch_marks_pose_unavailable(self):
        from src.markers.aruco_pose import ImageSizeMismatchError
        runtime = _runtime(pose_error=ImageSizeMismatchError("unsupported frame size"))
        asyncio.run(runtime.start())
        try:
            self._wait_for(lambda: runtime.get_latest_pose()["processed_at_utc"] is not None)
            pose = runtime.get_latest_pose()
            self.assertFalse(pose["available"])
            self.assertFalse(pose["frame_size_ok"])
            self.assertIn("unsupported frame size", pose["error"])
        finally:
            asyncio.run(runtime.stop())

    def test_optional_ml_failure_does_not_stop_camera(self):
        def fail_classifier():
            raise ImportError("torch unavailable")
        runtime = _runtime(enable_ml=True, classifier_factory=fail_classifier)
        asyncio.run(runtime.start())
        try:
            snapshot = runtime.get_system_snapshot()
            self.assertEqual(snapshot["components"]["camera"]["status"], "running")
            self.assertEqual(snapshot["components"]["ml"]["status"], "error")
            self.assertIn("torch unavailable", snapshot["ml"]["error"])
        finally:
            asyncio.run(runtime.stop())

    def test_ml_disabled_and_runtime_shutdown(self):
        runtime = SupraRuntime(enable_imu=False, enable_camera=False, enable_ml=False)
        async def flow():
            await runtime.start()
            snapshot = runtime.get_system_snapshot()
            self.assertEqual(snapshot["ml"]["status"], "disabled")
            self.assertEqual(snapshot["camera"]["stream_state"], "IDLE")
            await runtime.stop()
        asyncio.run(flow())
        self.assertEqual(runtime.get_system_snapshot()["system_status"], "stopped")

    def test_imu_packets_and_freshness_are_visible_in_system_snapshot(self):
        runtime = SupraRuntime(enable_imu=True, enable_camera=False)
        runtime.imu_service = IMUTelemetryService(stale_after_seconds=0.02)
        runtime.imu_service.mark_connected()
        runtime.imu_service.update(_sample_packet())
        snapshot = runtime.get_system_snapshot()
        self.assertTrue(snapshot["imu"]["connected"])
        self.assertTrue(snapshot["imu"]["fresh"])
        self.assertEqual(snapshot["imu"]["telemetry"]["packet_sequence"], 1)
        time.sleep(0.03)
        self.assertFalse(runtime.get_imu_snapshot()["fresh"])

    def test_ml_inference_status_failure_is_reported_without_stopping_camera(self):
        class FailingWorker:
            def __init__(self, *args, **kwargs):
                self.running = False
            def start(self):
                self.running = True
            def stop(self):
                self.running = False
            def get_status(self):
                raise RuntimeError("inference crashed")

        runtime = _runtime(
            enable_ml=True,
            classifier_factory=lambda: object(),
            worker_factory=lambda *args, **kwargs: FailingWorker(),
        )
        asyncio.run(runtime.start())
        try:
            self._wait_for(lambda: runtime.get_latest_ml_result().get("error") is not None)
            self.assertEqual(runtime.get_camera_status()["stream_state"], StreamState.CONNECTED)
            self.assertIn("inference crashed", runtime.get_latest_ml_result()["error"])
        finally:
            asyncio.run(runtime.stop())

    def test_camera_failure_isolated_from_imu(self):
        async def fake_serve(_service, _host, _port, stop_event):
            await stop_event.wait()

        runtime = SupraRuntime(enable_imu=True, enable_camera=True,
                               stream_config="not-a-config.json", imu_port=0)
        with patch("tools.imu_receiver.serve_receiver", side_effect=fake_serve):
            async def flow():
                await runtime.start()
                await asyncio.sleep(0)
                try:
                    snapshot = runtime.get_system_snapshot()
                    self.assertEqual(snapshot["components"]["camera"]["status"], "error")
                    self.assertEqual(snapshot["components"]["imu"]["status"], "waiting")
                    self.assertEqual(snapshot["system_status"], "running")
                finally:
                    await runtime.stop()
            asyncio.run(flow())

    @staticmethod
    def _wait_for(predicate, timeout=2.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.02)
        raise AssertionError("condition was not met before timeout")


if __name__ == "__main__":
    unittest.main()
