"""Hardware-free tests for the shared SUPRA runtime."""

import asyncio
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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


class LocalMjpegServer:
    """Real HTTP multipart MJPEG source for runtime integration tests."""

    def __init__(self):
        image = np.full((720, 1280, 3), 255, np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        marker = cv2.aruco.generateImageMarker(dictionary, 2, 180)
        image[270:450, 550:730] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        ok, encoded = cv2.imencode(".jpg", image)
        assert ok
        self.jpeg = encoded.tobytes()
        self.stopping = threading.Event()
        source = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *_args):
                pass

            def do_GET(self):
                if self.path != "/video":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace;boundary=supraRuntimeTest")
                self.end_headers()
                try:
                    while not source.stopping.is_set():
                        data = source.jpeg
                        self.wfile.write(
                            f"--supraRuntimeTest\r\nContent-Type: image/jpeg\r\n"
                            f"Content-Length: {len(data)}\r\n\r\n".encode()
                            + data + b"\r\n"
                        )
                        self.wfile.flush()
                        time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/video"

    def close(self):
        self.stopping.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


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
    @staticmethod
    def _record_frame(state, seq, detections, poses):
        arrival_mono = time.perf_counter()
        state.update_camera({
            "enabled": True, "connected": True, "frame_seq": seq,
            "frame_arrival_monotonic_s": arrival_mono,
            "last_frame_arrival_utc": "2026-12-15T00:00:00+00:00",
        })
        state.update_vision(
            frame_seq=seq, arrival_utc="2026-12-15T00:00:00+00:00",
            detections=detections, ignored_count=0, rejected_count=0,
            detection_ms=1.0, poses=poses, pose_error=None, frame_size_ok=True,
            calibration_status="PASS", calibration_accepted=True,
            processing_fps=10.0, frames_processed=seq, frames_skipped=0,
        )

    @staticmethod
    def _pose(valid=True):
        return {"marker_id": 2, "valid": valid, "status": "ok" if valid else "pnp_failed"}

    def test_camera_detection_and_valid_pose_freshness(self):
        state = IntegrationState()
        self._record_frame(state, 1, [{"marker_id": 2}], [self._pose()])
        snapshot = state.get_system_snapshot()
        self.assertTrue(snapshot["camera"]["frame_live"])
        self.assertIsNotNone(snapshot["camera"]["frame_age_ms"])
        self.assertIsNotNone(snapshot["camera"]["frame_updated_monotonic_s"])
        self.assertTrue(snapshot["aruco"]["live"])
        self.assertTrue(snapshot["aruco"]["detected"])
        self.assertIsNotNone(snapshot["aruco"]["updated_monotonic_s"])
        self.assertTrue(snapshot["pose"]["live"])
        self.assertEqual(snapshot["pose"]["current_markers"], [self._pose()])
        self.assertIsNotNone(snapshot["pose"]["valid_pose_updated_monotonic_s"])

    def test_vision_data_becomes_stale_and_is_not_reported_live(self):
        state = IntegrationState(camera_frame_stale_after_seconds=0.02,
                                 aruco_stale_after_seconds=0.02,
                                 pose_stale_after_seconds=0.02)
        self._record_frame(state, 1, [{"marker_id": 2}], [self._pose()])
        time.sleep(0.03)
        snapshot = state.get_system_snapshot()
        self.assertTrue(snapshot["camera"]["frame_stale"])
        self.assertTrue(snapshot["aruco"]["stale"])
        self.assertFalse(snapshot["aruco"]["detected"])
        self.assertTrue(snapshot["aruco"]["detected_last_frame"])
        self.assertTrue(snapshot["pose"]["stale"])
        self.assertFalse(snapshot["pose"]["live"])
        self.assertEqual(snapshot["pose"]["current_markers"], [])
        self.assertEqual(snapshot["pose"]["last_valid_markers"], [self._pose()])

    def test_camera_disconnection_preserves_diagnostics_but_clears_live_data(self):
        state = IntegrationState()
        self._record_frame(state, 1, [{"marker_id": 2}], [self._pose()])
        state.update_camera({"connected": False, "stream_state": "STOPPED"})
        snapshot = state.get_system_snapshot()
        self.assertFalse(snapshot["camera"]["frame_live"])
        self.assertFalse(snapshot["aruco"]["live"])
        self.assertFalse(snapshot["aruco"]["detected"])
        self.assertTrue(snapshot["aruco"]["detected_last_frame"])
        self.assertEqual(snapshot["aruco"]["markers"], [{"marker_id": 2}])
        self.assertFalse(snapshot["pose"]["live"])
        self.assertEqual(snapshot["pose"]["current_markers"], [])
        self.assertEqual(snapshot["pose"]["last_valid_markers"], [self._pose()])

    def test_no_detections_and_recovery_after_new_frame(self):
        state = IntegrationState()
        self._record_frame(state, 1, [{"marker_id": 2}], [self._pose()])
        self._record_frame(state, 2, [], [])
        empty = state.get_system_snapshot()
        self.assertTrue(empty["aruco"]["live"])
        self.assertFalse(empty["aruco"]["detected"])
        self.assertEqual(empty["aruco"]["markers"], [])
        self.assertFalse(empty["pose"]["live"])
        self.assertEqual(empty["pose"]["current_markers"], [])
        self.assertEqual(empty["pose"]["last_valid_markers"], [self._pose()])

        self._record_frame(state, 3, [{"marker_id": 2}], [self._pose()])
        recovered = state.get_system_snapshot()
        self.assertTrue(recovered["camera"]["frame_live"])
        self.assertTrue(recovered["aruco"]["detected"])
        self.assertTrue(recovered["pose"]["live"])

    def test_freshness_thresholds_must_be_positive_finite_numbers(self):
        for value in (0, -1, float("inf"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                IntegrationState(camera_frame_stale_after_seconds=value)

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
    def test_successful_and_repeated_shutdown_are_safe(self):
        runtime = SupraRuntime(enable_imu=False, enable_camera=False, enable_ml=False)
        async def flow():
            await runtime.start()
            await runtime.stop()
            await runtime.stop()
        asyncio.run(flow())
        snapshot = runtime.get_system_snapshot()
        self.assertEqual(snapshot["system_status"], "stopped")
        self.assertEqual(snapshot["health"], "stopped")

    def test_worker_timeout_is_reported_and_shutdown_can_be_retried(self):
        class FakeThread:
            def __init__(self):
                self.alive = True
            def join(self, _timeout):
                pass
            def is_alive(self):
                return self.alive

        class FakeService:
            def __init__(self):
                self.result = False
            def stop(self):
                return self.result

        runtime = SupraRuntime(enable_imu=False, enable_camera=False, enable_ml=False)
        worker = FakeThread()
        service = FakeService()
        async def flow():
            await runtime.start()
            runtime._camera_thread = worker
            runtime.ml_worker = service
            await runtime.stop()
            failed = runtime.get_system_snapshot()
            self.assertEqual(failed["system_status"], "shutdown_failed")
            self.assertEqual(failed["components"]["camera"]["status"], "error")
            self.assertIn("still alive", failed["components"]["camera"]["error"])
            self.assertEqual(failed["components"]["ml"]["status"], "error")
            self.assertIn("ML worker did not stop", failed["components"]["ml"]["error"])
            self.assertTrue(runtime._started)
            worker.alive = False
            service.result = True
            await runtime.stop()
            self.assertEqual(runtime.get_system_snapshot()["system_status"], "stopped")
            self.assertFalse(runtime._started)
        asyncio.run(flow())

    def test_camera_reader_shutdown_failure_is_component_specific(self):
        class FailingReader:
            def __init__(self):
                self.result = False
            def stop(self):
                return self.result

        runtime = SupraRuntime(enable_imu=False, enable_camera=False, enable_ml=False)
        reader = FailingReader()
        async def flow():
            await runtime.start()
            runtime.reader = reader
            await runtime.stop()
            failed = runtime.get_system_snapshot()
            self.assertEqual(failed["system_status"], "shutdown_failed")
            self.assertIn("camera reader did not stop", failed["components"]["camera"]["error"])
            reader.result = True
            await runtime.stop()
            recovered = runtime.get_system_snapshot()
            self.assertEqual(recovered["system_status"], "stopped")
            self.assertIsNone(recovered["components"]["camera"]["error"])
        asyncio.run(flow())

    def test_imu_receiver_exception_during_shutdown_keeps_runtime_unconfirmed(self):
        runtime = SupraRuntime(enable_imu=False, enable_camera=False, enable_ml=False)

        async def flow():
            await runtime.start()
            runtime._imu_stop = asyncio.Event()

            async def failing_receiver():
                await runtime._imu_stop.wait()
                raise RuntimeError("receiver cleanup failed")

            runtime._imu_task = asyncio.create_task(failing_receiver())
            await runtime.stop()
            snapshot = runtime.get_system_snapshot()
            self.assertEqual(snapshot["system_status"], "shutdown_failed")
            self.assertEqual(snapshot["components"]["imu"]["status"], "error")
            self.assertIn("receiver cleanup failed", snapshot["components"]["imu"]["error"])
            self.assertTrue(runtime._started)

            # Retrying must not turn a failed receiver task into a successful stop.
            await runtime.stop()
            self.assertEqual(runtime.get_system_snapshot()["system_status"], "shutdown_failed")
            self.assertTrue(runtime._started)

        asyncio.run(flow())

    def test_imu_shutdown_timeout_is_bounded_and_retryable_without_cancellation(self):
        runtime = SupraRuntime(enable_imu=False, enable_camera=False, enable_ml=False,
                               imu_shutdown_timeout_seconds=0.02)

        async def flow():
            await runtime.start()
            runtime._imu_stop = asyncio.Event()
            release_receiver = asyncio.Event()

            async def delayed_receiver():
                await runtime._imu_stop.wait()
                await release_receiver.wait()

            runtime._imu_task = asyncio.create_task(delayed_receiver())
            await runtime.stop()
            timed_out = runtime.get_system_snapshot()
            self.assertEqual(timed_out["system_status"], "shutdown_failed")
            self.assertIn("did not stop within 0.02s", timed_out["components"]["imu"]["error"])
            self.assertFalse(runtime._imu_task.cancelled())
            self.assertFalse(runtime._imu_task.done())
            self.assertTrue(runtime._started)

            release_receiver.set()
            await runtime.stop()
            self.assertTrue(runtime._imu_task.done())
            self.assertEqual(runtime.get_system_snapshot()["system_status"], "stopped")
            self.assertFalse(runtime._started)

        asyncio.run(flow())

    def test_camera_reader_is_cleaned_up_if_processor_thread_start_fails(self):
        class TrackingReader(FakeReader):
            def __init__(self, url):
                super().__init__(url)
                self.stop_calls = 0

            def stop(self, timeout=None):
                self.stop_calls += 1
                return super().stop(timeout)

        holder = {}
        runtime = SupraRuntime(
            enable_imu=False, enable_camera=True, enable_ml=False,
            stream_config=Path(__file__).resolve().parents[1] / "config" / "stream_config.json",
            camera_url="http://example.invalid/video",
            calibration_path="camera.json", reader_factory=lambda url: holder.setdefault(
                "reader", TrackingReader(url)),
            detector_factory=lambda **opts: FakeDetector(),
            camera_model_factory=_fake_model,
            pose_estimator_factory=lambda model, **opts: FakePoseEstimator(),
        )

        async def flow():
            with patch("supra_core.integration.runtime.threading.Thread.start",
                       side_effect=RuntimeError("processor thread start failed")):
                await runtime.start()
            reader = holder["reader"]
            self.assertTrue(reader.started)
            self.assertTrue(reader.stopped)
            self.assertEqual(reader.stop_calls, 1)
            self.assertEqual(runtime.get_system_snapshot()["components"]["camera"]["status"], "error")
            self.assertEqual(runtime.get_system_snapshot()["system_status"], "running")
            await runtime.stop()
            self.assertEqual(runtime.get_system_snapshot()["system_status"], "stopped")

        asyncio.run(flow())

    def test_camera_reader_cleanup_failure_is_reported_and_retryable(self):
        class FailingCleanupReader(FakeReader):
            def __init__(self, url):
                super().__init__(url)
                self.reader_thread = SimpleNamespace(alive=True)
                self._thread = SimpleNamespace(is_alive=lambda: self.reader_thread.alive)
                self.stop_calls = 0

            def stop(self, timeout=None):
                self.stop_calls += 1
                super().stop(timeout)
                # Simulate stop() claiming success while its worker remains alive.
                return True

        holder = {}
        runtime = SupraRuntime(
            enable_imu=False, enable_camera=True, enable_ml=False,
            stream_config=Path(__file__).resolve().parents[1] / "config" / "stream_config.json",
            camera_url="http://example.invalid/video",
            calibration_path="camera.json", reader_factory=lambda url: holder.setdefault(
                "reader", FailingCleanupReader(url)),
            detector_factory=lambda **opts: FakeDetector(),
            camera_model_factory=_fake_model,
            pose_estimator_factory=lambda model, **opts: FakePoseEstimator(),
        )

        async def flow():
            with patch("supra_core.integration.runtime.threading.Thread.start",
                       side_effect=RuntimeError("processor thread start failed")):
                await runtime.start()
            snapshot = runtime.get_system_snapshot()
            self.assertEqual(snapshot["components"]["camera"]["status"], "error")
            self.assertIn("camera reader thread is still alive", snapshot["components"]["camera"]["error"])
            self.assertEqual(snapshot["system_status"], "degraded")
            self.assertTrue(runtime._started)

            reader = holder["reader"]
            reader.reader_thread.alive = False
            await runtime.stop()
            recovered = runtime.get_system_snapshot()
            self.assertEqual(recovered["system_status"], "stopped")
            self.assertEqual(recovered["components"]["camera"]["status"], "stopped")
            self.assertIsNone(recovered["components"]["camera"]["error"])

        asyncio.run(flow())

    def test_shared_imu_instance_is_injected_into_receiver(self):
        captured = []

        async def fake_serve(service, host, port, stop_event, **kwargs):
            captured.append((service, host, port))
            if kwargs.get("ready_event"):
                kwargs["ready_event"].set()
            if kwargs.get("on_listening"):
                kwargs["on_listening"]()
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

    def test_imu_bind_failure_is_reported_before_start_returns(self):
        async def failed_serve(*_args, **_kwargs):
            raise OSError("port already in use")

        runtime = SupraRuntime(enable_imu=True, enable_camera=False, imu_port=0)
        with patch("tools.imu_receiver.serve_receiver", side_effect=failed_serve):
            async def flow():
                await runtime.start()
                snapshot = runtime.get_system_snapshot()
                self.assertEqual(snapshot["components"]["imu"]["status"], "error")
                self.assertIn("port already in use", snapshot["components"]["imu"]["error"])
                self.assertEqual(snapshot["health"], "degraded")
                await runtime.stop()
                self.assertEqual(runtime.get_system_snapshot()["system_status"], "shutdown_failed")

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
            camera = LocalMjpegServer()
            runtime = SupraRuntime(
                enable_imu=True, enable_camera=True, enable_ml=False,
                camera_url=camera.url, marker_ids=[2],
                allow_provisional=True, imu_host="127.0.0.1", imu_port=port,
                imu_log_dir=Path(directory) / "imu_logs",   # never write into data/logs
            )

            async def flow():
                with patch.object(imu_receiver, "create_csv_logger", return_value=(file, writer)):
                    await runtime.start()
                    try:
                        # Let websockets bind before connecting.
                        await asyncio.sleep(0.05)
                        async with connect(f"ws://127.0.0.1:{port}") as websocket:
                            await websocket.send(json.dumps(_sample_packet()))
                            for _ in range(100):
                                snapshot = runtime.get_system_snapshot()
                                if (snapshot["imu"]["telemetry"] is not None
                                        and snapshot["aruco"]["detected"]
                                        and snapshot["pose"]["markers"]):
                                    break
                                await asyncio.sleep(0.01)
                            snapshot = runtime.get_system_snapshot()
                            json.dumps(snapshot, allow_nan=False)
                            self.assertEqual(snapshot["imu"]["telemetry"]["packet_sequence"], 1)
                            self.assertTrue(snapshot["imu"]["connected"])
                            self.assertTrue(snapshot["camera"]["connected"])
                            self.assertEqual(snapshot["aruco"]["markers"][0]["marker_id"], 2)
                            self.assertTrue(snapshot["pose"]["markers"][0]["valid"])
                            self.assertFalse(snapshot["pose"]["calibration_accepted"])
                    finally:
                        await runtime.stop()
                file.close()

            try:
                asyncio.run(flow())
            finally:
                camera.close()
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
            self.assertEqual(snapshot["ml"]["model_type"], "solnet_binary")
            self.assertEqual(snapshot["ml"]["model_status"], "error")
            self.assertTrue(snapshot["ml"]["model_path"].endswith(
                "fold_05\\solnet_binary_fold_05_best.pth"
            ))
        finally:
            asyncio.run(runtime.stop())

    def test_ml_disabled_and_runtime_shutdown(self):
        runtime = SupraRuntime(enable_imu=False, enable_camera=False, enable_ml=False)
        async def flow():
            await runtime.start()
            snapshot = runtime.get_system_snapshot()
            self.assertEqual(snapshot["ml"]["status"], "disabled")
            self.assertEqual(snapshot["camera"]["stream_state"], "IDLE")
            imu = runtime.get_imu_snapshot()
            self.assertFalse(imu["enabled"])
            self.assertFalse(imu["connected"])
            self.assertEqual(imu["connection_status"], "disconnected")
            self.assertIsNone(imu["telemetry"])
            self.assertIsNone(imu["raw"])
            self.assertIsNone(imu["calibrated"])
            self.assertTrue(imu["telemetry_stale"])
            await runtime.stop()
        asyncio.run(flow())
        self.assertEqual(runtime.get_system_snapshot()["system_status"], "stopped")

    def test_imu_packets_and_freshness_are_visible_in_system_snapshot(self):
        runtime = SupraRuntime(enable_imu=True, enable_camera=False,
                               imu_stale_after_seconds=0.02)
        runtime.imu_service = IMUTelemetryService(stale_after_seconds=0.02)
        runtime.imu_service.mark_connected()
        runtime.imu_service.update(_sample_packet())
        runtime.telemetry_state.set_receiver_status("imu", "listening")
        runtime.telemetry_state.set_connection("imu", True)
        runtime.telemetry_state.update_imu(_sample_packet())
        snapshot = runtime.get_system_snapshot()
        self.assertTrue(snapshot["imu"]["connected"])
        self.assertTrue(snapshot["imu"]["fresh"])
        self.assertEqual(snapshot["imu"]["telemetry"]["packet_sequence"], 1)
        time.sleep(0.03)
        self.assertFalse(runtime.get_imu_snapshot()["fresh"])

    def test_disconnected_recent_imu_packet_is_not_reported_live(self):
        runtime = SupraRuntime(enable_imu=False, enable_camera=False, imu_stale_after_seconds=5.0)
        runtime.imu_service = IMUTelemetryService(stale_after_seconds=5.0)
        runtime.imu_service.update(_sample_packet())
        runtime.telemetry_state.set_receiver_status("imu", "listening")
        runtime.telemetry_state.update_imu(_sample_packet())

        imu = runtime.get_imu_snapshot()
        self.assertFalse(imu["connected"])
        self.assertTrue(imu["packet_fresh"])
        self.assertFalse(imu["fresh"])
        self.assertFalse(imu["telemetry_fresh"])

        snapshot = runtime.get_system_snapshot()
        self.assertTrue(snapshot["imu"]["packet_fresh"])
        self.assertFalse(snapshot["imu"]["fresh"])
        self.assertFalse(snapshot["imu"]["telemetry_fresh"])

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
        async def fake_serve(_service, _host, _port, stop_event, **kwargs):
            if kwargs.get("ready_event"):
                kwargs["ready_event"].set()
            if kwargs.get("on_listening"):
                kwargs["on_listening"]()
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
