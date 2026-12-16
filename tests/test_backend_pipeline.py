"""Tests for Phase 2 FastAPI vision pipeline integration."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import cv2
from fastapi import APIRouter
from fastapi.testclient import TestClient
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.main import create_app
from src.markers.aruco_pose import marker_object_points
from src.video.stream_reader import FramePacket, StreamState


def _marker_jpeg(
    ids_and_centers: list[tuple[int, tuple[int, int]]],
    *,
    size: tuple[int, int] = (640, 480),
    side: int = 140,
) -> bytes:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    canvas = np.full((size[1], size[0]), 255, dtype=np.uint8)
    for marker_id, (cx, cy) in ids_and_centers:
        marker = cv2.aruco.generateImageMarker(dictionary, marker_id, side, borderBits=1)
        x0 = cx - side // 2
        y0 = cy - side // 2
        canvas[y0 : y0 + side, x0 : x0 + side] = marker
    bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return buf.tobytes()


def _projected_pose_jpeg(
    *,
    marker_id: int = 0,
    size: tuple[int, int] = (1280, 720),
    side_m: float = 0.095,
) -> bytes:
    k_mat = np.array(
        [[950.0, 0.0, size[0] / 2.0], [0.0, 950.0, size[1] / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist = np.zeros(5, dtype=np.float64)
    rvec = np.array([np.pi, 0.0, 0.0], dtype=np.float64)
    tvec = np.array([0.05, -0.02, 0.65], dtype=np.float64)
    obj = marker_object_points(side_m)
    img_pts, _ = cv2.projectPoints(obj, rvec, tvec, k_mat, dist)
    dst_quad = img_pts.reshape(4, 2).astype(np.float32)

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    src_side = 400
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, src_side, borderBits=1)
    src_quad = np.array(
        [[-0.5, -0.5], [src_side - 0.5, -0.5], [src_side - 0.5, src_side - 0.5], [-0.5, src_side - 0.5]],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(src_quad, dst_quad)
    canvas = np.full((size[1], size[0]), 255, dtype=np.uint8)
    cv2.warpPerspective(
        marker,
        homography,
        size,
        dst=canvas,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_TRANSPARENT,
    )
    bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return buf.tobytes()


def _write_intrinsics(
    results_dir: Path,
    run_id: str,
    *,
    quality_status: str = "PASS",
    width: int = 1280,
    height: int = 720,
    rms: float = 0.25,
) -> Path:
    run_dir = results_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "supra.camera_intrinsics",
        "schema_version": 1,
        "image_width": width,
        "image_height": height,
        "camera_matrix": [
            [950.0, 0.0, width / 2.0],
            [0.0, 950.0, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
        "dist_model": "k1k2p1p2",
        "rms_reprojection_error_px": rms,
        "views_used": 30,
        "metadata": {
            "quality_status": quality_status,
            "warnings": ["Provisional test warning"] if quality_status != "PASS" else [],
        },
    }
    target = run_dir / "camera_intrinsics.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    return target


class FakeStreamReader:
    """In-memory synthetic frame source implementing the StreamReader contract."""

    def __init__(
        self,
        url: str,
        *,
        frames: list[bytes],
        fps: float = 40.0,
        event_log: list[str] | None = None,
        **reader_kwargs,
    ) -> None:
        self.url = url
        self.reader_kwargs = reader_kwargs
        self._frames = list(frames)
        self._period = 1.0 / fps
        self._event_log = event_log
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: FramePacket | None = None
        self._seq = 0
        self._history: list[tuple[float, float, int, int, int]] = []
        self.state = StreamState.IDLE
        self.stop_called = False

    @property
    def is_connected(self) -> bool:
        return self.state == StreamState.CONNECTED

    def start(self) -> "FakeStreamReader":
        self._stop.clear()
        self.state = StreamState.CONNECTED
        if self._event_log is not None:
            self._event_log.append("reader.start")
        self._thread = threading.Thread(target=self._run, name="FakeStreamReader", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        idx = 0
        while not self._stop.is_set():
            if self._frames:
                jpeg = self._frames[idx % len(self._frames)]
                idx += 1
                now_wall = time.time()
                now_mono = time.perf_counter()
                with self._cond:
                    self._seq += 1
                    self._history.append((now_wall, now_mono, self._seq, len(jpeg), 1))
                    if len(self._history) > 200:
                        self._history = self._history[-200:]
                    self._latest = FramePacket(
                        jpeg=jpeg,
                        seq=self._seq,
                        arrival_time=now_wall,
                        arrival_mono=now_mono,
                        size_bytes=len(jpeg),
                        frames_in_read=1,
                        index_in_read=0,
                        part_index=self._seq,
                    )
                    self._cond.notify_all()
            self._stop.wait(self._period)

    def get_latest(self, newer_than: int = 0, timeout: float | None = None) -> FramePacket | None:
        with self._cond:
            if timeout is not None and timeout > 0:
                deadline = time.monotonic() + timeout
                while (
                    (self._latest is None or self._latest.seq <= newer_than)
                    and not self._stop.is_set()
                ):
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    self._cond.wait(rem)
            pkt = self._latest
        if pkt is None or pkt.seq <= newer_than:
            return None
        return pkt

    def stop(self, timeout: float | None = None) -> bool:
        self.stop_called = True
        if self._event_log is not None:
            self._event_log.append("reader.stop")
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout if timeout is not None else 2.0)
        self.state = StreamState.STOPPED
        return True

    def stats(self) -> dict:
        return {
            "state": self.state,
            "frames_received": self._seq,
            "bytes_received": sum(e[3] for e in self._history),
            "connects": 1,
            "disconnects": 0,
            "connect_attempts": 1,
            "bad_frames": 0,
            "resyncs": 0,
            "last_error": None,
        }

    def arrival_history(self) -> list[tuple[float, float, int, int, int]]:
        with self._cond:
            return list(self._history)


def _wait_until(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return bool(predicate())


def _pipeline_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "SUPRA-Vision-Pipeline" and t.is_alive()]


class TestBackendPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.config_dir = self.root / "config"
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.config_dir / "stream_config.json"
        self.results_dir = self.root / "data" / "calibration" / "results"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.default_jpeg = _marker_jpeg([(0, (200, 240)), (1, (440, 240))])

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_config(self, payload) -> None:
        if isinstance(payload, str):
            self.config_path.write_text(payload, encoding="utf-8")
        else:
            self.config_path.write_text(json.dumps(payload), encoding="utf-8")

    def _make_app(
        self,
        *,
        frames: list[bytes] | None = None,
        created_readers: list[FakeStreamReader] | None = None,
        event_log: list[str] | None = None,
    ):
        frame_list = [self.default_jpeg] if frames is None else frames

        def factory(url: str, **kwargs):
            reader = FakeStreamReader(url, frames=frame_list, event_log=event_log, **kwargs)
            if created_readers is not None:
                created_readers.append(reader)
            return reader

        return create_app(
            repo_root=self.root,
            stream_config_path=self.config_path,
            calibration_results_dir=self.results_dir,
            reader_factory=factory,
        )

    def test_01_initial_idle_status_and_inert_import(self) -> None:
        app = self._make_app()
        self.assertEqual(_pipeline_threads(), [])
        with TestClient(app) as client:
            resp = client.get("/api/pipeline/status")

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "idle")
        self.assertFalse(body["running"])
        self.assertFalse(body["has_frame"])
        self.assertFalse(body["pose"]["enabled"])
        self.assertFalse(body["ml"]["enabled"])
        self.assertEqual(body["pose"]["pose_frame"], "camera_relative_marker")

    def test_02_valid_and_invalid_stream_configuration(self) -> None:
        created: list[FakeStreamReader] = []
        self._write_config(
            {
                "stream_url": "http://10.200.4.79:8080/video",
                "reader": {
                    "connect_timeout_s": 4.0,
                    "read_timeout_s": 2.5,
                    "reconnect_delay_s": 0.5,
                    "max_reconnect_delay_s": 8.0,
                    "username": "cam_user",
                    "password": "cam_secret_password",
                },
            }
        )
        app = self._make_app(created_readers=created)
        with TestClient(app) as client:
            start_resp = client.post("/api/pipeline/start")
            self.assertEqual(start_resp.status_code, 200)
            self.assertNotIn("cam_secret_password", start_resp.text)
            self.assertNotIn("cam_user", start_resp.text)
            self.assertEqual(created[0].reader_kwargs["connect_timeout"], 4.0)
            self.assertEqual(created[0].reader_kwargs["username"], "cam_user")
            self.assertEqual(created[0].reader_kwargs["password"], "cam_secret_password")
            self.assertEqual(client.post("/api/pipeline/stop").status_code, 200)

        for bad_cfg in (
            "{bad json",
            ["not", "an", "object"],
            {"stream_url": "rtsp://10.200.4.79:8080/video"},
            {"stream_url": "http://10.200.4.79:8080/video", "reader": {"read_timeout_s": -1}},
            {"stream_url": "http://10.200.4.79:8080/video", "reader": "invalid"},
        ):
            with self.subTest(bad_cfg=bad_cfg):
                self._write_config(bad_cfg)
                bad_app = self._make_app()
                with TestClient(bad_app) as client:
                    resp = client.post("/api/pipeline/start")
                    status = client.get("/api/pipeline/status").json()
                self.assertEqual(resp.status_code, 400)
                self.assertEqual(status["status"], "idle")

    def test_03_missing_and_placeholder_url(self) -> None:
        # Missing file
        app = self._make_app()
        with TestClient(app) as client:
            self.assertEqual(client.post("/api/pipeline/start").status_code, 400)

        # Empty file, missing stream_url key, and PHONE_IP placeholder
        for cfg in ("", {}, {"stream_url": "http://PHONE_IP:8080/video"}):
            with self.subTest(cfg=cfg):
                self._write_config(cfg)
                with TestClient(app) as client:
                    resp = client.post("/api/pipeline/start")
                self.assertEqual(resp.status_code, 400)

    def test_04_calibration_provisional_enforcement_and_pose_frame(self) -> None:
        self._write_config({"stream_url": "http://10.200.4.79:8080/video"})
        _write_intrinsics(self.results_dir, "run_fail", quality_status="FAIL", rms=0.62)
        _write_intrinsics(self.results_dir, "run_pass", quality_status="PASS", rms=0.21)

        pose_jpeg = _projected_pose_jpeg(marker_id=0, size=(1280, 720), side_m=0.095)
        app = self._make_app(frames=[pose_jpeg])

        with TestClient(app) as client:
            # FAIL calibration rejected without allow_provisional
            refused = client.post(
                "/api/pipeline/start",
                json={"calibration_run_id": "run_fail", "allow_provisional": False},
            )
            self.assertEqual(refused.status_code, 400)

            # FAIL calibration allowed when allow_provisional=True, explicitly marked provisional
            allowed = client.post(
                "/api/pipeline/start",
                json={"calibration_run_id": "run_fail", "allow_provisional": True},
            )
            self.assertEqual(allowed.status_code, 200)
            self.assertTrue(
                _wait_until(lambda: len(client.get("/api/pipeline/status").json()["pose"]["current_poses"]) > 0)
            )
            prov_status = client.get("/api/pipeline/status").json()
            self.assertTrue(prov_status["pose"]["enabled"])
            self.assertEqual(prov_status["pose"]["quality_status"], "FAIL")
            self.assertFalse(prov_status["pose"]["calibration_accepted"])
            self.assertTrue(prov_status["pose"]["provisional"])
            self.assertEqual(prov_status["pose"]["pose_frame"], "camera_relative_marker")
            self.assertIn("not global UAV position", prov_status["pose"]["note"])
            self.assertFalse(prov_status["pose"]["current_poses"][0]["calibration_accepted"])
            self.assertTrue(prov_status["pose"]["current_poses"][0]["provisional"])
            client.post("/api/pipeline/stop")

            # PASS calibration works without allow_provisional
            pass_resp = client.post(
                "/api/pipeline/start",
                json={"calibration_run_id": "run_pass", "allow_provisional": False},
            )
            self.assertEqual(pass_resp.status_code, 200)
            self.assertTrue(
                _wait_until(lambda: len(client.get("/api/pipeline/status").json()["pose"]["current_poses"]) > 0)
            )
            pass_status = client.get("/api/pipeline/status").json()
            self.assertTrue(pass_status["pose"]["calibration_accepted"])
            self.assertFalse(pass_status["pose"]["provisional"])
            self.assertTrue(pass_status["pose"]["current_poses"][0]["valid"])
            self.assertAlmostEqual(pass_status["pose"]["current_poses"][0]["distance_m"], 0.653, delta=0.05)
            client.post("/api/pipeline/stop")

        # ImageSizeMismatchError does not crash processing thread
        mismatch_app = self._make_app(frames=[_marker_jpeg([(0, (200, 240))], size=(640, 480))])
        with TestClient(mismatch_app) as client:
            resp = client.post("/api/pipeline/start", json={"calibration_run_id": "run_pass"})
            self.assertEqual(resp.status_code, 200)
            self.assertTrue(
                _wait_until(
                    lambda: client.get("/api/pipeline/status").json()["pose"]["frames_refused_size_mismatch"] >= 1
                )
            )
            mismatch_status = client.get("/api/pipeline/status").json()
            self.assertTrue(mismatch_status["running"])
            self.assertFalse(mismatch_status["pose"]["current_frame_size_ok"])
            client.post("/api/pipeline/stop")

    def test_05_calibration_path_traversal_rejection(self) -> None:
        self._write_config({"stream_url": "http://10.200.4.79:8080/video"})
        outside_file = self.root / "outside_intrinsics.json"
        outside_file.write_text("{}", encoding="utf-8")

        app = self._make_app()
        with TestClient(app) as client:
            for bad_payload in (
                {"calibration_run_id": "../outside"},
                {"calibration_run_id": "nested/run"},
                {"calibration_run_id": ".."},
                {"calibration_path": "../outside_intrinsics.json"},
                {"calibration_path": "../../outside_intrinsics.json"},
                {"calibration_path": str(outside_file)},
            ):
                with self.subTest(bad_payload=bad_payload):
                    resp = client.post("/api/pipeline/start", json=bad_payload)
                    self.assertEqual(resp.status_code, 400)

    def test_06_missing_ml_checkpoint_graceful_degradation_and_demo_mode(self) -> None:
        self._write_config({"stream_url": "http://10.200.4.79:8080/video"})
        empty_data_root = self.root / "empty_supra_dataset"
        env_overrides = {
            "SUPRA_DATA_ROOT": str(empty_data_root),
            "SUPRA_MODEL_PATH": str(empty_data_root / "models" / "missing_3class.pth"),
            "SUPRA_SOLNET_BINARY_MODEL_PATH": str(empty_data_root / "models" / "missing_binary.pth"),
        }
        with mock.patch.dict(os.environ, env_overrides):
            app = self._make_app()
            with TestClient(app) as client:
                for mode in ("3class", "binary"):
                    resp = client.post("/api/pipeline/start", json={"ml_mode": mode})
                    self.assertEqual(resp.status_code, 200)
                    self.assertTrue(
                        _wait_until(
                            lambda: client.get("/api/pipeline/status").json()["detection"]["frames_processed"] >= 1
                        )
                    )
                    st = client.get("/api/pipeline/status").json()
                    self.assertTrue(st["running"])
                    self.assertTrue(st["ml"]["enabled"])
                    self.assertFalse(st["ml"]["available"])
                    self.assertFalse(st["ml"]["model_trained"])
                    self.assertIn("FileNotFoundError", st["ml"]["unavailable_reason"])
                    self.assertEqual(st["detection"]["current_ids"], [0, 1])
                    client.post("/api/pipeline/stop")

                # Explicit demo mode runs untrained 3-class model clearly marked untrained
                demo_resp = client.post(
                    "/api/pipeline/start",
                    json={"ml_mode": "demo", "ml_interval_s": 0.05},
                )
                self.assertEqual(demo_resp.status_code, 200)
                self.assertTrue(
                    _wait_until(
                        lambda: client.get("/api/pipeline/status").json()["ml"]["inferences_completed"] >= 1,
                        timeout=6.0,
                    )
                )
                demo_st = client.get("/api/pipeline/status").json()
                self.assertTrue(demo_st["ml"]["available"])
                self.assertFalse(demo_st["ml"]["model_trained"])
                self.assertEqual(demo_st["ml"]["latest_result"]["prediction"]["status"], "untrained_demo")
                self.assertIsNone(demo_st["ml"]["latest_result"]["prediction"]["predicted_class"])
                client.post("/api/pipeline/stop")

    def test_07_successful_pipeline_start_and_detection(self) -> None:
        self._write_config({"stream_url": "http://10.200.4.79:8080/video"})
        app = self._make_app()
        with TestClient(app) as client:
            resp = client.post("/api/pipeline/start", json={"ids": [0, 1]})
            self.assertEqual(resp.status_code, 200)
            self.assertTrue(
                _wait_until(lambda: client.get("/api/pipeline/status").json()["detection"]["frames_processed"] >= 2)
            )
            st = client.get("/api/pipeline/status").json()
            self.assertEqual(st["status"], "running")
            self.assertTrue(st["running"])
            self.assertTrue(st["has_frame"])
            self.assertEqual(st["detection"]["current_ids"], [0, 1])
            self.assertEqual(len(st["detection"]["current_detections"]), 2)
            client.post("/api/pipeline/stop")

    def test_08_duplicate_start_conflict(self) -> None:
        self._write_config({"stream_url": "http://10.200.4.79:8080/video"})
        app = self._make_app()
        with TestClient(app) as client:
            first = client.post("/api/pipeline/start")
            second = client.post("/api/pipeline/start")
            self.assertEqual(first.status_code, 200)
            self.assertEqual(second.status_code, 409)
            self.assertTrue(client.get("/api/pipeline/status").json()["running"])
            client.post("/api/pipeline/stop")

    def test_09_successful_stop_and_repeated_stop(self) -> None:
        self._write_config({"stream_url": "http://10.200.4.79:8080/video"})
        app = self._make_app()
        with TestClient(app) as client:
            self.assertEqual(client.post("/api/pipeline/start").status_code, 200)
            stop1 = client.post("/api/pipeline/stop")
            stop2 = client.post("/api/pipeline/stop")

        self.assertEqual(stop1.status_code, 200)
        self.assertEqual(stop1.json()["status"], "idle")
        self.assertFalse(stop1.json()["running"])
        self.assertEqual(stop2.status_code, 200)
        self.assertEqual(stop2.json()["status"], "idle")

    def test_10_and_11_snapshot_valid_jpeg_and_raw_annotated_separation(self) -> None:
        self._write_config({"stream_url": "http://10.200.4.79:8080/video"})
        app = self._make_app()
        with TestClient(app) as client:
            client.post("/api/pipeline/start")
            self.assertTrue(_wait_until(lambda: client.get("/api/pipeline/status").json()["has_frame"]))

            raw_resp = client.get("/api/video/snapshot?annotated=false")
            ann_resp = client.get("/api/video/snapshot?annotated=true")

            self.assertEqual(raw_resp.status_code, 200)
            self.assertEqual(ann_resp.status_code, 200)
            self.assertEqual(raw_resp.headers["content-type"], "image/jpeg")
            self.assertEqual(ann_resp.headers["content-type"], "image/jpeg")

            self.assertTrue(raw_resp.content.startswith(b"\xff\xd8"))
            self.assertTrue(raw_resp.content.endswith(b"\xff\xd9"))
            self.assertTrue(ann_resp.content.startswith(b"\xff\xd8"))
            self.assertTrue(ann_resp.content.endswith(b"\xff\xd9"))

            self.assertEqual(raw_resp.content, self.default_jpeg)
            self.assertNotEqual(ann_resp.content, raw_resp.content)

            raw_img = cv2.imdecode(np.frombuffer(raw_resp.content, np.uint8), cv2.IMREAD_COLOR)
            ann_img = cv2.imdecode(np.frombuffer(ann_resp.content, np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(raw_img)
            self.assertIsNotNone(ann_img)
            self.assertFalse(np.array_equal(raw_img, ann_img))

            client.post("/api/pipeline/stop")

    def test_12_mjpeg_response_content_type_and_boundaries(self) -> None:
        self._write_config({"stream_url": "http://10.200.4.79:8080/video"})
        app = self._make_app()
        with TestClient(app) as client:
            idle_mjpeg = client.get("/api/video/mjpeg")
            self.assertEqual(idle_mjpeg.status_code, 409)

            self.assertEqual(client.post("/api/pipeline/start").status_code, 200)
            self.assertTrue(_wait_until(lambda: client.get("/api/pipeline/status").json()["has_frame"]))

            collected = bytearray()
            with client.stream("GET", "/api/video/mjpeg") as stream_resp:
                self.assertEqual(stream_resp.status_code, 200)
                self.assertIn(
                    "multipart/x-mixed-replace; boundary=frame",
                    stream_resp.headers["content-type"],
                )
                for chunk in stream_resp.iter_raw():
                    collected.extend(chunk)
                    if b"--frame\r\n" in collected and b"\xff\xd9\r\n" in collected:
                        break

            self.assertIn(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ", bytes(collected))
            self.assertIn(b"\xff\xd8", bytes(collected))
            self.assertIn(b"\xff\xd9", bytes(collected))
            client.post("/api/pipeline/stop")

    def test_13_no_frame_snapshot_behavior(self) -> None:
        self._write_config({"stream_url": "http://10.200.4.79:8080/video"})
        app = self._make_app(frames=[])
        with TestClient(app) as client:
            idle_snap = client.get("/api/video/snapshot")
            self.assertEqual(idle_snap.status_code, 409)

            self.assertEqual(client.post("/api/pipeline/start").status_code, 200)
            no_frame_snap = client.get("/api/video/snapshot")
            self.assertEqual(no_frame_snap.status_code, 503)
            client.post("/api/pipeline/stop")

    def test_14_processing_thread_ml_stop_order_and_pose_csv_cleanup(self) -> None:
        self._write_config({"stream_url": "http://10.200.4.79:8080/video"})
        _write_intrinsics(self.results_dir, "run_pass", quality_status="PASS")
        pose_jpeg = _projected_pose_jpeg(marker_id=0, size=(1280, 720), side_m=0.095)
        event_log: list[str] = []
        created: list[FakeStreamReader] = []

        app = self._make_app(frames=[pose_jpeg], created_readers=created, event_log=event_log)

        class TrackingMlWorker:
            def __init__(self, reader, classifier=None, inference_interval=1.0):
                self.reader = reader
                self.inference_interval = inference_interval

            def start(self):
                event_log.append("ml.start")

            def stop(self, timeout=5.0):
                event_log.append("ml.stop")

            def get_status(self):
                return {
                    "running": True,
                    "last_frame_seq": 1,
                    "latest_result": {
                        "frame_seq": 1,
                        "prediction": {
                            "status": "untrained_demo",
                            "predicted_class": None,
                            "raw_prediction": "clean",
                            "confidence": 50.0,
                            "inference_time_ms": 1.0,
                        },
                    },
                    "last_error": None,
                    "inferences_completed": 1,
                    "inference_errors": 0,
                    "frames_skipped_total": 0,
                    "inference_interval_s": self.inference_interval,
                }

        with mock.patch("ml.video_worker.SUPRAVideoWorker", TrackingMlWorker), mock.patch(
            "ml.inference.SUPRAClassifier", return_value=mock.MagicMock(is_trained=False)
        ):
            with TestClient(app) as client:
                start_resp = client.post(
                    "/api/pipeline/start",
                    json={
                        "calibration_run_id": "run_pass",
                        "record_pose_csv": True,
                        "ml_mode": "demo",
                    },
                )
                self.assertEqual(start_resp.status_code, 200)
                pose_csv_rel = start_resp.json()["config"]["pose_csv_path"]
                self.assertIsNotNone(pose_csv_rel)
                self.assertGreaterEqual(len(_pipeline_threads()), 1)
                self.assertTrue(
                    _wait_until(
                        lambda: client.get("/api/pipeline/status").json()["pose"]["frames_with_pose_attempt"] >= 1
                    )
                )
                # Do NOT call /stop manually: verify lifespan exit cleans up thread, ML, CSV, and reader.

        self.assertEqual(_pipeline_threads(), [])
        self.assertTrue(created[0].stop_called)
        self.assertLess(event_log.index("ml.stop"), event_log.index("reader.stop"))
        pose_csv_file = self.root / pose_csv_rel
        self.assertTrue(pose_csv_file.is_file())
        csv_lines = pose_csv_file.read_text(encoding="utf-8").splitlines()
        self.assertGreaterEqual(len(csv_lines), 2)

    def test_15_http_exception_status_codes_preserved_and_500_isolated(self) -> None:
        self._write_config({"stream_url": "http://10.200.4.79:8080/video"})
        app = self._make_app()
        crash_router = APIRouter()

        @crash_router.get("/api/test-boom")
        def _boom():
            raise RuntimeError("boom")

        app.include_router(crash_router)

        with TestClient(app, raise_server_exceptions=False) as client:
            # 422 Pydantic cross-field validation (ml_threshold without binary mode)
            r422 = client.post("/api/pipeline/start", json={"ml_mode": "none", "ml_threshold": 0.8})
            self.assertEqual(r422.status_code, 422)

            # 400 Invalid ArUco dictionary
            r400 = client.post("/api/pipeline/start", json={"dictionary": "DICT_DOES_NOT_EXIST"})
            self.assertEqual(r400.status_code, 400)

            # 409 Snapshot when pipeline is not running
            r409 = client.get("/api/video/snapshot")
            self.assertEqual(r409.status_code, 409)

            # 404 Non-existent endpoint
            r404 = client.get("/api/nonexistent")
            self.assertEqual(r404.status_code, 404)

            # 500 Unexpected non-HTTP exception still handled cleanly
            r500 = client.get("/api/test-boom")
            self.assertEqual(r500.status_code, 500)
            self.assertEqual(r500.json(), {"detail": "Internal server error."})

    def test_16_pipeline_config_snapshot_synchronization_across_start_status_and_stop(self) -> None:
        self._write_config({"stream_url": "http://10.200.4.79:8080/video"})
        _write_intrinsics(self.results_dir, "run_sync", quality_status="PASS", rms=0.22)
        pose_jpeg = _projected_pose_jpeg(marker_id=3, size=(1280, 720), side_m=0.095)
        app = self._make_app(frames=[pose_jpeg])

        start_payload = {
            "calibration_run_id": "run_sync",
            "allow_provisional": False,
            "dictionary": "DICT_4X4_50",
            "marker_size_m": 0.095,
            "ml_mode": "none",
            "ml_interval_s": 1.0,
            "ml_threshold": None,
            "record_pose_csv": True,
        }

        with TestClient(app) as client:
            started = client.post("/api/pipeline/start", json=start_payload)
            self.assertEqual(started.status_code, 200)
            start_body = started.json()
            self.assertEqual(start_body["status"], "running")
            self.assertEqual(start_body["config"]["calibration_run_id"], "run_sync")
            self.assertTrue(start_body["config"]["record_pose_csv"])
            self.assertIsNotNone(start_body["config"]["pose_csv_path"])
            self.assertEqual(start_body["config"]["marker_size_m"], 0.095)
            self.assertEqual(start_body["config"]["dictionary"], "DICT_4X4_50")
            self.assertEqual(start_body["config"]["ml_mode"], "none")

            self.assertTrue(
                _wait_until(
                    lambda: len(client.get("/api/pipeline/status").json()["pose"]["current_poses"]) > 0
                )
            )
            polled = client.get("/api/pipeline/status").json()
            self.assertEqual(polled["status"], "running")
            self.assertEqual(polled["pose"]["calibration_run_id"], "run_sync")
            self.assertTrue(polled["pose"]["calibration_accepted"])
            self.assertEqual(polled["config"]["calibration_run_id"], "run_sync")
            self.assertTrue(polled["config"]["record_pose_csv"])
            self.assertEqual(polled["config"]["pose_csv_path"], start_body["config"]["pose_csv_path"])

            stopped = client.post("/api/pipeline/stop")
            self.assertEqual(stopped.status_code, 200)
            self.assertEqual(stopped.json()["status"], "idle")

            idle_status = client.get("/api/pipeline/status").json()
            self.assertEqual(idle_status["status"], "idle")
            self.assertFalse(idle_status["running"])
            self.assertFalse(idle_status["pose"]["enabled"])
            self.assertEqual(idle_status["config"]["calibration_run_id"], "run_sync")
            self.assertTrue(idle_status["config"]["record_pose_csv"])

    def test_supra_marker_ids_accepted_and_others_rejected(self) -> None:
        self._write_config({"stream_url": "http://10.200.4.79:8080/video"})
        centers = [(110, 120), (320, 120), (530, 120), (110, 350), (320, 350), (530, 350)]
        frame = _marker_jpeg(list(zip((0, 1, 2, 3, 4, 17), centers)))
        app = self._make_app(frames=[frame])
        with TestClient(app) as client:
            for payload, expected in (({}, [0, 1, 2, 3, 4]), ({"ids": [4, 17]}, [4])):
                with self.subTest(payload=payload):
                    self.assertEqual(client.post("/api/pipeline/start", json=payload).status_code, 200)
                    self.assertTrue(_wait_until(
                        lambda: client.get("/api/pipeline/status").json()["detection"]["current_detections"]))
                    st = client.get("/api/pipeline/status").json()
                    self.assertEqual(st["config"]["allowed_ids"], expected)
                    self.assertEqual(st["detection"]["current_ids"], expected)
                    self.assertEqual(
                        [d["marker_id"] for d in st["detection"]["current_detections"]], expected)
                    self.assertNotIn("17", st["detection"]["per_id"])
                    client.post("/api/pipeline/stop")
            only_17 = client.post("/api/pipeline/start", json={"ids": [17]})
            self.assertEqual(only_17.status_code, 400)
            self.assertIn("not SUPRA markers", only_17.json()["detail"])

    def test_readings_expire_two_seconds_after_the_last_frame(self) -> None:
        self._write_config({"stream_url": "http://10.200.4.79:8080/video"})
        _write_intrinsics(self.results_dir, "run_pass", quality_status="PASS")
        readers: list[FakeStreamReader] = []
        jpeg = _projected_pose_jpeg(marker_id=4, side_m=0.093)
        app = self._make_app(frames=[jpeg], created_readers=readers)

        def status() -> dict:
            return client.get("/api/pipeline/status").json()

        with TestClient(app) as client:
            client.post("/api/pipeline/start",
                        json={"calibration_run_id": "run_pass", "marker_size_m": 0.093})
            self.assertTrue(_wait_until(lambda: status()["pose"]["current_poses"]))
            time.sleep(2.3)                                  # frames keep coming: stays live
            live = status()
            self.assertTrue(live["pose"]["current_poses"][0]["valid"])
            self.assertAlmostEqual(live["pose"]["current_poses"][0]["distance_m"], 0.653, delta=0.02)

            readers[0]._stop.set()                           # frames stop; still "connected"
            frozen_at = time.monotonic()
            marked = client.get("/api/video/snapshot").content
            service = client.app.state.vision_pipeline
            revision = service._preview_rev
            self.assertTrue(status()["detection"]["current_detections"])
            self.assertTrue(_wait_until(lambda: not status()["detection"]["current_detections"]))
            self.assertAlmostEqual(time.monotonic() - frozen_at, 2.0, delta=0.4)
            self.assertTrue(_wait_until(lambda: not status()["detection"]["current_ids"], timeout=0.5))
            lost = status()
            self.assertTrue(lost["running"])
            self.assertEqual(lost["detection"]["current_ids"], [])
            self.assertEqual(lost["pose"]["current_poses"], [])
            self.assertGreater(lost["detection"]["per_id"]["4"]["frames_seen"], 0)

            # An open video page receives a new picture, without the drawn marker and pose.
            frame = service.wait_for_frame(revision + 1, timeout=2.0)
            self.assertIsNotNone(frame)
            clean, drawn, shown = (
                cv2.resize(cv2.imdecode(np.frombuffer(b, np.uint8), 1), (960, 540)).astype(int)[200:]
                for b in (jpeg, marked, frame[0])
            )
            self.assertGreater(np.abs(drawn - clean).max(), 100)
            self.assertLess(np.abs(shown - clean).max(), 80)
            self.assertLess(np.abs(shown - clean).mean(), np.abs(drawn - clean).mean() / 3)
            client.post("/api/pipeline/stop")


if __name__ == "__main__":
    unittest.main()
