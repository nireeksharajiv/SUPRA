r"""
Tests for tools/aruco_live.py (live ArUco detection preview).

No phone, no printed markers and no calibration are needed:
  * LiveStats is tested with hand-made DetectionResults and a fake clock.
  * The live loop runs against a local MJPEG server (127.0.0.1) that sends
    synthetic frames - markers 0 and 1 in two of every three frames, none in
    the third - and drops its first connection once.
  * The window path runs with OpenCV's window functions replaced by a fake.
  * Pose (v2): 1280x720 frames with markers rendered at KNOWN poses, and
    temporary calibration files (PASS, FAIL, broken). These check the
    integration and arithmetic only - not real-world accuracy.

Run from the project folder (PowerShell):
    python -m unittest tests.test_aruco_live -v
"""

import contextlib
import importlib.util
import io
import json
import logging
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.markers.aruco_detector import (ArucoMarkerDetector, DetectionResult,   # noqa: E402
                                        MarkerDetection)
from src.video.stream_reader import FramePacket, StreamReader, StreamState      # noqa: E402

_spec = importlib.util.spec_from_file_location("aruco_live", os.path.join(ROOT, "tools", "aruco_live.py"))
AL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AL)

if not os.environ.get("SUPRA_TEST_LOGS"):
    logging.getLogger("supra").setLevel(logging.CRITICAL)

TOKEN = "Ba4oTvQMY8ew04N8dcnM"
W, H = 640, 480


def marker_frame(ids_and_pos, size=(W, H), side=120):
    """White frame with DICT_4X4_50 markers (white around them) at given top-left positions."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    img = np.full((size[1], size[0]), 255, np.uint8)
    for marker_id, (x, y) in ids_and_pos:
        img[y:y + side, x:x + side] = cv2.aruco.generateImageMarker(d, marker_id, side, borderBits=1)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def jpeg(img, quality=90):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


FRAME_WITH = jpeg(marker_frame([(0, (80, 150)), (1, (400, 150))]))
FRAME_WITHOUT = jpeg(marker_frame([]))


def fake_result(ids, side=100.0):
    markers = []
    for k, i in enumerate(ids):
        x = 10 + 200 * k
        c = np.array([[x, 10], [x + side, 10], [x + side, 10 + side], [x, 10 + side]], np.float32)
        markers.append(MarkerDetection(i, c))
    return DetectionResult(markers, [], (W, H), 2.0)


class FakeClock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


# --------------------------------------------------------------------------
# LiveStats and helpers
# --------------------------------------------------------------------------

class LiveStatsTests(unittest.TestCase):

    def test_counts_and_rates(self):
        clk = FakeClock()
        s = AL.LiveStats(clock=clk)
        for seq, ids in ((1, [0, 1]), (2, [0]), (3, []), (4, [0, 0])):
            clk.t += 0.1
            s.update(seq, fake_result(ids))
        self.assertEqual(s.processed, 4)
        self.assertEqual(s.frames_with_markers, 3)
        self.assertEqual(s.frames_without_markers, 1)
        self.assertEqual(s.per_id[0].frames_seen, 3)        # duplicate in one frame counts once
        self.assertEqual(s.per_id[0].detections, 4)
        self.assertAlmostEqual(s.detection_rate(0), 0.75)
        self.assertAlmostEqual(s.detection_rate(1), 0.25)
        self.assertEqual(s.detection_rate(9), 0.0)
        self.assertAlmostEqual(s.per_id[1].mean_side_px, 100.0)
        self.assertEqual(s.current_ids, [0, 0])
        self.assertEqual(s.skipped, 0)

    def test_skipped_frames_from_seq_gaps(self):
        s = AL.LiveStats(clock=FakeClock())
        s.update(1, fake_result([]))
        s.update(2, fake_result([]))
        s.update(5, fake_result([]))      # 3 and 4 were replaced before processing
        s.record_decode_failure(6)
        s.update(10, fake_result([]))     # 7, 8, 9 skipped
        self.assertEqual(s.skipped, 5)
        self.assertEqual(s.decode_failures, 1)
        self.assertEqual(s.processed, 4)

    def test_fps(self):
        clk = FakeClock(100.0)
        s = AL.LiveStats(clock=clk, window_s=2.0)
        for k in range(40):                       # 20 FPS for 2 s
            clk.t = 100.0 + 0.05 * (k + 1)
            s.update(k + 1, fake_result([]))
        self.assertAlmostEqual(s.processing_fps(), 20.0, delta=0.6)
        history = [(0, 100.0 + k / 30.0, k, 1000, 1) for k in range(1, 61)]   # 30 FPS arrivals
        self.assertAlmostEqual(s.received_fps(history), 30.0, delta=1.0)
        clk.t += 5.0                                # nothing for 5 s
        self.assertEqual(s.processing_fps(), 0.0)
        self.assertEqual(s.received_fps(history), 0.0)

    def test_summary(self):
        clk = FakeClock()
        s = AL.LiveStats(clock=clk)
        clk.t += 1.0
        s.update(1, fake_result([3]))
        d = s.summary()
        json.dumps(d)                                # serialisable
        self.assertEqual(d["frames_processed"], 1)
        self.assertEqual(d["per_id"]["3"]["frames_seen"], 1)
        self.assertEqual(d["per_id"]["3"]["detection_rate"], 1.0)

    def test_process_packet(self):
        det = ArucoMarkerDetector()
        pkt = FramePacket(jpeg=FRAME_WITH, seq=1, arrival_time=0, arrival_mono=0,
                          size_bytes=len(FRAME_WITH))
        image, result = AL.process_packet(pkt, det)
        self.assertEqual(image.shape, (H, W, 3))
        self.assertEqual(result.ids, [0, 1])
        bad = FramePacket(jpeg=b"\xff\xd8 not a jpeg \xff\xd9", seq=2, arrival_time=0,
                          arrival_mono=0, size_bytes=20)
        self.assertEqual(AL.process_packet(bad, det), (None, None))

    def test_overlay_lines(self):
        s = AL.LiveStats(clock=FakeClock())
        s.update(1, fake_result([]))
        text = " | ".join(t for t, _ in AL.overlay_lines(s, StreamState.CONNECTED, 30.0, 0.02, 100.0))
        self.assertIn("received 30.0 FPS", text)
        self.assertIn("No markers in this frame", text)
        s.update(2, fake_result([4]))
        lines = AL.overlay_lines(s, StreamState.RECONNECTING, 0.0, 3.5, 100.0)
        text = " | ".join(t for t, _ in lines)
        self.assertIn("RECONNECTING", text)
        self.assertIn("3.5 s old", text)
        self.assertIn("Markers now: 4", text)
        self.assertIn("id 4:  50.0% of frames", text)

    def test_parse_ids(self):
        self.assertEqual(AL.parse_ids("0,1, 4"), [0, 1, 4])
        self.assertIsNone(AL.parse_ids(""))
        for bad in ("a,b", "1,-2"):
            with self.assertRaises(Exception):
                AL.parse_ids(bad)


# --------------------------------------------------------------------------
# Local MJPEG server with synthetic marker frames
# --------------------------------------------------------------------------

class MjpegServer:
    """Sends FRAME_WITH, FRAME_WITH, FRAME_WITHOUT, ... at `fps` (or cycles
    through `frames` if given). The first connection is closed after `first_n` frames."""

    def __init__(self, fps=30.0, first_n=None, frames=None):
        self.sent = 0
        self.connections = 0
        self.stopping = threading.Event()
        srv = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *a):
                pass

            def do_GET(self):
                if not self.path.startswith("/video"):
                    self.send_error(404)
                    return
                srv.connections += 1
                conn = srv.connections
                self.send_response(200)
                self.send_header("Content-Type", f"multipart/x-mixed-replace;boundary={TOKEN}")
                self.end_headers()
                n = 0
                try:
                    while not srv.stopping.is_set():
                        if conn == 1 and first_n is not None and n >= first_n:
                            return
                        if frames:
                            data = frames[srv.sent % len(frames)]
                        else:
                            data = FRAME_WITHOUT if srv.sent % 3 == 2 else FRAME_WITH
                        self.wfile.write(f"--{TOKEN}\r\nContent-Type: image/jpeg\r\n"
                                         f"Content-Length: {len(data)}\r\n\r\n".encode() + data + b"\r\n")
                        self.wfile.flush()
                        srv.sent += 1
                        n += 1
                        time.sleep(1.0 / fps)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/video"

    def close(self):
        self.stopping.set()
        self.httpd.shutdown()
        self.httpd.server_close()


class FakeCV2:
    """Real cv2, except window and keyboard functions; quits after `frames` shown."""

    def __init__(self, frames=15):
        self.frames = frames
        self.shown = []

    def __getattr__(self, name):
        return getattr(cv2, name)

    def namedWindow(self, *a, **k):
        pass

    def imshow(self, name, img):
        self.shown.append(img.shape)

    def waitKey(self, ms):
        return ord("q") if len(self.shown) >= self.frames else -1

    def getWindowProperty(self, *a):
        return 1.0

    def destroyAllWindows(self):
        pass


class SlowDetector:
    """Wraps the real detector and adds 80 ms per frame."""

    def __init__(self):
        self.inner = ArucoMarkerDetector()

    def detect(self, image):
        time.sleep(0.08)
        return self.inner.detect(image)


class LiveLoopTests(unittest.TestCase):

    def test_headless_with_reconnect(self):
        server = MjpegServer(fps=30, first_n=20)
        reader = StreamReader(server.url, read_timeout=1.0, reconnect_delay=0.1).start()
        try:
            stats = AL.run_live(reader, ArucoMarkerDetector(), AL.LiveStats(),
                                seconds=3.0, display=False)
        finally:
            reader.stop()
            server.close()
        rs = reader.stats()
        self.assertGreaterEqual(rs["disconnects"], 1)
        self.assertGreaterEqual(server.connections, 2)
        self.assertGreater(stats.last_seq, 20)           # kept processing after the reconnect
        self.assertGreater(stats.processed, 30)
        self.assertEqual(sorted(stats.per_id), [0, 1])
        for i in (0, 1):                                 # markers in 2 of every 3 frames
            self.assertAlmostEqual(stats.detection_rate(i), 2 / 3, delta=0.15)
        self.assertGreater(stats.frames_without_markers, 0)
        self.assertEqual(stats.decode_failures, 0)

    def test_latest_frame_policy_with_slow_processing(self):
        server = MjpegServer(fps=30)
        reader = StreamReader(server.url).start()
        try:
            stats = AL.run_live(reader, SlowDetector(), AL.LiveStats(), seconds=2.0, display=False)
            received = reader.stats()["frames_received"]
        finally:
            reader.stop()
            server.close()
        self.assertLessEqual(stats.processed, 2.0 / 0.08 + 2)  # bounded by the slow detector
        self.assertGreater(stats.skipped, 10)                  # newer frames replaced older ones
        # every received frame is either processed or counted as skipped - nothing waits in a queue
        self.assertLessEqual(stats.processed + stats.skipped, received)
        self.assertGreaterEqual(stats.processed + stats.skipped, received - 3)

    def test_display_path_with_fake_window(self):
        server = MjpegServer(fps=30)
        reader = StreamReader(server.url).start()
        fake = FakeCV2(frames=15)
        try:
            stats = AL.run_live(reader, ArucoMarkerDetector(), AL.LiveStats(), fake,
                                preview_width=320, seconds=10.0, display=True)
        finally:
            reader.stop()
            server.close()
        self.assertGreaterEqual(len(fake.shown), 15)
        self.assertIn((240, 320, 3), fake.shown)          # preview scaled to 320 wide
        self.assertGreater(stats.processed, 0)

    def test_no_stream(self):
        reader = StreamReader("http://127.0.0.1:9/video", connect_timeout=0.3,
                              reconnect_delay=0.1).start()       # nothing listens on port 9
        fake = FakeCV2(frames=10)
        try:
            stats = AL.run_live(reader, ArucoMarkerDetector(), AL.LiveStats(), fake,
                                seconds=5.0, display=True)
        finally:
            reader.stop()
        self.assertEqual(stats.processed, 0)
        self.assertEqual(len(fake.shown), 10)              # window kept updating


class MainTests(unittest.TestCase):

    def run_main(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = AL.main(argv)
        return code, out.getvalue()

    def test_headless_run(self):
        server = MjpegServer(fps=30)
        try:
            code, out = self.run_main(["--url", server.url, "--no-display", "--seconds", "1.5"])
        finally:
            server.close()
        self.assertEqual(code, 0)
        self.assertIn("Processed", out)
        self.assertIn("id 0: seen in", out)
        self.assertIn("id 1: seen in", out)

    def test_allowed_ids(self):
        server = MjpegServer(fps=30)
        try:
            code, out = self.run_main(["--url", server.url, "--no-display", "--seconds", "1.0",
                                       "--ids", "1"])
        finally:
            server.close()
        self.assertEqual(code, 0)
        self.assertIn("id 1: seen in", out)
        self.assertNotIn("id 0: seen in", out)

    def test_display_main_with_fake_window(self):
        server = MjpegServer(fps=30)
        fake = FakeCV2(frames=10)
        try:
            with mock.patch.dict(sys.modules, {"cv2": fake}):
                code, out = self.run_main(["--url", server.url, "--preview-width", "0"])
        finally:
            server.close()
        self.assertEqual(code, 0)
        self.assertIn((H, W, 3), fake.shown)

    def test_argument_errors(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "cfg.json")
            with open(cfg, "w") as f:
                json.dump({"stream_url": "http://PHONE_IP:8080/video"}, f)
            self.assertEqual(self.run_main(["--config", cfg, "--no-display", "--seconds", "1"])[0], 2)
        self.assertEqual(self.run_main(["--url", "http://127.0.0.1:9/video", "--no-display"])[0], 2)
        self.assertEqual(self.run_main(["--url", "http://127.0.0.1:9/video", "--no-display",
                                        "--seconds", "1", "--dictionary", "DICT_NOPE"])[0], 2)
        with self.assertRaises(SystemExit) as cm:
            self.run_main(["--help"])
        self.assertEqual(cm.exception.code, 0)
        with self.assertRaises(SystemExit) as cm:
            self.run_main(["--ids", "x"])
        self.assertEqual(cm.exception.code, 2)


# --------------------------------------------------------------------------
# Pose integration (v2)
# --------------------------------------------------------------------------

from src.markers import aruco_pose as AP      # noqa: E402

PW, PH = 1280, 720
PK = np.array([[953.24, 0.0, 634.09], [0.0, 952.38, 374.10], [0.0, 0.0, 1.0]])
SIDE = 0.095
# Truth for the rendered frames: marker 0 face-on, marker 3 tilted and turned
TRUTH = {0: ((0.0, 0.0, 0.0), (-0.12, 0.02, 0.70)),
         3: ((25.0, -15.0, 30.0), (0.14, -0.03, 0.85))}


def facing_rvec(tilt_x=0.0, tilt_y=0.0, spin=0.0):
    """Marker facing the camera (marker Z towards the camera), then tilted/turned."""
    R = (cv2.Rodrigues(np.array([np.pi, 0.0, 0.0]))[0]
         @ cv2.Rodrigues(np.array([np.radians(tilt_x), 0.0, 0.0]))[0]
         @ cv2.Rodrigues(np.array([0.0, np.radians(tilt_y), 0.0]))[0]
         @ cv2.Rodrigues(np.array([0.0, 0.0, np.radians(spin)]))[0])
    return cv2.Rodrigues(R)[0].ravel()


def render_pose_frame(markers, size=(PW, PH), K=PK, ss=4):
    """BGR frame with DICT_4X4_50 markers rendered at known poses (pinhole, no distortion)."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    big = np.full((size[1] * ss, size[0] * ss), 255, np.uint8)
    n = 600
    src = np.array([[-0.5, -0.5], [n - 0.5, -0.5], [n - 0.5, n - 0.5], [-0.5, n - 0.5]], np.float32)
    for marker_id, rvec, tvec in markers:
        quad, _ = cv2.projectPoints(AP.marker_object_points(SIDE), np.asarray(rvec, float),
                                    np.asarray(tvec, float), K, None)
        dst = (quad.reshape(4, 2) * ss + (ss - 1) / 2).astype(np.float32)
        Hm = cv2.getPerspectiveTransform(src, dst)
        cv2.warpPerspective(cv2.aruco.generateImageMarker(d, marker_id, n, borderBits=1), Hm,
                            (big.shape[1], big.shape[0]), dst=big, borderMode=cv2.BORDER_TRANSPARENT)
    return cv2.cvtColor(cv2.resize(big, size, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)


POSE_FRAME = render_pose_frame([(i, facing_rvec(*rot), t) for i, (rot, t) in TRUTH.items()])
POSE_JPEG = jpeg(POSE_FRAME, quality=95)
BLANK_JPEG = jpeg(np.full((PH, PW, 3), 255, np.uint8))


def write_calib(path, status="PASS", size=(PW, PH), K=PK, dist=(0, 0, 0, 0, 0), **extra):
    d = {"schema": "supra.camera_intrinsics", "schema_version": 1,
         "image_width": size[0], "image_height": size[1],
         "camera_matrix": np.asarray(K).tolist(), "dist_coeffs": list(dist),
         "metadata": {"quality_status": status, "warnings": []}}
    d.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f)
    return path


def estimator(status="PASS", **kw):
    cam = AP.CameraModel.from_arrays(PK, np.zeros(5), (PW, PH), accepted=(status == "PASS"),
                                     quality_status=status)
    return AP.ArucoPoseEstimator(cam, marker_size_m=SIDE, **kw)


def fake_pose(marker_id, d, valid=True):
    t = np.array([0.0, 0.0, d])
    return AP.MarkerPose(marker_id, AP.OK if valid else AP.HIGH_REPROJECTION_ERROR, SIDE,
                         np.zeros((4, 2)), False, rvec=np.zeros(3), tvec_m=t,
                         rotation_matrix=np.eye(3), reprojection_rms_px=0.2, reprojection_max_px=0.3)


class PoseStatsTests(unittest.TestCase):

    def test_record_poses(self):
        s = AL.LiveStats(clock=FakeClock())
        for k, d in enumerate((0.50, 0.52, 0.48)):
            s.update(k + 1, fake_result([2]))
            s.record_poses([fake_pose(2, d)], 0.4)
        s.update(4, fake_result([2]))
        s.record_poses([fake_pose(2, 9.9, valid=False)], 0.4)
        s.update(5, fake_result([]))
        s.record_poses([], 0.1)                                  # frame without markers
        st = s.per_id[2]
        self.assertEqual((st.poses_valid, st.poses_invalid), (3, 1))
        self.assertAlmostEqual(st.mean_distance_m, 0.50)
        self.assertAlmostEqual(st.distance_sd_m, 0.02, places=6)
        self.assertFalse(st.last_pose.valid)
        self.assertEqual(s.current_poses, [])
        d = s.summary()
        json.dumps(d)
        self.assertEqual(d["pose"]["frames_with_pose_attempt"], 5)
        self.assertEqual(d["pose"]["status_counts"], {"ok": 3, "high_reprojection_error": 1})
        self.assertEqual(d["pose"]["per_id"]["2"]["valid"], 3)

    def test_size_mismatch_record(self):
        s = AL.LiveStats(clock=FakeClock())
        s.update(1, fake_result([0]))
        s.record_pose_size_mismatch("image is 640x480 but the intrinsics are for 1280x720")
        self.assertFalse(s.current_frame_size_ok)
        self.assertEqual(s.summary()["pose"]["frames_refused_size_mismatch"], 1)

    def test_without_pose_nothing_changes(self):
        s = AL.LiveStats(clock=FakeClock())
        s.update(1, fake_result([0]))
        self.assertIsNone(s.summary()["pose"])
        text = " | ".join(t for t, _ in AL.overlay_lines(s, StreamState.CONNECTED, 30.0, 0.0, 100.0))
        self.assertNotIn("POSE", text)


class PoseOverlayTests(unittest.TestCase):

    def test_banner_and_lines(self):
        """No top banner (removed on request); per-ID pose lines and the size warning stay."""
        s = AL.LiveStats(clock=FakeClock())
        s.update(1, fake_result([2]))
        s.record_poses([fake_pose(2, 0.5)], 0.3)
        self.assertFalse(hasattr(AL, "pose_banner"))
        pose_line = "X +0.000 Y +0.000 Z +0.500 m, d 0.500 m, reproj 0.20 px, ok"
        for status in ("FAIL", "PASS"):
            cam = estimator(status).camera
            lines = AL.overlay_lines(s, StreamState.CONNECTED, 30.0, 0.0, 100.0, camera=cam)
            text = " | ".join(t for t, _ in lines)
            self.assertNotIn("POSE PROVISIONAL", text, status)               # provisional banner gone
            self.assertNotIn("POSE:", text, status)                          # accepted-calibration banner gone
            self.assertNotIn("not drone position", text, status)
            self.assertNotIn("NO POSE", text, status)                        # frame size was fine
            self.assertIn("received 30.0 FPS", text, status)                 # stream line unchanged
            self.assertIn("Markers now: 2", text, status)
            self.assertIn("id 2: 100.0% of frames", text, status)
            self.assertIn(pose_line, text, status)                           # X/Y/Z, distance, reproj, status
            # Same lines as without pose, plus exactly one pose line per ID
            no_pose = AL.overlay_lines(s, StreamState.CONNECTED, 30.0, 0.0, 100.0)
            self.assertEqual(len(lines), len(no_pose) + 1, status)
        prov = estimator("FAIL").camera
        s.record_pose_size_mismatch("image is 640x480 but the intrinsics are for 1280x720")
        lines = AL.overlay_lines(s, StreamState.CONNECTED, 30.0, 0.0, 100.0, camera=prov)
        text = " | ".join(t for t, _ in lines)
        self.assertIn("NO POSE: image is 640x480", text)
        self.assertEqual(lines[1], ("NO POSE: image is 640x480 but the intrinsics are for 1280x720",
                                    (0, 0, 255)))                            # red, right under the stream line
        self.assertNotIn("not drone position", text)

    def test_marker_labels_keep_provisional(self):
        """The labels beside each marker are unchanged: PROVISIONAL only for a non-PASS calibration."""
        class Rec:
            def __init__(self):
                self.texts = []

            def __getattr__(self, name):
                return getattr(cv2, name)

            def putText(self, img, text, *a, **k):
                self.texts.append(text)
                return cv2.putText(img, text, *a, **k)

        pose = fake_pose(2, 0.5)
        pose = AP.MarkerPose(2, AP.OK, SIDE, np.array([[600, 300], [680, 300], [680, 380], [600, 380]], float),
                             False, rvec=pose.rvec, tvec_m=pose.tvec_m, rotation_matrix=pose.rotation_matrix,
                             reprojection_rms_px=0.2, reprojection_max_px=0.3)
        for status, provisional in (("FAIL", True), ("PASS", False)):
            rec = Rec()
            AL.draw_poses(np.zeros((PH, PW, 3), np.uint8), [pose], estimator(status).camera, rec)
            texts = set(rec.texts)
            self.assertIn("id 2  ok", texts)
            self.assertIn("X +0.000 Y +0.000 Z +0.500 m", texts)
            self.assertIn("d 0.500 m  reproj 0.20 px", texts)
            self.assertEqual("PROVISIONAL" in texts, provisional, status)

    def test_axes_drawn_only_for_valid_poses(self):
        det = ArucoMarkerDetector().detect(POSE_FRAME)
        est = estimator("FAIL")
        poses = est.estimate(det)
        self.assertTrue(all(p.valid for p in poses))
        p0 = [p for p in poses if p.marker_id == 0][0]
        # A point 60 % along the marker's X axis must turn red (BGR 0, 0, 255)
        pt, _ = cv2.projectPoints(np.array([[0.6 * SIDE / 2, 0, 0]]), p0.rvec, p0.tvec_m, PK, None)
        u, v = np.round(pt.ravel()).astype(int)
        drawn = AL.draw_poses(POSE_FRAME.copy(), poses, est.camera, cv2)
        b, g, r = drawn[v, u].astype(int)
        self.assertGreater(r, 180); self.assertLess(g, 90); self.assertLess(b, 90)
        # Same point with the pose marked invalid: no axes
        bad = [AP.MarkerPose(p.marker_id, AP.HIGH_REPROJECTION_ERROR, p.marker_size_m, p.corners_px,
                             False, p.rvec, p.tvec_m, p.rotation_matrix, 3.0, 4.0) for p in poses]
        drawn_bad = AL.draw_poses(POSE_FRAME.copy(), bad, est.camera, cv2)
        np.testing.assert_array_equal(drawn_bad[v, u], POSE_FRAME[v, u])
        # Labels are drawn for both (beside the marker)
        self.assertGreater(int(np.abs(drawn_bad.astype(int) - POSE_FRAME.astype(int)).sum()), 0)

    def test_y_axis_points_to_marker_top(self):
        """Convention check: the marker's +Y axis (green) goes towards corner 0/1 (its top)."""
        det = ArucoMarkerDetector().detect(POSE_FRAME)
        (p0,) = [p for p in estimator().estimate(det) if p.marker_id == 0]
        tip, _ = cv2.projectPoints(np.array([[0, SIDE / 2, 0]]), p0.rvec, p0.tvec_m, PK, None)
        top_mid = (p0.corners_px[0] + p0.corners_px[1]) / 2
        self.assertLess(np.linalg.norm(tip.ravel() - top_mid), 1.5)


class PoseLiveLoopTests(unittest.TestCase):

    def setUp(self):
        if not os.environ.get("SUPRA_TEST_LOGS"):           # main() tests switch logging on
            logging.getLogger("supra").setLevel(logging.CRITICAL)

    def run_loop(self, frames, est, seconds=2.0, **kw):
        server = MjpegServer(fps=20, frames=frames, **kw)
        reader = StreamReader(server.url, read_timeout=1.0, reconnect_delay=0.1).start()
        try:
            return AL.run_live(reader, ArucoMarkerDetector(), AL.LiveStats(), seconds=seconds,
                               display=False, pose_estimator=est), reader.stats()
        finally:
            reader.stop()
            server.close()

    def test_poses_on_detected_markers_multiple(self):
        stats, rs = self.run_loop([POSE_JPEG, POSE_JPEG, BLANK_JPEG], estimator(), seconds=2.5,
                                  first_n=10)
        self.assertGreaterEqual(rs["disconnects"], 1)               # reconnect still handled
        self.assertGreater(stats.pose_frames, 10)
        for marker_id, (rot, t) in TRUTH.items():
            st = stats.per_id[marker_id]
            self.assertGreater(st.poses_valid, 5, marker_id)
            self.assertEqual(st.poses_invalid, 0)
            true_d = float(np.linalg.norm(t))
            self.assertLess(abs(st.mean_distance_m - true_d) / true_d, 0.01, marker_id)
            np.testing.assert_allclose(st.last_pose.tvec_m, t, atol=0.01)
        self.assertGreater(stats.frames_without_markers, 0)          # blank frames handled
        self.assertEqual(set(stats.pose_status_counts), {"ok"})

    def test_no_marker_frames(self):
        stats, _ = self.run_loop([BLANK_JPEG], estimator(), seconds=1.0)
        self.assertGreater(stats.pose_frames, 0)
        self.assertEqual(sum(stats.pose_status_counts.values()), 0)
        self.assertEqual(stats.per_id, {})

    def test_invalid_pose_results(self):
        stats, _ = self.run_loop([POSE_JPEG], estimator(max_reprojection_error_px=1e-9), seconds=1.0)
        self.assertEqual(set(stats.pose_status_counts), {"high_reprojection_error"})
        for marker_id in TRUTH:
            self.assertEqual(stats.per_id[marker_id].poses_valid, 0)
            self.assertGreater(stats.per_id[marker_id].poses_invalid, 0)

    def test_size_mismatch_gives_no_pose(self):
        stats, _ = self.run_loop([FRAME_WITH], estimator(), seconds=1.0)     # 640x480 frames
        self.assertGreater(stats.pose_size_mismatches, 0)
        self.assertEqual(stats.pose_frames, 0)
        self.assertGreater(stats.per_id[0].frames_seen, 0)                    # detection continues
        self.assertIn("640x480", stats.last_size_mismatch)

    def test_display_with_pose(self):
        server = MjpegServer(fps=20, frames=[POSE_JPEG])
        reader = StreamReader(server.url).start()
        shown = []

        class Cap(FakeCV2):
            def imshow(self, name, img):
                super().imshow(name, img)
                shown.append(img.copy())

        try:
            AL.run_live(reader, ArucoMarkerDetector(), AL.LiveStats(), Cap(frames=10),
                        preview_width=960, seconds=10, display=True, pose_estimator=estimator("FAIL"))
        finally:
            reader.stop()
            server.close()
        self.assertEqual(shown[-1].shape, (540, 960, 3))
        # Red X-axis pixels appear on the preview
        img = shown[-1].astype(int)
        red = (img[:, :, 2] > 200) & (img[:, :, 1] < 60) & (img[:, :, 0] < 60)
        self.assertGreater(int(red.sum()), 20)


class PoseMainTests(unittest.TestCase):

    def run_main(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = AL.main(argv)
        return code, out.getvalue()

    def test_calibration_options(self):
        with tempfile.TemporaryDirectory() as d:
            fail = write_calib(os.path.join(d, "fail.json"), "FAIL")
            ok = write_calib(os.path.join(d, "pass.json"), "PASS")
            broken = os.path.join(d, "broken.json")
            with open(broken, "w") as f:
                f.write("{ not json")
            url = ["--url", "http://127.0.0.1:9/video", "--no-display", "--seconds", "0.5"]
            code, out = self.run_main(url + ["--calibration", fail])
            self.assertEqual(code, 2)
            self.assertIn("--allow-provisional", out)
            self.assertEqual(self.run_main(url + ["--calibration", broken])[0], 2)
            self.assertEqual(self.run_main(url + ["--calibration", os.path.join(d, "none.json")])[0], 2)
            self.assertEqual(self.run_main(url + ["--allow-provisional"])[0], 2)
            self.assertEqual(self.run_main(url + ["--calibration", ok, "--marker-size", "0"])[0], 2)

            server = MjpegServer(fps=20, frames=[POSE_JPEG])
            try:
                code, out = self.run_main(["--url", server.url, "--no-display", "--seconds", "1.5",
                                           "--calibration", fail, "--allow-provisional"])
            finally:
                server.close()
            self.assertEqual(code, 0)
            self.assertIn("PROVISIONAL calibration (camera-relative, not drone position)", out)
            self.assertIn("valid / 0 invalid poses, mean distance", out)

            server = MjpegServer(fps=20, frames=[POSE_JPEG])
            try:
                code, out = self.run_main(["--url", server.url, "--no-display", "--seconds", "1.0",
                                           "--calibration", ok])
            finally:
                server.close()
            self.assertEqual(code, 0)
            self.assertNotIn("PROVISIONAL", out)

    def test_real_provisional_calibration_if_present(self):
        path = os.path.join(ROOT, "data", "calibration", "results",
                            "20261212_180800_20261212_181749", "camera_intrinsics.json")
        if not os.path.exists(path):
            self.skipTest("provisional calibration file not in this checkout")
        with self.assertRaises(AP.ProvisionalCalibrationError):
            AP.CameraModel.from_intrinsics_file(path)
        cam = AP.CameraModel.from_intrinsics_file(path, allow_provisional=True)
        self.assertEqual(cam.image_size, (1280, 720))
        self.assertFalse(cam.accepted)


if __name__ == "__main__":
    unittest.main()
