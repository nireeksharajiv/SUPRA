r"""
Tests for tools/capture_calibration.py.

No phone and no display are needed:
  * CaptureSession (the saving logic) is tested with real JPEG images and a
    fake clock.
  * The reader + saving path is tested against a small MJPEG server on
    127.0.0.1 that disconnects once, to check capture after reconnection.
  * The preview loop and main() are run with the OpenCV window functions
    replaced by a fake that "presses" keys.

Run from the project folder (PowerShell):
    python -m unittest tests.test_capture_calibration -v
"""

import csv
import hashlib
import importlib.util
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

from src.video.stream_reader import FramePacket, StreamReader   # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "capture_calibration", os.path.join(ROOT, "tools", "capture_calibration.py"))
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)

if not os.environ.get("SUPRA_TEST_LOGS"):
    logging.getLogger("supra").setLevel(logging.CRITICAL)

TOKEN = "Ba4oTvQMY8ew04N8dcnM"


def make_jpeg(n, w=320, h=240, quality=80):
    """A real JPEG whose content (and bytes) differ for each n."""
    img = np.full((h, w, 3), (n * 37) % 255, np.uint8)
    cv2.putText(img, str(n), (10, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 2,
                (255, 255, 255), 3)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


def packet(n, seq=None, arrival=1000.0, **kw):
    jpeg = kw.pop("jpeg", None) or make_jpeg(n, **kw)
    return FramePacket(jpeg=jpeg, seq=seq if seq is not None else n,
                       arrival_time=arrival, arrival_mono=arrival,
                       size_bytes=len(jpeg), part_index=n)


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read_bytes(path):
    with open(path, "rb") as f:          # closed at once (Windows file locks)
        return f.read()


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# CaptureSession
# --------------------------------------------------------------------------

class SessionTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.clock = FakeClock(1000.0)
        self.s = cc.CaptureSession(self.tmp.name, min_interval_s=1.0,
                                   max_frame_age_s=0.5, clock=self.clock)

    def tearDown(self):
        self.s.close()
        self.tmp.cleanup()

    def rows(self):
        self.s._csv_file.flush()
        with open(self.s.csv_path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def save(self, n, **kw):
        self.clock.t += 2.0
        return self.s.attempt(packet(n, arrival=self.clock.t - 0.02, **kw))

    def test_saves_original_bytes_unchanged(self):
        p = packet(1, arrival=999.99)
        r = self.s.attempt(p)
        self.assertTrue(r.ok, r)
        self.assertEqual(read_bytes(os.path.join(self.s.images_dir,
                                                 r.filename)), p.jpeg)          # byte-for-byte

    def test_sequential_filenames(self):
        names = [self.save(n).filename for n in (1, 2, 3)]
        self.assertEqual(names, ["calib_0001.jpg", "calib_0002.jpg",
                                 "calib_0003.jpg"])
        self.assertEqual(self.s.saved, 3)

    def test_csv_metadata(self):
        r = self.save(7, w=640, h=360)
        row = self.rows()[0]
        self.assertEqual(row["filename"], r.filename)
        self.assertEqual(int(row["seq"]), 7)
        self.assertEqual(int(row["part_index"]), 7)
        self.assertEqual((int(row["width"]), int(row["height"])), (640, 360))
        self.assertAlmostEqual(float(row["arrival_time"]), self.clock.t - 0.02,
                               places=5)
        self.assertAlmostEqual(float(row["frame_age_ms"]), 20.0, places=1)
        data = read_bytes(os.path.join(self.s.images_dir, r.filename))
        self.assertEqual(int(row["size_bytes"]), len(data))
        self.assertEqual(row["sha256"], sha(data))
        self.assertEqual(list(row), cc.CSV_FIELDS)

    def test_duplicate_frame_refused(self):
        self.assertTrue(self.save(1).ok)
        self.clock.t += 5
        r = self.s.attempt(packet(1, arrival=self.clock.t))
        self.assertEqual(r.reason, "duplicate_frame")
        self.assertEqual(self.s.saved, 1)

    def test_too_soon_then_allowed(self):
        self.assertTrue(self.s.attempt(packet(1, arrival=1000.0)).ok)
        self.clock.t = 1000.4
        r = self.s.attempt(packet(2, arrival=1000.4))
        self.assertEqual(r.reason, "too_soon")
        self.clock.t = 1001.05
        self.assertTrue(self.s.attempt(packet(3, arrival=1001.0)).ok)
        self.assertEqual(self.s.rejected, {"too_soon": 1})

    def test_stale_frame_refused(self):
        self.clock.t = 1002.0
        r = self.s.attempt(packet(1, arrival=1000.0))   # 2 s old
        self.assertEqual(r.reason, "stale_frame")
        self.assertEqual(os.listdir(self.s.images_dir), [])

    def test_no_frame(self):
        self.assertEqual(self.s.attempt(None).reason, "no_frame")

    def test_undecodable_refused_and_nothing_written(self):
        bad = b"\xff\xd8" + b"\x00" * 500 + b"\xff\xd9"   # valid markers, no image
        r = self.s.attempt(packet(1, arrival=1000.0, jpeg=bad))
        self.assertEqual(r.reason, "decode_failed")
        self.assertEqual(os.listdir(self.s.images_dir), [])
        self.assertEqual(self.rows(), [])

    def test_size_change_refused(self):
        self.assertTrue(self.save(1, w=320, h=240).ok)
        r = self.save(2, w=640, h=480)
        self.assertEqual(r.reason, "size_changed")
        self.assertEqual(self.s.image_size, (320, 240))

    def test_never_overwrites_existing_file(self):
        existing = os.path.join(self.s.images_dir, "calib_0001.jpg")
        with open(existing, "wb") as f:
            f.write(b"user file")
        r = self.save(1)
        self.assertEqual(r.filename, "calib_0002.jpg")
        self.assertEqual(read_bytes(existing), b"user file")

    def test_write_failure_reported_and_cleaned(self):
        p = packet(1, arrival=1000.0)
        calls = {"n": 0}

        def flaky_decoder(b):            # decodes the frame, fails on read-back
            calls["n"] += 1
            return cc.decode_jpeg(b) if calls["n"] == 1 else None

        self.s.decoder = flaky_decoder
        r = self.s.attempt(p)
        self.assertEqual(r.reason, "write_failed")
        self.assertEqual(os.listdir(self.s.images_dir), [])   # temp file removed
        self.assertEqual(self.s.saved, 0)

    def test_no_temp_files_left(self):
        for n in range(1, 4):
            self.save(n)
        self.assertEqual(sorted(os.listdir(self.s.images_dir)),
                         ["calib_0001.jpg", "calib_0002.jpg", "calib_0003.jpg"])

    def test_session_json(self):
        self.save(1)
        self.s.attempt(None)
        self.s.close(extra_info="x")
        data = read_json(self.s.json_path)
        self.assertEqual(data["images_saved"], 1)
        self.assertEqual(data["save_attempts_rejected"], {"no_frame": 1})
        self.assertEqual(data["image_size"], [320, 240])
        self.assertEqual(data["extra_info"], "x")
        self.assertIn("ended", data)

    def test_saved_files_decode(self):
        for n in (1, 2):
            self.save(n)
        for name in os.listdir(self.s.images_dir):
            img = cv2.imread(os.path.join(self.s.images_dir, name))
            self.assertIsNotNone(img)
            self.assertEqual(img.shape[:2], (240, 320))


class HelperTests(unittest.TestCase):

    def test_settings_changes(self):
        a = {"video_size": "1280x720", "focusmode": "continuous-video"}
        b = {"video_size": "1920x1080", "focusmode": "continuous-video"}
        self.assertEqual(cc.settings_changes(a, b),
                         ["video_size: 1280x720 -> 1920x1080"])
        self.assertEqual(cc.settings_changes(a, {"unavailable": "x"}), [])

    def test_new_session_dir_unique(self):
        with tempfile.TemporaryDirectory() as d:
            import datetime
            t = datetime.datetime(2026, 12, 11, 10, 0, 0)
            a = cc.new_session_dir(d, t)
            b = cc.new_session_dir(d, t)
            self.assertNotEqual(a, b)
            self.assertTrue(os.path.isdir(a) and os.path.isdir(b))


# --------------------------------------------------------------------------
# Local MJPEG server (closes the first connection after a few frames)
# --------------------------------------------------------------------------

class MjpegServer:
    def __init__(self, first_connection_frames=5, interval=0.03):
        self.sent = []                 # every JPEG sent, in order
        self.connections = 0
        self.first_n = first_connection_frames
        self.interval = interval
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
                self.send_header("Content-Type",
                                 f"multipart/x-mixed-replace;boundary={TOKEN}")
                self.end_headers()
                n = 0
                try:
                    while not srv.stopping.is_set():
                        if conn == 1 and n >= srv.first_n:
                            return               # drop the first connection
                        jpg = make_jpeg(len(srv.sent) + 1)
                        srv.sent.append(jpg)
                        self.wfile.write(
                            f"--{TOKEN}\r\nContent-Type: image/jpeg\r\n"
                            f"Content-Length: {len(jpg)}\r\n\r\n".encode()
                            + jpg + b"\r\n")
                        self.wfile.flush()
                        n += 1
                        time.sleep(srv.interval)
                except (BrokenPipeError, ConnectionResetError,
                        ConnectionAbortedError):
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/video"

    def close(self):
        self.stopping.set()
        self.httpd.shutdown()
        self.httpd.server_close()


def wait_for(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


class ReaderIntegrationTests(unittest.TestCase):
    """StreamReader + CaptureSession, including a reconnection."""

    def setUp(self):
        self.server = MjpegServer(first_connection_frames=5)
        self.tmp = tempfile.TemporaryDirectory()
        self.reader = StreamReader(self.server.url, read_timeout=1.0,
                                   reconnect_delay=0.1).start()
        self.session = cc.CaptureSession(self.tmp.name, min_interval_s=0.0)

    def tearDown(self):
        self.reader.stop()
        self.session.close()
        self.server.close()
        self.tmp.cleanup()

    def test_capture_before_and_after_reconnect(self):
        p1 = self.reader.get_latest(0, timeout=3.0)
        self.assertIsNotNone(p1)
        r1 = self.session.attempt(p1)
        self.assertTrue(r1.ok, r1)

        self.assertTrue(wait_for(lambda: self.reader.stats()["disconnects"] >= 1
                                 and self.reader.is_connected),
                        "reader did not reconnect")
        p2 = self.reader.get_latest(p1.seq, timeout=3.0)
        self.assertIsNotNone(p2)
        r2 = self.session.attempt(p2)
        self.assertTrue(r2.ok, r2)
        self.assertGreater(p2.seq, p1.seq)

        sent_hashes = {sha(j) for j in self.server.sent}
        for r in (r1, r2):
            data = read_bytes(os.path.join(self.session.images_dir,
                                           r.filename))
            self.assertIn(sha(data), sent_hashes)   # identical to what was sent


# --------------------------------------------------------------------------
# Preview loop and main() with a fake OpenCV window
# --------------------------------------------------------------------------

class FakeCV2:
    """Real cv2 for everything except the window and keyboard functions."""

    def __init__(self, keys_when, quit_after=10.0):
        self.keys_when = list(keys_when)   # [(condition(), key), ...] in order
        self.shown = 0
        self.t0 = time.time()
        self.quit_after = quit_after

    def __getattr__(self, name):
        return getattr(cv2, name)

    def namedWindow(self, *a, **k):
        pass

    def imshow(self, name, img):
        self.shown += 1
        self.last_image = img

    def destroyAllWindows(self):
        pass

    def getWindowProperty(self, *a):
        return 1.0

    def waitKey(self, ms):
        if time.time() - self.t0 > self.quit_after:
            return ord("q")                  # safety stop
        if self.keys_when and self.keys_when[0][0]():
            return self.keys_when.pop(0)[1]
        return -1


class PreviewTests(unittest.TestCase):

    def setUp(self):
        self.server = MjpegServer(first_connection_frames=10_000)
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.server.close()
        self.tmp.cleanup()

    def test_run_preview_save_refuse_quit(self):
        reader = StreamReader(self.server.url).start()
        session = cc.CaptureSession(self.tmp.name, min_interval_s=5.0)
        state = {}

        def have_frames():
            return reader.stats()["frames_received"] >= 3

        def mark():
            state["t"] = time.time()
            return True

        fake = FakeCV2([
            (have_frames, ord("S")),                   # saved
            (lambda: True, ord("s")),                  # too soon -> refused
            (mark, -1),
            (lambda: time.time() - state["t"] > 0.3, 27),   # Esc
        ])
        try:
            shown = cc.run_preview(reader, session, fake, preview_width=160)
        finally:
            reader.stop()
            session.close()
        self.assertGreater(shown, 0)
        self.assertEqual(session.saved, 1)
        self.assertEqual(session.rejected, {"too_soon": 1})
        self.assertEqual(fake.last_image.shape[1], 160)     # preview scaled
        saved = os.listdir(session.images_dir)
        self.assertEqual(saved, ["calib_0001.jpg"])
        img = cv2.imread(os.path.join(session.images_dir, saved[0]))
        self.assertEqual(img.shape[:2], (240, 320))         # full size saved

    def test_main_end_to_end(self):
        fake = FakeCV2([
            (lambda: len(self.server.sent) >= 3, ord("s")),
            (lambda: True, ord("q")),
        ])
        cfg = os.path.join(self.tmp.name, "cfg.json")
        with open(cfg, "w") as f:
            json.dump({"stream_url": "http://PHONE_IP:8080/video"}, f)
        out_root = os.path.join(self.tmp.name, "sessions")
        with mock.patch.dict(sys.modules, {"cv2": fake}), \
                mock.patch("sys.stdout"):
            rc = cc.main(["--config", cfg, "--url", self.server.url,
                          "--out-root", out_root, "--preview-width", "0"])
        self.assertEqual(rc, 0)
        (session,) = os.listdir(out_root)
        sdir = os.path.join(out_root, session)
        self.assertEqual(os.listdir(os.path.join(sdir, "images")),
                         ["calib_0001.jpg"])
        data = read_json(os.path.join(sdir, "session.json"))
        self.assertEqual(data["images_saved"], 1)
        self.assertEqual(data["url"], self.server.url)
        self.assertIn("unavailable", data["ipwebcam_settings_start"])  # no /status.json here
        self.assertIn("reader_stats", data)
        with open(os.path.join(sdir, "captures.csv"), newline="") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 1)
        self.assertTrue(os.path.exists(os.path.join(sdir, "capture.log")))

    def test_main_refuses_placeholder_url(self):
        cfg = os.path.join(self.tmp.name, "cfg.json")
        with open(cfg, "w") as f:
            json.dump({"stream_url": "http://PHONE_IP:8080/video"}, f)
        with mock.patch("sys.stdout"):
            rc = cc.main(["--config", cfg,
                          "--out-root", os.path.join(self.tmp.name, "s")])
        self.assertEqual(rc, 2)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "s")))


if __name__ == "__main__":
    unittest.main()
