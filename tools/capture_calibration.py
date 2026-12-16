r"""
SUPRA - camera calibration, task 3: capture calibration images from the phone.

Shows a live preview of the IP Webcam stream. Press S to save the frame that is
currently on screen. The ORIGINAL JPEG bytes received from the phone are
written to disk unchanged (no decoding/re-encoding), so the saved file is
exactly what the camera sent.

Keys:   S = save current frame      Q or Esc = quit

Output (one folder per run):
    data\calibration\sessions\<YYYYmmdd_HHMMSS>\
        images\calib_0001.jpg, calib_0002.jpg, ...
        captures.csv     one row per saved image
        session.json     settings, IP Webcam status at start/end, counts
        capture.log      log messages

A save is REFUSED (and counted, with the reason) if:
    no_frame         nothing has been received yet
    duplicate_frame  this exact frame (same seq) was already saved
    too_soon         less than --min-interval seconds since the last save
                     (protects against key auto-repeat / double presses)
    stale_frame      the frame on screen is older than --max-frame-age seconds
                     (e.g. the stream is reconnecting and the picture is frozen)
    decode_failed    the bytes do not decode as an image
    size_changed     image size differs from earlier images in this session
                     (calibration is only valid for one resolution)
    write_failed     the file could not be written or verified on disk

Usage (from the project folder):
    python tools\capture_calibration.py
    python tools\capture_calibration.py --url http://10.200.4.79:8080/video
    python tools\capture_calibration.py --min-interval 1.5 --preview-width 960

This script does not detect the board or calibrate anything.
"""

import argparse
import csv
import datetime
import hashlib
import json
import logging
import os
import sys
import time
import urllib.request

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.video.stream_reader import StreamReader, StreamState, decode_jpeg   # noqa: E402

TOOL_VERSION = "tools/capture_calibration.py v1"
DEFAULT_CONFIG = os.path.join(REPO_ROOT, "config", "stream_config.json")
DEFAULT_OUT_ROOT = os.path.join(REPO_ROOT, "data", "calibration", "sessions")
WINDOW = "SUPRA calibration capture  (S = save, Q/Esc = quit)"

CSV_FIELDS = [
    "filename",          # e.g. calib_0001.jpg
    "seq",               # StreamReader frame sequence number (valid frames)
    "part_index",        # StreamReader candidate number (valid + rejected parts)
    "arrival_time",      # laptop time.time() when the frame's socket read completed
    "arrival_time_iso",  # same, human readable (laptop local time)
    "saved_time",        # laptop time.time() when the file was written
    "frame_age_ms",      # saved_time - arrival_time
    "width",             # decoded image width, pixels
    "height",            # decoded image height, pixels
    "size_bytes",        # JPEG file size
    "sha256",            # hash of the saved bytes (= bytes received)
]

log = logging.getLogger("supra.tools.capture_calibration")


# --------------------------------------------------------------------------
# Saving logic (no GUI, no network - unit-tested)
# --------------------------------------------------------------------------

class CaptureResult:
    """Outcome of one save attempt."""

    def __init__(self, ok, reason="", filename=None, width=None, height=None,
                 detail=""):
        self.ok, self.reason, self.filename = ok, reason, filename
        self.width, self.height, self.detail = width, height, detail

    def __repr__(self):
        return (f"CaptureResult(ok={self.ok}, reason={self.reason!r}, "
                f"filename={self.filename!r})")


class CaptureSession:
    """Writes calibration images, the CSV and session.json into one folder.

    attempt(packet) saves packet.jpeg exactly as received, after checks.
    `clock` and `decoder` can be replaced in tests.
    """

    def __init__(self, session_dir, min_interval_s=1.0, max_frame_age_s=0.5,
                 prefix="calib_", clock=time.time, decoder=decode_jpeg,
                 metadata=None):
        self.session_dir = os.path.abspath(session_dir)
        self.images_dir = os.path.join(self.session_dir, "images")
        self.csv_path = os.path.join(self.session_dir, "captures.csv")
        self.json_path = os.path.join(self.session_dir, "session.json")
        self.min_interval_s = float(min_interval_s)
        self.max_frame_age_s = float(max_frame_age_s)
        self.prefix = prefix
        self.clock = clock
        self.decoder = decoder
        self.saved = 0
        self.rejected = {}
        self.image_size = None          # (width, height) of the first image
        self.saved_seqs = set()
        self.last_save_time = None
        self._next_index = 1
        self.metadata = dict(metadata or {})
        self.metadata.setdefault("tool", TOOL_VERSION)
        self.metadata.setdefault(
            "started", datetime.datetime.now().isoformat(timespec="seconds"))

        os.makedirs(self.images_dir, exist_ok=True)
        new_csv = not os.path.exists(self.csv_path)
        self._csv_file = open(self.csv_path, "a", newline="", encoding="utf-8")
        self._csv = csv.DictWriter(self._csv_file, fieldnames=CSV_FIELDS)
        if new_csv:
            self._csv.writeheader()
            self._csv_file.flush()
        self.write_session_json()

    # ---- public ---------------------------------------------------------

    def attempt(self, packet):
        """Try to save one FramePacket. Never raises for expected problems."""
        now = self.clock()
        if packet is None:
            return self._reject("no_frame", "no frame received yet")
        if packet.seq in self.saved_seqs:
            return self._reject("duplicate_frame",
                                f"frame seq {packet.seq} is already saved")
        if (self.last_save_time is not None
                and now - self.last_save_time < self.min_interval_s):
            return self._reject(
                "too_soon", f"{now - self.last_save_time:.2f} s since last "
                            f"save (minimum {self.min_interval_s:.2f} s)")
        age = now - packet.arrival_time
        if age > self.max_frame_age_s:
            return self._reject(
                "stale_frame", f"frame is {age:.2f} s old (maximum "
                               f"{self.max_frame_age_s:.2f} s) - stream "
                               f"stalled or reconnecting?")

        jpeg = bytes(packet.jpeg)
        image = self.decoder(jpeg)
        if image is None:
            return self._reject("decode_failed",
                                f"frame seq {packet.seq} does not decode")
        height, width = image.shape[:2]
        if self.image_size is not None and (width, height) != self.image_size:
            return self._reject(
                "size_changed", f"{width}x{height} differs from this "
                                f"session's {self.image_size[0]}x"
                                f"{self.image_size[1]} - start a new session "
                                f"for a different resolution")

        filename, error = self._write_verified(jpeg, (width, height))
        if filename is None:
            return self._reject("write_failed", error)

        saved_time = self.clock()
        self._csv.writerow({
            "filename": filename,
            "seq": packet.seq,
            "part_index": getattr(packet, "part_index", 0),
            "arrival_time": f"{packet.arrival_time:.6f}",
            "arrival_time_iso": datetime.datetime.fromtimestamp(
                packet.arrival_time).isoformat(timespec="milliseconds"),
            "saved_time": f"{saved_time:.6f}",
            "frame_age_ms": f"{(saved_time - packet.arrival_time) * 1000:.1f}",
            "width": width,
            "height": height,
            "size_bytes": len(jpeg),
            "sha256": hashlib.sha256(jpeg).hexdigest(),
        })
        self._csv_file.flush()

        self.saved += 1
        self.saved_seqs.add(packet.seq)
        self.last_save_time = now
        if self.image_size is None:
            self.image_size = (width, height)
        log.info("Saved %s (seq %d, %dx%d, %d bytes)", filename, packet.seq,
                 width, height, len(jpeg))
        return CaptureResult(True, "saved", filename, width, height)

    def write_session_json(self, **extra):
        self.metadata.update(extra)
        data = dict(self.metadata)
        data.update({
            "session_dir": self.session_dir,
            "images_saved": self.saved,
            "save_attempts_rejected": dict(self.rejected),
            "image_size": list(self.image_size) if self.image_size else None,
            "min_interval_s": self.min_interval_s,
            "max_frame_age_s": self.max_frame_age_s,
            "timestamp_note": ("arrival_time is when the laptop finished "
                               "reading the frame from the network, not when "
                               "the camera captured it"),
        })
        tmp = self.json_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, self.json_path)

    def close(self, **extra):
        extra.setdefault(
            "ended", datetime.datetime.now().isoformat(timespec="seconds"))
        self.write_session_json(**extra)
        if not self._csv_file.closed:
            self._csv_file.close()

    # ---- internals ------------------------------------------------------

    def _reject(self, reason, detail):
        self.rejected[reason] = self.rejected.get(reason, 0) + 1
        log.info("Save refused (%s): %s", reason, detail)
        return CaptureResult(False, reason, detail=detail)

    def _next_free_name(self):
        while True:
            name = f"{self.prefix}{self._next_index:04d}.jpg"
            self._next_index += 1
            if not os.path.exists(os.path.join(self.images_dir, name)):
                return name

    def _write_verified(self, jpeg, size):
        """Write to a temp file, read it back, compare and decode, then rename.
        Returns (filename, None) or (None, error). Never overwrites a file."""
        name = self._next_free_name()
        final = os.path.join(self.images_dir, name)
        tmp = os.path.join(self.images_dir, "." + name + ".tmp")
        try:
            with open(tmp, "xb") as f:
                f.write(jpeg)
                f.flush()
                os.fsync(f.fileno())
            with open(tmp, "rb") as f:
                back = f.read()
            if back != jpeg:
                raise OSError("file content differs from the received bytes")
            check = self.decoder(back)
            if check is None or (check.shape[1], check.shape[0]) != size:
                raise OSError("file written but does not decode to the "
                              "same image size")
            if os.path.exists(final):
                raise OSError(f"{name} appeared while saving - not overwriting")
            os.rename(tmp, final)
            return name, None
        except OSError as exc:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            return None, f"{name}: {exc}"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def load_config(path):
    """Read config/stream_config.json. Returns {} if missing or empty."""
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return {}
    # utf-8-sig: also accepts a UTF-8 byte-order mark (PowerShell 5 Set-Content/Out-File add one)
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def ipwebcam_status(stream_url, timeout=2.0):
    """Best effort: IP Webcam's current settings from /status.json."""
    base = stream_url.rstrip("/")
    if base.endswith("/video"):
        base = base[: -len("/video")]
    try:
        with urllib.request.urlopen(base + "/status.json", timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        return data.get("curvals", data)
    except Exception as exc:   # status is optional; never stop the capture
        return {"unavailable": str(exc)}


def settings_changes(before, after,
                     keys=("video_size", "quality", "orientation", "focusmode",
                           "zoom", "night_vision")):
    """List of 'key: a -> b' for settings that changed during the session."""
    if "unavailable" in before or "unavailable" in after:
        return []
    return [f"{k}: {before.get(k)} -> {after.get(k)}" for k in keys
            if before.get(k) != after.get(k)]


def new_session_dir(out_root, now=None):
    now = now or datetime.datetime.now()
    base = os.path.join(out_root, now.strftime("%Y%m%d_%H%M%S"))
    path, n = base, 1
    while os.path.exists(path):
        n += 1
        path = f"{base}_{n}"
    os.makedirs(path)
    return path


# --------------------------------------------------------------------------
# Preview loop
# --------------------------------------------------------------------------

def run_preview(reader, session, cv2, preview_width=960, flash_s=0.3,
                message_s=2.5):
    """Show the newest frame; S saves it, Q/Esc quits. Returns frames shown.

    Only the newest frame is decoded (get_latest), so nothing queues up when
    the laptop is slower than the stream.
    """
    import numpy as np

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    shown_packet, preview = None, None
    last_seq, frames_shown = 0, 0
    message, message_color, message_until = "Waiting for the stream...", (0, 255, 255), float("inf")
    flash_until = 0.0
    fps_t0, fps_n, fps = time.monotonic(), 0, 0.0

    while True:
        packet = reader.get_latest(newer_than=last_seq, timeout=0.03)
        if packet is not None:
            last_seq = packet.seq
            image = decode_jpeg(packet.jpeg)
            if image is not None:
                shown_packet = packet
                h, w = image.shape[:2]
                if preview_width and w > preview_width:
                    scale = preview_width / float(w)
                    preview = cv2.resize(image, (preview_width, int(round(h * scale))),
                                         interpolation=cv2.INTER_AREA)
                else:
                    preview = image
                frames_shown += 1
                fps_n += 1
                if message.startswith("Waiting"):
                    message_until = 0.0

        now_m = time.monotonic()
        if now_m - fps_t0 >= 1.0:
            fps, fps_n, fps_t0 = fps_n / (now_m - fps_t0), 0, now_m

        canvas = (preview.copy() if preview is not None
                  else np.zeros((540, preview_width or 960, 3), np.uint8))
        state = reader.state
        age = (time.time() - shown_packet.arrival_time) if shown_packet else None
        size_txt = (f"{session.image_size[0]}x{session.image_size[1]}"
                    if session.image_size else "-")
        lines = [
            (f"Saved: {session.saved}", (0, 255, 0)),
            (f"Stream: {state}  {fps:4.1f} FPS" +
             (f"  frame age {age * 1000:.0f} ms" if age is not None else ""),
             (255, 255, 255) if state == StreamState.CONNECTED else (0, 0, 255)),
            (f"Session size: {size_txt}   S = save   Q/Esc = quit", (255, 255, 255)),
        ]
        if now_m < message_until or message_until == float("inf"):
            lines.append((message, message_color))
        y = 28
        for text, color in lines:
            cv2.putText(canvas, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(canvas, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        color, 2, cv2.LINE_AA)
            y += 30
        if now_m < flash_until:
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1] - 1, canvas.shape[0] - 1),
                          (0, 255, 0), 12)

        cv2.imshow(WINDOW, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if key in (ord("s"), ord("S")):
            result = session.attempt(shown_packet)
            if result.ok:
                message = (f"Saved {result.filename} "
                           f"({result.width}x{result.height})")
                message_color, flash_until = (0, 255, 0), now_m + flash_s
            else:
                message = f"NOT saved - {result.reason}: {result.detail}"
                message_color = (0, 0, 255)
            message_until = now_m + message_s
        try:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break                       # window closed with the X button
        except cv2.error:
            break
    cv2.destroyAllWindows()
    return frames_shown


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(description="Capture calibration images "
                                            "(original JPEG bytes) from IP Webcam.")
    p.add_argument("--config", default=DEFAULT_CONFIG,
                   help="stream config JSON (default config/stream_config.json)")
    p.add_argument("--url", help="stream URL; overrides stream_url in the config")
    p.add_argument("--out-root", default=DEFAULT_OUT_ROOT,
                   help="folder that receives the session folders")
    p.add_argument("--min-interval", type=float, default=1.0,
                   help="minimum seconds between two saves (default 1.0)")
    p.add_argument("--max-frame-age", type=float, default=0.5,
                   help="refuse to save a frame older than this, seconds "
                        "(default 0.5)")
    p.add_argument("--preview-width", type=int, default=960,
                   help="preview window width in pixels (saved images are "
                        "always full size); 0 = full size")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    url = args.url or cfg.get("stream_url")
    if not url or "PHONE_IP" in url:
        print('No phone address: set "stream_url" in config\\stream_config.json '
              'or pass --url http://<phone-ip>:8080/video')
        return 2

    import cv2   # imported here so the saving logic can be tested without a display

    session_dir = new_session_dir(args.out_root)
    handler = logging.FileHandler(os.path.join(session_dir, "capture.log"),
                                  encoding="utf-8")
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    handler.setFormatter(fmt)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root = logging.getLogger("supra")
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    root.addHandler(console)

    status_start = ipwebcam_status(url)
    log.info("Session folder: %s", session_dir)
    log.info("URL %s | IP Webcam settings: %s", url, status_start)
    if str(status_start.get("focusmode", "")).startswith("continuous"):
        log.warning("Focus mode is '%s': the lens may refocus between images, "
                    "which changes the intrinsics. Lock focus for real "
                    "calibration sessions.", status_start.get("focusmode"))

    session = CaptureSession(
        session_dir, min_interval_s=args.min_interval,
        max_frame_age_s=args.max_frame_age,
        metadata={"url": url, "ipwebcam_settings_start": status_start,
                  "python": sys.version.split()[0],
                  "opencv": cv2.__version__})

    rcfg = cfg.get("reader", {})
    reader = StreamReader(url,
                          connect_timeout=float(rcfg.get("connect_timeout_s", 5.0)),
                          read_timeout=float(rcfg.get("read_timeout_s", 3.0)),
                          reconnect_delay=float(rcfg.get("reconnect_delay_s", 1.0)),
                          max_reconnect_delay=float(rcfg.get("max_reconnect_delay_s", 10.0)),
                          username=rcfg.get("username"), password=rcfg.get("password"),
                          bad_frame_dir=os.path.join(session_dir, "bad_frames"))
    frames_shown = 0
    reader.start()
    try:
        frames_shown = run_preview(reader, session, cv2, args.preview_width)
    except KeyboardInterrupt:
        log.info("Interrupted with Ctrl+C")
    finally:
        reader.stop()
        stats = reader.stats()
        status_end = ipwebcam_status(url)
        changes = settings_changes(status_start, status_end)
        for c in changes:
            log.warning("IP Webcam setting changed during the session: %s", c)
        keep = ("frames_received", "bad_frames", "connects", "disconnects",
                "connect_attempts", "resyncs", "length_mismatches",
                "partial_parts_dropped")
        session.close(ipwebcam_settings_end=status_end,
                      settings_changed_during_session=changes,
                      frames_shown=frames_shown,
                      reader_stats={k: stats.get(k) for k in keep})
        root.removeHandler(handler)
        root.removeHandler(console)
        handler.close()

    print()
    print(f"Saved {session.saved} image(s) to {session.images_dir}")
    if session.rejected:
        print("Refused saves: " + ", ".join(f"{k} {v}" for k, v in
                                            sorted(session.rejected.items())))
    print(f"Stream: {stats.get('frames_received')} frames received, "
          f"{stats.get('disconnects')} disconnect(s), "
          f"{stats.get('bad_frames')} malformed frame(s) rejected by the reader")
    print(f"Metadata: {session.csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
