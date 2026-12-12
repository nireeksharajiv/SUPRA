r"""
SUPRA - live ArUco marker DETECTION preview (no pose, no calibration).

Reads the IP Webcam stream with the existing StreamReader (newest frame only,
so nothing queues up), detects ArUco markers on each full-resolution frame
with src/markers/aruco_detector.py, and shows:

    marker outlines, IDs and corner points (corner 0 red, 1 green, 2 blue, 3 yellow)
    received FPS    frames arriving from the phone per second (reader)
    processing FPS  frames this tool decoded + detected per second
    skipped         frames replaced by a newer one before they were processed
    per-ID stats    % of processed frames in which each ID was found,
                    mean side length in pixels, time since last seen

No camera intrinsics are used: corners are raw image pixels of the
(distorted) image. Nothing is written to disk.

Keys: Q or Esc = quit.

Usage (from the project folder):
    python tools\aruco_live.py
    python tools\aruco_live.py --url http://<phone-ip>:8080/video
    python tools\aruco_live.py --ids 0,1,2,3,4 --preview-width 960
    python tools\aruco_live.py --no-display --seconds 60      # statistics only
"""

import argparse
import collections
import logging
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.video.stream_reader import StreamReader, StreamState, decode_jpeg   # noqa: E402
from src.markers.aruco_detector import (ArucoMarkerDetector, DEFAULT_DICTIONARY,  # noqa: E402
                                        draw_detections)
from tools.capture_calibration import DEFAULT_CONFIG, load_config           # noqa: E402

TOOL_VERSION = "tools/aruco_live.py v1"
WINDOW = "SUPRA ArUco detection  (Q/Esc = quit)"
FPS_WINDOW_S = 2.0          # FPS figures are averaged over the last 2 s

log = logging.getLogger("supra.tools.aruco_live")


# --------------------------------------------------------------------------
# Statistics (no GUI, no network - unit-tested)
# --------------------------------------------------------------------------

class IdStats:
    __slots__ = ("frames_seen", "side_sum_px", "last_seen_mono", "detections")

    def __init__(self):
        self.frames_seen = 0        # processed frames in which this ID appeared
        self.detections = 0         # markers with this ID (counts duplicates)
        self.side_sum_px = 0.0
        self.last_seen_mono = None

    @property
    def mean_side_px(self):
        return self.side_sum_px / self.detections if self.detections else None


class LiveStats:
    """Counts what the live loop processed. `clock` = time.perf_counter, the
    same clock as FramePacket.arrival_mono, so the two FPS figures compare."""

    def __init__(self, clock=time.perf_counter, window_s=FPS_WINDOW_S):
        self.clock = clock
        self.window_s = window_s
        self.started = clock()
        self.processed = 0
        self.frames_with_markers = 0
        self.frames_without_markers = 0
        self.decode_failures = 0
        self.skipped = 0                 # valid frames never processed (latest-frame policy)
        self.rejected_candidates = 0
        self.detect_ms_total = 0.0
        self.detect_ms_max = 0.0
        self.last_seq = None
        self.per_id = {}
        self._times = collections.deque()      # processing timestamps in the window
        self.current_ids = []

    def record_decode_failure(self, seq):
        self._account_seq(seq)
        self.decode_failures += 1

    def update(self, seq, result):
        """Record one processed frame and its DetectionResult."""
        now = self.clock()
        self._account_seq(seq)
        self.processed += 1
        self._times.append(now)
        self._trim(now)
        self.detect_ms_total += result.elapsed_ms
        self.detect_ms_max = max(self.detect_ms_max, result.elapsed_ms)
        self.rejected_candidates += len(result.rejected)
        self.current_ids = result.ids
        if result.markers:
            self.frames_with_markers += 1
        else:
            self.frames_without_markers += 1
        for marker_id in set(result.ids):
            s = self.per_id.setdefault(marker_id, IdStats())
            s.frames_seen += 1
            s.last_seen_mono = now
        for m in result.markers:
            s = self.per_id[m.marker_id]
            s.detections += 1
            s.side_sum_px += m.mean_side_px

    def _account_seq(self, seq):
        # Frames that arrived before the first processed one, or between two
        # processed ones, were replaced by newer frames (latest-frame policy).
        previous = 0 if self.last_seq is None else self.last_seq
        if seq > previous + 1:
            self.skipped += seq - previous - 1
        self.last_seq = seq if self.last_seq is None else max(self.last_seq, seq)

    def _trim(self, now):
        while self._times and now - self._times[0] > self.window_s:
            self._times.popleft()

    def processing_fps(self):
        now = self.clock()
        self._trim(now)
        # Same definition as received_fps: events in the last window / window length
        elapsed = min(self.window_s, max(now - self.started, 1e-6))
        return len(self._times) / elapsed

    def received_fps(self, arrival_history):
        """Frames that ARRIVED in the last window, from StreamReader.arrival_history()
        entries (arrival_time, arrival_mono, seq, size_bytes, frames_in_read)."""
        now = self.clock()
        n = sum(1 for e in arrival_history if now - e[1] <= self.window_s)
        elapsed = min(self.window_s, max(now - self.started, 1e-6))
        return n / elapsed

    def detection_rate(self, marker_id):
        s = self.per_id.get(marker_id)
        return (s.frames_seen / self.processed) if (s and self.processed) else 0.0

    def summary(self):
        elapsed = self.clock() - self.started
        return {
            "tool": TOOL_VERSION,
            "elapsed_s": round(elapsed, 2),
            "frames_processed": self.processed,
            "mean_processing_fps": round(self.processed / elapsed, 2) if elapsed > 0 else None,
            "frames_skipped_latest_frame_policy": self.skipped,
            "frames_with_markers": self.frames_with_markers,
            "frames_without_markers": self.frames_without_markers,
            "decode_failures": self.decode_failures,
            "rejected_candidates_total": self.rejected_candidates,
            "detect_ms_mean": round(self.detect_ms_total / self.processed, 2) if self.processed else None,
            "detect_ms_max": round(self.detect_ms_max, 2),
            "per_id": {
                str(i): {"frames_seen": s.frames_seen,
                         "detection_rate": round(self.detection_rate(i), 4),
                         "mean_side_px": round(s.mean_side_px, 1) if s.mean_side_px else None}
                for i, s in sorted(self.per_id.items())
            },
        }


def process_packet(packet, detector):
    """Decode one FramePacket and detect markers on the FULL-resolution image.
    Returns (image, DetectionResult), or (None, None) if the JPEG does not decode."""
    image = decode_jpeg(packet.jpeg)
    if image is None:
        return None, None
    return image, detector.detect(image)


# --------------------------------------------------------------------------
# Preview
# --------------------------------------------------------------------------

def overlay_lines(stats, reader_state, received_fps, frame_age_s, now_mono):
    """Text lines + colours (BGR) for the preview."""
    connected = reader_state == StreamState.CONNECTED
    lines = [(f"Stream: {reader_state}   received {received_fps:4.1f} FPS   "
              f"processing {stats.processing_fps():4.1f} FPS",
              (255, 255, 255) if connected else (0, 0, 255))]
    if not connected and frame_age_s is not None:
        lines.append((f"No new frames - last frame is {frame_age_s:.1f} s old", (0, 0, 255)))
    mean_ms = stats.detect_ms_total / stats.processed if stats.processed else 0.0
    lines.append((f"Processed {stats.processed}   skipped {stats.skipped}   "
                  f"detect {mean_ms:.1f} ms avg", (255, 255, 255)))
    if stats.current_ids:
        lines.append(("Markers now: " + ", ".join(str(i) for i in stats.current_ids),
                      (0, 255, 0)))
    elif stats.processed:
        lines.append(("No markers in this frame", (0, 200, 255)))
    for marker_id, s in sorted(stats.per_id.items()):
        ago = now_mono - s.last_seen_mono if s.last_seen_mono is not None else None
        lines.append((f"id {marker_id}: {stats.detection_rate(marker_id) * 100:5.1f}% of frames, "
                      f"side {s.mean_side_px:.0f} px, last seen {ago:.1f} s ago",
                      (0, 255, 0) if marker_id in stats.current_ids else (200, 200, 200)))
    return lines


def draw_overlay(canvas, lines, cv2):
    # Dark translucent panel behind the text so it stays readable on bright scenes
    if lines:
        widths = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0] for t, _ in lines]
        x1 = min(canvas.shape[1], max(widths) + 20)
        y1 = min(canvas.shape[0], 24 * len(lines) + 10)
        panel = canvas[0:y1, 0:x1]
        cv2.addWeighted(panel, 0.35, panel * 0, 0.65, 0, dst=panel)
    y = 26
    for text, colour in lines:
        cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
        y += 24
    return canvas


def run_live(reader, detector, stats, cv2=None, preview_width=960, seconds=0.0,
             display=True):
    """Main loop. Stops on Q/Esc, window close, or after `seconds` (> 0).
    Only the newest frame is fetched (get_latest), so the loop never falls
    behind: frames that arrive while it is busy are counted as skipped."""
    import numpy as np
    if display:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    last_seq, canvas_base, last_packet = 0, None, None
    t_end = time.perf_counter() + seconds if seconds and seconds > 0 else None
    while True:
        packet = reader.get_latest(newer_than=last_seq, timeout=0.05)
        if packet is not None:
            last_seq = packet.seq
            last_packet = packet
            image, result = process_packet(packet, detector)
            if image is None:
                stats.record_decode_failure(packet.seq)
            else:
                stats.update(packet.seq, result)
                if display:
                    drawn = draw_detections(image, result)
                    h, w = drawn.shape[:2]
                    if preview_width and w > preview_width:
                        drawn = cv2.resize(drawn, (preview_width, int(round(h * preview_width / w))),
                                           interpolation=cv2.INTER_AREA)
                    canvas_base = drawn
        now = time.perf_counter()
        if display:
            canvas = (canvas_base.copy() if canvas_base is not None
                      else np.zeros((540, preview_width or 960, 3), np.uint8))
            age = (time.time() - last_packet.arrival_time) if last_packet else None
            lines = overlay_lines(stats, reader.state,
                                  stats.received_fps(reader.arrival_history()), age, now)
            if last_packet is None:
                lines.append(("Waiting for the stream...", (0, 255, 255)))
            cv2.imshow(WINDOW, draw_overlay(canvas, lines, cv2))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
        if t_end is not None and now >= t_end:
            break
    if display:
        cv2.destroyAllWindows()
    return stats


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def parse_ids(text):
    if not text:
        return None
    try:
        ids = [int(t) for t in text.replace(" ", "").split(",") if t != ""]
    except ValueError:
        raise argparse.ArgumentTypeError(f"--ids must be comma-separated integers, got {text!r}")
    if any(i < 0 for i in ids):
        raise argparse.ArgumentTypeError("--ids must not be negative")
    return ids


def main(argv=None):
    p = argparse.ArgumentParser(description="Live ArUco marker detection preview "
                                            "(detection only: no pose, no calibration).")
    p.add_argument("--config", default=DEFAULT_CONFIG,
                   help="stream config JSON (default config/stream_config.json)")
    p.add_argument("--url", help="stream URL; overrides stream_url in the config")
    p.add_argument("--preview-width", type=int, default=960,
                   help="preview window width in pixels (detection always uses "
                        "the full frame); 0 = full size")
    p.add_argument("--dictionary", default=DEFAULT_DICTIONARY,
                   help=f"ArUco dictionary (default {DEFAULT_DICTIONARY}, as in tools/generate_aruco.py)")
    p.add_argument("--ids", type=parse_ids, default=None,
                   help="only report these IDs, e.g. 0,1,2,3,4 (others are ignored)")
    p.add_argument("--seconds", type=float, default=0.0,
                   help="stop after this many seconds (default 0 = until Q/Esc)")
    p.add_argument("--no-display", action="store_true",
                   help="no window; print statistics at the end (use with --seconds)")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    url = args.url or cfg.get("stream_url")
    if not url or "PHONE_IP" in url:
        print('No phone address: set "stream_url" in config\\stream_config.json '
              'or pass --url http://<phone-ip>:8080/video')
        return 2
    if args.no_display and not (args.seconds and args.seconds > 0):
        print("--no-display needs --seconds N (there is no window to quit from)")
        return 2
    try:
        detector = ArucoMarkerDetector(args.dictionary, allowed_ids=args.ids)
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 2

    cv2 = None
    if not args.no_display:
        import cv2   # noqa: F811  (window functions only needed with a display)

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    root = logging.getLogger("supra")
    root.setLevel(logging.INFO)
    root.addHandler(console)

    rcfg = cfg.get("reader", {})
    reader = StreamReader(url,
                          connect_timeout=float(rcfg.get("connect_timeout_s", 5.0)),
                          read_timeout=float(rcfg.get("read_timeout_s", 3.0)),
                          reconnect_delay=float(rcfg.get("reconnect_delay_s", 1.0)),
                          max_reconnect_delay=float(rcfg.get("max_reconnect_delay_s", 10.0)),
                          username=rcfg.get("username"), password=rcfg.get("password"))
    stats = LiveStats()
    log.info("URL %s | dictionary %s | ids %s", url, args.dictionary,
             args.ids if args.ids is not None else "all")
    reader.start()
    try:
        run_live(reader, detector, stats, cv2, args.preview_width, args.seconds,
                 display=not args.no_display)
    except KeyboardInterrupt:
        log.info("Interrupted with Ctrl+C")
    finally:
        reader.stop()
        if cv2 is not None:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        rstats = reader.stats()
        root.removeHandler(console)

    s = stats.summary()
    print()
    print(f"Processed {s['frames_processed']} frames in {s['elapsed_s']} s "
          f"({s['mean_processing_fps']} FPS); skipped {s['frames_skipped_latest_frame_policy']} "
          f"(latest-frame policy); decode failures {s['decode_failures']}")
    print(f"Frames with markers {s['frames_with_markers']}, without {s['frames_without_markers']}; "
          f"detection {s['detect_ms_mean']} ms mean, {s['detect_ms_max']} ms max")
    for marker_id, d in s["per_id"].items():
        print(f"  id {marker_id}: seen in {d['frames_seen']} frames "
              f"({d['detection_rate'] * 100:.1f}%), mean side {d['mean_side_px']} px")
    if not s["per_id"]:
        print("  No markers detected.")
    print(f"Stream: {rstats.get('frames_received')} frames received, "
          f"{rstats.get('disconnects')} disconnect(s), "
          f"{rstats.get('bad_frames')} malformed frame(s) rejected by the reader")
    return 0


if __name__ == "__main__":
    sys.exit(main())
