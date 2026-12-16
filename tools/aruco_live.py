r"""
SUPRA - live ArUco marker detection preview, with optional camera-relative POSE.

Reads the IP Webcam stream with the existing StreamReader (newest frame only,
so nothing queues up), detects ArUco markers on each full-resolution frame
with src/markers/aruco_detector.py, and shows:

    marker outlines, IDs and corner points (corner 0 red, 1 green, 2 blue, 3 yellow)
    received FPS    frames arriving from the phone per second (reader)
    processing FPS  frames this tool decoded + detected per second
    skipped         frames replaced by a newer one before they were processed
    per-ID stats    % of processed frames in which each ID was found,
                    mean side length in pixels, time since last seen

Without --calibration no camera intrinsics are used: corners are raw image
pixels of the (distorted) image.

With --calibration (optional), each detected marker's pose is estimated with
src/markers/aruco_pose.py and shown next to the marker: X/Y/Z of the marker
centre in the CAMERA frame (metres; +X right, +Y down, +Z forward), straight-
line distance, reprojection error and status, plus the marker's axes (X red,
Y green, Z blue = out of the printed face) for valid poses.
  * This is the marker's position RELATIVE TO THE CAMERA, not the drone's
    position. No GPS, IMU or flight controller is involved.
  * A calibration whose quality_status is not PASS is refused unless
    --allow-provisional is given; poses are then labelled PROVISIONAL.
  * Frames whose size differs from the calibration's get no pose (counted
    and shown in red); detection continues.
  * Accuracy has not been validated against measured distances.

CSV pose log (only with --calibration): every processed frame is written to
data/logs/pose/pose_<local date>_<time>.csv, or to --pose-csv PATH. One row
per detected marker (in detection order, so duplicate IDs each keep their own
pose), one "no_marker" row for a frame without markers, and
"image_size_mismatch" rows for frames refused pose. Values that do not exist
are left blank. timestamp_utc is when the frame ARRIVED at this laptop, not
when the phone captured it. Existing files are never overwritten.

Without --calibration nothing is written to disk. Keys: Q or Esc = quit.

Usage (from the project folder):
    python tools\aruco_live.py
    python tools\aruco_live.py --url http://<phone-ip>:8080/video
    python tools\aruco_live.py --ids 0,1,2,3,4 --preview-width 960
    python tools\aruco_live.py --no-display --seconds 60      # statistics only
    python tools\aruco_live.py --calibration data\calibration\results\<run>\camera_intrinsics.json --allow-provisional
    python tools\aruco_live.py --calibration <json> --allow-provisional --pose-csv data\logs\pose\run1.csv
"""

import argparse
import collections
import csv
import logging
import os
import sys
import time
from datetime import datetime, timezone

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.video.stream_reader import StreamReader, StreamState, decode_jpeg   # noqa: E402
from src.markers.aruco_detector import (ArucoMarkerDetector, DEFAULT_DICTIONARY,  # noqa: E402
                                        draw_detections)
from src.markers.aruco_pose import (ArucoPoseEstimator, CalibrationError,  # noqa: E402
                                    CameraModel, DEFAULT_MARKER_SIZE_M,
                                    ImageSizeMismatchError, ProvisionalCalibrationError)
from tools.capture_calibration import DEFAULT_CONFIG, load_config           # noqa: E402

TOOL_VERSION = "tools/aruco_live.py v2"
WINDOW = "SUPRA ArUco detection  (Q/Esc = quit)"
FPS_WINDOW_S = 2.0          # FPS figures are averaged over the last 2 s
MARKER_STALE_AFTER_S = 2.0  # older marker and pose readings are never shown as current
SUPRA_MARKER_IDS = (0, 1, 2, 3, 4)   # the printed SUPRA markers; any other ID is a false detection
DEFAULT_POSE_LOG_DIR = os.path.join(REPO_ROOT, "data", "logs", "pose")

log = logging.getLogger("supra.tools.aruco_live")


# --------------------------------------------------------------------------
# Statistics (no GUI, no network - unit-tested)
# --------------------------------------------------------------------------

def accepted_marker_ids(requested=None):
    """IDs the detector may report: SUPRA_MARKER_IDS, or the requested subset of them.
    Raises ValueError when IDs were requested but none is a SUPRA marker."""
    if requested is None:
        return list(SUPRA_MARKER_IDS)
    accepted = [i for i in SUPRA_MARKER_IDS if i in set(requested)]
    if requested and not accepted:
        raise ValueError(f"marker IDs {sorted(set(requested))} are not SUPRA markers "
                         f"(accepted: {list(SUPRA_MARKER_IDS)})")
    return accepted


def is_fresh(seen_mono, now_mono):
    """True while a reading taken at seen_mono may still be shown as current."""
    return seen_mono is not None and now_mono - seen_mono <= MARKER_STALE_AFTER_S


class IdStats:
    __slots__ = ("frames_seen", "side_sum_px", "last_seen_mono", "detections",
                 "poses_valid", "poses_invalid", "dist_sum", "dist_sq_sum", "last_pose",
                 "last_pose_mono")

    def __init__(self):
        self.frames_seen = 0        # processed frames in which this ID appeared
        self.detections = 0         # markers with this ID (counts duplicates)
        self.side_sum_px = 0.0
        self.last_seen_mono = None
        self.poses_valid = 0        # valid pose estimates for this ID
        self.poses_invalid = 0
        self.dist_sum = 0.0         # sums over valid poses, for mean and spread of distance
        self.dist_sq_sum = 0.0
        self.last_pose = None       # latest MarkerPose for this ID
        self.last_pose_mono = None  # when last_pose was recorded

    @property
    def mean_distance_m(self):
        return self.dist_sum / self.poses_valid if self.poses_valid else None

    @property
    def distance_sd_m(self):
        if self.poses_valid < 2:
            return None
        var = (self.dist_sq_sum - self.dist_sum ** 2 / self.poses_valid) / (self.poses_valid - 1)
        return max(var, 0.0) ** 0.5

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
        self.last_update_mono = None           # when the latest frame was processed
        # Pose (only used when a pose estimator is given)
        self.pose_frames = 0                   # frames with a pose attempt
        self.pose_ms_total = 0.0
        self.pose_status_counts = collections.Counter()
        self.pose_size_mismatches = 0          # frames refused: image size != calibration
        self.last_size_mismatch = ""
        self.current_poses = []
        self.current_frame_size_ok = True

    def record_decode_failure(self, seq):
        self._account_seq(seq)
        self.decode_failures += 1

    def update(self, seq, result):
        """Record one processed frame and its DetectionResult."""
        now = self.clock()
        self._account_seq(seq)
        self.processed += 1
        self._times.append(now)
        self.last_update_mono = now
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

    def record_poses(self, poses, elapsed_ms):
        """Record the MarkerPose list estimated for the frame just passed to update()."""
        now = self.clock()
        self.pose_frames += 1
        self.pose_ms_total += elapsed_ms
        self.current_poses = list(poses)
        self.current_frame_size_ok = True
        for pose in poses:
            self.pose_status_counts[pose.status] += 1
            s = self.per_id.setdefault(pose.marker_id, IdStats())
            s.last_pose = pose
            s.last_pose_mono = now
            if pose.valid:
                s.poses_valid += 1
                s.dist_sum += pose.distance_m
                s.dist_sq_sum += pose.distance_m ** 2
            else:
                s.poses_invalid += 1

    def record_pose_size_mismatch(self, message):
        """The frame's size differs from the calibration's: no pose for it."""
        self.pose_size_mismatches += 1
        self.last_size_mismatch = str(message)
        self.current_poses = []
        self.current_frame_size_ok = False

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
            "pose": None if not (self.pose_frames or self.pose_size_mismatches) else {
                "frames_with_pose_attempt": self.pose_frames,
                "pose_ms_mean": round(self.pose_ms_total / self.pose_frames, 3) if self.pose_frames else None,
                "status_counts": dict(self.pose_status_counts),
                "frames_refused_size_mismatch": self.pose_size_mismatches,
                "per_id": {
                    str(i): {"valid": s.poses_valid, "invalid": s.poses_invalid,
                             "mean_distance_m": round(s.mean_distance_m, 4) if s.mean_distance_m else None,
                             "distance_sd_m": round(s.distance_sd_m, 4) if s.distance_sd_m is not None else None}
                    for i, s in sorted(self.per_id.items()) if s.poses_valid or s.poses_invalid
                },
            },
        }


def process_packet(packet, detector):
    """Decode one FramePacket and detect markers on the FULL-resolution image.
    Returns (image, DetectionResult), or (None, None) if the JPEG does not decode."""
    image = decode_jpeg(packet.jpeg)
    if image is None:
        return None, None
    return image, detector.detect(image)


def estimate_frame_poses(estimator, result):
    """Pose for every detected marker in one DetectionResult.
    Returns (list of MarkerPose, elapsed ms). Raises ImageSizeMismatchError
    when the frame size differs from the calibration's."""
    t0 = time.perf_counter()
    poses = estimator.estimate(result)
    return poses, (time.perf_counter() - t0) * 1000.0


# --------------------------------------------------------------------------
# CSV pose log (only with pose estimation on)
# --------------------------------------------------------------------------

NO_MARKER = "no_marker"
IMAGE_SIZE_MISMATCH = "image_size_mismatch"

POSE_CSV_COLUMNS = (
    "timestamp_utc", "frame_seq", "marker_id", "pose_status", "calibration_accepted",
    "x_m", "y_m", "z_m", "distance_m", "reprojection_rms_px", "reprojection_max_px",
    "ambiguity_ratio", "pose_time_ms",
    "detection_index",      # position of the marker in this frame's detections (0, 1, ...)
    "duplicate_id",         # true if another marker in the same frame has the same ID
)


def _num(value, fmt):
    """Number as text; None (not measured) becomes an empty cell."""
    if value is None:
        return ""
    return format(float(value), fmt)


def utc_iso(epoch_s):
    """time.time() value -> ISO 8601 UTC with microseconds, e.g. 2026-12-13T01:52:03.123456Z."""
    return datetime.fromtimestamp(epoch_s, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def default_pose_csv_path(log_dir=None, now=None):
    """data/logs/pose/pose_YYYYMMDD_HHMMSS.csv (local time, like the session folders);
    _1, _2, ... is added if that name is taken."""
    log_dir = DEFAULT_POSE_LOG_DIR if log_dir is None else log_dir
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    path = os.path.join(log_dir, f"pose_{stamp}.csv")
    k = 1
    while os.path.exists(path):
        path = os.path.join(log_dir, f"pose_{stamp}_{k}.csv")
        k += 1
    return path


class PoseCsvLogger:
    """Writes one CSV row per marker pose (or one per frame without markers).

    The file is created new (an existing file is never overwritten: FileExistsError),
    the header is written at once, and every frame is flushed, so a crash or
    power cut loses at most the frame being written. Use close() or `with`."""

    def __init__(self, path):
        self.path = os.path.abspath(path)
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._file = open(self.path, "x", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(POSE_CSV_COLUMNS)
        self._file.flush()
        self.rows_written = 0
        self.frames_written = 0

    @property
    def closed(self):
        return self._file.closed

    def _write(self, rows):
        self._writer.writerows(rows)
        self._file.flush()
        self.rows_written += len(rows)
        self.frames_written += 1

    def log_frame(self, frame_seq, poses, pose_time_ms, calibration_accepted, timestamp):
        """Rows for one frame whose markers went through the pose estimator.
        `poses` is the estimator's list, one MarkerPose per detection in the same
        order, so each row carries that detection's own pose."""
        ts, acc = utc_iso(timestamp), "true" if calibration_accepted else "false"
        t_ms = _num(pose_time_ms, ".3f")
        if not poses:
            self._write([[ts, frame_seq, "", NO_MARKER, acc] + [""] * 7 + [t_ms, "", ""]])
            return
        counts = collections.Counter(p.marker_id for p in poses)
        rows = []
        for k, p in enumerate(poses):
            if p.tvec_m is not None:
                x, y, z = (float(v) for v in p.tvec_m)
                xyz = [_num(x, ".6f"), _num(y, ".6f"), _num(z, ".6f"), _num(p.distance_m, ".6f")]
            else:
                xyz = ["", "", "", ""]
            rows.append([ts, frame_seq, p.marker_id, p.status,
                         "true" if p.calibration_accepted else "false", *xyz,
                         _num(p.reprojection_rms_px, ".4f"), _num(p.reprojection_max_px, ".4f"),
                         _num(p.ambiguity_ratio, ".4f"), t_ms,
                         k, "true" if counts[p.marker_id] > 1 else "false"])
        self._write(rows)

    def log_size_mismatch(self, frame_seq, result, calibration_accepted, timestamp):
        """Rows for a frame refused pose because its size differs from the
        calibration's: one per detected marker (no pose values), or one row
        without a marker ID if nothing was detected."""
        ts, acc = utc_iso(timestamp), "true" if calibration_accepted else "false"
        markers = list(result.markers) if result is not None else []
        if not markers:
            self._write([[ts, frame_seq, "", IMAGE_SIZE_MISMATCH, acc] + [""] * 8 + ["", ""]])
            return
        counts = collections.Counter(m.marker_id for m in markers)
        self._write([[ts, frame_seq, m.marker_id, IMAGE_SIZE_MISMATCH, acc] + [""] * 8
                     + [k, "true" if counts[m.marker_id] > 1 else "false"]
                     for k, m in enumerate(markers)])

    def close(self):
        if not self._file.closed:
            self._file.flush()
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# --------------------------------------------------------------------------
# Preview
# --------------------------------------------------------------------------

def fmt_pose(pose):
    """One line describing a MarkerPose (camera frame, metres)."""
    if pose.tvec_m is None:
        return f"pose {pose.status}"
    x, y, z = pose.tvec_m
    return (f"X {x:+.3f} Y {y:+.3f} Z {z:+.3f} m, d {pose.distance_m:.3f} m, "
            f"reproj {pose.reprojection_rms_px:.2f} px, {pose.status}")


def overlay_lines(stats, reader_state, received_fps, frame_age_s, now_mono, camera=None):
    """Text lines + colours (BGR) for the preview. `camera` = CameraModel when pose is on."""
    connected = reader_state == StreamState.CONNECTED
    lines = [(f"Stream: {reader_state}   received {received_fps:4.1f} FPS   "
              f"processing {stats.processing_fps():4.1f} FPS",
              (255, 255, 255) if connected else (0, 0, 255))]
    if camera is not None and not stats.current_frame_size_ok:
        lines.append((f"NO POSE: {stats.last_size_mismatch}", (0, 0, 255)))
    if not connected and frame_age_s is not None:
        lines.append((f"No new frames - last frame is {frame_age_s:.1f} s old", (0, 0, 255)))
    mean_ms = stats.detect_ms_total / stats.processed if stats.processed else 0.0
    lines.append((f"Processed {stats.processed}   skipped {stats.skipped}   "
                  f"detect {mean_ms:.1f} ms avg", (255, 255, 255)))
    live = is_fresh(stats.last_update_mono, now_mono)
    if live and stats.current_ids:
        lines.append(("Markers now: " + ", ".join(str(i) for i in stats.current_ids),
                      (0, 255, 0)))
    elif stats.processed and not live:
        lines.append(("No current marker reading", (0, 200, 255)))
    elif stats.processed:
        lines.append(("No markers in this frame", (0, 200, 255)))
    for marker_id, s in sorted(stats.per_id.items()):
        if not is_fresh(s.last_seen_mono, now_mono):
            continue                 # an old reading must not look like a measurement
        ago = now_mono - s.last_seen_mono
        lines.append((f"id {marker_id}: {stats.detection_rate(marker_id) * 100:5.1f}% of frames, "
                      f"side {s.mean_side_px:.0f} px, last seen {ago:.1f} s ago",
                      (0, 255, 0) if marker_id in stats.current_ids else (200, 200, 200)))
        if camera is not None and is_fresh(s.last_pose_mono, now_mono):
            current = any(p.marker_id == marker_id for p in stats.current_poses)
            colour = ((0, 255, 0) if s.last_pose.valid else (0, 0, 255)) if current else (200, 200, 200)
            lines.append((f"   {fmt_pose(s.last_pose)}", colour))
    return lines


def draw_poses(image, poses, camera, cv2, axis_length_m=None):
    """Draw axes (valid poses only) and a pose label beside each marker, in place,
    on the FULL-resolution image (the intrinsics are for that size).
    Axes use the pose module's convention: rvec/tvec map the marker frame
    (X right, Y up, Z out of the face) into the camera frame, which is what
    cv2.drawFrameAxes expects. X red, Y green, Z blue."""
    for pose in poses:
        c = pose.corners_px
        if pose.valid:
            length = axis_length_m if axis_length_m else pose.marker_size_m / 2.0
            cv2.drawFrameAxes(image, camera.camera_matrix, camera.dist_coeffs,
                              pose.rvec, pose.tvec_m, length, 2)
        if c is None or len(c) != 4:
            continue
        x = int(round(float(c[:, 0].max()))) + 8
        y = int(round(float(c[:, 1].min())))
        colour = (0, 255, 0) if pose.valid else (0, 0, 255)
        if pose.tvec_m is not None:
            tx, ty, tz = pose.tvec_m
            texts = [f"id {pose.marker_id}  {pose.status}",
                     f"X {tx:+.3f} Y {ty:+.3f} Z {tz:+.3f} m",
                     f"d {pose.distance_m:.3f} m  reproj {pose.reprojection_rms_px:.2f} px"]
        else:
            texts = [f"id {pose.marker_id}  {pose.status}"]
        if not camera.accepted:
            texts.append("PROVISIONAL")
        for k, t in enumerate(texts):
            yy = max(16, y + 18 + 22 * k)
            cv2.putText(image, t, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(image, t, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
    return image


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


def ml_binary_overlay(result, displayed_seq, interval_s):
    """Overlay text + BGR colour for a SolNet binary (clean/dirty) ML result.
    Binary soiling only - never phrased as crack/damage or three-class output."""
    pred = result["prediction"]
    seq = result["frame_seq"]
    behind = max(0, (displayed_seq or seq) - seq)
    age = result.get("result_age_s")
    stale = age is not None and age > max(3.0, 3.0 * (interval_s or 0.0))
    timing = (f"frame {seq} ({behind} behind) | age {age:.2f} s | {pred['inference_time_ms']:.1f} ms"
              if age is not None else f"frame {seq} | {pred['inference_time_ms']:.1f} ms")
    p_dirty = f"P(dirty) {pred['dirty_probability']:.1f}%"
    if pred.get("status") == "classified":
        text = f"ML binary [exp]: {pred['predicted_class'].upper()} {pred['confidence']:.1f}% | {p_dirty} | {timing}"
        colour = (0, 140, 255) if pred["predicted_class"] == "dirty" else (0, 255, 0)
    else:
        text = (f"ML binary [exp]: UNCERTAIN (leans {pred['raw_prediction']} {pred['confidence']:.1f}%) "
                f"| {p_dirty} | {timing}")
        colour = (0, 200, 255)
    if stale:
        text += " | STALE"
        colour = (0, 0, 255)
    return text, colour


def run_live(reader, detector, stats, cv2=None, preview_width=960, seconds=0.0,
             display=True, pose_estimator=None, pose_logger=None, ml_worker=None,
             ml_unavailable_reason=None):
    """Main loop. Stops on Q/Esc, window close, or after `seconds` (> 0).
    Only the newest frame is fetched (get_latest), so the loop never falls
    behind: frames that arrive while it is busy are counted as skipped.
    With pose_estimator (ArucoPoseEstimator), each processed frame's markers
    also get a camera-relative pose; detection is unchanged. With pose_logger
    (PoseCsvLogger), every processed frame's pose outcome is also written to CSV.
    With ml_worker (SUPRAVideoWorker), latest ML status is overlaid."""
    import numpy as np
    if display:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    last_seq, canvas_base, last_packet = 0, None, None
    marked_image = None             # clean copy of the shown frame while markers are drawn on it

    def fit_preview(img):
        h, w = img.shape[:2]
        if preview_width and w > preview_width:
            img = cv2.resize(img, (preview_width, int(round(h * preview_width / w))),
                             interpolation=cv2.INTER_AREA)
        return img

    latest_ml_result = None
    latest_ml_error = None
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
                poses = []
                if pose_estimator is not None:
                    try:
                        poses, pose_ms = estimate_frame_poses(pose_estimator, result)
                        stats.record_poses(poses, pose_ms)
                        if pose_logger is not None:
                            pose_logger.log_frame(packet.seq, poses, pose_ms,
                                                  pose_estimator.camera.accepted, packet.arrival_time)
                    except ImageSizeMismatchError as exc:
                        if stats.pose_size_mismatches == 0:
                            log.warning("No pose: %s", exc)
                        stats.record_pose_size_mismatch(exc)
                        if pose_logger is not None:
                            pose_logger.log_size_mismatch(packet.seq, result,
                                                          pose_estimator.camera.accepted,
                                                          packet.arrival_time)
                if display:
                    drawn = draw_detections(image, result)
                    if poses:
                        draw_poses(drawn, poses, pose_estimator.camera, cv2)
                    canvas_base = fit_preview(drawn)
                    marked_image = image if result.markers else None
        now = time.perf_counter()
        if marked_image is not None and not is_fresh(stats.last_update_mono, now):
            canvas_base, marked_image = fit_preview(marked_image), None   # frozen: remove drawn markers
        if ml_worker is not None:
            ml_status = ml_worker.get_status()
            if ml_status.get("latest_result") is not None:
                latest_ml_result = ml_status["latest_result"]
            latest_ml_error = ml_status.get("last_error")

        if display:
            canvas = (canvas_base.copy() if canvas_base is not None
                      else np.zeros((540, preview_width or 960, 3), np.uint8))
            age = (time.time() - last_packet.arrival_time) if last_packet else None
            lines = overlay_lines(stats, reader.state,
                                  stats.received_fps(reader.arrival_history()), age, now,
                                  camera=pose_estimator.camera if pose_estimator is not None else None)
            if last_packet is None:
                lines.append(("Waiting for the stream...", (0, 255, 255)))

            if ml_worker is None and ml_unavailable_reason:
                lines.append((f"ML UNAVAILABLE: {ml_unavailable_reason[:90]}", (0, 0, 255)))
            if ml_worker is not None:
                if (latest_ml_result is not None
                        and latest_ml_result["prediction"].get("model_type") == "solnet_binary"):
                    ml_text, ml_colour = ml_binary_overlay(
                        latest_ml_result, last_seq, getattr(ml_worker, "inference_interval", None))
                    if latest_ml_error:
                        ml_text += " | last error: " + latest_ml_error[:40]
                elif latest_ml_result is not None:
                    pred = latest_ml_result["prediction"]
                    seq = latest_ml_result["frame_seq"]
                    status = pred.get("status")
                    if status == "untrained_demo":
                        ml_text = (f"ML DEMO - UNTRAINED | no valid classification "
                                   f"| frame {seq} | inference {pred['inference_time_ms']:.1f} ms")
                        ml_colour = (0, 200, 255)
                    elif status == "classified":
                        ml_text = (f"ML: {pred['predicted_class']} "
                                   f"{pred['confidence']:.1f}% | frame {seq} "
                                   f"| {pred['inference_time_ms']:.1f} ms")
                        ml_colour = (0, 255, 0)
                    else:
                        ml_text = (f"ML: UNCERTAIN | frame {seq} "
                                   f"| confidence {pred['confidence']:.1f}%")
                        ml_colour = (0, 200, 255)
                elif latest_ml_error:
                    ml_text = f"ML ERROR: {latest_ml_error[:90]}"
                    ml_colour = (0, 0, 255)
                else:
                    ml_text = "ML: waiting for first inference..."
                    ml_colour = (0, 255, 255)
                lines.append((ml_text, ml_colour))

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
    p = argparse.ArgumentParser(description="Live ArUco marker detection preview, with optional "
                                            "camera-relative pose (--calibration).")
    p.add_argument("--config", default=DEFAULT_CONFIG,
                   help="stream config JSON (default config/stream_config.json)")
    p.add_argument("--url", help="stream URL; overrides stream_url in the config")
    p.add_argument("--preview-width", type=int, default=960,
                   help="preview window width in pixels (detection always uses "
                        "the full frame); 0 = full size")
    p.add_argument("--dictionary", default=DEFAULT_DICTIONARY,
                   help=f"ArUco dictionary (default {DEFAULT_DICTIONARY}, as in tools/generate_aruco.py)")
    p.add_argument("--ids", type=parse_ids, default=None,
                   help="only report these IDs; SUPRA markers 0-4 only (default: all five)")
    p.add_argument("--seconds", type=float, default=0.0,
                   help="stop after this many seconds (default 0 = until Q/Esc)")
    p.add_argument("--no-display", action="store_true",
                   help="no window; print statistics at the end (use with --seconds)")
    p.add_argument("--calibration", metavar="JSON",
                   help="camera_intrinsics.json; turns on camera-relative pose estimation")
    p.add_argument("--allow-provisional", action="store_true",
                   help="accept a calibration whose quality_status is not PASS "
                        "(poses are then labelled PROVISIONAL)")
    p.add_argument("--marker-size", type=float, default=DEFAULT_MARKER_SIZE_M,
                   help=f"outer black-square side in metres (default {DEFAULT_MARKER_SIZE_M}, measured)")
    p.add_argument("--pose-csv", metavar="PATH",
                   help="CSV file for the per-frame pose log (needs --calibration; must not "
                        "exist yet). Default: data/logs/pose/pose_<date>_<time>.csv")
    ml_group = p.add_mutually_exclusive_group()
    ml_group.add_argument("--ml", action="store_true",
                          help="enable trained solar-panel ML classification")
    ml_group.add_argument("--ml-demo", action="store_true",
                          help="run explicitly untrained ML demo; outputs are NOT classifications")
    ml_group.add_argument("--ml-binary", action="store_true",
                          help="EXPERIMENTAL binary SolNet E2A classifier (clean vs dirty soiling only; "
                               "no crack/damage detection)")
    p.add_argument("--ml-interval", type=float, default=1.0,
                   help="minimum interval between ML inferences in seconds (default: 1.0)")
    p.add_argument("--ml-model", metavar="PTH",
                   help="binary checkpoint for --ml-binary (default: SUPRA_SOLNET_BINARY_MODEL_PATH "
                        "or the selected E2A fold checkpoint)")
    p.add_argument("--ml-threshold", type=float, default=None,
                   help="--ml-binary confidence threshold in [0.5, 1.0] (default 0.70, not calibrated); "
                        "below it the result is UNCERTAIN")
    args = p.parse_args(argv)

    if args.ml_interval < 0:
        p.error("--ml-interval must be >= 0")
    if (args.ml_model or args.ml_threshold is not None) and not args.ml_binary:
        p.error("--ml-model and --ml-threshold only apply together with --ml-binary")
    if args.ml_threshold is not None and not 0.5 <= args.ml_threshold <= 1.0:
        p.error("--ml-threshold must lie in [0.5, 1.0]")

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
        marker_ids = accepted_marker_ids(args.ids)
        detector = ArucoMarkerDetector(args.dictionary, allowed_ids=marker_ids)
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 2

    pose_estimator = None
    if args.allow_provisional and not args.calibration:
        print("--allow-provisional only applies together with --calibration")
        return 2
    if args.pose_csv and not args.calibration:
        print("--pose-csv only applies together with --calibration (pose is off without it)")
        return 2
    if args.pose_csv and os.path.exists(args.pose_csv):
        print(f"ERROR: {args.pose_csv} already exists; choose a new --pose-csv path "
              f"(existing logs are never overwritten)")
        return 2
    if args.calibration:
        try:
            camera = CameraModel.from_intrinsics_file(args.calibration,
                                                      allow_provisional=args.allow_provisional)
            pose_estimator = ArucoPoseEstimator(camera, marker_size_m=args.marker_size)
        except ProvisionalCalibrationError as exc:
            print(f"ERROR: {exc}\nAdd --allow-provisional to use it for development.")
            return 2
        except (CalibrationError, ValueError, RuntimeError) as exc:
            print(f"ERROR: cannot use calibration: {exc}")
            return 2

    cv2 = None
    if not args.no_display:
        import cv2   # noqa: F811  (window functions only needed with a display)

    rcfg = cfg.get("reader", {})
    reader = StreamReader(url,
                          connect_timeout=float(rcfg.get("connect_timeout_s", 5.0)),
                          read_timeout=float(rcfg.get("read_timeout_s", 3.0)),
                          reconnect_delay=float(rcfg.get("reconnect_delay_s", 1.0)),
                          max_reconnect_delay=float(rcfg.get("max_reconnect_delay_s", 10.0)),
                          username=rcfg.get("username"), password=rcfg.get("password"))
    stats = LiveStats()
    pose_logger = None
    ml_worker = None
    ml_unavailable_reason = None
    ml_enabled = args.ml or args.ml_demo or args.ml_binary
    if pose_estimator is not None:
        csv_path = args.pose_csv or default_pose_csv_path()
        try:
            pose_logger = PoseCsvLogger(csv_path)        # opened last, closed in the finally below
        except OSError as exc:                           # includes FileExistsError
            print(f"ERROR: cannot create pose CSV {csv_path}: {exc}")
            return 2

    # Everything opened from here on is released in the finally below, whatever happens
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    root = logging.getLogger("supra")
    root.setLevel(logging.INFO)
    root.addHandler(console)
    try:
        log.info("URL %s | dictionary %s | ids %s", url, args.dictionary,
                 marker_ids)
        if pose_estimator is not None:
            cam = pose_estimator.camera
            log.info("Pose ON: %s | calibration %s%s | %dx%d | marker %.4f m | "
                     "camera-relative marker position, not drone position",
                     args.calibration, cam.quality_status,
                     "" if cam.accepted else " (PROVISIONAL)", cam.image_size[0], cam.image_size[1],
                     pose_estimator.marker_size_m)
            log.info("Pose CSV: %s", pose_logger.path)
        if ml_enabled:
            try:
                # Lazy import: default ArUco-only mode does not load PyTorch.
                from ml.video_worker import SUPRAVideoWorker

                if args.ml_binary:
                    from ml.inference import SOLNET_BINARY_CONFIDENCE_THRESHOLD, SolNetBinaryClassifier

                    classifier = SolNetBinaryClassifier(
                        model_path=args.ml_model,
                        confidence_threshold=(args.ml_threshold if args.ml_threshold is not None
                                              else SOLNET_BINARY_CONFIDENCE_THRESHOLD),
                    )
                    classifier.warmup()
                else:
                    from ml.inference import SUPRAClassifier

                    classifier = SUPRAClassifier(allow_untrained=args.ml_demo)
                ml_worker = SUPRAVideoWorker(
                    reader,
                    classifier=classifier,
                    inference_interval=args.ml_interval,
                )
                if args.ml_demo:
                    log.warning("ML DEMO MODE: model is untrained; no valid class predictions will be shown.")
                elif args.ml_binary:
                    log.warning("EXPERIMENTAL binary ML enabled (clean vs dirty soiling only; "
                                "not crack/damage detection): %s", classifier.describe())
                else:
                    log.info("Trained ML classification enabled.")
            except Exception as exc:
                # ML is optional: a missing checkpoint or ML initialization error
                # must not prevent the ArUco camera pipeline from running. The
                # reason is shown in the preview, never replaced by an untrained model.
                log.error("ML initialization failed; continuing with ArUco only: %s", exc)
                ml_worker = None
                ml_unavailable_reason = f"{type(exc).__name__}: {exc}"
        reader.start()
        if ml_worker is not None:
            ml_worker.start()
        run_live(reader, detector, stats, cv2, args.preview_width, args.seconds,
                 display=not args.no_display, pose_estimator=pose_estimator,
                 pose_logger=pose_logger, ml_worker=ml_worker,
                 ml_unavailable_reason=ml_unavailable_reason)
    except KeyboardInterrupt:
        log.info("Interrupted with Ctrl+C")
    finally:
        # Nested so that a failure in one step cannot skip the others; any error
        # raised before this point still propagates after cleanup.
        try:
            if ml_worker is not None:
                ml_worker.stop()
        finally:
            try:
                if pose_logger is not None:
                    pose_logger.close()          # flushed per frame; close() is idempotent
            finally:
                try:
                    reader.stop()                # safe if start() failed: no thread, no response
                    if cv2 is not None:
                        try:
                            cv2.destroyAllWindows()
                        except Exception:
                            pass
                    rstats = reader.stats()
                finally:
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
    if ml_worker is not None:
        ml_status = ml_worker.get_status()
        ml_result = ml_status.get("latest_result")
        if ml_result is None:
            print(f"ML: no completed inference. Last error: {ml_status.get('last_error')}")
        else:
            pred = ml_result["prediction"]
            if pred.get("model_type") == "solnet_binary":
                leaning = (f"{pred['predicted_class']} ({pred['confidence']:.1f}%)"
                           if pred["status"] == "classified"
                           else f"uncertain, leans {pred['raw_prediction']} ({pred['confidence']:.1f}%)")
                print(f"ML binary [experimental, clean/dirty only]: {leaning}, P(dirty) "
                      f"{pred['dirty_probability']:.1f}% on frame {ml_result['frame_seq']}; "
                      f"{ml_status.get('inferences_completed')} inferences, "
                      f"{ml_status.get('inference_errors')} errors, "
                      f"arrival->result {ml_result['arrival_to_result_ms']:.1f} ms.")
            elif pred["status"] == "untrained_demo":
                print(f"ML DEMO (UNTRAINED): inference ran on frame {ml_result['frame_seq']}; "
                      "no valid classification produced.")
            elif pred["status"] == "classified":
                print(f"ML: {pred['predicted_class']} ({pred['confidence']:.1f}%) "
                      f"on frame {ml_result['frame_seq']}.")
            else:
                print(f"ML: uncertain ({pred['confidence']:.1f}%) "
                      f"on frame {ml_result['frame_seq']}.")
        if ml_status.get("last_error"):
            print(f"ML last error: {ml_status['last_error']}")
    elif ml_unavailable_reason:
        print(f"ML UNAVAILABLE (ran ArUco only): {ml_unavailable_reason}")

    if pose_estimator is not None:
        ps = s["pose"] or {}
        label = "" if pose_estimator.camera.accepted else " - PROVISIONAL calibration"
        print(f"Pose{label} (camera-relative, not drone position): "
              f"{ps.get('frames_with_pose_attempt', 0)} frames, {ps.get('pose_ms_mean')} ms mean; "
              f"status counts {ps.get('status_counts', {})}")
        if ps.get("frames_refused_size_mismatch"):
            print(f"  WARNING: {ps['frames_refused_size_mismatch']} frame(s) got no pose: "
                  f"{stats.last_size_mismatch}")
        for marker_id, d in (ps.get("per_id") or {}).items():
            sd = f", spread (sd) {d['distance_sd_m'] * 1000:.1f} mm" if d["distance_sd_m"] is not None else ""
            mean = f"{d['mean_distance_m']:.3f} m" if d["mean_distance_m"] else "-"
            print(f"  id {marker_id}: {d['valid']} valid / {d['invalid']} invalid poses, "
                  f"mean distance {mean}{sd}")
        print(f"Pose CSV: {pose_logger.rows_written} row(s) for {pose_logger.frames_written} "
              f"frame(s) -> {pose_logger.path}")
    print(f"Stream: {rstats.get('frames_received')} frames received, "
          f"{rstats.get('disconnects')} disconnect(s), "
          f"{rstats.get('bad_frames')} malformed frame(s) rejected by the reader")
    return 0


if __name__ == "__main__":
    sys.exit(main())
