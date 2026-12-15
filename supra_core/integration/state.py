"""Thread-safe, JSON-friendly snapshots for the SUPRA Python runtime."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import threading
import time
import math
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class IntegrationState:
    """Owns the latest component state and returns defensive copies."""

    def __init__(self, *, camera_frame_stale_after_seconds: float = 1.0,
                 aruco_stale_after_seconds: float = 1.0,
                 pose_stale_after_seconds: float = 1.0,
                 gps_stale_after_seconds: float = 2.0) -> None:
        thresholds = {
            "camera_frame": camera_frame_stale_after_seconds,
            "aruco": aruco_stale_after_seconds,
            "pose": pose_stale_after_seconds,
            "gps": gps_stale_after_seconds,
        }
        for name, value in thresholds.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} freshness threshold must be a positive finite number")
        self._freshness_thresholds = thresholds
        self._camera_frame_updated_mono: float | None = None
        self._aruco_updated_mono: float | None = None
        self._valid_pose_updated_mono: float | None = None
        self._gps_updated_mono: float | None = None
        self._current_frame_has_valid_pose = False
        self._lock = threading.RLock()
        self._snapshot: dict[str, Any] = {
            "system_status": "starting",
            "updated_at_utc": utc_now(),
            "health": "starting",
            "components": {
                name: {"status": "starting", "error": None}
                for name in ("imu", "gps", "camera", "aruco", "pose", "ml")
            },
            "imu": {
                "enabled": False, "connected": False, "fresh": False,
                "last_packet_age_ms": None, "telemetry": None,
            },
            "gps": {
                "enabled": False, "connected": False, "available": False,
                "fix_status": "no_fix", "fix_valid": False, "fresh": False,
                "stale": True, "last_update_timestamp_utc": None,
                "last_packet_age_ms": None, "telemetry": None, "error": None,
            },
            "camera": {
                "enabled": False, "connected": False, "stream_state": "IDLE",
                "received_fps": 0.0, "processing_fps": 0.0,
                "frames_received": 0, "frames_processed": 0,
                "frames_skipped": 0, "frame_arrival_timestamp_kind": "laptop_read_completion",
                "last_frame_arrival_utc": None,
                "frame_updated_monotonic_s": None, "frame_age_ms": None,
                "frame_stale": True, "frame_live": False,
            },
            "aruco": {
                "available": False, "detected": False, "markers": [],
                "ignored_count": 0, "rejected_count": 0,
                "last_frame_seq": None, "processed_at_utc": None,
                "updated_monotonic_s": None, "age_ms": None,
                "stale": True, "live": False, "detected_last_frame": False,
            },
            "pose": {
                "available": False, "coordinate_frame": "camera",
                "units": "metres", "calibration_status": "unavailable",
                "calibration_accepted": False, "frame_size_ok": None,
                "markers": [], "processed_at_utc": None,
                "last_valid_markers": [], "updated_monotonic_s": None,
                "valid_pose_updated_monotonic_s": None,
                "age_ms": None, "stale": True, "live": False,
            },
            "ml": {
                "enabled": False, "available": False, "model_type": None,
                "model_status": "disabled", "status": "disabled", "prediction": None,
                "confidence": None, "inference_latency_ms": None,
                "result_timestamp_utc": None, "result_stale": True,
            },
        }

    def set_system_status(self, status: str) -> None:
        with self._lock:
            self._snapshot["system_status"] = status
            self._refresh_health()
            self._touch()

    def set_component(self, name: str, status: str, error: str | None = None,
                      details: dict[str, Any] | None = None) -> None:
        with self._lock:
            component = self._snapshot["components"].setdefault(name, {})
            component.update({"status": status, "error": error})
            if details:
                component.update(deepcopy(details))
            statuses = [item.get("status") for item in self._snapshot["components"].values()]
            self._snapshot["health"] = (
                "degraded" if "error" in statuses else
                "running" if any(value == "running" for value in statuses) else
                self._snapshot["system_status"]
            )
            self._touch()

    def update_imu(self, snapshot: dict[str, Any], enabled: bool = True) -> None:
        with self._lock:
            self._snapshot["imu"] = {"enabled": enabled, **deepcopy(snapshot)}
            status = "disabled" if not enabled else (
                "receiving" if snapshot.get("connected") and snapshot.get("fresh") else
                "stale" if snapshot.get("telemetry") is not None else
                "waiting"
            )
            component = self._snapshot["components"]["imu"]
            if component.get("status") not in ("error", "stopped"):
                if enabled and not snapshot.get("connected") and snapshot.get("telemetry") is not None:
                    status = "disconnected"
                component.update({"status": status, "error": None})
            self._refresh_health()
            self._touch()

    def set_gps_connection(self, connected: bool, error: str | None = None,
                           *, enabled: bool = True) -> None:
        with self._lock:
            gps = self._snapshot["gps"]
            gps.update({"enabled": enabled, "connected": bool(connected), "error": error})
            if not enabled:
                status = "disabled"
            elif connected:
                status = "receiving" if gps.get("fix_valid") else "waiting"
            else:
                status = "disconnected" if gps.get("available") else "waiting"
            component = self._snapshot["components"]["gps"]
            if component.get("status") not in ("stopped",):
                component.update({"status": status, "error": None})
            self._refresh_health()
            self._touch()

    def update_gps(self, reading: dict[str, Any], *, enabled: bool = True) -> None:
        """Store one normalized NMEA GPS reading and validate coordinates."""
        status = reading.get("fix_status", "invalid")
        if status not in ("fix", "no_fix", "invalid"):
            raise ValueError("GPS fix_status must be fix, no_fix, or invalid")
        lat, lon = reading.get("latitude"), reading.get("longitude")
        valid = status == "fix"
        if valid:
            if isinstance(lat, bool) or isinstance(lon, bool) \
                    or not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)) \
                    or not math.isfinite(lat) or not math.isfinite(lon) \
                    or not -90 <= lat <= 90 or not -180 <= lon <= 180:
                raise ValueError("valid GPS fix requires finite in-range coordinates")
        else:
            lat = lon = None
        now_mono = time.perf_counter()
        now_utc = utc_now()
        normalized = deepcopy(reading)
        normalized.update({"latitude": lat, "longitude": lon,
                           "fix_status": status, "fix_valid": valid})
        with self._lock:
            self._gps_updated_mono = now_mono
            self._snapshot["gps"].update({
                "enabled": enabled, "available": True,
                "fix_status": status, "fix_valid": valid,
                "last_update_timestamp_utc": now_utc,
                "last_packet_age_ms": 0.0, "telemetry": normalized,
                "error": None,
            })
            component = self._snapshot["components"]["gps"]
            if component.get("status") != "stopped":
                component.update({"status": "receiving" if valid else "waiting", "error": None})
            self._refresh_health()
            self._touch()

    def get_gps_snapshot(self) -> dict[str, Any]:
        return self.get_system_snapshot()["gps"]

    def update_camera(self, details: dict[str, Any]) -> None:
        with self._lock:
            self._snapshot["camera"].update(deepcopy(details))
            frame_time = details.get("frame_arrival_monotonic_s")
            if frame_time is not None:
                self._camera_frame_updated_mono = float(frame_time)
                self._snapshot["camera"]["frame_updated_monotonic_s"] = float(frame_time)
                if details.get("last_frame_arrival_utc") is not None:
                    self._snapshot["camera"]["last_frame_arrival_utc"] = details["last_frame_arrival_utc"]
            self._touch()

    def update_vision(self, *, frame_seq: int, arrival_utc: str,
                      detections: list[dict[str, Any]], ignored_count: int,
                      rejected_count: int, detection_ms: float,
                      poses: list[dict[str, Any]] | None,
                      pose_error: str | None, frame_size_ok: bool | None,
                      calibration_status: str, calibration_accepted: bool,
                      processing_fps: float, frames_processed: int,
                      frames_skipped: int) -> None:
        now = utc_now()
        now_mono = time.perf_counter()
        with self._lock:
            self._snapshot["aruco"] = {
                "available": True, "detected": bool(detections),
                "markers": deepcopy(detections), "ignored_count": ignored_count,
                "rejected_count": rejected_count, "detection_latency_ms": detection_ms,
                "last_frame_seq": frame_seq, "processed_at_utc": now,
                "updated_monotonic_s": now_mono,
            }
            self._aruco_updated_mono = now_mono
            valid_poses = [pose for pose in (poses or []) if pose.get("valid")]
            if valid_poses:
                self._valid_pose_updated_mono = now_mono
            self._current_frame_has_valid_pose = bool(valid_poses)
            self._snapshot["pose"] = {
                "available": poses is not None and pose_error is None,
                "coordinate_frame": "camera", "units": "metres",
                "calibration_status": calibration_status,
                "calibration_accepted": calibration_accepted,
                "frame_size_ok": frame_size_ok,
                "error": pose_error,
                "markers": deepcopy(poses) if poses is not None else [],
                "last_valid_markers": deepcopy(valid_poses) if valid_poses else
                    deepcopy(self._snapshot["pose"].get("last_valid_markers", [])),
                "processed_at_utc": now,
                "updated_monotonic_s": now_mono,
                "valid_pose_updated_monotonic_s": self._valid_pose_updated_mono,
            }
            self._snapshot["camera"].update({
                "last_frame_arrival_utc": arrival_utc,
                "processing_fps": processing_fps,
                "frames_processed": frames_processed,
                "frames_skipped": frames_skipped,
            })
            self._snapshot["components"]["aruco"].update({"status": "running", "error": None})
            self._snapshot["components"]["pose"].update({
                "status": "error" if pose_error else "running" if poses is not None else "unavailable",
                "error": pose_error,
            })
            self._refresh_health()
            self._touch()

    def update_ml(self, result: dict[str, Any] | None, error: str | None = None,
                  enabled: bool = True, running: bool = True,
                  model_type: str | None = None, model_status: str | None = None,
                  model_path: str | None = None) -> None:
        now = utc_now()
        with self._lock:
            if result is None:
                self._snapshot["ml"].update({
                    "enabled": enabled, "available": False,
                    "status": "error" if error else "waiting" if enabled else "disabled",
                    "model_status": model_status or (
                        "error" if error else "ready" if enabled and running else
                        "disabled" if not enabled else "loading"
                    ),
                    "error": error,
                })
                if model_type is not None:
                    self._snapshot["ml"]["model_type"] = model_type
                if model_path is not None:
                    self._snapshot["ml"]["model_path"] = model_path
                status = (
                    "error" if error else
                    "loading" if enabled and model_status == "loading" else
                    "running" if running and enabled else
                    "disabled"
                )
                self._snapshot["components"]["ml"].update({"status": status, "error": error})
            else:
                prediction = deepcopy(result.get("prediction") or {})
                age_s = result.get("result_age_s")
                stale = age_s is None or age_s > 10.0
                self._snapshot["ml"].update({
                    "enabled": enabled, "available": not stale,
                    "status": "stale" if stale else prediction.get("status", "ready"),
                    "model_type": prediction.get("model_type") or model_type,
                    "model_status": model_status or "ready",
                    "prediction": prediction.get("predicted_class") or prediction.get("raw_prediction"),
                    "confidence": prediction.get("confidence"),
                    "inference_latency_ms": result.get("classify_ms"),
                    "result_timestamp_utc": datetime.fromtimestamp(
                        result.get("worker_time", 0), timezone.utc
                    ).isoformat() if result.get("worker_time") else now,
                    "frame_seq": result.get("frame_seq"), "result_age_s": age_s,
                    "result_stale": stale, "experimental": prediction.get("experimental", True),
                    "error": error,
                })
                self._snapshot["components"]["ml"].update({
                    "status": "error" if error else "running", "error": error
                })
                if model_path is not None:
                    self._snapshot["ml"]["model_path"] = model_path
            self._refresh_health()
            self._touch()

    def get_system_snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._snapshot["updated_at_utc"] = utc_now()
            snapshot = deepcopy(self._snapshot)
            now_mono = time.perf_counter()

            def age_ms(updated: float | None) -> float | None:
                return None if updated is None else max(0.0, (now_mono - updated) * 1000.0)

            frame_age = age_ms(self._camera_frame_updated_mono)
            gps_age = age_ms(self._gps_updated_mono)
            gps_connected = bool(snapshot["gps"].get("connected"))
            gps_data_current = gps_age is not None \
                and gps_age <= self._freshness_thresholds["gps"] * 1000.0
            gps_fresh = gps_connected and bool(snapshot["gps"].get("fix_valid")) \
                and gps_data_current
            snapshot["gps"].update({
                "last_packet_age_ms": gps_age,
                "fresh": gps_fresh,
                "stale": not gps_data_current,
            })
            camera_live = bool(snapshot["camera"].get("connected")) and frame_age is not None \
                and frame_age <= self._freshness_thresholds["camera_frame"] * 1000.0
            snapshot["camera"].update({
                "frame_age_ms": frame_age,
                "frame_stale": not camera_live,
                "frame_live": camera_live,
            })

            aruco_age = age_ms(self._aruco_updated_mono)
            aruco_stale = aruco_age is None or aruco_age > self._freshness_thresholds["aruco"] * 1000.0
            aruco_live = camera_live and not aruco_stale
            last_detected = bool(snapshot["aruco"].get("detected"))
            snapshot["aruco"].update({
                "age_ms": aruco_age,
                "stale": not aruco_live,
                "live": aruco_live,
                "detected_last_frame": last_detected,
                "detected": last_detected and aruco_live,
            })

            pose_age = age_ms(self._valid_pose_updated_mono)
            pose_stale = pose_age is None or pose_age > self._freshness_thresholds["pose"] * 1000.0
            pose_live = camera_live and self._current_frame_has_valid_pose and not pose_stale
            snapshot["pose"].update({
                "age_ms": pose_age,
                "stale": not pose_live,
                "live": pose_live,
                "current_markers": deepcopy(snapshot["pose"].get("markers", [])) if pose_live else [],
            })
            return snapshot

    def _touch(self) -> None:
        self._snapshot["updated_at_utc"] = utc_now()

    def _refresh_health(self) -> None:
        statuses = [item.get("status") for item in self._snapshot["components"].values()]
        if "error" in statuses:
            self._snapshot["health"] = "degraded"
        elif any(value in ("running", "receiving", "waiting", "stale") for value in statuses):
            self._snapshot["health"] = "running"
        else:
            self._snapshot["health"] = self._snapshot["system_status"]
