"""Thread-safe, JSON-friendly snapshots for the SUPRA Python runtime."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import threading
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class IntegrationState:
    """Owns the latest component state and returns defensive copies."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._snapshot: dict[str, Any] = {
            "system_status": "starting",
            "updated_at_utc": utc_now(),
            "health": "starting",
            "components": {
                name: {"status": "starting", "error": None}
                for name in ("imu", "camera", "aruco", "pose", "ml")
            },
            "imu": {
                "enabled": False, "connected": False, "fresh": False,
                "last_packet_age_ms": None, "telemetry": None,
            },
            "camera": {
                "enabled": False, "connected": False, "stream_state": "IDLE",
                "received_fps": 0.0, "processing_fps": 0.0,
                "frames_received": 0, "frames_processed": 0,
                "frames_skipped": 0, "frame_arrival_timestamp_kind": "laptop_read_completion",
                "last_frame_arrival_utc": None,
            },
            "aruco": {
                "available": False, "detected": False, "markers": [],
                "ignored_count": 0, "rejected_count": 0,
                "last_frame_seq": None, "processed_at_utc": None,
            },
            "pose": {
                "available": False, "coordinate_frame": "camera",
                "units": "metres", "calibration_status": "unavailable",
                "calibration_accepted": False, "frame_size_ok": None,
                "markers": [], "processed_at_utc": None,
            },
            "ml": {
                "enabled": False, "available": False, "model_type": None,
                "status": "disabled", "prediction": None,
                "confidence": None, "inference_latency_ms": None,
                "result_timestamp_utc": None, "result_stale": True,
            },
            "gps": {"status": "not_configured", "available": False},
        }

    def set_system_status(self, status: str) -> None:
        with self._lock:
            self._snapshot["system_status"] = status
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

    def update_camera(self, details: dict[str, Any]) -> None:
        with self._lock:
            self._snapshot["camera"].update(deepcopy(details))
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
        with self._lock:
            self._snapshot["aruco"] = {
                "available": True, "detected": bool(detections),
                "markers": deepcopy(detections), "ignored_count": ignored_count,
                "rejected_count": rejected_count, "detection_latency_ms": detection_ms,
                "last_frame_seq": frame_seq, "processed_at_utc": now,
            }
            self._snapshot["pose"] = {
                "available": poses is not None and pose_error is None,
                "coordinate_frame": "camera", "units": "metres",
                "calibration_status": calibration_status,
                "calibration_accepted": calibration_accepted,
                "frame_size_ok": frame_size_ok,
                "error": pose_error,
                "markers": deepcopy(poses) if poses is not None else [],
                "processed_at_utc": now,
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
                  enabled: bool = True, running: bool = True) -> None:
        now = utc_now()
        with self._lock:
            if result is None:
                self._snapshot["ml"].update({
                    "enabled": enabled, "available": False,
                    "status": "error" if error else "waiting" if enabled else "disabled",
                    "error": error,
                })
                status = "error" if error else "running" if running and enabled else "disabled"
                self._snapshot["components"]["ml"].update({"status": status, "error": error})
            else:
                prediction = deepcopy(result.get("prediction") or {})
                age_s = result.get("result_age_s")
                stale = age_s is None or age_s > 10.0
                self._snapshot["ml"].update({
                    "enabled": enabled, "available": not stale,
                    "status": "stale" if stale else prediction.get("status", "ready"),
                    "model_type": prediction.get("model_type"),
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
                self._snapshot["components"]["ml"].update({"status": "running", "error": error})
            self._refresh_health()
            self._touch()

    def get_system_snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._snapshot["updated_at_utc"] = utc_now()
            return deepcopy(self._snapshot)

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
