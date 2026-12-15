"""Thread-safe latest GPS and IMU telemetry state for backend consumers."""

from __future__ import annotations

import threading
import time
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Callable, Mapping


class TelemetryState:
    """In-process latest-value store shared by receiver handlers and an API.

    A central telemetry service must own both WebSocket handlers in the same
    process as this state. Standalone receiver processes cannot update it.
    """

    def __init__(
        self,
        *,
        gps_stale_after_seconds: float = 30.0,
        imu_stale_after_seconds: float = 1.0,
        monotonic_clock: Callable[[], float] = time.monotonic,
        utc_clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        if gps_stale_after_seconds <= 0 or imu_stale_after_seconds <= 0:
            raise ValueError("stale thresholds must be positive")
        self.gps_stale_after_seconds = float(gps_stale_after_seconds)
        self.imu_stale_after_seconds = float(imu_stale_after_seconds)
        self._monotonic = monotonic_clock
        self._utc = utc_clock
        self._lock = threading.RLock()
        self._latest: dict[str, dict[str, Any] | None] = {"gps": None, "imu": None}
        self._updated_at: dict[str, datetime | None] = {"gps": None, "imu": None}
        self._updated_monotonic: dict[str, float | None] = {"gps": None, "imu": None}
        self._active_connections = {"gps": 0, "imu": 0}

    def set_connection(self, stream: str, connected: bool) -> None:
        self._check_stream(stream)
        with self._lock:
            if connected:
                self._active_connections[stream] += 1
            else:
                self._active_connections[stream] = max(
                    0, self._active_connections[stream] - 1
                )

    def update_gps(self, packet: Mapping[str, Any]) -> None:
        """Store one already-validated GPSFix mapping or Android-shaped packet."""
        self._update("gps", self._normalize_gps(packet))

    def update_imu(self, packet: Mapping[str, Any]) -> None:
        """Store one already-validated Android IMU packet."""
        self._update("imu", self._normalize_imu(packet))

    def _update(self, stream: str, reading: dict[str, Any]) -> None:
        with self._lock:
            now = self._utc()
            reading["receiver_timestamp_utc"] = now.isoformat()
            self._latest[stream] = reading
            self._updated_at[stream] = now
            self._updated_monotonic[stream] = self._monotonic()

    @staticmethod
    def _normalize_gps(packet: Mapping[str, Any]) -> dict[str, Any]:
        # GPSFix objects can be converted with dataclasses.asdict before calling.
        return {
            "latitude": packet["latitude"],
            "longitude": packet["longitude"],
            "altitude_m": packet.get("altitude_m"),
            "accuracy_m": packet.get("accuracy_m"),
            "speed_mps": packet.get("speed_mps"),
            "bearing_deg": packet.get("course_over_ground_deg", packet.get("bearing_deg")),
            "provider": packet.get("provider", "unknown"),
            "device_timestamp_ms": packet.get("device_timestamp_ms"),
            "elapsed_realtime_ns": packet.get("elapsed_realtime_ns"),
            "receiver_timestamp_utc": packet.get("received_at_utc"),
            "sequence_number": packet.get("packet_sequence"),
            "fix_status": packet.get("fix_status", "fix"),
            "is_mock": packet.get("is_mock"),
        }

    @staticmethod
    def _normalize_imu(packet: Mapping[str, Any]) -> dict[str, Any]:
        accel = deepcopy(packet["accelerometer"])
        gyro = deepcopy(packet["gyroscope"])
        magnetometer = deepcopy(packet["magnetometer"])
        bias = magnetometer.pop("bias", None)
        timestamps = [
            accel.get("timestamp_ns", 0),
            gyro.get("timestamp_ns", 0),
            magnetometer.get("timestamp_ns", 0),
        ]
        return {
            "accelerometer": accel,
            "gyroscope": gyro,
            "magnetometer": magnetometer,
            "magnetometer_bias": bias,
            "device_timestamp_ns": max(timestamps),
            "receiver_timestamp_utc": None,
            "sequence_number": packet.get("packet_sequence"),
        }

    def get_latest_gps(self) -> dict[str, Any] | None:
        with self._lock:
            return self._copy(self._latest["gps"])

    def get_latest_imu(self) -> dict[str, Any] | None:
        with self._lock:
            return self._copy(self._latest["imu"])

    def get_gps_status(self) -> dict[str, Any]:
        return self._status("gps", self.gps_stale_after_seconds)

    def get_imu_status(self) -> dict[str, Any]:
        return self._status("imu", self.imu_stale_after_seconds)

    def get_combined(self) -> dict[str, Any]:
        with self._lock:
            return {
                "generated_at_utc": self._utc().isoformat(),
                "gps": self._status("gps", self.gps_stale_after_seconds),
                "imu": self._status("imu", self.imu_stale_after_seconds),
            }

    def _status(self, stream: str, stale_after: float) -> dict[str, Any]:
        with self._lock:
            reading = self._copy(self._latest[stream])
            updated = self._updated_at[stream]
            updated_monotonic = self._updated_monotonic[stream]
            connected = self._active_connections[stream] > 0
            age = (
                max(0.0, self._monotonic() - updated_monotonic)
                if updated_monotonic is not None
                else None
            )
            fresh = age is not None and age <= stale_after
            if reading is not None and updated is not None:
                reading["receiver_timestamp_utc"] = updated.isoformat()
            return {
                "connection_status": "connected" if connected else "disconnected",
                "available": reading is not None,
                "latest": reading,
                "last_update_timestamp_utc": updated.isoformat() if updated else None,
                "data_age_seconds": round(age, 3) if age is not None else None,
                "is_fresh": fresh,
                "is_stale": not fresh,
            }

    @staticmethod
    def _copy(value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        # State values contain only JSON-compatible dictionaries/lists/scalars.
        return deepcopy(value)

    @staticmethod
    def _check_stream(stream: str) -> None:
        if stream not in {"gps", "imu"}:
            raise ValueError(f"unknown telemetry stream: {stream}")
