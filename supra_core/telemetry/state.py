"""Thread-safe latest GPS and IMU telemetry state for backend consumers."""

from __future__ import annotations

import math
import threading
import time
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Callable, Mapping


class TelemetryState:
    """In-process latest-value store. Receiver callbacks publish validated data here."""

    def __init__(
        self,
        *,
        gps_stale_after_seconds: float = 30.0,
        imu_stale_after_seconds: float = 1.0,
        monotonic_clock: Callable[[], float] = time.monotonic,
        utc_clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        thresholds = {"gps": gps_stale_after_seconds, "imu": imu_stale_after_seconds}
        for name, value in thresholds.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} stale threshold must be a positive finite number")
        self.gps_stale_after_seconds = float(gps_stale_after_seconds)
        self.imu_stale_after_seconds = float(imu_stale_after_seconds)
        self._thresholds = {key: float(value) for key, value in thresholds.items()}
        self._monotonic = monotonic_clock
        self._utc = utc_clock
        self._lock = threading.RLock()
        self._latest: dict[str, dict[str, Any] | None] = {"gps": None, "imu": None}
        self._updated_at: dict[str, datetime | None] = {"gps": None, "imu": None}
        self._updated_monotonic: dict[str, float | None] = {"gps": None, "imu": None}
        self._active_connections = {"gps": 0, "imu": 0}
        self._receiver_status = {"gps": "unavailable", "imu": "unavailable"}
        self._errors: dict[str, str | None] = {"gps": None, "imu": None}

    def set_receiver_status(self, stream: str, status: str, error: str | None = None) -> None:
        self._check_stream(stream)
        allowed = {"disabled", "unavailable", "starting", "listening", "error", "stopped"}
        if status not in allowed:
            raise ValueError(f"invalid {stream} receiver status: {status}")
        with self._lock:
            self._receiver_status[stream] = status
            self._errors[stream] = error

    def set_connection(self, stream: str, connected: bool) -> None:
        self._check_stream(stream)
        if not isinstance(connected, bool):
            raise TypeError("connected must be a bool")
        with self._lock:
            if connected:
                self._active_connections[stream] += 1
            else:
                self._active_connections[stream] = max(0, self._active_connections[stream] - 1)

    def can_accept_connection(self, stream: str, maximum: int = 1) -> bool:
        """Check a single-source policy; callbacks run synchronously on one event loop."""
        self._check_stream(stream)
        with self._lock:
            return self._active_connections[stream] < maximum

    def update_gps(self, packet: Mapping[str, Any]) -> bool:
        """Store a GPS fix. Invalid input is recorded as invalid, never as live position."""
        try:
            reading = self._normalize_gps(packet)
            error = None
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            reading = {
                "latitude": None, "longitude": None, "altitude_m": None,
                "accuracy_m": None, "speed_mps": None, "bearing_deg": None,
                "fix_quality": None, "satellites": None, "hdop": None,
                "measurement_timestamp_utc": None,
                "provider": None, "device_timestamp_ms": None,
                "elapsed_realtime_ns": None, "sequence_number": None,
                "fix_status": "invalid", "fix_valid": False,
                "is_mock": None,
            }
            error = f"{type(exc).__name__}: {exc}"
        self._update("gps", reading, error=error)
        return error is None and bool(reading["fix_valid"])

    def update_imu(self, packet: Mapping[str, Any], *, calibrated: dict[str, Any] | None = None) -> None:
        self._update("imu", self._normalize_imu(packet, calibrated=calibrated))

    def _update(self, stream: str, reading: dict[str, Any], error: str | None = None) -> None:
        with self._lock:
            now = self._utc()
            reading["receiver_timestamp_utc"] = now.isoformat()
            self._latest[stream] = reading
            self._updated_at[stream] = now
            self._updated_monotonic[stream] = self._monotonic()
            if error is not None:
                self._errors[stream] = error
            elif stream == "gps":
                self._errors[stream] = None

    @classmethod
    def _normalize_gps(cls, packet: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(packet, Mapping):
            raise TypeError("GPS packet must be a mapping")
        status = packet.get("fix_status", "fix")
        if status not in {"fix", "no_fix", "invalid"}:
            raise ValueError("fix_status must be fix, no_fix, or invalid")
        explicit_valid = packet.get("fix_valid")
        if explicit_valid is not None and not isinstance(explicit_valid, bool):
            raise ValueError("fix_valid must be a bool")
        valid = status == "fix" if explicit_valid is None else explicit_valid
        valid = valid and status == "fix"

        latitude = packet.get("latitude")
        longitude = packet.get("longitude")
        if valid:
            latitude = cls._finite(latitude, "latitude")
            longitude = cls._finite(longitude, "longitude")
            if not -90 <= latitude <= 90:
                raise ValueError("latitude must be between -90 and 90 degrees")
            if not -180 <= longitude <= 180:
                raise ValueError("longitude must be between -180 and 180 degrees")
        else:
            latitude = longitude = None

        altitude = cls._optional_finite(packet.get("altitude_m"), "altitude_m") if valid else None
        accuracy = cls._optional_finite(packet.get("accuracy_m"), "accuracy_m") if valid else None
        speed = cls._optional_finite(packet.get("speed_mps"), "speed_mps") if valid else None
        bearing = cls._optional_finite(
            packet.get("course_over_ground_deg", packet.get("bearing_deg")), "bearing_deg"
        ) if valid else None
        quality = packet.get("fix_quality")
        satellites = packet.get("satellites")
        hdop = cls._optional_finite(packet.get("hdop"), "hdop")
        if quality is not None and (isinstance(quality, bool) or not isinstance(quality, int) or not 0 <= quality <= 8):
            raise ValueError("fix_quality must be an integer from 0 through 8")
        if satellites is not None and (isinstance(satellites, bool) or not isinstance(satellites, int) or not 0 <= satellites <= 99):
            raise ValueError("satellites must be an integer from 0 through 99")
        measurement_timestamp = packet.get("measurement_timestamp_utc")
        if measurement_timestamp is not None and not isinstance(measurement_timestamp, str):
            raise ValueError("measurement_timestamp_utc must be a string or null")
        if accuracy is not None and accuracy < 0:
            raise ValueError("accuracy_m must be nonnegative")
        if speed is not None and speed < 0:
            raise ValueError("speed_mps must be nonnegative")
        if bearing is not None and not 0 <= bearing < 360:
            raise ValueError("bearing_deg must be in [0, 360)")

        sequence = packet.get("packet_sequence")
        if sequence is not None and (
            isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0
        ):
            raise ValueError("packet_sequence must be a nonnegative integer")
        device_timestamp = packet.get("device_timestamp_ms")
        elapsed_realtime = packet.get("elapsed_realtime_ns")
        for name, value in (("device_timestamp_ms", device_timestamp),
                            ("elapsed_realtime_ns", elapsed_realtime)):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a nonnegative integer")
        provider = packet.get("provider", "unknown")
        is_mock = packet.get("is_mock")
        if not isinstance(provider, str) or (is_mock is not None and not isinstance(is_mock, bool)):
            raise ValueError("provider must be a string and is_mock must be a bool or null")
        return {
            "latitude": latitude, "longitude": longitude, "altitude_m": altitude,
            "accuracy_m": accuracy, "speed_mps": speed, "bearing_deg": bearing,
            "fix_quality": quality if not valid or quality is not None else None,
            "satellites": satellites, "hdop": hdop,
            "measurement_timestamp_utc": measurement_timestamp,
            "provider": provider, "device_timestamp_ms": device_timestamp,
            "elapsed_realtime_ns": elapsed_realtime, "sequence_number": sequence,
            "fix_status": status if valid else (status if status != "fix" else "invalid"),
            "fix_valid": valid, "is_mock": is_mock,
        }

    @staticmethod
    def _finite(value: Any, field: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{field} must be a finite number")
        return float(value)

    @classmethod
    def _optional_finite(cls, value: Any, field: str) -> float | None:
        return None if value is None else cls._finite(value, field)

    @staticmethod
    def _normalize_imu(packet: Mapping[str, Any], *, calibrated: dict[str, Any] | None) -> dict[str, Any]:
        accel = deepcopy(packet["accelerometer"])
        gyro = deepcopy(packet["gyroscope"])
        magnetometer = deepcopy(packet["magnetometer"])
        bias = magnetometer.pop("bias", None)
        timestamps = [accel.get("timestamp_ns", 0), gyro.get("timestamp_ns", 0),
                      magnetometer.get("timestamp_ns", 0)]
        sequence = packet.get("packet_sequence")
        return {
            "accelerometer": accel, "gyroscope": gyro, "magnetometer": magnetometer,
            "magnetometer_bias": bias, "device_timestamp_ns": max(timestamps),
            "sequence_number": sequence, "raw": {
                "accelerometer": deepcopy(accel), "gyroscope": deepcopy(gyro),
                "magnetometer": deepcopy(magnetometer), "magnetometer_bias": deepcopy(bias),
            },
            "calibrated": deepcopy(calibrated.get("telemetry")) if calibrated else None,
        }

    def get_latest_gps(self) -> dict[str, Any] | None:
        with self._lock:
            return self._copy(self._latest["gps"])

    def get_latest_imu(self) -> dict[str, Any] | None:
        with self._lock:
            return self._copy(self._latest["imu"])

    def get_gps_status(self) -> dict[str, Any]:
        return self._status("gps")

    def get_imu_status(self) -> dict[str, Any]:
        return self._status("imu")

    def get_combined(self) -> dict[str, Any]:
        with self._lock:
            return {
                "generated_at_utc": self._utc().isoformat(),
                "gps": self._status("gps"), "imu": self._status("imu"),
            }

    def _status(self, stream: str) -> dict[str, Any]:
        with self._lock:
            reading = self._copy(self._latest[stream])
            updated = self._updated_at[stream]
            updated_mono = self._updated_monotonic[stream]
            connected = self._active_connections[stream] > 0
            age = max(0.0, self._monotonic() - updated_mono) if updated_mono is not None else None
            packet_fresh = age is not None and age <= self._thresholds[stream]
            valid_fix = bool(reading and reading.get("fix_valid")) if stream == "gps" else reading is not None
            receiver_status = self._receiver_status[stream]
            fresh = packet_fresh and connected and valid_fix and receiver_status not in {"error", "unavailable", "stopped"}
            if receiver_status == "error":
                status = "error"
            elif receiver_status == "disabled":
                status = "disabled"
            elif receiver_status == "unavailable":
                status = "unavailable"
            elif receiver_status == "stopped":
                status = "disconnected"
            elif not connected:
                status = "listening" if receiver_status == "listening" else "connecting"
            elif not packet_fresh:
                status = "stale"
            elif stream == "gps" and reading and not reading.get("fix_valid"):
                status = "invalid_fix"
            elif stream == "gps":
                status = "valid_fix"
            else:
                status = "receiving"
            return {
                "receiver_status": receiver_status,
                "connection_status": "connected" if connected else "disconnected",
                "status": status,
                "available": valid_fix,
                "fix_valid": valid_fix if stream == "gps" else None,
                "latest": reading,
                "last_update_timestamp_utc": updated.isoformat() if updated else None,
                "data_age_seconds": round(age, 3) if age is not None else None,
                "packet_fresh": packet_fresh,
                "is_fresh": fresh,
                "is_stale": not packet_fresh,
                "error": self._errors[stream],
            }

    @staticmethod
    def _copy(value: dict[str, Any] | None) -> dict[str, Any] | None:
        return deepcopy(value) if value is not None else None

    @staticmethod
    def _check_stream(stream: str) -> None:
        if stream not in {"gps", "imu"}:
            raise ValueError(f"unknown telemetry stream: {stream}")
