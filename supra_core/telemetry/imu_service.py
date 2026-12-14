from __future__ import annotations

import json
import math
import threading
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CALIBRATION_DIR = PROJECT_ROOT / "data" / "calibration" / "imu"

ACCELEROMETER_FILE = CALIBRATION_DIR / "accelerometer_calibration.json"
GYROSCOPE_FILE = CALIBRATION_DIR / "gyroscope_calibration.json"


def _finite_number(value: Any, field: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"Invalid numeric value: {field}")
    return float(value)


class IMUTelemetryService:
    """Thread-safe in-memory IMU telemetry and calibration service."""

    def __init__(self, stale_after_seconds: float = 1.0) -> None:
        if not math.isfinite(stale_after_seconds) or stale_after_seconds <= 0:
            raise ValueError("stale_after_seconds must be positive")

        self._lock = threading.RLock()
        self._stale_after_ns = int(stale_after_seconds * 1_000_000_000)

        self._accelerometer_calibration = self._load_accelerometer()
        self._gyroscope_calibration = self._load_gyroscope()

        self._connected = False
        self._connection_count = 0
        self._latest: dict[str, Any] | None = None
        self._last_received_monotonic_ns: int | None = None
        self._last_connected_at_utc: str | None = None
        self._last_disconnected_at_utc: str | None = None

    @staticmethod
    def _read_json(path: Path) -> dict:
        if not path.is_file():
            raise FileNotFoundError(f"Calibration file not found: {path}")

        with path.open("r", encoding="utf-8-sig") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError(f"Invalid calibration file: {path.name}")

        return data

    def _load_accelerometer(self) -> dict[str, dict[str, float]]:
        data = self._read_json(ACCELEROMETER_FILE)

        quality = data.get("quality_summary", {})
        if quality.get("all_checks_passed") is not True:
            raise ValueError("Accelerometer calibration quality checks failed")

        calibration = data.get("calibration")
        if not isinstance(calibration, dict):
            raise ValueError("Missing accelerometer calibration")

        result = {}

        for axis in ("x", "y", "z"):
            entry = calibration.get(axis)
            if not isinstance(entry, dict):
                raise ValueError(f"Missing accelerometer axis: {axis}")

            bias = _finite_number(
                entry.get("bias_m_s2"), f"accelerometer.{axis}.bias"
            )
            scale = _finite_number(
                entry.get("scale_factor"), f"accelerometer.{axis}.scale"
            )

            if scale <= 0:
                raise ValueError(f"Invalid accelerometer scale: {axis}")

            result[axis] = {"bias": bias, "scale": scale}

        return result

    def _load_gyroscope(self) -> dict[str, float]:
        data = self._read_json(GYROSCOPE_FILE)
        calibration = data.get("calibration")

        if not isinstance(calibration, dict):
            raise ValueError("Missing gyroscope calibration")

        result = {}

        for axis in ("x", "y", "z"):
            entry = calibration.get(axis)
            if not isinstance(entry, dict):
                raise ValueError(f"Missing gyroscope axis: {axis}")

            result[axis] = _finite_number(
                entry.get("bias_rad_s"), f"gyroscope.{axis}.bias"
            )

        return result

    def mark_connected(self) -> bool:
        with self._lock:
            if self._connection_count:
                return False
            self._connection_count += 1
            self._connected = True
            self._last_connected_at_utc = datetime.now(
                timezone.utc
            ).isoformat()
            return True

    def mark_disconnected(self) -> None:
        with self._lock:
            if self._connection_count:
                self._connection_count -= 1
            self._connected = self._connection_count > 0
            if not self._connected:
                self._last_disconnected_at_utc = datetime.now(timezone.utc).isoformat()

    def update(self, data: dict, received_at_utc: str | None = None) -> None:
        """Store one already-validated raw Android IMU packet."""

        acc = data["accelerometer"]["values"]
        gyro = data["gyroscope"]["values"]
        mag = data["magnetometer"]["values"]
        mag_bias = data["magnetometer"].get("bias")

        raw_acc = {
            axis: _finite_number(acc[i], f"raw_accelerometer.{axis}")
            for i, axis in enumerate(("x", "y", "z"))
        }
        raw_gyro = {
            axis: _finite_number(gyro[i], f"raw_gyroscope.{axis}")
            for i, axis in enumerate(("x", "y", "z"))
        }
        raw_mag = {
            axis: _finite_number(mag[i], f"raw_magnetometer.{axis}")
            for i, axis in enumerate(("x", "y", "z"))
        }

        calibrated_acc = {
            axis: (
                raw_acc[axis] - self._accelerometer_calibration[axis]["bias"]
            ) * self._accelerometer_calibration[axis]["scale"]
            for axis in ("x", "y", "z")
        }

        calibrated_gyro = {
            axis: raw_gyro[axis] - self._gyroscope_calibration[axis]
            for axis in ("x", "y", "z")
        }

        if mag_bias is not None:
            raw_mag_bias = {
                axis: _finite_number(
                    mag_bias[i], f"magnetometer_bias.{axis}"
                )
                for i, axis in enumerate(("x", "y", "z"))
            }
        else:
            raw_mag_bias = None

        sequence = data.get("packet_sequence")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1:
            raise ValueError("Invalid packet sequence")

        timestamps = {}
        accuracies = {}
        for sensor in ("accelerometer", "gyroscope", "magnetometer"):
            reading = data[sensor]
            timestamp = reading.get("timestamp_ns")
            accuracy = reading.get("accuracy")
            if isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp < 0:
                raise ValueError(f"Invalid timestamp for {sensor}")
            if isinstance(accuracy, bool) or not isinstance(accuracy, int):
                raise ValueError(f"Invalid accuracy for {sensor}")
            timestamps[sensor] = timestamp
            accuracies[sensor] = accuracy

        snapshot = {
            "packet_sequence": sequence,
            "received_at_utc": (
                received_at_utc or datetime.now(timezone.utc).isoformat()
            ),
            "sensor_timestamps_ns": {
                **timestamps
            },
            "raw": {
                "accelerometer_m_s2": raw_acc,
                "gyroscope_rad_s": raw_gyro,
                "magnetometer_uT": raw_mag,
                "magnetometer_bias_uT": raw_mag_bias,
            },
            "calibrated": {
                "accelerometer_m_s2": calibrated_acc,
                "gyroscope_rad_s": calibrated_gyro,
            },
            "sensor_accuracy": {
                **accuracies
            },
            "calibration_status": {
                "accelerometer": "validated",
                "gyroscope": "provisional",
                "magnetometer": "not_applied",
            },
        }

        with self._lock:
            self._latest = snapshot
            self._last_received_monotonic_ns = time.monotonic_ns()

    def get_snapshot(self) -> dict[str, Any]:
        """Return an independent snapshot with current freshness metadata."""

        with self._lock:
            now_ns = time.monotonic_ns()

            if self._last_received_monotonic_ns is None:
                age_ms = None
                fresh = False
            else:
                age_ns = max(0, now_ns - self._last_received_monotonic_ns)
                age_ms = age_ns / 1_000_000
                fresh = age_ns <= self._stale_after_ns

            return {
                "connected": self._connected,
                "fresh": fresh,
                "last_packet_age_ms": age_ms,
                "last_connected_at_utc": self._last_connected_at_utc,
                "last_disconnected_at_utc": self._last_disconnected_at_utc,
                "telemetry": deepcopy(self._latest),
            }
