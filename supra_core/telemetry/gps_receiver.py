"""Optional serial NMEA receiver compatible with SUPRA's telemetry lifecycle."""

from __future__ import annotations

import asyncio
import csv
from datetime import datetime, timezone
import importlib.util
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable

from .nmea import parse_nmea

LOG = logging.getLogger("supra.telemetry.gps")
ROOT = Path(__file__).resolve().parents[2]


class GPSReceiver:
    """Read NMEA from a configured serial port, without blocking asyncio.

    Constructed by TelemetryService as ``GPSReceiver(log_dir)``. Serial config
    is read from ``SUPRA_GPS_CONFIG`` or ``config/gps_config.json``.
    """

    def __init__(self, log_dir: str | Path):
        self.log_dir = Path(log_dir)
        config_path = Path(os.environ.get("SUPRA_GPS_CONFIG", ROOT / "config" / "gps_config.json"))
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(self.config, dict):
            raise ValueError("GPS configuration must be a JSON object")
        self._log = None
        self._writer = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._serial = None
        self._callbacks: tuple[Callable[..., Any], Callable[..., Any]] | None = None
        self._log_lock = threading.Lock()
        self._pair: dict[str, dict[str, Any]] = {}
        self._pair_received: dict[str, float] = {}

    def open_log(self) -> None:
        if not self.config.get("logging", True):
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        path = self.log_dir / f"gps_{stamp}.csv"
        self._log = path.open("x", newline="", encoding="utf-8")
        columns = ["fix_status", "latitude", "longitude", "altitude_m", "speed_mps",
                   "course_over_ground_deg", "fix_quality", "satellites", "hdop",
                   "measurement_timestamp_utc", "reception_timestamp_utc"]
        self._writer = csv.DictWriter(self._log, fieldnames=columns)
        self._writer.writeheader()
        self._log.flush()

    async def start(self, on_packet: Callable[[dict[str, Any]], None],
                    on_connection: Callable[[bool], None]) -> None:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("GPS serial reader is already running")
        if not self.config.get("enabled", False):
            raise RuntimeError("GPS serial receiver is disabled in config/gps_config.json")
        port = self.config.get("port")
        if not isinstance(port, str) or not port.strip():
            raise RuntimeError("GPS serial port is not configured")
        try:
            baud = int(self.config.get("baud_rate", 9600))
            timeout = float(self.config.get("read_timeout_seconds", 1.0))
            reconnect = float(self.config.get("reconnect_interval_seconds", 2.0))
            pair_window = float(self.config.get("pair_window_seconds", 2.0))
        except (TypeError, ValueError) as exc:
            raise RuntimeError("GPS baud rate, read timeout, and reconnect interval must be numeric") from exc
        if baud <= 0 or timeout <= 0 or reconnect <= 0 or pair_window <= 0:
            raise RuntimeError("GPS baud rate and timing intervals must be positive")
        if importlib.util.find_spec("serial") is None:
            raise RuntimeError("GPS serial input requires pyserial; install with: python -m pip install pyserial")
        self._callbacks = (on_packet, on_connection)
        self._stop.clear()
        self._thread = threading.Thread(target=self._read_loop, name="supra-gps-serial", daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        on_packet, on_connection = self._callbacks
        baud = int(self.config.get("baud_rate", 9600))
        timeout = float(self.config.get("read_timeout_seconds", 1.0))
        reconnect = float(self.config.get("reconnect_interval_seconds", 2.0))
        while not self._stop.is_set():
            try:
                import serial
                self._serial = serial.Serial(self.config["port"], baudrate=baud, timeout=timeout)
                self._pair.clear()
                self._pair_received.clear()
                on_connection(True)
                LOG.info("GPS serial connected on %s at %d baud", self.config["port"], baud)
                while not self._stop.is_set():
                    raw = self._serial.readline()
                    if not raw:
                        continue
                    try:
                        parsed = parse_nmea(raw.decode("ascii", errors="strict"))
                    except (UnicodeDecodeError, ValueError) as exc:
                        LOG.debug("Discarding malformed GPS NMEA sentence: %s", exc)
                        continue
                    if parsed is None:
                        continue
                    packet = self._combine(parsed)
                    if packet is not None:
                        on_packet(packet)
                        self._write_log(packet)
            except Exception as exc:
                if not self._stop.is_set():
                    LOG.warning("GPS serial read failed; retrying: %s", exc)
            finally:
                on_connection(False)
                port, self._serial = self._serial, None
                if port is not None:
                    try:
                        port.close()
                    except Exception:
                        LOG.exception("Failed to close GPS serial port")
            self._stop.wait(reconnect)

    def _combine(self, sentence: dict[str, Any]) -> dict[str, Any] | None:
        timestamp = sentence["time"]
        if sentence["fix_status"] == "no_fix":
            self._pair.clear()
            self._pair_received.clear()
            return {"fix_status": "no_fix", "fix_valid": False,
                    "fix_quality": sentence.get("fix_quality"),
                    "satellites": sentence.get("satellites"), "hdop": sentence.get("hdop"),
                    "measurement_timestamp_utc": timestamp.isoformat()}
        now = time.monotonic()
        pair_window = float(self.config.get("pair_window_seconds", 2.0))
        if sentence["type"] == "GGA":
            self._pair["GGA"] = sentence
            self._pair_received["GGA"] = now
        else:
            self._pair["RMC"] = sentence
            self._pair_received["RMC"] = now
        gga, rmc = self._pair.get("GGA"), self._pair.get("RMC")
        if not gga or not rmc:
            return None
        # GGA has no date. Pair by exact UTC second plus a short monotonic arrival
        # window so host date errors cannot pair stale or unrelated sentences.
        if abs(self._pair_received["GGA"] - self._pair_received["RMC"]) > pair_window:
            older = min(self._pair_received, key=self._pair_received.get)
            self._pair.pop(older, None)
            self._pair_received.pop(older, None)
            return None
        if gga["time"].strftime("%H%M%S") != rmc["time"].strftime("%H%M%S"):
            return None
        if abs(gga["latitude"] - rmc["latitude"]) > 0.00002 \
                or abs(gga["longitude"] - rmc["longitude"]) > 0.00002:
            LOG.warning("Discarding mismatched GPS GGA/RMC positions")
            self._pair.clear()
            self._pair_received.clear()
            return None
        self._pair.clear()
        self._pair_received.clear()
        return {
            "fix_status": "fix", "fix_valid": True,
            "latitude": gga["latitude"], "longitude": gga["longitude"],
            "altitude_m": gga["altitude_m"], "speed_mps": rmc.get("speed_mps"),
            "course_over_ground_deg": rmc.get("course_over_ground_deg"),
            "fix_quality": gga["fix_quality"], "satellites": gga["satellites"],
            "hdop": gga["hdop"],
            "measurement_timestamp_utc": rmc["time"].isoformat(),
        }

    def _write_log(self, packet: dict[str, Any]) -> None:
        if self._writer is None:
            return
        row = dict(packet)
        row["reception_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        with self._log_lock:
            self._writer.writerow(row)
            self._log.flush()

    async def handle(self, websocket, on_packet, on_connection):
        """Compatibility with the legacy adapter surface; serial mode has no WS client."""
        raise RuntimeError("serial GPS receiver does not accept GPS WebSocket clients")

    def close(self) -> None:
        self._stop.set()
        port = self._serial
        if port is not None:
            try:
                port.close()
            except Exception:
                LOG.exception("Failed to close GPS serial port during shutdown")
        thread = self._thread
        if thread is not None:
            thread.join(timeout=float(self.config.get("read_timeout_seconds", 1.0)) + 2.0)
            if thread.is_alive():
                raise RuntimeError("GPS serial reader thread did not stop")
            self._thread = None
        if self._log is not None:
            with self._log_lock:
                self._log.flush()
                self._log.close()
                self._log = self._writer = None
