"""JSON WebSocket adapter for the existing SUPRA Android GPS sender."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Callable

LOG = logging.getLogger("supra.telemetry.gps")


class GPSReceiver:
    """Adapt JSON GPS messages on port 8766 to TelemetryService's v1 callback."""

    def __init__(self, log_dir: str | Path):
        self.log_dir = Path(log_dir)
        self._log = None
        self._writer = None

    def open_log(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        from datetime import datetime, timezone

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        self._log = (self.log_dir / f"gps_ws_{stamp}.csv").open(
            "x", newline="", encoding="utf-8"
        )
        self._writer = csv.DictWriter(self._log, fieldnames=[
            "fix_status", "latitude", "longitude", "altitude_m", "speed_mps",
            "accuracy_m", "course_over_ground_deg", "device_timestamp_ms",
            "measurement_timestamp_utc", "provider",
        ], extrasaction="ignore")
        self._writer.writeheader()
        self._log.flush()

    @staticmethod
    def parse_message(message: str | bytes) -> dict[str, Any] | None:
        try:
            packet = json.loads(message)
            if not isinstance(packet, dict):
                raise ValueError("GPS WebSocket message must be a JSON object")
            return packet
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            LOG.warning("Discarding malformed GPS WebSocket message: %s", exc)
            return None

    def record_packet(self, packet: dict[str, Any]) -> None:
        if self._writer is not None:
            self._writer.writerow(packet)
            self._log.flush()

    async def handle(
        self,
        websocket,
        on_packet: Callable[[dict[str, Any]], Any],
        on_connection: Callable[[bool], Any],
    ) -> None:
        on_connection(True)
        try:
            async for message in websocket:
                packet = self.parse_message(message)
                if packet is None:
                    continue
                on_packet(packet)
                self.record_packet(packet)
        finally:
            on_connection(False)

    def close(self) -> None:
        if self._log is not None:
            self._log.flush()
            self._log.close()
            self._log = self._writer = None
