"""Optional asynchronous serial/NMEA GPS acquisition service."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import math
from typing import Any, Callable

from supra_core.telemetry.nmea import NMEAReading, parse_nmea_sentence

logger = logging.getLogger("supra.telemetry.serial_gps")


class SerialGPSTelemetryService:
    """Read NMEA lines using a finite-timeout serial port in worker threads."""

    def __init__(self, port: str, baud_rate: int, *, on_reading: Callable[[dict[str, Any]], None],
                 on_connection: Callable[[bool, str | None], None] | None = None,
                 read_timeout: float = 1.0, reconnect_interval: float = 3.0,
                 serial_factory: Callable[..., Any] | None = None) -> None:
        if not isinstance(port, str) or not port.strip():
            raise ValueError("serial port must be specified")
        if isinstance(baud_rate, bool) or not isinstance(baud_rate, int) or baud_rate <= 0:
            raise ValueError("baud_rate must be a positive integer")
        for name, value in (("read_timeout", read_timeout),
                            ("reconnect_interval", reconnect_interval)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number")
        self.port = port
        self.baud_rate = baud_rate
        self.read_timeout = float(read_timeout)
        self.reconnect_interval = float(reconnect_interval)
        self.on_reading = on_reading
        self.on_connection = on_connection
        self._serial_factory = serial_factory
        self._serial: Any | None = None
        self._task: asyncio.Task | None = None
        self._stop_event: asyncio.Event | None = None
        self._sequence = 0
        self._latest: dict[str, Any] = {}
        self._last_error: str | None = None

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._run(), name="supra-serial-gps")
        logger.info("Serial GPS service starting on %s at %d baud", self.port, self.baud_rate)

    async def stop(self) -> None:
        task = self._task
        if task is None:
            return
        if self._stop_event is not None:
            self._stop_event.set()
        serial_port = self._serial
        if serial_port is not None:
            cancel_read = getattr(serial_port, "cancel_read", None)
            if callable(cancel_read):
                try:
                    await asyncio.to_thread(cancel_read)
                except Exception:
                    logger.debug("Serial GPS cancel_read failed during shutdown", exc_info=True)
        try:
            await task
        finally:
            self._task = None
            self._stop_event = None
        logger.info("Serial GPS service stopped")

    async def _open_serial(self) -> Any:
        if self._serial_factory is None:
            import serial  # pyserial is optional when physical GPS is disabled.
            factory = serial.Serial
        else:
            factory = self._serial_factory
        return await asyncio.to_thread(
            factory, port=self.port, baudrate=self.baud_rate,
            timeout=self.read_timeout,
        )

    async def _readline(self, serial_port: Any) -> bytes:
        return await asyncio.to_thread(serial_port.readline)

    def _notify_connection(self, connected: bool, error: str | None = None) -> None:
        if self.on_connection is not None:
            try:
                self.on_connection(connected, error)
            except Exception:
                logger.exception("Serial GPS connection callback failed")

    async def _close_serial(self) -> None:
        serial_port, self._serial = self._serial, None
        if serial_port is not None:
            try:
                await asyncio.to_thread(serial_port.close)
            except Exception:
                logger.debug("Error closing serial GPS port", exc_info=True)

    async def _wait_to_retry(self) -> None:
        if self._stop_event is None:
            return
        try:
            await asyncio.wait_for(self._stop_event.wait(), self.reconnect_interval)
        except asyncio.TimeoutError:
            pass

    async def _run(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                self._serial = await self._open_serial()
                self._last_error = None
                logger.info("Serial GPS connected on %s", self.port)
                self._notify_connection(True)
                while not self._stop_event.is_set():
                    line = await self._readline(self._serial)
                    if not line:
                        continue
                    try:
                        reading = parse_nmea_sentence(line)
                    except ValueError as exc:
                        logger.debug("Ignoring invalid NMEA from %s: %s", self.port, exc)
                        continue
                    if reading is None:
                        continue
                    self._publish(reading)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                if message != self._last_error:
                    logger.warning("Serial GPS unavailable on %s: %s", self.port, message)
                    self._last_error = message
                self._notify_connection(False, message)
            finally:
                await self._close_serial()
            if not self._stop_event.is_set():
                await self._wait_to_retry()
        self._notify_connection(False, None)

    def _publish(self, reading: NMEAReading) -> None:
        self._sequence += 1
        self._latest.update({
            key: value for key, value in {
                "latitude": reading.latitude,
                "longitude": reading.longitude,
                "altitude_m": reading.altitude_m,
                "fix_quality": reading.fix_quality,
                "satellites": reading.satellites,
                "hdop": reading.hdop,
                "speed_mps": reading.speed_mps,
                "course_deg": reading.course_deg,
                "utc_time": reading.utc_time,
                "utc_timestamp": reading.utc_timestamp,
            }.items() if value is not None
        })
        if reading.fix_status != "fix":
            self._latest.update({"latitude": None, "longitude": None,
                                 "altitude_m": None, "speed_mps": None,
                                 "course_deg": None})
        packet = {
            **self._latest,
            "fix_status": reading.fix_status,
            "fix_valid": reading.fix_status == "fix",
            "provider": "serial",
            "sequence_number": self._sequence,
            "device_timestamp_utc": reading.utc_timestamp or reading.utc_time,
            "receiver_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        try:
            self.on_reading(packet)
        except Exception:
            logger.exception("Serial GPS reading callback failed")

