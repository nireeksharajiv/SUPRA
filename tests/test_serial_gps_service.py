"""Mocked serial receiver and runtime-state integration tests."""

import asyncio
import threading
import unittest
from unittest.mock import patch

from supra_core.integration.runtime import SupraRuntime
from supra_core.integration.state import IntegrationState
from supra_core.telemetry.serial_gps_service import SerialGPSTelemetryService


def nmea(body: str) -> bytes:
    checksum = 0
    for char in body:
        checksum ^= ord(char)
    return f"${body}*{checksum:02X}\r\n".encode("ascii")


class FakeSerial:
    def __init__(self, lines, *, block=False):
        self.lines = list(lines)
        self.block = block
        self.cancelled = threading.Event()
        self.closed = False

    def readline(self):
        if self.lines:
            item = self.lines.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        if self.block:
            self.cancelled.wait(0.2)
        else:
            raise OSError("serial disconnected")
        return b""

    def cancel_read(self):
        self.cancelled.set()

    def close(self):
        self.closed = True
        self.cancelled.set()


class SerialServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_reads_valid_fix_and_closes_cleanly(self):
        fake = FakeSerial([b"malformed line\r\n",
                           nmea("GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,,,")],
                          block=True)
        packets = []
        connected = []
        service = SerialGPSTelemetryService(
            "COM9", 38400, on_reading=packets.append,
            on_connection=lambda value, error=None: connected.append(value),
            read_timeout=0.05, reconnect_interval=0.02,
            serial_factory=lambda **_kwargs: fake,
        )
        await service.start()
        for _ in range(100):
            if packets:
                break
            await asyncio.sleep(0.01)
        self.assertTrue(packets)
        self.assertEqual(packets[0]["fix_status"], "fix")
        self.assertAlmostEqual(packets[0]["latitude"], 48.1173)
        await asyncio.wait_for(service.stop(), timeout=1)
        self.assertTrue(fake.closed)
        self.assertIn(True, connected)
        self.assertFalse(connected[-1])

    async def test_reconnects_after_serial_disconnect(self):
        first = FakeSerial([nmea("GPRMC,123519,A,4807.038,N,01131.000,E,1.0,2.0,230394,,"),
                            OSError("unplugged")])
        second = FakeSerial([nmea("GPRMC,123520,A,4807.038,N,01131.000,E,1.0,2.0,230394,,")], block=True)
        ports = [first, second]
        opened = []
        packets = []

        def factory(**_kwargs):
            opened.append(True)
            return ports.pop(0)

        service = SerialGPSTelemetryService(
            "COM9", 9600, on_reading=packets.append,
            read_timeout=0.05, reconnect_interval=0.01, serial_factory=factory,
        )
        await service.start()
        for _ in range(100):
            if len(opened) >= 2 and len(packets) >= 2:
                break
            await asyncio.sleep(0.01)
        await asyncio.wait_for(service.stop(), timeout=1)
        self.assertGreaterEqual(len(opened), 2)
        self.assertGreaterEqual(len(packets), 2)
        self.assertEqual([packet["sequence_number"] for packet in packets[:2]], [1, 2])

    async def test_missing_hardware_retries_without_raising(self):
        attempts = []
        states = []

        def unavailable(**_kwargs):
            attempts.append(True)
            raise OSError("device missing")

        service = SerialGPSTelemetryService(
            "COM404", 9600, on_reading=lambda _packet: None,
            on_connection=lambda connected, error=None: states.append((connected, error)),
            reconnect_interval=0.01, serial_factory=unavailable,
        )
        await service.start()
        await asyncio.sleep(0.04)
        await asyncio.wait_for(service.stop(), timeout=1)
        self.assertGreaterEqual(len(attempts), 2)
        self.assertTrue(any(not connected and "device missing" in error
                            for connected, error in states))

    async def test_invalid_configuration_rejected(self):
        with self.assertRaises(ValueError):
            SerialGPSTelemetryService("", 9600, on_reading=lambda _packet: None)
        with self.assertRaises(ValueError):
            SerialGPSTelemetryService("COM9", 0, on_reading=lambda _packet: None)


class RuntimeGPSTests(unittest.IsolatedAsyncioTestCase):
    def test_state_validates_and_tracks_freshness(self):
        state = IntegrationState(gps_stale_after_seconds=0.01)
        state.update_gps({"fix_status": "fix", "latitude": 12.3, "longitude": 45.6})
        state.set_gps_connection(True)
        snapshot = state.get_gps_snapshot()
        self.assertTrue(snapshot["fix_valid"])
        self.assertTrue(snapshot["fresh"])
        self.assertEqual(snapshot["telemetry"]["latitude"], 12.3)
        state.update_gps({"fix_status": "no_fix", "latitude": None, "longitude": None})
        self.assertFalse(state.get_gps_snapshot()["fresh"])
        with self.assertRaises(ValueError):
            state.update_gps({"fix_status": "fix", "latitude": 91, "longitude": 0})

    async def test_runtime_disabled_by_default_and_gps_lifecycle(self):
        runtime = SupraRuntime(enable_imu=False, enable_camera=False)
        self.assertFalse(runtime.get_gps_snapshot()["enabled"])
        await runtime.start()
        await runtime.stop()

        class FakeService:
            def __init__(self, _port, _baud, *, on_reading, on_connection, **_kwargs):
                self.on_reading = on_reading
                self.on_connection = on_connection
                self.stopped = False

            async def start(self):
                self.on_connection(True, None)
                self.on_reading({"fix_status": "fix", "latitude": 12.3,
                                 "longitude": 45.6, "provider": "serial"})

            async def stop(self):
                self.stopped = True

        runtime = SupraRuntime(enable_imu=False, enable_camera=False, enable_gps=True,
                               gps_serial_port="COM9", gps_baud_rate=38400)
        with patch("supra_core.integration.runtime.SerialGPSTelemetryService", FakeService):
            await runtime.start()
            combined = runtime.get_system_snapshot()
            self.assertEqual(combined["gps"]["telemetry"]["latitude"], 12.3)
            self.assertIn("gps", combined)
            service = runtime.gps_service
            await runtime.stop()
            self.assertTrue(service.stopped)

    async def test_missing_hardware_does_not_fail_runtime(self):
        runtime = SupraRuntime(enable_imu=False, enable_camera=False, enable_gps=True,
                               gps_serial_port="COM404", gps_baud_rate=9600,
                               gps_reconnect_interval=0.01)
        with patch.object(SerialGPSTelemetryService, "_open_serial",
                          side_effect=OSError("device unavailable")):
            await runtime.start()
            for _ in range(100):
                if runtime.get_gps_snapshot()["error"]:
                    break
                await asyncio.sleep(0.01)
            snapshot = runtime.get_system_snapshot()
            self.assertEqual(snapshot["system_status"], "running")
            self.assertFalse(snapshot["gps"]["connected"])
            self.assertIn("device unavailable", snapshot["gps"]["error"])
            await runtime.stop()

    def test_enabled_runtime_requires_explicit_hardware_configuration(self):
        with self.assertRaises(ValueError):
            SupraRuntime(enable_gps=True)


if __name__ == "__main__":
    unittest.main()
