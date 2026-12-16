import asyncio
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from websockets.asyncio.client import connect

from supra_core.telemetry.service import TelemetryService
from supra_core.telemetry import gps_websocket
from supra_core.integration.runtime import SupraRuntime
from tools import imu_receiver as imu_module

class MockGPSReceiver:
    """Test-only WebSocket adapter. It does not represent GPS hardware."""

    def __init__(self, log_dir):
        self.log_dir = Path(log_dir)
        self.log_file = None

    def open_log(self):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = (self.log_dir / "mock-gps.csv").open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.log_file, fieldnames=["packet_sequence", "latitude", "longitude"])
        self.writer.writeheader()

    async def handle(self, websocket, on_packet, on_connection):
        on_connection(True)
        try:
            async for message in websocket:
                packet = json.loads(message)
                self.writer.writerow({key: packet.get(key) for key in ("packet_sequence", "latitude", "longitude")})
                self.log_file.flush()
                on_packet(packet)
        finally:
            on_connection(False)

    def close(self):
        if self.log_file is not None:
            self.log_file.flush()
            self.log_file.close()
            self.log_file = None


GPS_MODULE = SimpleNamespace(GPSReceiver=MockGPSReceiver)


def gps_packet(sequence=1):
    return {
        "packet_sequence": sequence,
        "fix_status": "fix",
        "latitude": 12.9716,
        "longitude": 77.5946,
        "altitude_m": 920.0,
        "accuracy_m": 5.0,
        "speed_mps": 2.5,
        "course_over_ground_deg": 120.0,
        "device_timestamp_ms": 1797331200000,
        "elapsed_realtime_ns": 768801168429443,
        "packet_created_elapsed_realtime_ns": 768801170000000,
        "provider": "gps",
        "is_mock": False,
    }


def imu_packet(sequence=1):
    return {
        "packet_sequence": sequence,
        "accelerometer": {"timestamp_ns": 1001, "values": [0.24, 2.34, 9.25], "accuracy": 3},
        "gyroscope": {"timestamp_ns": 1002, "values": [0.12, 0.13, -0.23], "accuracy": 3},
        "magnetometer": {
            "timestamp_ns": 1003,
            "values": [-35.7, -6.96, -0.48],
            "bias": [1.25, -4.5, 0.75],
            "accuracy": 3,
        },
    }


class TelemetryServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_android_gps_json_websocket_updates_runtime_location_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime = SupraRuntime(
                enable_imu=False, enable_camera=False, enable_gps=True,
                gps_receiver_module=gps_websocket,
                gps_host="127.0.0.1", gps_port=0,
                gps_log_dir=Path(tmp) / "gps",
            )
            await runtime.start()
            try:
                port = runtime.telemetry_service.bound_ports["gps"]
                async with connect(f"ws://127.0.0.1:{port}") as websocket:
                    await websocket.send(json.dumps(gps_packet(3)))
                    for _ in range(100):
                        snapshot = runtime.get_gps_snapshot()
                        if snapshot["latest"] is not None:
                            break
                        await asyncio.sleep(0.01)
                    self.assertEqual(snapshot["latest"]["latitude"], 12.9716)
                    self.assertEqual(snapshot["latest"]["longitude"], 77.5946)
                    self.assertEqual(snapshot["latest"]["accuracy_m"], 5.0)
                    self.assertEqual(snapshot["connection_status"], "connected")
                    self.assertTrue(snapshot["is_fresh"])
                    await websocket.send(json.dumps({"fix_status": "no_fix"}))
                    for _ in range(100):
                        snapshot = runtime.get_gps_snapshot()
                        if snapshot["latest"] and snapshot["latest"]["fix_status"] == "no_fix":
                            break
                        await asyncio.sleep(0.01)
                    self.assertEqual(snapshot["status"], "invalid_fix")
                    self.assertIsNone(snapshot["latest"]["latitude"])
                    self.assertFalse(snapshot["is_fresh"])
            finally:
                await runtime.stop()

    async def test_runtime_exposes_injected_gps_and_unconfigured_is_unavailable(self):
        unavailable = SupraRuntime(enable_imu=False, enable_camera=False, enable_gps=True)
        await unavailable.start()
        try:
            snapshot = unavailable.get_system_snapshot()
            self.assertEqual(snapshot["gps"]["status"], "unavailable")
            self.assertIsNone(snapshot["gps"]["latest"])
        finally:
            await unavailable.stop()

        with tempfile.TemporaryDirectory() as tmp:
            runtime = SupraRuntime(
                enable_imu=False, enable_camera=False, enable_gps=True,
                gps_receiver_module=GPS_MODULE, gps_host="127.0.0.1", gps_port=0,
                gps_log_dir=Path(tmp) / "gps",
            )
            await runtime.start()
            try:
                port = runtime.telemetry_service.bound_ports["gps"]
                async with connect(f"ws://127.0.0.1:{port}") as websocket:
                    await websocket.send(json.dumps(gps_packet(24)))
                    for _ in range(50):
                        status = runtime.get_gps_snapshot()
                        if status["available"]:
                            break
                        await asyncio.sleep(0.01)
                    self.assertEqual(status["latest"]["sequence_number"], 24)
                    self.assertTrue(status["is_fresh"])
                    self.assertEqual(runtime.get_system_snapshot()["gps"]["status"], "valid_fix")
            finally:
                await runtime.stop()

    async def test_both_existing_receivers_update_state_and_write_csv(self):
        gps_module = GPS_MODULE
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = TelemetryService(
                imu_receiver=imu_module,
                gps_receiver_module=gps_module,
                imu_host="127.0.0.1",
                imu_port=0,
                gps_host="127.0.0.1",
                gps_port=0,
                imu_log_dir=root / "imu",
                gps_log_dir=root / "gps",
            )
            await service.start()
            imu_port = service.bound_ports["imu"]
            gps_port = service.bound_ports["gps"]
            try:
                async with connect(f"ws://127.0.0.1:{imu_port}") as imu_ws, connect(
                    f"ws://127.0.0.1:{gps_port}"
                ) as gps_ws:
                    await asyncio.gather(
                        imu_ws.send(json.dumps(imu_packet(4))),
                        gps_ws.send(json.dumps(gps_packet(8))),
                    )
                    for _ in range(50):
                        combined = service.state.get_combined()
                        if combined["gps"]["available"] and combined["imu"]["available"]:
                            break
                        await asyncio.sleep(0.01)
                    self.assertEqual(combined["gps"]["latest"]["sequence_number"], 8)
                    self.assertEqual(combined["imu"]["latest"]["sequence_number"], 4)
                    self.assertEqual(combined["gps"]["connection_status"], "connected")
                    self.assertEqual(combined["imu"]["connection_status"], "connected")
            finally:
                await service.close()

            imu_files = list((root / "imu").glob("*.csv"))
            gps_files = list((root / "gps").glob("*.csv"))
            self.assertEqual(len(imu_files), 1)
            self.assertEqual(len(gps_files), 1)
            with imu_files[0].open(newline="", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 1)
            with gps_files[0].open(newline="", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 1)


if __name__ == "__main__":
    unittest.main()
