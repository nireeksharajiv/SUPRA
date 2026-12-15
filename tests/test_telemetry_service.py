import asyncio
import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from websockets.asyncio.client import connect

from supra_core.telemetry.service import TelemetryService

STAGE_ROOT = Path(__file__).resolve().parents[1]
GPS_RECEIVER_PATH = Path(
    r"D:\SUPRA_GPS_WORK\SUPRA_GPS_Implementation\SUPRA_Python\tools\gps_receiver.py"
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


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
    async def test_both_existing_receivers_update_state_and_write_csv(self):
        imu_module = load_module("staged_imu_receiver", STAGE_ROOT / "tools" / "imu_receiver.py")
        gps_module = load_module("staged_gps_receiver", GPS_RECEIVER_PATH)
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
