"""Tests for tools/imu_receiver.py packet validation and CSV logging."""

import asyncio
import copy
import csv
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from supra_core.telemetry.imu_service import IMUTelemetryService

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "imu_receiver", os.path.join(ROOT, "tools", "imu_receiver.py")
)
IR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(IR)


def _sample_packet(include_bias=True, seq=1):
    mag = {
        "timestamp_ns": 1003,
        "values": [-35.7, -6.96, -0.48],
        "accuracy": 3,
    }
    if include_bias:
        mag["bias"] = [1.25, -4.5, 0.75]
    return {
        "packet_sequence": seq,
        "accelerometer": {
            "timestamp_ns": 1001,
            "values": [0.24, 2.34, 9.25],
            "accuracy": 3,
        },
        "gyroscope": {
            "timestamp_ns": 1002,
            "values": [0.12, 0.13, -0.23],
            "accuracy": 3,
        },
        "magnetometer": mag,
    }


class TestImuReceiverValidation(unittest.TestCase):
    def test_accepts_uncalibrated_packet_with_bias(self):
        pkt = _sample_packet(include_bias=True)
        validated = IR.validate_message(pkt)
        self.assertEqual(validated["magnetometer"]["values"], [-35.7, -6.96, -0.48])
        self.assertEqual(validated["magnetometer"]["bias"], [1.25, -4.5, 0.75])

    def test_accepts_legacy_three_value_magnetometer_packet(self):
        pkt = _sample_packet(include_bias=False)
        validated = IR.validate_message(pkt)
        self.assertNotIn("bias", validated["magnetometer"])

    def test_rejects_missing_or_invalid_sensor_values(self):
        invalid_cases = []

        # Missing required sensor
        p = _sample_packet()
        del p["magnetometer"]
        invalid_cases.append(p)

        # Missing values / timestamp / accuracy
        for key in ("values", "timestamp_ns", "accuracy"):
            p = _sample_packet()
            del p["magnetometer"][key]
            invalid_cases.append(p)

        # Wrong lengths for magnetometer values or bias
        for bad_vec in ([], [1.0, 2.0], [1.0, 2.0, 3.0, 4.0], [1.0] * 6):
            p = _sample_packet()
            p["magnetometer"]["values"] = bad_vec
            invalid_cases.append(p)

            p2 = _sample_packet()
            p2["magnetometer"]["bias"] = bad_vec
            invalid_cases.append(p2)

        # Null or non-list bias when key is present
        for bad_bias in (None, "1,2,3", {"x": 1, "y": 2, "z": 3}):
            p = _sample_packet()
            p["magnetometer"]["bias"] = bad_bias
            invalid_cases.append(p)

        # Non-finite floats, booleans, strings
        for bad_scalar in (float("nan"), float("inf"), float("-inf"), True, "1.0"):
            p = _sample_packet()
            p["accelerometer"]["values"] = [bad_scalar, 0.0, 0.0]
            invalid_cases.append(p)

            p2 = _sample_packet()
            p2["magnetometer"]["bias"] = [0.0, bad_scalar, 0.0]
            invalid_cases.append(p2)

        # Negative timestamp and boolean accuracy/sequence
        p = _sample_packet()
        p["gyroscope"]["timestamp_ns"] = -1
        invalid_cases.append(p)

        p = _sample_packet()
        p["magnetometer"]["accuracy"] = False
        invalid_cases.append(p)

        p = _sample_packet()
        p["packet_sequence"] = True
        invalid_cases.append(p)

        for case in invalid_cases:
            with self.subTest(case=copy.deepcopy(case)):
                with self.assertRaises(ValueError):
                    IR.validate_message(case)


class TestImuReceiverCsvAndWebsocket(unittest.TestCase):
    def test_writes_six_magnetometer_columns_and_legacy_blank_bias(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "test_imu.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=IR.CSV_COLUMNS)
                writer.writeheader()
                IR.write_csv_row(writer, f, _sample_packet(include_bias=True, seq=1))
                IR.write_csv_row(writer, f, _sample_packet(include_bias=False, seq=2))

            with csv_path.open("r", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))

            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["mag_x"], "-35.7")
            self.assertEqual(rows[0]["mag_y"], "-6.96")
            self.assertEqual(rows[0]["mag_z"], "-0.48")
            self.assertEqual(rows[0]["mag_bias_x"], "1.25")
            self.assertEqual(rows[0]["mag_bias_y"], "-4.5")
            self.assertEqual(rows[0]["mag_bias_z"], "0.75")

            self.assertEqual(rows[1]["mag_x"], "-35.7")
            self.assertEqual(rows[1]["mag_bias_x"], "")
            self.assertEqual(rows[1]["mag_bias_y"], "")
            self.assertEqual(rows[1]["mag_bias_z"], "")

    def test_websocket_end_to_end_filters_invalid_and_logs_valid(self):
        async def run_flow():
            with tempfile.TemporaryDirectory() as tmpdir:
                csv_path = Path(tmpdir) / "ws_imu.csv"
                with csv_path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=IR.CSV_COLUMNS)
                    writer.writeheader()

                    async with serve(
                        lambda ws: IR.handle_client(
                            ws, f, writer, IMUTelemetryService()
                        ),
                        "127.0.0.1",
                        0,
                    ) as server:
                        port = server.sockets[0].getsockname()[1]
                        async with connect(f"ws://127.0.0.1:{port}") as ws:
                            # Invalid packet (NaN / short bias) should be rejected cleanly
                            await ws.send('{"packet_sequence": 1, "accelerometer": {"timestamp_ns": 1, "values": [NaN, 0, 0], "accuracy": 3}}')
                            # Valid uncalibrated packet
                            await ws.send(json.dumps(_sample_packet(include_bias=True, seq=1)))
                            # Valid legacy 3-value packet
                            # A sequence gap is accepted and remains visible in CSV.
                            await ws.send(json.dumps(_sample_packet(include_bias=False, seq=3)))
                        await asyncio.sleep(0.05)

                with csv_path.open("r", newline="", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[0]["mag_bias_x"], "1.25")
                self.assertEqual(rows[1]["mag_bias_x"], "")
                self.assertEqual([row["packet_sequence"] for row in rows], ["1", "3"])

        asyncio.run(run_flow())

    def test_telemetry_failure_does_not_write_packet_to_csv(self):
        class BrokenTelemetry:
            def mark_connected(self):
                return True

            def mark_disconnected(self):
                pass

            def update(self, _data):
                raise ValueError("calibration unavailable")

        async def run_flow():
            with tempfile.TemporaryDirectory() as tmpdir:
                csv_path = Path(tmpdir) / "failure.csv"
                with csv_path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=IR.CSV_COLUMNS)
                    writer.writeheader()
                    async with serve(
                        lambda ws: IR.handle_client(ws, f, writer, BrokenTelemetry()),
                        "127.0.0.1", 0,
                    ) as server:
                        port = server.sockets[0].getsockname()[1]
                        async with connect(f"ws://127.0.0.1:{port}") as ws:
                            await ws.send(json.dumps(_sample_packet()))
                        await asyncio.sleep(0.02)
                with csv_path.open("r", newline="", encoding="utf-8") as f:
                    self.assertEqual(list(csv.DictReader(f)), [])

        asyncio.run(run_flow())


if __name__ == "__main__":
    unittest.main()
