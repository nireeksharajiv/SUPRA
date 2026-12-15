"""Tests for tools/imu_receiver.py packet validation and CSV logging."""

import asyncio
import copy
import csv
from datetime import datetime
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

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


class _TrackingFile:
    def __init__(self):
        self.buffer = io.StringIO()
        self.flush_count = 0
        self.closed = False

    def write(self, value):
        return self.buffer.write(value)

    def flush(self):
        self.flush_count += 1
        self.buffer.flush()

    def close(self):
        self.closed = True
        self.buffer.close()


class _PacketSocket:
    remote_address = ("local-test", 1)

    def __init__(self, packets=()):
        self.packets = list(packets)

    def __aiter__(self):
        self._iterator = iter(self.packets)
        return self

    async def __anext__(self):
        try:
            return self._iterator.__next__()
        except StopIteration:
            raise StopAsyncIteration


class TestImuReceiverValidation(unittest.TestCase):
    def test_rejects_huge_integer_sensor_values_cleanly(self):
        pkt = _sample_packet()
        pkt["accelerometer"]["values"][0] = 10 ** 10000
        with self.assertRaises(ValueError):
            IR.validate_message(pkt)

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
    def test_create_csv_logger_never_overwrites_timestamp_collision(self):
        fixed_time = datetime(2026, 12, 15, 1, 2, 3, 456789)
        datetime_mock = Mock()
        datetime_mock.now.return_value = fixed_time
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir)
            existing_path = log_dir / "imu_20261215_010203_456789.csv"
            existing_path.write_text("preserve this log", encoding="utf-8")
            with patch.object(IR, "LOG_DIR", log_dir), patch.object(IR, "datetime", datetime_mock):
                csv_file, writer = IR.create_csv_logger()
            try:
                self.assertNotEqual(Path(csv_file.name), existing_path)
                self.assertEqual(Path(csv_file.name).name,
                                 "imu_20261215_010203_456789_1.csv")
                self.assertEqual(existing_path.read_text(encoding="utf-8"),
                                 "preserve this log")
            finally:
                csv_file.close()

    def _run_fake_client(self, packets=(), **overrides):
        async def flow():
            tracking_file = _TrackingFile()
            writer = csv.DictWriter(tracking_file, fieldnames=IR.CSV_COLUMNS)
            writer.writeheader()

            class Telemetry:
                def __init__(self):
                    self.connected = False
                    self.updates = 0
                def mark_connected(self):
                    self.connected = True
                    return True
                def mark_disconnected(self):
                    self.connected = False
                def update(self, _data):
                    self.updates += 1

            telemetry = Telemetry()
            with patch.object(IR, "CSV_FLUSH_PACKET_THRESHOLD", overrides.get("threshold", 50)), \
                    patch.object(IR, "CSV_FLUSH_INTERVAL_SECONDS", overrides.get("interval", 1.0)):
                await IR.handle_client(
                    _PacketSocket(json.dumps(packet) for packet in packets),
                    tracking_file, writer, telemetry,
                )
            return tracking_file, telemetry
        return asyncio.run(flow())

    def test_csv_flushes_after_packet_threshold(self):
        tracked, telemetry = self._run_fake_client(
            [_sample_packet(seq=1), _sample_packet(seq=2)], threshold=2,
        )
        self.assertEqual(telemetry.updates, 2)
        self.assertGreaterEqual(tracked.flush_count, 2)  # threshold and disconnect

    def test_csv_flushes_after_time_interval(self):
        tracked, telemetry = self._run_fake_client(
            [_sample_packet(seq=1)], interval=0.0,
        )
        self.assertEqual(telemetry.updates, 1)
        self.assertGreaterEqual(tracked.flush_count, 2)  # interval and disconnect

    def test_csv_flushes_on_disconnect(self):
        tracked, telemetry = self._run_fake_client()
        self.assertEqual(tracked.flush_count, 1)
        self.assertFalse(telemetry.connected)

    def test_csv_flushes_and_closes_on_receiver_shutdown(self):
        async def flow():
            tracked = _TrackingFile()
            writer = csv.DictWriter(tracked, fieldnames=IR.CSV_COLUMNS)
            writer.writeheader()
            stop_event = asyncio.Event()
            stop_event.set()
            with patch.object(IR, "create_csv_logger", return_value=(tracked, writer)):
                await IR.serve_receiver(IMUTelemetryService(), "127.0.0.1", 0, stop_event)
            self.assertEqual(tracked.flush_count, 1)
            self.assertTrue(tracked.closed)
        asyncio.run(flow())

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
