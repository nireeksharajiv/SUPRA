"""Tests for Phase 3 FastAPI IMU telemetry integration."""

from __future__ import annotations

import ast
import csv
import json
import logging
from pathlib import Path
import sys
import tempfile
import time
import unittest

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.main import create_app
from backend.services.imu_service import MAX_IMU_PAYLOAD_BYTES, _load_imu_receiver_module


def _sample_packet(*, seq: int = 1, include_bias: bool = True) -> dict:
    mag: dict = {
        "timestamp_ns": 1003 + seq,
        "values": [-35.7, -6.96, -0.48],
        "accuracy": 3,
    }
    if include_bias:
        mag["bias"] = [1.25, -4.5, 0.75]
    return {
        "packet_sequence": seq,
        "accelerometer": {
            "timestamp_ns": 1001 + seq,
            "values": [0.24, 2.34, 9.25],
            "accuracy": 3,
        },
        "gyroscope": {
            "timestamp_ns": 1002 + seq,
            "values": [0.12, 0.13, -0.23],
            "accuracy": 3,
        },
        "magnetometer": mag,
    }


def _wait_until(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


class TestBackendImuTelemetry(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.app = create_app(repo_root=self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _imu_csv_files(self) -> list[Path]:
        log_dir = self.root / "data" / "logs" / "imu"
        if not log_dir.is_dir():
            return []
        return sorted(log_dir.glob("*.csv"))

    def test_01_initial_idle_state_and_no_csv_created(self) -> None:
        with TestClient(self.app) as client:
            status_resp = client.get("/api/imu/status")
            latest_resp = client.get("/api/imu/latest")
            history_resp = client.get("/api/imu/history")

        self.assertEqual(status_resp.status_code, 200)
        st = status_resp.json()
        self.assertFalse(st["connected"])
        self.assertEqual(st["active_clients"], 0)
        self.assertEqual(st["packets_received"], 0)
        self.assertEqual(st["packets_accepted"], 0)
        self.assertEqual(st["packets_invalid"], 0)
        self.assertEqual(st["packets_duplicate"], 0)
        self.assertEqual(st["packets_missing"], 0)
        self.assertFalse(st["csv_active"])
        self.assertIsNone(st["csv_path"])
        self.assertEqual(st["csv_rows_written"], 0)
        self.assertIn("does not provide global UAV positioning", st["note"])

        self.assertEqual(latest_resp.status_code, 200)
        lt = latest_resp.json()
        self.assertFalse(lt["has_telemetry"])
        self.assertFalse(lt["connected"])
        self.assertIsNone(lt["latest"])
        self.assertIn("does not provide global UAV positioning", lt["note"])

        self.assertEqual(history_resp.status_code, 200)
        hs = history_resp.json()
        self.assertEqual(hs["total_buffered"], 0)
        self.assertEqual(hs["returned_count"], 0)
        self.assertEqual(hs["items"], [])
        self.assertIn("does not provide global UAV positioning", hs["note"])

        self.assertEqual(self._imu_csv_files(), [])

    def test_02_valid_packets_with_and_without_bias_and_history_limit(self) -> None:
        with TestClient(self.app) as client:
            with client.websocket_connect("/ws/telemetry") as ws:
                self.assertTrue(_wait_until(lambda: client.get("/api/imu/status").json()["connected"]))
                ws.send_text(json.dumps(_sample_packet(seq=1, include_bias=True)))
                ws.send_text(json.dumps(_sample_packet(seq=2, include_bias=False)))
                ws.send_text(json.dumps(_sample_packet(seq=3, include_bias=True)))
                self.assertTrue(
                    _wait_until(lambda: client.get("/api/imu/status").json()["packets_accepted"] == 3)
                )

                latest = client.get("/api/imu/latest").json()
                self.assertTrue(latest["has_telemetry"])
                self.assertTrue(latest["connected"])
                self.assertEqual(latest["latest"]["packet_sequence"], 3)
                self.assertEqual(latest["latest"]["magnetometer"]["bias"], [1.25, -4.5, 0.75])
                self.assertIn("does not provide global UAV positioning", latest["latest"]["note"])

                hist_limited = client.get("/api/imu/history?limit=2").json()
                self.assertEqual(hist_limited["total_buffered"], 3)
                self.assertEqual(hist_limited["returned_count"], 2)
                self.assertEqual([i["packet_sequence"] for i in hist_limited["items"]], [2, 3])
                self.assertIsNone(hist_limited["items"][0]["magnetometer"]["bias"])
                self.assertEqual(hist_limited["items"][1]["magnetometer"]["bias"], [1.25, -4.5, 0.75])

                bad_limit = client.get("/api/imu/history?limit=0")
                self.assertEqual(bad_limit.status_code, 422)

    def test_03_invalid_json_nan_infinity_booleans_and_oversized_payloads(self) -> None:
        invalid_payloads = [
            "{not valid json",
            json.dumps([1, 2, 3]),
            '{"packet_sequence": 1, "accelerometer": {"timestamp_ns": 1, "values": [NaN, 0, 0], "accuracy": 3}, "gyroscope": {"timestamp_ns": 1, "values": [0, 0, 0], "accuracy": 3}, "magnetometer": {"timestamp_ns": 1, "values": [0, 0, 0], "accuracy": 3}}',
            '{"packet_sequence": 1, "accelerometer": {"timestamp_ns": 1, "values": [Infinity, 0, 0], "accuracy": 3}, "gyroscope": {"timestamp_ns": 1, "values": [0, 0, 0], "accuracy": 3}, "magnetometer": {"timestamp_ns": 1, "values": [0, 0, 0], "accuracy": 3}}',
            json.dumps({**_sample_packet(seq=1), "packet_sequence": True}),
            json.dumps({
                **_sample_packet(seq=1),
                "magnetometer": {"timestamp_ns": 1003, "values": [1.0, 2.0, 3.0], "bias": None, "accuracy": 3},
            }),
            json.dumps({
                **_sample_packet(seq=1),
                "gyroscope": {"timestamp_ns": -5, "values": [0.0, 0.0, 0.0], "accuracy": 3},
            }),
            json.dumps({
                **_sample_packet(seq=1),
                "magnetometer": {"timestamp_ns": 1003, "values": [1.0, 2.0, 3.0], "accuracy": False},
            }),
            json.dumps({
                **_sample_packet(seq=1),
                "accelerometer": {"timestamp_ns": 1001, "values": [True, 0.0, 0.0], "accuracy": 3},
            }),
            "{" + (" " * (MAX_IMU_PAYLOAD_BYTES + 64)) + "}",
        ]

        with TestClient(self.app) as client:
            with client.websocket_connect("/ws/telemetry") as ws:
                for raw in invalid_payloads:
                    ws.send_text(raw)
                # Oversized binary frame should also be rejected safely
                ws.send_bytes(b"x" * (MAX_IMU_PAYLOAD_BYTES + 16))
                # Connection must remain usable for a subsequent valid packet
                ws.send_text(json.dumps(_sample_packet(seq=1, include_bias=True)))
                self.assertTrue(
                    _wait_until(lambda: client.get("/api/imu/status").json()["packets_accepted"] == 1)
                )

            st = client.get("/api/imu/status").json()
            self.assertEqual(st["packets_invalid"], len(invalid_payloads) + 1)
            self.assertEqual(st["packets_accepted"], 1)
            self.assertEqual(st["packets_received"], len(invalid_payloads) + 2)
            self.assertEqual(st["csv_rows_written"], 1)

    def test_04_duplicate_out_of_order_and_missing_sequences(self) -> None:
        with TestClient(self.app) as client:
            with client.websocket_connect("/ws/telemetry") as ws:
                ws.send_text(json.dumps(_sample_packet(seq=1)))
                ws.send_text(json.dumps(_sample_packet(seq=4)))  # missing: 2, 3 (2 packets)
                ws.send_text(json.dumps(_sample_packet(seq=4)))  # duplicate
                ws.send_text(json.dumps(_sample_packet(seq=2)))  # out-of-order
                ws.send_text(json.dumps(_sample_packet(seq=5)))
                self.assertTrue(
                    _wait_until(lambda: client.get("/api/imu/status").json()["packets_received"] == 5)
                )

            st = client.get("/api/imu/status").json()
            self.assertEqual(st["packets_accepted"], 3)
            self.assertEqual(st["packets_missing"], 2)
            self.assertEqual(st["packets_duplicate"], 2)
            self.assertEqual(st["last_sequence"], 5)
            self.assertEqual(st["csv_rows_written"], 3)

            hist = client.get("/api/imu/history").json()
            self.assertEqual([i["packet_sequence"] for i in hist["items"]], [1, 4, 5])

        csv_files = self._imu_csv_files()
        self.assertEqual(len(csv_files), 1)
        with csv_files[0].open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([int(r["packet_sequence"]) for r in rows], [1, 4, 5])

    def test_05_csv_schema_compatibility_and_legacy_blank_bias(self) -> None:
        imu_mod = _load_imu_receiver_module()
        with TestClient(self.app) as client:
            with client.websocket_connect("/ws/telemetry") as ws:
                ws.send_text(json.dumps(_sample_packet(seq=1, include_bias=True)))
                ws.send_text(json.dumps(_sample_packet(seq=2, include_bias=False)))
                self.assertTrue(
                    _wait_until(lambda: client.get("/api/imu/status").json()["csv_rows_written"] == 2)
                )

        csv_files = self._imu_csv_files()
        self.assertEqual(len(csv_files), 1)
        with csv_files[0].open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(reader.fieldnames, list(imu_mod.CSV_COLUMNS))
            rows = list(reader)

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["acc_x"], "0.24")
        self.assertEqual(rows[0]["gyro_z"], "-0.23")
        self.assertEqual(rows[0]["mag_x"], "-35.7")
        self.assertEqual(rows[0]["mag_bias_x"], "1.25")
        self.assertEqual(rows[0]["mag_bias_y"], "-4.5")
        self.assertEqual(rows[0]["mag_bias_z"], "0.75")

        self.assertEqual(rows[1]["mag_x"], "-35.7")
        self.assertEqual(rows[1]["mag_bias_x"], "")
        self.assertEqual(rows[1]["mag_bias_y"], "")
        self.assertEqual(rows[1]["mag_bias_z"], "")

    def test_06_multiple_clients_independent_sequences_disconnect_and_lifespan_cleanup(self) -> None:
        with TestClient(self.app) as client:
            with client.websocket_connect("/ws/telemetry") as ws1:
                ws1.send_text(json.dumps(_sample_packet(seq=1)))
                ws1.send_text(json.dumps(_sample_packet(seq=5)))  # missing: 2, 3, 4 (3)
                self.assertTrue(
                    _wait_until(lambda: client.get("/api/imu/status").json()["packets_accepted"] == 2)
                )

                # Second simultaneous client starts from seq=1 cleanly without being flagged duplicate
                with client.websocket_connect("/ws/telemetry") as ws2:
                    self.assertTrue(
                        _wait_until(lambda: client.get("/api/imu/status").json()["active_clients"] == 2)
                    )
                    ws2.send_text(json.dumps(_sample_packet(seq=1)))
                    ws2.send_text(json.dumps(_sample_packet(seq=2)))
                    self.assertTrue(
                        _wait_until(lambda: client.get("/api/imu/status").json()["packets_accepted"] == 4)
                    )

                self.assertTrue(
                    _wait_until(lambda: client.get("/api/imu/status").json()["active_clients"] == 1)
                )
                # First client continues at seq=6 without missing packets
                ws1.send_text(json.dumps(_sample_packet(seq=6)))
                self.assertTrue(
                    _wait_until(lambda: client.get("/api/imu/status").json()["packets_accepted"] == 5)
                )

            self.assertTrue(
                _wait_until(lambda: not client.get("/api/imu/status").json()["connected"])
            )
            st = client.get("/api/imu/status").json()
            self.assertEqual(st["active_clients"], 0)
            self.assertIsNotNone(st["last_disconnected_at_utc"])
            self.assertEqual(st["packets_duplicate"], 0)
            self.assertEqual(st["packets_missing"], 3)
            self.assertTrue(st["csv_active"])

        # Lifespan exit must flush and close the CSV file cleanly
        after_status = self.app.state.imu_service.get_status()
        self.assertFalse(after_status.csv_active)
        self.assertIsNone(self.app.state.imu_service._csv_file)
        csv_files = self._imu_csv_files()
        self.assertEqual(len(csv_files), 1)
        with csv_files[0].open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 5)

    def test_07_no_eager_imu_receiver_import_and_root_logging_unaffected(self) -> None:
        source = (ROOT / "backend" / "services" / "imu_service.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("tools.imu_receiver"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertFalse(node.module.startswith("tools.imu_receiver"))

        root_logger = logging.getLogger()
        saved_level = root_logger.level
        saved_handlers = list(root_logger.handlers)
        saved_mod = sys.modules.pop("tools.imu_receiver", None)
        try:
            root_logger.handlers[:] = []
            root_logger.setLevel(logging.WARNING)

            mod = _load_imu_receiver_module()
            self.assertTrue(hasattr(mod, "validate_message"))
            self.assertEqual(root_logger.handlers, [])
            self.assertEqual(root_logger.level, logging.WARNING)
        finally:
            # Restore BOTH sys.modules and the tools package attribute; otherwise a later
            # "from tools import imu_receiver" and "from tools.imu_receiver import ..."
            # resolve to two different module objects (patches then miss).
            import tools as tools_pkg
            if saved_mod is not None:
                sys.modules["tools.imu_receiver"] = saved_mod
                tools_pkg.imu_receiver = saved_mod
            else:
                sys.modules.pop("tools.imu_receiver", None)
                if hasattr(tools_pkg, "imu_receiver"):
                    delattr(tools_pkg, "imu_receiver")
            root_logger.handlers[:] = saved_handlers
            root_logger.setLevel(saved_level)


if __name__ == "__main__":
    unittest.main()
