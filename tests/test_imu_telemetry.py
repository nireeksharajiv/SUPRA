"""Unit tests for calibrated IMU telemetry snapshots."""

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from supra_core.telemetry import imu_service
from tests.test_imu_receiver import _sample_packet


class TestIMUTelemetry(unittest.TestCase):
    def setUp(self):
        self.service = imu_service.IMUTelemetryService(stale_after_seconds=0.02)

    def test_calibration_formulas_match_known_coefficients(self):
        packet = _sample_packet()
        self.service.update(packet)
        telemetry = self.service.get_snapshot()["telemetry"]
        for i, axis in enumerate(("x", "y", "z")):
            acc = self.service._accelerometer_calibration[axis]
            gyro = self.service._gyroscope_calibration[axis]
            self.assertAlmostEqual(
                telemetry["calibrated"]["accelerometer_m_s2"][axis],
                (packet["accelerometer"]["values"][i] - acc["bias"])
                * acc["scale"],
            )
            self.assertAlmostEqual(
                telemetry["calibrated"]["gyroscope_rad_s"][axis],
                packet["gyroscope"]["values"][i] - gyro,
            )
        self.assertEqual(telemetry["raw"]["magnetometer_uT"],
                         {"x": -35.7, "y": -6.96, "z": -0.48})

    def test_missing_and_invalid_calibration_files_raise(self):
        with patch.object(imu_service, "ACCELEROMETER_FILE", Path("missing.json")):
            with self.assertRaises(FileNotFoundError):
                imu_service.IMUTelemetryService()
        with tempfile.TemporaryDirectory() as directory:
            acc = Path(directory) / "acc.json"
            gyro = Path(directory) / "gyro.json"
            acc.write_text("{}", encoding="utf-8")
            gyro.write_text("{}", encoding="utf-8")
            with patch.object(imu_service, "ACCELEROMETER_FILE", acc), \
                    patch.object(imu_service, "GYROSCOPE_FILE", gyro):
                with self.assertRaises(ValueError):
                    imu_service.IMUTelemetryService()

    def test_invalid_nonfinite_update_does_not_replace_snapshot(self):
        packet = _sample_packet()
        self.service.update(packet)
        before = self.service.get_snapshot()["telemetry"]
        invalid = copy.deepcopy(packet)
        invalid["gyroscope"]["values"][1] = math.inf
        with self.assertRaises(ValueError):
            self.service.update(invalid)
        self.assertEqual(self.service.get_snapshot()["telemetry"], before)

    def test_connection_count_and_reconnect_lifecycle(self):
        self.assertTrue(self.service.mark_connected())
        self.assertFalse(self.service.mark_connected())
        self.service.update(_sample_packet())
        self.service.mark_disconnected()
        self.assertFalse(self.service.get_snapshot()["connected"])
        self.assertTrue(self.service.mark_connected())
        self.assertTrue(self.service.get_snapshot()["connected"])

    def test_stale_telemetry_and_sequence_gap_are_observable(self):
        packet = _sample_packet(seq=1)
        self.service.update(packet)
        self.assertTrue(self.service.get_snapshot()["fresh"])
        packet["packet_sequence"] = 4
        self.service.update(packet)
        self.assertEqual(self.service.get_snapshot()["telemetry"]["packet_sequence"], 4)
        import time
        time.sleep(0.03)
        self.assertFalse(self.service.get_snapshot()["fresh"])

    def test_invalid_calibration_coefficients_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            acc, gyro = Path(directory) / "acc.json", Path(directory) / "gyro.json"
            acc_data = json.loads(imu_service.ACCELEROMETER_FILE.read_text(encoding="utf-8"))
            acc_data["calibration"]["x"]["scale_factor"] = 0
            acc.write_text(json.dumps(acc_data), encoding="utf-8")
            gyro.write_text(imu_service.GYROSCOPE_FILE.read_text(encoding="utf-8"), encoding="utf-8")
            with patch.object(imu_service, "ACCELEROMETER_FILE", acc), \
                    patch.object(imu_service, "GYROSCOPE_FILE", gyro):
                with self.assertRaises(ValueError):
                    imu_service.IMUTelemetryService()


if __name__ == "__main__":
    unittest.main()
