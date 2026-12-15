import unittest
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor

from supra_core.telemetry import TelemetryState


class FakeClock:
    def __init__(self):
        self.monotonic = 100.0
        self.utc = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)

    def tick(self, seconds):
        self.monotonic += seconds


def gps_packet(sequence=7):
    return {
        "packet_sequence": sequence,
        "latitude": 12.9,
        "longitude": 77.5,
        "altitude_m": 900.0,
        "accuracy_m": 8.5,
        "speed_mps": None,
        "course_over_ground_deg": None,
        "provider": "network",
        "device_timestamp_ms": 123456789,
        "received_at_utc": "2026-12-15T06:30:00+00:00",
    }


def imu_packet(sequence=3):
    return {
        "packet_sequence": sequence,
        "accelerometer": {"timestamp_ns": 100, "values": [1.0, 2.0, 3.0], "accuracy": 3},
        "gyroscope": {"timestamp_ns": 101, "values": [0.1, 0.2, 0.3], "accuracy": 3},
        "magnetometer": {
            "timestamp_ns": 102,
            "values": [10.0, 20.0, 30.0],
            "bias": [1.0, 2.0, 3.0],
            "accuracy": 2,
        },
    }


class TelemetryStateTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.state = TelemetryState(
            gps_stale_after_seconds=30,
            imu_stale_after_seconds=1,
            monotonic_clock=lambda: self.clock.monotonic,
            utc_clock=lambda: self.clock.utc,
        )
        self.state.set_receiver_status("gps", "listening")
        self.state.set_receiver_status("imu", "listening")

    def test_gps_state_update_preserves_fields_and_sequence(self):
        self.state.update_gps(gps_packet(9))
        reading = self.state.get_latest_gps()
        self.assertEqual(reading["latitude"], 12.9)
        self.assertEqual(reading["bearing_deg"], None)
        self.assertEqual(reading["sequence_number"], 9)

    def test_imu_state_update_preserves_sensors_and_bias(self):
        self.state.update_imu(imu_packet(12))
        reading = self.state.get_latest_imu()
        self.assertEqual(reading["accelerometer"]["values"], [1.0, 2.0, 3.0])
        self.assertEqual(reading["magnetometer_bias"], [1.0, 2.0, 3.0])
        self.assertEqual(reading["device_timestamp_ns"], 102)
        self.assertEqual(reading["sequence_number"], 12)

    def test_combined_retrieval_contains_both_statuses(self):
        self.state.update_gps(gps_packet())
        self.state.update_imu(imu_packet())
        combined = self.state.get_combined()
        self.assertEqual(combined["gps"]["latest"]["sequence_number"], 7)
        self.assertEqual(combined["imu"]["latest"]["sequence_number"], 3)
        self.assertIn("generated_at_utc", combined)

    def test_missing_gps_is_unavailable_and_stale(self):
        status = self.state.get_gps_status()
        self.assertFalse(status["available"])
        self.assertIsNone(status["latest"])
        self.assertIsNone(status["data_age_seconds"])
        self.assertTrue(status["is_stale"])

    def test_missing_imu_is_unavailable_and_stale(self):
        status = self.state.get_imu_status()
        self.assertFalse(status["available"])
        self.assertIsNone(status["latest"])
        self.assertTrue(status["is_stale"])

    def test_stale_detection_uses_monotonic_age(self):
        self.state.set_connection("imu", True)
        self.state.update_imu(imu_packet())
        self.assertTrue(self.state.get_imu_status()["is_fresh"])
        self.clock.tick(1.1)
        status = self.state.get_imu_status()
        self.assertEqual(status["data_age_seconds"], 1.1)
        self.assertTrue(status["is_stale"])

    def test_receiver_timestamp_is_assigned_and_age_is_reported(self):
        self.state.set_connection("gps", True)
        self.state.set_connection("imu", True)
        self.state.update_gps(gps_packet())
        self.state.update_imu(imu_packet())
        status = self.state.get_gps_status()
        self.assertEqual(status["last_update_timestamp_utc"], "2026-12-15T12:00:00+00:00")
        self.assertEqual(status["latest"]["receiver_timestamp_utc"], status["last_update_timestamp_utc"])
        self.assertEqual(status["data_age_seconds"], 0.0)
        self.assertEqual(
            self.state.get_latest_imu()["receiver_timestamp_utc"],
            "2026-12-15T12:00:00+00:00",
        )

    def test_gps_fix_validity_and_connection_are_separate_from_packet_freshness(self):
        self.state.set_connection("gps", True)
        self.assertTrue(self.state.update_gps(gps_packet()))
        status = self.state.get_gps_status()
        self.assertTrue(status["fix_valid"])
        self.assertTrue(status["is_fresh"])
        self.state.set_connection("gps", False)
        disconnected = self.state.get_gps_status()
        self.assertTrue(disconnected["packet_fresh"])
        self.assertFalse(disconnected["is_fresh"])
        self.assertEqual(disconnected["status"], "listening")

    def test_invalid_gps_packet_never_exposes_a_valid_position(self):
        self.state.set_connection("gps", True)
        bad = gps_packet()
        bad["latitude"] = float("nan")
        self.assertFalse(self.state.update_gps(bad))
        status = self.state.get_gps_status()
        self.assertFalse(status["fix_valid"])
        self.assertFalse(status["available"])
        self.assertFalse(status["is_fresh"])
        self.assertEqual(status["latest"]["latitude"], None)
        self.assertIsNotNone(status["error"])

    def test_gps_bounds_and_optional_measurements_are_validated(self):
        for field, value in (("latitude", 91), ("longitude", -181),
                             ("altitude_m", float("inf")), ("speed_mps", -1),
                             ("course_over_ground_deg", 360), ("accuracy_m", -0.1)):
            packet = gps_packet()
            packet[field] = value
            with self.subTest(field=field, value=value):
                self.assertFalse(self.state.update_gps(packet))
                self.assertFalse(self.state.get_gps_status()["fix_valid"])

    def test_gps_no_fix_has_fresh_packet_but_no_fresh_position(self):
        self.state.set_connection("gps", True)
        packet = {"fix_status": "no_fix", "fix_valid": False,
                  "latitude": None, "longitude": None}
        self.assertFalse(self.state.update_gps(packet))
        status = self.state.get_gps_status()
        self.assertTrue(status["packet_fresh"])
        self.assertFalse(status["is_fresh"])
        self.assertEqual(status["status"], "invalid_fix")

    def test_updates_copy_nested_sensor_arrays(self):
        packet = imu_packet()
        self.state.update_imu(packet)
        packet["accelerometer"]["values"][0] = 999.0
        self.assertEqual(self.state.get_latest_imu()["accelerometer"]["values"][0], 1.0)

    def test_connection_status_tracks_connections(self):
        self.state.set_connection("gps", True)
        self.state.set_connection("gps", True)
        self.state.set_connection("gps", False)
        self.assertEqual(self.state.get_gps_status()["connection_status"], "connected")
        self.state.set_connection("gps", False)
        self.assertEqual(self.state.get_gps_status()["connection_status"], "disconnected")

    def test_concurrent_updates_remain_complete_and_sequence_is_preserved(self):
        def update(sequence):
            packet = imu_packet(sequence)
            packet["accelerometer"]["values"] = [float(sequence)] * 3
            self.state.update_imu(packet)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(update, range(1, 201)))
        latest = self.state.get_latest_imu()
        sequence = latest["sequence_number"]
        self.assertGreaterEqual(sequence, 1)
        self.assertLessEqual(sequence, 200)
        self.assertEqual(latest["accelerometer"]["values"], [float(sequence)] * 3)


if __name__ == "__main__":
    unittest.main()
