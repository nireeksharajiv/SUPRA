import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from supra_core.telemetry.nmea import KNOTS_TO_MPS, parse_nmea
from supra_core.telemetry.gps_receiver import GPSReceiver
from supra_core.telemetry.state import TelemetryState


def sentence(body, *, corrupt=False):
    checksum = 0
    for char in body:
        checksum ^= ord(char)
    return f"${body}*{checksum ^ (1 if corrupt else 0):02X}\r\n"


class NMEAParserTests(unittest.TestCase):
    def test_valid_gga_and_gp_gn_talkers(self):
        for talker in ("GP", "GN"):
            parsed = parse_nmea(sentence(f"{talker}GGA,123519.00,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,"))
            self.assertEqual(parsed["type"], "GGA")
            self.assertEqual(parsed["talker"], talker)
            self.assertAlmostEqual(parsed["latitude"], 48.1173)
            self.assertAlmostEqual(parsed["longitude"], 11.5166667)
            self.assertEqual(parsed["fix_quality"], 1)
            self.assertEqual(parsed["satellites"], 8)

    def test_valid_rmc_speed_course_and_utc(self):
        parsed = parse_nmea(sentence("GNRMC,123519.00,A,4807.038,N,01131.000,E,22.4,84.4,230394,,,A"))
        self.assertAlmostEqual(parsed["speed_mps"], 22.4 * KNOTS_TO_MPS)
        self.assertEqual(parsed["course_over_ground_deg"], 84.4)
        self.assertEqual(parsed["time"], datetime(1994, 3, 23, 12, 35, 19, tzinfo=timezone.utc))

    def test_southern_western_hemispheres(self):
        parsed = parse_nmea(sentence("GPRMC,123519,A,3450.000,S,05822.000,W,0.0,0.0,230394,,,A"))
        self.assertLess(parsed["latitude"], 0)
        self.assertLess(parsed["longitude"], 0)

    def test_invalid_checksum_malformed_missing_fields_and_unsupported(self):
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            parse_nmea(sentence("GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,", corrupt=True))
        with self.assertRaises(ValueError):
            parse_nmea(sentence("GPGGA,123519,4807.038,N"))
        self.assertIsNone(parse_nmea(sentence("GPGSA,A,3,,,,,,,,,,,,,1.8,1.0,1.5")))

    def test_invalid_coordinate_and_no_fix_status(self):
        with self.assertRaises(ValueError):
            parse_nmea(sentence("GPRMC,123519,A,9960.000,N,01131.000,E,0,0,230394,,,A"))
        gga = parse_nmea(sentence("GPGGA,123519,,,,,0,00,99.9,,,,,,"))
        rmc = parse_nmea(sentence("GPRMC,123519,V,,,,,,,230394,,,N"))
        self.assertEqual(gga["fix_status"], "no_fix")
        self.assertEqual(rmc["fix_status"], "no_fix")


class GPSReceiverTests(unittest.IsolatedAsyncioTestCase):
    def test_pair_only_matching_epoch_and_preserve_optional_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "gps.json"
            config.write_text(json.dumps({"enabled": False, "logging": False}), encoding="utf-8")
            with patch.dict(os.environ, {"SUPRA_GPS_CONFIG": str(config)}):
                receiver = GPSReceiver(Path(tmp) / "logs")
                self.assertTrue(asyncio.iscoroutinefunction(receiver.handle))
            gga = parse_nmea(sentence("GPGGA,123519.00,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,"))
            date_text = datetime.now(timezone.utc).strftime("%d%m%y")
            rmc_wrong_epoch = parse_nmea(sentence(f"GPRMC,123520.00,A,4807.038,N,01131.000,E,2.0,84.4,{date_text},,,A"))
            rmc = parse_nmea(sentence(f"GPRMC,123519.00,A,4807.038,N,01131.000,E,2.0,84.4,{date_text},,,A"))
            self.assertIsNone(receiver._combine(gga))
            self.assertIsNone(receiver._combine(rmc_wrong_epoch))
            packet = receiver._combine(rmc)
            self.assertEqual(packet["fix_quality"], 1)
            self.assertEqual(packet["satellites"], 8)
            self.assertEqual(packet["altitude_m"], 545.4)

    def test_pairing_drops_sentences_outside_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "gps.json"
            config.write_text(json.dumps({"enabled": False, "logging": False,
                                          "pair_window_seconds": 0.01}), encoding="utf-8")
            with patch.dict(os.environ, {"SUPRA_GPS_CONFIG": str(config)}):
                receiver = GPSReceiver(Path(tmp) / "logs")
            gga = parse_nmea(sentence("GPGGA,123519.00,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,"))
            rmc = parse_nmea(sentence("GPRMC,123519.00,A,4807.038,N,01131.000,E,2.0,84.4,230394,,,A"))
            self.assertIsNone(receiver._combine(gga))
            receiver._pair_received["GGA"] -= 1.0
            self.assertIsNone(receiver._combine(rmc))
            self.assertNotIn("GGA", receiver._pair)

    async def test_serial_reader_reconnects_and_shutdown_joins(self):
        import sys
        import types
        from importlib.machinery import ModuleSpec

        today = datetime.now(timezone.utc).strftime("%d%m%y")
        lines = [sentence("GPGGA,123519.00,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,").encode(),
                 sentence(f"GPRMC,123519.00,A,4807.038,N,01131.000,E,2.0,84.4,{today},,,A").encode()]
        opened = []
        class FakePort:
            def __init__(self, port, baudrate, timeout):
                opened.append(port)
                if len(opened) == 1:
                    raise OSError("simulated disconnect")
                self.items = iter(lines)
                self.closed = False
            def readline(self):
                try:
                    return next(self.items)
                except StopIteration:
                    time.sleep(0.01)
                    return b""
            def close(self):
                self.closed = True
        serial_module = types.ModuleType("serial")
        serial_module.__spec__ = ModuleSpec("serial", loader=None)
        serial_module.Serial = FakePort
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "gps.json"
            config.write_text(json.dumps({"enabled": True, "port": "MOCK", "baud_rate": 9600,
                                          "read_timeout_seconds": 0.01, "reconnect_interval_seconds": 0.01,
                                          "logging": False}), encoding="utf-8")
            with patch.dict(os.environ, {"SUPRA_GPS_CONFIG": str(config)}), patch.dict(sys.modules, {"serial": serial_module}):
                receiver = GPSReceiver(Path(tmp) / "logs")
                packets, connections = [], []
                got_packet = threading.Event()
                await receiver.start(lambda packet: (packets.append(packet), got_packet.set()), connections.append)
                self.assertTrue(await asyncio.to_thread(got_packet.wait, 5.0))
                await asyncio.to_thread(receiver.close)
                self.assertFalse(receiver._thread)
            self.assertGreaterEqual(len(opened), 2)
            self.assertTrue(packets[0]["fix_valid"])
            self.assertIn(True, connections)
            self.assertIn(False, connections)


class GPSStateTests(unittest.TestCase):
    def test_no_fix_clears_coordinates_and_exposes_gga_metadata(self):
        state = TelemetryState()
        state.set_receiver_status("gps", "listening")
        state.set_connection("gps", True)
        self.assertTrue(state.update_gps({"fix_status": "fix", "latitude": 1.0, "longitude": 2.0}))
        self.assertFalse(state.update_gps({"fix_status": "no_fix", "fix_quality": 0, "satellites": 0, "hdop": 9.9}))
        status = state.get_gps_status()
        self.assertIsNone(status["latest"]["latitude"])
        self.assertFalse(status["fix_valid"])
        self.assertEqual(status["latest"]["fix_quality"], 0)
        self.assertEqual(status["latest"]["hdop"], 9.9)


if __name__ == "__main__":
    unittest.main()
