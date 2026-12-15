"""Hardware-free tests for NMEA GPS parsing."""

import unittest

from supra_core.telemetry.nmea import coordinate_to_decimal, parse_nmea_sentence


def sentence(body: str) -> str:
    checksum = 0
    for char in body:
        checksum ^= ord(char)
    return f"${body}*{checksum:02X}"


class NMEATests(unittest.TestCase):
    def test_valid_gga_gp_and_fields(self):
        reading = parse_nmea_sentence(sentence(
            "GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,"
        ))
        self.assertEqual(reading.fix_status, "fix")
        self.assertAlmostEqual(reading.latitude, 48.1173)
        self.assertAlmostEqual(reading.longitude, 11.5166667)
        self.assertEqual(reading.fix_quality, 1)
        self.assertEqual(reading.satellites, 8)
        self.assertEqual(reading.hdop, 0.9)
        self.assertEqual(reading.altitude_m, 545.4)
        self.assertEqual(reading.utc_time, "123519")

    def test_valid_rmc_gn_and_speed_conversion(self):
        reading = parse_nmea_sentence(sentence(
            "GNRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W"
        ))
        self.assertEqual(reading.fix_status, "fix")
        self.assertAlmostEqual(reading.speed_mps, 22.4 * 0.514444)
        self.assertEqual(reading.course_deg, 84.4)
        self.assertTrue(reading.utc_timestamp.startswith("1994-03-23T12:35:19"))

    def test_southern_and_western_coordinates(self):
        self.assertAlmostEqual(coordinate_to_decimal("3450.000", "S", latitude=True), -34.8333333)
        self.assertAlmostEqual(coordinate_to_decimal("05822.000", "W", latitude=False), -58.3666667)

    def test_invalid_checksum_and_coordinate(self):
        with self.assertRaisesRegex(ValueError, "checksum"):
            parse_nmea_sentence("$GPGGA,123519,,,,,0,00,99.9,,,,,,*00")
        with self.assertRaises(ValueError):
            coordinate_to_decimal("9160.0", "N", latitude=True)
        with self.assertRaises(ValueError):
            coordinate_to_decimal("1261.0", "E", latitude=False)

    def test_no_fix_and_invalid_rmc(self):
        gga = parse_nmea_sentence(sentence("GPGGA,123519,,,,,0,00,99.9,,,,,,"))
        rmc = parse_nmea_sentence(sentence("GPRMC,123519,V,,,,,,,230394,,"))
        self.assertEqual(gga.fix_status, "no_fix")
        self.assertIsNone(gga.latitude)
        self.assertEqual(rmc.fix_status, "no_fix")
        self.assertIsNone(rmc.longitude)

    def test_incomplete_and_malformed_sentences(self):
        with self.assertRaises(ValueError):
            parse_nmea_sentence("not nmea")
        with self.assertRaises(ValueError):
            parse_nmea_sentence(sentence("GPGGA,123519,4807.0,N,,E,1"))
        self.assertIsNone(parse_nmea_sentence(sentence("GPGSA,A,3,,,,,,,,,,,,,1.8,1.0,1.5")))


if __name__ == "__main__":
    unittest.main()
