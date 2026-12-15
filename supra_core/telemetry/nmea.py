"""Small strict parser for the NMEA 0183 GGA and RMC sentences used by SUPRA."""

from __future__ import annotations

from datetime import datetime, timezone
import math

KNOTS_TO_MPS = 0.5144444444444445


def _checksum(sentence: str) -> str:
    if not sentence.startswith("$") or "*" not in sentence:
        raise ValueError("NMEA sentence must include '$' and checksum")
    body, checksum = sentence[1:].rsplit("*", 1)
    if len(checksum) != 2:
        raise ValueError("NMEA checksum must contain two hexadecimal digits")
    try:
        expected = int(checksum, 16)
    except ValueError as exc:
        raise ValueError("invalid NMEA checksum") from exc
    actual = 0
    for char in body:
        actual ^= ord(char)
    if actual != expected:
        raise ValueError("NMEA checksum mismatch")
    return body


def _coordinate(value: str, hemisphere: str, degree_digits: int, maximum: float) -> float:
    if not value or hemisphere not in ({"N", "S"} if degree_digits == 2 else {"E", "W"}):
        raise ValueError("missing or invalid coordinate/hemisphere")
    degrees = int(value[:degree_digits])
    minutes = float(value[degree_digits:])
    if not math.isfinite(minutes) or not 0 <= minutes < 60:
        raise ValueError("coordinate minutes must be in [0, 60)")
    result = degrees + minutes / 60.0
    if result > maximum or (result == maximum and minutes != 0):
        raise ValueError("coordinate outside legal range")
    if hemisphere in {"S", "W"}:
        result = -result
    return result


def _utc_time(value: str, date_value: str | None = None) -> datetime:
    if not value:
        raise ValueError("missing NMEA UTC time")
    if date_value:
        if len(date_value) != 6:
            raise ValueError("invalid RMC date")
        day, month, year = int(date_value[:2]), int(date_value[2:4]), int(date_value[4:6])
        year += 2000 if year < 80 else 1900
        date = datetime(year, month, day, tzinfo=timezone.utc).date()
    else:
        # GGA lacks a date; use today's UTC date only as an internal pair key.
        date = datetime.now(timezone.utc).date()
    parsed = datetime.strptime(value[:6], "%H%M%S")
    fraction = float("0." + value[7:]) if len(value) > 6 and value[6] == "." else 0.0
    return datetime(date.year, date.month, date.day, parsed.hour, parsed.minute,
                    parsed.second, int(fraction * 1_000_000), tzinfo=timezone.utc)


def parse_nmea(sentence: str) -> dict | None:
    """Return normalized GGA/RMC fields; ignore supported-independent sentence types."""
    body = _checksum(sentence.strip())
    fields = body.split(",")
    if fields[0] not in {"GPGGA", "GNGGA", "GPRMC", "GNRMC"}:
        return None
    kind = fields[0][-3:]
    talker = fields[0][:2]
    if kind == "GGA":
        if len(fields) < 15:
            raise ValueError("incomplete GGA sentence")
        stamp = _utc_time(fields[1])
        try:
            quality = int(fields[6])
            satellites = int(fields[7])
            hdop = float(fields[8]) if fields[8] else None
        except (ValueError, IndexError) as exc:
            raise ValueError("invalid GGA numeric field") from exc
        if not 0 <= quality <= 8 or not 0 <= satellites <= 99 \
                or (hdop is not None and (not math.isfinite(hdop) or hdop < 0)):
            raise ValueError("GGA fix quality, satellites, or HDOP out of range")
        if quality == 0:
            return {"type": "GGA", "talker": talker, "time": stamp,
                    "fix_status": "no_fix", "fix_quality": quality,
                    "satellites": satellites, "hdop": hdop}
        try:
            altitude = float(fields[9])
        except (ValueError, IndexError) as exc:
            raise ValueError("invalid GGA altitude") from exc
        if not math.isfinite(altitude) or fields[10] != "M":
            raise ValueError("GGA altitude must be finite metres")
        lat = _coordinate(fields[2], fields[3], 2, 90)
        lon = _coordinate(fields[4], fields[5], 3, 180)
        return {"type": "GGA", "talker": talker, "time": stamp,
                "fix_status": "fix", "fix_quality": quality, "latitude": lat,
                "longitude": lon, "satellites": satellites, "hdop": hdop,
                "altitude_m": altitude}
    if len(fields) < 10:
        raise ValueError("incomplete RMC sentence")
    stamp = _utc_time(fields[1], fields[9])
    if fields[2] == "V":
        return {"type": "RMC", "talker": talker, "time": stamp, "fix_status": "no_fix"}
    if fields[2] != "A":
        raise ValueError("RMC status must be A or V")
    lat = _coordinate(fields[3], fields[4], 2, 90)
    lon = _coordinate(fields[5], fields[6], 3, 180)
    try:
        speed = float(fields[7]) * KNOTS_TO_MPS if fields[7] else None
        course = float(fields[8]) if fields[8] else None
    except ValueError as exc:
        raise ValueError("invalid RMC speed or course") from exc
    if speed is not None and (not math.isfinite(speed) or speed < 0):
        raise ValueError("RMC speed must be finite and nonnegative")
    if course is not None and (not math.isfinite(course) or not 0 <= course < 360):
        raise ValueError("RMC course must be in [0, 360)")
    return {"type": "RMC", "talker": talker, "time": stamp,
            "fix_status": "fix", "latitude": lat, "longitude": lon,
            "speed_mps": speed, "course_over_ground_deg": course}
