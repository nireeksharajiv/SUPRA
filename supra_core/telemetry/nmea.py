"""NMEA 0183 GGA/RMC parsing and GPS value validation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import math
import re


@dataclass(frozen=True)
class NMEAReading:
    sentence_type: str
    fix_status: str
    latitude: float | None
    longitude: float | None
    fix_quality: int | None = None
    satellites: int | None = None
    hdop: float | None = None
    altitude_m: float | None = None
    speed_mps: float | None = None
    course_deg: float | None = None
    utc_time: str | None = None
    utc_timestamp: str | None = None


def _finite_float(value: str, field: str) -> float | None:
    if not value:
        return None
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"invalid {field}") from exc
    if not math.isfinite(number):
        raise ValueError(f"non-finite {field}")
    return number


def coordinate_to_decimal(value: str, hemisphere: str, *, latitude: bool) -> float | None:
    """Convert NMEA ddmm.mmmm / dddmm.mmmm coordinates to decimal degrees."""
    if not value and not hemisphere:
        return None
    allowed = ("N", "S") if latitude else ("E", "W")
    if hemisphere not in allowed:
        raise ValueError("invalid coordinate hemisphere")
    try:
        raw = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid coordinate") from exc
    if not math.isfinite(raw) or raw < 0:
        raise ValueError("invalid coordinate")
    degrees = int(raw // 100)
    minutes = raw - degrees * 100
    limit = 90 if latitude else 180
    if minutes >= 60 or degrees > limit or (degrees == limit and minutes != 0):
        raise ValueError("coordinate out of range")
    decimal = degrees + minutes / 60
    if hemisphere in ("S", "W"):
        decimal = -decimal
    if not math.isfinite(decimal) or not -limit <= decimal <= limit:
        raise ValueError("coordinate out of range")
    return decimal


def _coordinates(fields: list[str], lat_i: int, ns_i: int,
                 lon_i: int, ew_i: int) -> tuple[float | None, float | None]:
    lat_raw, ns, lon_raw, ew = (fields[i] if i < len(fields) else ""
                                for i in (lat_i, ns_i, lon_i, ew_i))
    if not lat_raw and not lon_raw and not ns and not ew:
        return None, None
    if not all((lat_raw, ns, lon_raw, ew)):
        raise ValueError("incomplete coordinate")
    return (coordinate_to_decimal(lat_raw, ns, latitude=True),
            coordinate_to_decimal(lon_raw, ew, latitude=False))


def _time(value: str) -> str | None:
    if not value:
        return None
    if not re.fullmatch(r"\d{6}(?:\.\d+)?", value):
        raise ValueError("invalid UTC time")
    hour, minute = int(value[0:2]), int(value[2:4])
    second = float(value[4:])
    if hour > 23 or minute > 59 or second >= 60:
        raise ValueError("invalid UTC time")
    return value


def _checksum(sentence: str) -> str:
    text = sentence.strip()
    if not text.startswith("$") or "*" not in text:
        raise ValueError("NMEA sentence must include start marker and checksum")
    body, supplied = text[1:].rsplit("*", 1)
    if not re.fullmatch(r"[0-9A-Fa-f]{2}", supplied):
        raise ValueError("malformed NMEA checksum")
    actual = 0
    for char in body:
        actual ^= ord(char)
    if actual != int(supplied, 16):
        raise ValueError("NMEA checksum mismatch")
    return body


def parse_nmea_sentence(sentence: str | bytes) -> NMEAReading | None:
    """Parse one checksummed GP/GN GGA or RMC sentence; return None for others.

    Malformed or invalid supported sentences raise ``ValueError`` so callers can
    count/log them without treating them as a valid fix.
    """
    if isinstance(sentence, bytes):
        try:
            sentence = sentence.decode("ascii").strip()
        except UnicodeDecodeError as exc:
            raise ValueError("NMEA sentence is not ASCII") from exc
    if not isinstance(sentence, str) or not sentence.strip():
        raise ValueError("empty NMEA sentence")
    body = _checksum(sentence)
    fields = body.split(",")
    tag = fields[0]
    if not re.fullmatch(r"(?:GP|GN)(?:GGA|RMC)", tag):
        return None
    kind = tag[-3:]
    utc_time = _time(fields[1] if len(fields) > 1 else "")
    if kind == "GGA":
        lat, lon = _coordinates(fields, 2, 3, 4, 5)
        quality_value = _finite_float(fields[6] if len(fields) > 6 else "", "fix quality")
        quality = int(quality_value) if quality_value is not None else None
        if quality is not None and quality_value != quality:
            raise ValueError("invalid fix quality")
        satellites_value = _finite_float(fields[7] if len(fields) > 7 else "", "satellites")
        satellites = int(satellites_value) if satellites_value is not None else None
        if satellites is not None and satellites_value != satellites:
            raise ValueError("invalid satellite count")
        hdop = _finite_float(fields[8] if len(fields) > 8 else "", "HDOP")
        altitude = _finite_float(fields[9] if len(fields) > 9 else "", "altitude")
        valid = bool(quality and quality > 0 and lat is not None and lon is not None)
        return NMEAReading("GGA", "fix" if valid else "no_fix",
                           lat if valid else None, lon if valid else None,
                           quality, satellites, hdop, altitude,
                           utc_time=utc_time)

    status = fields[2] if len(fields) > 2 else ""
    if status not in ("A", "V"):
        raise ValueError("invalid RMC status")
    lat, lon = _coordinates(fields, 3, 4, 5, 6)
    speed_knots = _finite_float(fields[7] if len(fields) > 7 else "", "speed")
    course = _finite_float(fields[8] if len(fields) > 8 else "", "course")
    date_text = fields[9] if len(fields) > 9 else ""
    timestamp = None
    if date_text:
        if not re.fullmatch(r"\d{6}", date_text):
            raise ValueError("invalid UTC date")
        day, month, year = int(date_text[:2]), int(date_text[2:4]), int(date_text[4:])
        year += 2000 if year < 80 else 1900
        try:
            parsed = datetime.combine(date(year, month, day), datetime.min.time(), timezone.utc)
        except ValueError as exc:
            raise ValueError("invalid UTC date") from exc
        if utc_time:
            whole = int(float(utc_time))
            fraction = float(utc_time) - whole
            parsed = parsed.replace(hour=whole // 10000,
                                    minute=(whole // 100) % 100,
                                    second=whole % 100,
                                    microsecond=round(fraction * 1_000_000))
        timestamp = parsed.isoformat()
    valid = status == "A" and lat is not None and lon is not None
    if speed_knots is not None and speed_knots < 0:
        raise ValueError("speed cannot be negative")
    if course is not None and not 0 <= course <= 360:
        raise ValueError("course out of range")
    return NMEAReading("RMC", "fix" if valid else "no_fix",
                       lat if valid else None, lon if valid else None,
                       speed_mps=None if speed_knots is None else speed_knots * 0.514444,
                       course_deg=course, utc_time=utc_time,
                       utc_timestamp=timestamp)
