"""Builds the CSV files and the PDF report for a set of saved inspections.

Every figure comes from the records and telemetry logs passed in. Missing values stay blank
in the CSV files and read "Unavailable" in the PDF. The PDF is printed by the installed
Microsoft Edge or Chrome, so no extra Python package is needed.
"""

from __future__ import annotations

import base64
import csv
from datetime import datetime, timedelta, timezone
import hashlib
from html import escape
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from backend.schemas import InspectionRecord, InspectionStatistics

logger = logging.getLogger("supra.backend.inspections")

IST = timezone(timedelta(hours=5, minutes=30))
RECORDS_CSV = "supra_inspection_records.csv"
SUMMARY_CSV = "supra_inspection_summary.csv"
TELEMETRY_CSV = "supra_sensor_telemetry.csv"
REPORT_PDF = "supra_inspection_report.pdf"
REPORT_FILES = (REPORT_PDF, RECORDS_CSV, SUMMARY_CSV, TELEMETRY_CSV)

THREE_CLASS_MODEL = "SUPRA three-class classifier"
OPERATOR_DAMAGE = "Possible damage reported by the operator. Needs a physical check."
TELEMETRY_MARGIN = timedelta(seconds=30)
PDF_TIMEOUT_S = 60
CHART_MAX_ROWS = 20

RECORD_COLUMNS = [name for name in InspectionRecord.model_fields if name != "report_id"]
# Text typed by the operator. Excel would run it as a formula if it starts with one of these.
_OPERATOR_COLUMNS = {"panel_id", "observations"}
_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")

IMU_COLUMN_COUNT = 20
GPS_COLUMN_COUNT = 10
TELEMETRY_COLUMNS = (
    "record_type,timestamp_ist,timestamp_utc_original,timestamp_meaning,packet_sequence,"
    "accel_sensor_timestamp_ns,accel_x_m_s2,accel_y_m_s2,accel_z_m_s2,accel_accuracy_0to3,"
    "gyro_sensor_timestamp_ns,gyro_x_rad_s,gyro_y_rad_s,gyro_z_rad_s,gyro_accuracy_0to3,"
    "mag_sensor_timestamp_ns,mag_x_uncalibrated_uT,mag_y_uncalibrated_uT,mag_z_uncalibrated_uT,"
    "mag_bias_x_uT,mag_bias_y_uT,mag_bias_z_uT,mag_accuracy_0to3,"
    "gps_fix_status,gps_latitude_deg,gps_longitude_deg,gps_altitude_m,gps_speed_m_s,"
    "gps_accuracy_m,gps_course_deg,gps_device_timestamp_ms,gps_provider,source_file,source_row"
).split(",")

Window = Tuple[datetime, datetime]


def format_ist(moment: datetime) -> str:
    return moment.astimezone(IST).strftime("%Y-%m-%d %H:%M:%S")


# ---- statistics ---------------------------------------------------------------


def _has_damage_model(records: Sequence[InspectionRecord]) -> bool:
    return any(r.model_name == THREE_CLASS_MODEL for r in records)


def _damage_reported(record: InspectionRecord) -> bool:
    text = (record.possible_physical_defect_visual_review or "").lower()
    return "physical check" in text or "then check" in text


def statistics(records: Sequence[InspectionRecord]) -> InspectionStatistics:
    predicted = [r.predicted_class for r in records]
    confidences = [r.confidence_pct for r in records if r.confidence_pct is not None]
    labelled = [r for r in records if r.human_verified_label and r.predicted_class]
    completed = sum(r.inspection_status == "Completed" for r in records)
    return InspectionStatistics(
        total=len(records),
        completed=completed,
        not_completed=len(records) - completed,
        identified_panels=len({r.panel_id for r in records if r.panel_id}),
        clean=predicted.count("Clean"),
        dusty=predicted.count("Dusty"),
        # Only a model with a damage class can report zero damaged panels.
        damaged=predicted.count("Damaged") if _has_damage_model(records) else None,
        uncertain=predicted.count("Uncertain"),
        no_prediction=predicted.count(None),
        possible_damage_reported=sum(_damage_reported(r) for r in records),
        average_confidence_pct=(
            round(sum(confidences) / len(confidences), 2) if confidences else None
        ),
        labelled=len(labelled),
        labelled_correct=sum(r.predicted_class == r.human_verified_label for r in labelled),
    )


def performance(records: Sequence[InspectionRecord]) -> Dict[str, Optional[float]]:
    """Scores for finding dusty panels, empty without human labels.

    An uncertain result counts as not found."""
    labelled = [r for r in records if r.human_verified_label and r.predicted_class]
    if not labelled:
        return {}
    said = sum(r.predicted_class == "Dusty" for r in labelled)
    actual = sum(r.human_verified_label == "Dusty" for r in labelled)
    found = sum(r.predicted_class == r.human_verified_label == "Dusty" for r in labelled)
    correct = sum(r.predicted_class == r.human_verified_label for r in labelled)
    return {
        "Accuracy": correct / len(labelled),
        "Precision (Dusty)": found / said if said else None,
        "Recall (Dusty)": found / actual if actual else None,
        "F1-score (Dusty)": 2 * found / (said + actual) if said and actual else None,
    }


def _summary_rows(
    records: Sequence[InspectionRecord], telemetry: Dict[str, int]
) -> List[List[Any]]:
    stats = statistics(records)
    rows: List[List[Any]] = []

    def add(metric: str, value: Any, unit: str, basis: str, note: str = "") -> None:
        rows.append([metric, "" if value is None else value, unit, basis, note])

    add("Total inspections", stats.total, "count", "All inspections")
    add("Identified panels", stats.identified_panels, "count", "Distinct panel IDs entered")
    add("Completed inspections", stats.completed, "count", "All inspections")
    add("Failed or incomplete inspections", stats.not_completed, "count", "All inspections")
    for name, count in (
        ("Clean", stats.clean),
        ("Dusty", stats.dusty),
        ("Damaged", stats.damaged),
        ("Uncertain", stats.uncertain),
        ("No prediction", stats.no_prediction),
    ):
        note = ""
        share = None
        if count is None:
            note = "Unavailable: the model used has no damage class. Blank does not mean zero."
        else:
            share = round(100 * count / stats.total, 2)
        add(f"{name} count", count, "count", "Model prediction", note)
        add(f"{name} percentage", share, "percent", "Model prediction", note)
    add("Average model confidence", stats.average_confidence_pct, "percent", "Model prediction")
    for name in ("Clean", "Dusty"):
        count = sum(r.human_verified_label == name for r in records)
        add(f"{name} count", count, "count", "Human label")
    add(
        "Possible damage reported",
        stats.possible_damage_reported,
        "count",
        "Operator observation",
        "Not confirmed by a physical check",
    )
    for name, value in performance(records).items():
        add(
            name,
            None if value is None else round(100 * value, 2),
            "percent",
            f"{stats.labelled} inspections with a human label and a model result",
            "An uncertain model result counts as not correct",
        )
    times = [r.inspection_timestamp_ist for r in records]
    add("First inspection timestamp", min(times), "IST", "All inspections")
    add("Last inspection timestamp", max(times), "IST", "All inspections")
    window = "Within 30 seconds of an inspection"
    add("IMU packets recorded", telemetry["imu"], "count", window)
    add("GPS fixes recorded", telemetry["gps"], "count", window)
    return rows


# ---- CSV files ----------------------------------------------------------------


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    # The byte order mark makes Excel read the file as UTF-8.
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _record_row(record: InspectionRecord) -> List[Any]:
    row = []
    for name in RECORD_COLUMNS:
        value = getattr(record, name)
        if value is None:
            value = ""
        elif name in _OPERATOR_COLUMNS and value.startswith(_FORMULA_START):
            value = f"'{value}"
        row.append(value)
    return row


def _log_rows(
    folder: Path, pattern: str, time_column: int, width: int, windows: Sequence[Window]
) -> Iterator[Tuple[datetime, List[str], str, int]]:
    earliest = min(start for start, _ in windows).timestamp()
    for path in sorted(folder.glob(pattern)):
        if path.stat().st_mtime < earliest:
            continue  # this log ended before the first window began
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            next(reader, None)
            for number, row in enumerate(reader, start=2):
                if len(row) != width:
                    continue  # the last line may still be being written
                try:
                    moment = datetime.fromisoformat(row[time_column].replace("Z", "+00:00"))
                except ValueError:
                    continue
                if moment.tzinfo is None:
                    moment = moment.replace(tzinfo=timezone.utc)
                if any(start <= moment <= end for start, end in windows):
                    yield moment, row, path.name, number


def _telemetry_rows(
    repo_root: Path, times: Sequence[datetime], runtime_data_dir: Optional[Path] = None
) -> Tuple[List[List[str]], Dict[str, int]]:
    """Original log values around each inspection, with their source file and row."""
    windows = [(moment - TELEMETRY_MARGIN, moment + TELEMETRY_MARGIN) for moment in times]
    logs = (runtime_data_dir or repo_root / "data") / "logs"
    found: List[Tuple[datetime, List[str]]] = []

    def stamp(moment: datetime) -> str:
        return moment.astimezone(IST).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    for moment, row, name, number in _log_rows(
        logs / "imu", "imu_*.csv", 1, IMU_COLUMN_COUNT, windows
    ):
        start = ["IMU", stamp(moment), row[1], "received by laptop", row[0]]
        found.append((moment, [*start, *row[2:], *[""] * 9, name, str(number)]))
    imu_count = len(found)
    for moment, row, name, number in _log_rows(
        logs / "gps", "gps_ws_*.csv", 8, GPS_COLUMN_COUNT, windows
    ):
        start = ["GPS", stamp(moment), row[8], "measured by phone", ""]
        found.append((moment, [*start, *[""] * 18, *row[:8], row[9], name, str(number)]))
    found.sort(key=lambda item: item[0])
    return [row for _, row in found], {"imu": imu_count, "gps": len(found) - imu_count}


# ---- PDF ----------------------------------------------------------------------

_COLOURS = {"Clean": "#257de0", "Dusty": "#f47230", "Damaged": "#00b894", "Uncertain": "#8a8a8a"}

_CSS = """
@page{size:A4;margin:17mm 16mm 18mm;
 @bottom-left{content:"SUPRA inspection report";font:8.5pt "Segoe UI",sans-serif;color:#666}
 @bottom-right{content:counter(page) " / " counter(pages);font:8.5pt "Segoe UI",sans-serif;color:#666}}
*{box-sizing:border-box}
body{font:10pt/1.5 "Segoe UI",sans-serif;color:#191919;margin:0;-webkit-print-color-adjust:exact}
h1{font-size:23pt;line-height:1.15;margin:0 0 4pt;font-weight:600}
h2{font-size:15pt;margin:20pt 0 6pt;font-weight:600;break-after:avoid}
h3{font-size:11pt;margin:12pt 0 4pt;font-weight:600;break-after:avoid}
p{margin:0 0 7pt}ul{margin:0 0 8pt;padding-left:15pt}li{margin-bottom:3.5pt}
.sub{color:#555;margin-bottom:14pt}
.kp{display:grid;grid-template-columns:repeat(4,1fr);border-top:1.5pt solid #191919;
 border-bottom:.75pt solid #ccc;margin:10pt 0 12pt;break-inside:avoid}
.kp div{padding:7pt 8pt 8pt 0}.kp span{display:block;color:#555;font-size:8.5pt;line-height:1.35}
.kp b{font-size:19pt;font-weight:600;display:block;line-height:1.3}
table{border-collapse:collapse;width:100%;margin:5pt 0 10pt;font-size:9pt}
th{text-align:left;border-bottom:1pt solid #191919;padding:3.5pt 8pt 3.5pt 0;font-weight:600}
td{border-bottom:.5pt solid #ddd;padding:4pt 8pt 4pt 0;vertical-align:top;overflow-wrap:anywhere}
td:first-child{min-width:30mm}
tr{break-inside:avoid}thead{display:table-header-group}
.card{display:grid;grid-template-columns:68mm 1fr;gap:7mm;break-inside:avoid;
 border-top:.75pt solid #ccc;padding:9pt 0 11pt}
.card img{width:68mm;display:block}.card h3{margin:0 0 5pt;overflow-wrap:anywhere}
dl{display:grid;grid-template-columns:31mm 1fr;gap:3pt 4mm;margin:0;font-size:9pt}
dt{color:#555}dd{margin:0;overflow-wrap:anywhere}
.key{display:inline-block;width:8pt;height:8pt;border-radius:2pt;margin-right:4pt}
.leg{display:flex;gap:14pt;font-size:9pt;margin:2pt 0 4pt}
svg{width:100%;display:block;font-family:"Segoe UI",sans-serif}
.fig{break-inside:avoid;margin:6pt 0 12pt}
code{font:8.5pt Consolas,monospace;overflow-wrap:anywhere}
"""


def _text(value: Any, missing: str = "Unavailable") -> str:
    return escape(str(value)) if value not in (None, "") else missing


def _plural(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    """Cells must already be escaped HTML."""
    head = "".join(f"<th>{cell}</th>" for cell in header)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _key(name: str) -> str:
    return f'<i class="key" style="background:{_COLOURS.get(name, "#8a8a8a")}"></i>'


def _svg_text(
    x: float,
    y: float,
    text: str,
    *,
    anchor: str = "start",
    colour: str = "#191919",
    size: int = 12,
    weight: int = 400,
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" fill="{colour}" '
        f'font-size="{size}" font-weight="{weight}">{escape(text)}</text>'
    )


def _distribution_chart(records: Sequence[InspectionRecord]) -> str:
    series = [
        ("Model prediction", [r.predicted_class for r in records if r.predicted_class]),
        ("Human label", [r.human_verified_label for r in records if r.human_verified_label]),
    ]
    series = [(name, values) for name, values in series if values]
    if not series:
        return ""
    present = [name for name in _COLOURS if any(name in values for _, values in series)]
    parts = []
    top, left, width = 4, 160, 470
    for series_name, values in series:
        parts.append(_svg_text(left - 10, top + 19, series_name, anchor="end"))
        x = float(left)
        for category in present:
            count = values.count(category)
            if not count:
                continue
            span = width * count / len(values)
            parts.append(
                f'<rect x="{x:.1f}" y="{top}" width="{max(span - 2, 1):.1f}" height="28" rx="4" '
                f'fill="{_COLOURS[category]}"/>'
            )
            label = f"{count} of {len(values)}"
            if span > 8 * len(label):
                colour = "#ffffff" if category == "Clean" else "#191919"
                parts.append(_svg_text(x + 10, top + 19, label, colour=colour, weight=600))
            x += span
        top += 42
    legend = "".join(f"<span>{_key(name)}{name}</span>" for name in present)
    return (
        f'<div class="fig"><h3>Panel condition</h3><div class="leg">{legend}</div>'
        f'<svg viewBox="0 0 640 {top - 8}">{"".join(parts)}</svg></div>'
    )


def _score_chart(records: Sequence[InspectionRecord]) -> str:
    scored = [(r.dusty_score_pct, r) for r in records if r.dusty_score_pct is not None]
    if not scored or len(scored) > CHART_MAX_ROWS:
        return ""
    scored.sort(key=lambda item: item[0], reverse=True)
    left, width = 190, 390
    bottom = 8 + 26 * len(scored)
    parts = []
    for tick in (0, 25, 50, 75, 100):
        x = left + width * tick / 100
        parts.append(f'<line x1="{x}" x2="{x}" y1="4" y2="{bottom}" stroke="#e4e4e4"/>')
        parts.append(
            _svg_text(x, bottom + 16, f"{tick}%", anchor="middle", colour="#666666", size=11)
        )
    top = 8
    for score, record in scored:
        name = record.panel_id or record.inspection_id
        name = name if len(name) <= 25 else f"…{name[-24:]}"
        length = max(width * score / 100, 3)
        parts.append(_svg_text(left - 10, top + 13, name, anchor="end", size=11))
        parts.append(
            f'<rect x="{left}" y="{top}" width="{length:.1f}" height="16" rx="3" fill="#257de0"/>'
        )
        parts.append(_svg_text(left + length + 6, top + 13, f"{score:.2f}%", size=11, weight=600))
        top += 26
    return (
        '<div class="fig"><h3>Model’s dusty score for each inspection</h3>'
        f'<svg viewBox="0 0 640 {bottom + 22}">{"".join(parts)}</svg></div>'
    )


def resolve_image(
    repo_root: Path,
    record: InspectionRecord,
    *,
    runtime_data_dir: Optional[Path] = None,
) -> Optional[Path]:
    """The source image, only if it is still byte for byte the one that was inspected."""
    if not record.image_path or not record.image_sha256:
        return None
    recorded_path = Path(record.image_path)
    if recorded_path.is_absolute():
        candidates = [recorded_path]
    else:
        candidates = [repo_root / recorded_path]
        if runtime_data_dir is not None:
            candidates.insert(0, runtime_data_dir / recorded_path)
            if recorded_path.parts[:1] == ("data",):
                candidates.append(runtime_data_dir.parent / recorded_path)
    for path in candidates:
        try:
            if hashlib.sha256(path.read_bytes()).hexdigest() == record.image_sha256:
                return path
        except OSError:
            continue
    return None


def _embedded_image(
    repo_root: Path,
    record: InspectionRecord,
    runtime_data_dir: Optional[Path] = None,
) -> str:
    import cv2
    import numpy as np

    path = resolve_image(repo_root, record, runtime_data_dir=runtime_data_dir)
    image = None
    if path is not None:
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return "<p>Source image unavailable.</p>"
    height, width = image.shape[:2]
    if width > 720:
        size = (720, max(1, round(height * 720 / width)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return "<p>Source image unavailable.</p>"
    encoded = base64.b64encode(data.tobytes()).decode("ascii")
    return f'<img alt="" src="data:image/jpeg;base64,{encoded}">'


def _condition(record: InspectionRecord) -> Optional[str]:
    """A person's label outranks the model's."""
    return record.human_verified_label or record.predicted_class


def _needs_check(record: InspectionRecord) -> bool:
    return _damage_reported(record) or record.predicted_class == "Damaged"


def _recommendation(record: InspectionRecord) -> str:
    actions = []
    if _condition(record) == "Dusty":
        actions.append("Clean the panel.")
        if record.human_verified_label and record.predicted_class == "Clean":
            actions.append("The model missed this soiling.")
    elif record.human_verified_label == "Clean":
        actions.append("No cleaning needed.")
    elif record.predicted_class == "Clean":
        actions.append("Have a person confirm it: the model can miss light dust.")
    elif record.predicted_class != "Damaged":
        actions.append("Inspect again, with one panel filling the picture.")
    if _needs_check(record):
        actions.append("Check the panel physically for damage.")
    return " ".join(actions)


def _result(record: InspectionRecord) -> str:
    if not record.predicted_class:
        return f"Unavailable ({escape(record.inspection_status.lower())})"
    text = f"{_key(record.predicted_class)}<b>{escape(record.predicted_class)}</b>"
    if record.confidence_pct is not None:
        text += f", {record.confidence_pct:.2f}% confidence"
    if record.predicted_class == "Uncertain" and record.model_class_label:
        text += f" (leans {escape(record.model_class_label)})"
    return text


def _position(record: InspectionRecord) -> str:
    values = (record.position_x_m, record.position_y_m, record.position_z_m)
    if None in values:
        return "Unavailable"
    x, y, z = (f"{value:.3f}" for value in values)
    return (
        f"Marker {record.aruco_marker_id} at x {x}, y {y}, z {z} m from the camera "
        f"({_text(record.pose_validity).lower()})"
    )


def _card(
    repo_root: Path,
    record: InspectionRecord,
    runtime_data_dir: Optional[Path] = None,
) -> str:
    facts = [
        ("Model prediction", _result(record)),
        ("Human label", _text(record.human_verified_label, "Not checked by a person")),
        ("Possible damage", _text(record.possible_physical_defect_visual_review, "None reported")),
        ("Notes", _text(record.observations, "None")),
        ("Marker position", _position(record)),
        (
            "Inspected",
            f"{record.inspection_timestamp_ist} IST, {escape(record.inspection_status.lower())}",
        ),
        ("Record", f"{escape(record.inspection_id)}, frame {_text(record.frame_number)}"),
        ("Image SHA-256", f"<code>{_text((record.image_sha256 or '')[:16])}…</code>"),
    ]
    title = f"Panel {escape(record.panel_id)}" if record.panel_id else "Panel not identified"
    details = "".join(f"<dt>{name}</dt><dd>{value}</dd>" for name, value in facts)
    return (
        f'<section class="card"><div>{_embedded_image(repo_root, record, runtime_data_dir)}</div>'
        f"<div><h3>{title}</h3><dl>{details}</dl></div></section>"
    )


def _summary_html(records: Sequence[InspectionRecord], stats: InspectionStatistics) -> str:
    dusty = sum(_condition(r) == "Dusty" for r in records)
    checks = sum(map(_needs_check, records))
    sentences = [
        f"{_plural(stats.total, 'inspection was', 'inspections were')} saved from the live camera, "
        f"covering {_plural(stats.identified_panels, 'identified panel', 'identified panels')}.",
        f"<b>{_plural(dusty, 'inspection shows', 'inspections show')} a panel that needs "
        "cleaning.</b>",
    ]
    if checks:
        sentences.append(
            f"<b>{_plural(checks, 'inspection reports', 'inspections report')} possible damage</b> "
            "that needs a physical check."
        )
    if stats.uncertain:
        sentences.append(
            f"The model was uncertain in {_plural(stats.uncertain, 'case', 'cases')}."
        )
    if stats.labelled:
        sentences.append(
            f"A person also labelled {stats.labelled}, and the model agreed with "
            f"{stats.labelled_correct}."
        )
    else:
        sentences.append("No inspection has a human label, so these are model results only.")
    agreement = f"{stats.labelled_correct} of {stats.labelled}" if stats.labelled else "—"
    tiles = [
        (stats.total, "inspections"),
        (dusty, "dusty (human label first, otherwise the model)"),
        (checks, "need a physical check"),
        (agreement, "model results match the human label" if stats.labelled else "no human labels"),
    ]
    tile_html = "".join(f"<div><b>{value}</b><span>{label}</span></div>" for value, label in tiles)
    return f'<p>{" ".join(sentences)}</p><div class="kp">{tile_html}</div>'


def _method_html(records: Sequence[InspectionRecord], threshold: str) -> str:
    models = sorted(
        {
            (r.model_name, r.model_checkpoint or "", r.model_checkpoint_sha256 or "")
            for r in records
            if r.model_name
        }
    )
    model_html = "<br>".join(
        f"{escape(name)}<br><code>{_text(Path(path).name)}</code><br>SHA-256 <code>{_text(sha)}</code>"
        for name, path, sha in models
    )
    damage = (
        "The three-class model has a Damaged category."
        if _has_damage_model(records)
        else "There is no Damaged category. Possible damage is only what the operator reported."
    )
    return _table(
        ["Step", "What was used"],
        [
            ["Image", "One frame from the live phone camera for each inspection, stored unchanged."],
            ["Preprocessing", "The model’s own preparation of the frame, as for live results."],
            ["Model", model_html or "No trained model was running."],
            [
                "Categories",
                "Clean or Dusty, where Dusty means any soiling. Below the decision threshold "
                f"({threshold}) the result is Uncertain. {damage}",
            ],
            ["Human label", "Clean or Dusty, entered by the operator when saving."],
            [
                "Marker position",
                "Measured from an ArUco marker in the same frame, when one is in view.",
            ],
        ],
    )


def _statistics_html(records: Sequence[InspectionRecord], stats: InspectionStatistics) -> str:
    def share(count: Optional[int]) -> str:
        if count is None:
            return "Unavailable, no such class in the model"
        return f"{count} of {stats.total} ({100 * count / stats.total:.2f}%)"

    def human(name: str) -> str:
        return str(sum(r.human_verified_label == name for r in records))

    distribution = _table(
        ["Category", "Model prediction", "Human label"],
        [
            ["Clean", share(stats.clean), human("Clean")],
            ["Dusty", share(stats.dusty), human("Dusty")],
            [
                "Damaged",
                share(stats.damaged),
                f"{stats.possible_damage_reported} reported, not confirmed",
            ],
            ["Uncertain", share(stats.uncertain), "Not applicable"],
            ["No prediction", share(stats.no_prediction), "Not applicable"],
        ],
    )
    average = stats.average_confidence_pct
    confidence = "unavailable" if average is None else f"{average:.2f}%"
    scores = performance(records)
    if scores:
        cells = ["Unavailable" if v is None else f"{100 * v:.2f}%" for v in scores.values()]
        performance_html = (
            _table(["Labelled inspections", *scores], [[str(stats.labelled), *cells]])
            + "<p>An uncertain model result counts as not correct. A small number of labelled "
            "inspections does not measure general accuracy.</p>"
        )
    else:
        performance_html = (
            "<p>Unavailable. Accuracy, precision, recall and F1-score need human labels.</p>"
        )
    return (
        f"{distribution}<p>Average model confidence: {confidence}. "
        f"Failed or incomplete inspections: {stats.not_completed}.</p>{_score_chart(records)}"
        f"<h3>Model performance against human labels</h3>{performance_html}"
    )


def _status_html(
    records: Sequence[InspectionRecord],
    stats: InspectionStatistics,
    telemetry: Dict[str, int],
    threshold: str,
) -> str:
    def tally(name: str) -> str:
        values = [getattr(r, name) or "Unavailable" for r in records]
        return ", ".join(f"{escape(v)}: {values.count(v)}" for v in sorted(set(values)))

    return _table(
        ["Component", "State when saved", "Data"],
        [
            ["Camera", tally("camera_status"), "One stored frame for each inspection"],
            [
                "Model",
                f"{stats.total - stats.no_prediction} of {stats.total} inspections have a result",
                f"Decision threshold: {threshold}",
            ],
            ["IMU", tally("imu_status"), f"{telemetry['imu']:,} packets in the telemetry file"],
            ["GPS", tally("gps_status"), f"{telemetry['gps']:,} positions in the telemetry file"],
            [
                "Marker position",
                tally("pose_validity"),
                "Relative to the camera, not a position on the map",
            ],
        ],
    )


def _build_html(
    repo_root: Path,
    records: Sequence[InspectionRecord],
    telemetry: Dict[str, int],
    generated_at: datetime,
    runtime_data_dir: Optional[Path] = None,
) -> str:
    stats = statistics(records)
    times = [r.inspection_timestamp_ist for r in records]
    thresholds = sorted({r.decision_threshold_pct for r in records if r.decision_threshold_pct})
    threshold = ", ".join(f"{value:g}%" for value in thresholds) or "unavailable"
    cards = "".join(_card(repo_root, record, runtime_data_dir) for record in records)
    findings = _table(
        ["Panel", "Condition", "Recommended action"],
        [
            [
                escape(r.panel_id or r.inspection_id),
                _text(_condition(r)),
                escape(_recommendation(r)),
            ]
            for r in records
        ],
    )
    dusty = sum(_condition(r) == "Dusty" for r in records)
    checks = sum(map(_needs_check, records))
    conclusion = (
        f"Inspections showing a panel that needs cleaning: {dusty} of {stats.total}. "
        f"Inspections calling for a physical check: {checks} of {stats.total}."
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>SUPRA Solar Panel Inspection Report</title><style>{_CSS}</style></head><body>
<h1>Solar Panel Inspection Report</h1>
<p class="sub">SUPRA: Solar UAV for Precision Recognition and Analysis<br>
Inspected {min(times)} to {max(times)} IST. Generated {format_ist(generated_at)} IST.</p>
<h2>A. Executive summary</h2>{_summary_html(records, stats)}{_distribution_chart(records)}
<h2>B. Inspection methodology</h2>{_method_html(records, threshold)}
<h2>C. Individual panel results</h2>{cards}
<h2>D. Statistical analysis</h2>{_statistics_html(records, stats)}
<h2>E. Technical system status</h2>{_status_html(records, stats, telemetry, threshold)}
<p>The telemetry file holds the sensor readings within 30 seconds of each inspection. It contains
exact GPS coordinates if any were recorded, so take care before sharing it.</p>
<h2>F. Findings and recommendations</h2>{findings}
<h3>Limitations</h3><ul>
<li>The model can miss light dust while reporting high confidence.</li>
<li>A result only means something when one panel fills the picture. The model can answer clean or
dusty even when no panel is in view.</li>
<li>Possible damage is an observation, not a confirmed fault. No electrical test was made.</li></ul>
<h2>G. Conclusion</h2><p>{conclusion} Where no person has labelled a panel, treat the model’s
result as a first screen and not as a final decision.</p>
<h3>Source data</h3><p>Each result traces to its stored frame by inspection ID and SHA-256 in
<code>{RECORDS_CSV}</code>. Totals are in <code>{SUMMARY_CSV}</code> and sensor readings in
<code>{TELEMETRY_CSV}</code>.</p></body></html>"""


def find_pdf_browser() -> Optional[Path]:
    configured = os.environ.get("SUPRA_PDF_BROWSER", "").strip()
    if configured:
        browser = Path(configured).expanduser()
        if browser.is_file():
            return browser
        found = shutil.which(configured)
        if found:
            return Path(found)
        logger.warning("Configured SUPRA_PDF_BROWSER was not found: %s", configured)
    for variable in ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData"):
        base = os.environ.get(variable)
        if not base:
            continue
        for relative in (
            "Microsoft/Edge/Application/msedge.exe",
            "Google/Chrome/Application/chrome.exe",
        ):
            candidate = Path(base) / relative
            if candidate.is_file():
                return candidate
    for name in ("msedge", "google-chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def _print_pdf(html: str, target: Path) -> None:
    browser = find_pdf_browser()
    if browser is None:
        raise RuntimeError("Microsoft Edge or Chrome was not found, so no PDF could be made.")
    # A separate profile keeps this away from the user's own browser windows.
    with tempfile.TemporaryDirectory(prefix="supra_pdf_", ignore_cleanup_errors=True) as temp:
        page = Path(temp) / "report.html"
        page.write_text(html, encoding="utf-8")
        output = Path(temp) / "report.pdf"
        subprocess.run(
            [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--no-first-run",
                f"--user-data-dir={Path(temp) / 'profile'}",
                "--no-pdf-header-footer",
                f"--print-to-pdf={output}",
                page.as_uri(),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=PDF_TIMEOUT_S,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if not output.is_file() or not output.read_bytes().startswith(b"%PDF"):
            raise RuntimeError("The browser did not produce a PDF.")
        shutil.copyfile(output, target)


def write_report(
    folder: Path,
    *,
    repo_root: Path,
    runtime_data_dir: Optional[Path] = None,
    records: Sequence[InspectionRecord],
    times: Sequence[datetime],
    generated_at: datetime,
) -> Optional[str]:
    """Write all report files. Returns why the PDF is missing, or None if it was made."""
    _write_csv(folder / RECORDS_CSV, RECORD_COLUMNS, map(_record_row, records))
    rows, counts = _telemetry_rows(repo_root, times, runtime_data_dir)
    _write_csv(folder / TELEMETRY_CSV, TELEMETRY_COLUMNS, rows)
    pdf_error = None
    try:
        _print_pdf(
            _build_html(repo_root, records, counts, generated_at, runtime_data_dir),
            folder / REPORT_PDF,
        )
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        logger.exception("Could not create the PDF for %s", folder.name)
        pdf_error = str(exc) or type(exc).__name__
    # Last, because its presence marks the report as finished.
    _write_csv(
        folder / SUMMARY_CSV,
        ["metric", "value", "unit", "basis", "note"],
        _summary_rows(records, counts),
    )
    return pdf_error
