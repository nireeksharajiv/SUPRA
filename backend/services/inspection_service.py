"""Stores inspections taken from the live pipeline and lists them with their reports.

Layout below data/logs/inspections (ignored by Git):
  records/<inspection_id>/  record.json and the exact frame that was classified
  <report_id>/              the PDF and CSV files of one report, never changed afterwards
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

from backend.schemas import (
    InspectionCreateRequest,
    InspectionHistoryResponse,
    InspectionRecord,
    InspectionReportFile,
    InspectionReportSummary,
)
from backend.services import inspection_report as report

logger = logging.getLogger("supra.backend.inspections")

OPERATOR_SOURCE = "Operator, entered on the dashboard"
# The model calls any soiling "dirty"; the inspection category for it is Dusty.
CATEGORY_NAMES = {"clean": "Clean", "dirty": "Dusty", "dusty": "Dusty", "damaged": "Damaged"}
MODEL_NAMES = {
    "binary": "SolNet binary classifier (MobileNetV3-Small)",
    "3class": report.THREE_CLASS_MODEL,
}
_REPORT_ID = re.compile(r"\d{8}_\d{6}")


class InspectionError(Exception):
    """An inspection request that cannot be fulfilled."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class InspectionService:
    def __init__(
        self,
        *,
        repo_root: Path,
        runtime_data_dir: Optional[Path] = None,
        pipeline: Any,
        imu_service: Any,
        gps_state: Any,
    ) -> None:
        self._repo_root = Path(repo_root)
        self._runtime_data_dir = (
            Path(runtime_data_dir) if runtime_data_dir is not None else self._repo_root / "data"
        )
        self._root = self._runtime_data_dir / "logs" / "inspections"
        self._records_dir = self._root / "records"
        self._pipeline = pipeline
        self._imu_service = imu_service
        self._gps_state = gps_state
        self._save_lock = threading.Lock()
        self._report_lock = threading.Lock()

    # ---- saving -------------------------------------------------------------

    def save_current_view(self, request: InspectionCreateRequest) -> InspectionRecord:
        with self._save_lock:
            capture = self._pipeline.capture_inspection()
            now = datetime.now(timezone.utc)
            folder = self._new_record_folder(now)
            image = folder / "image.jpg"
            image.write_bytes(capture["jpeg"])
            record = self._build_record(folder.name, now, image, capture, request)
            payload = {
                "saved_at_utc": now.isoformat(),
                "record": record.model_dump(exclude={"report_id"}),
                "markers": [item.model_dump() for item in capture["detections"]],
                "poses": [item.model_dump() for item in capture["poses"]],
            }
            # Written last: a folder without record.json is not an inspection.
            (folder / "record.json").write_text(
                json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        logger.info("Saved inspection %s", record.inspection_id)
        return record

    def _new_record_folder(self, now: datetime) -> Path:
        stamp = now.astimezone(report.IST).strftime("%Y%m%d-%H%M%S")
        for suffix in ("", *(f"-{n}" for n in range(2, 100))):
            folder = self._records_dir / f"SUPRA-{stamp}{suffix}"
            try:
                folder.mkdir(parents=True, exist_ok=False)
                return folder
            except FileExistsError:
                continue
        raise InspectionError(503, "Too many inspections saved in the same second.")

    def _build_record(
        self,
        inspection_id: str,
        now: datetime,
        image: Path,
        capture: Dict[str, Any],
        request: InspectionCreateRequest,
    ) -> InspectionRecord:
        stamp = report.format_ist(now)
        fields: Dict[str, Any] = {
            "inspection_id": inspection_id,
            "inspection_timestamp_ist": stamp,
            "source_type": "Live camera",
            "image_filename": image.name,
            "image_path": _stored_image_path(image, self._repo_root, self._runtime_data_dir),
            "image_sha256": hashlib.sha256(capture["jpeg"]).hexdigest(),
            "image_capture_time": stamp,
            "panel_id": request.panel_id or None,
            "camera_status": "Connected",
            "frame_number": capture["frame_seq"],
            "observations": request.notes or None,
            "possible_physical_defect_visual_review": (
                report.OPERATOR_DAMAGE if request.possible_damage else None
            ),
        }
        if request.notes or request.possible_damage:
            fields["observation_source"] = OPERATOR_SOURCE
        fields.update(self._model_fields(capture))
        fields.update(self._pose_fields(capture))
        if request.human_label:
            fields["human_verified_label"] = request.human_label
            fields["human_label_source"] = OPERATOR_SOURCE
            if fields.get("predicted_class"):
                matches = fields["predicted_class"] == request.human_label
                fields["prediction_matches_label"] = "Yes" if matches else "No"
        fields["imu_status"] = (
            "Connected" if self._imu_service.get_status().connected else "Disconnected"
        )
        gps = self._gps_state.get_gps_status()
        if gps.get("is_fresh"):
            fields["gps_status"] = "Current position"
        else:
            fields["gps_status"] = "Old position" if gps.get("latest") else "No position"
        return InspectionRecord(**fields)

    @staticmethod
    def _model_fields(capture: Dict[str, Any]) -> Dict[str, Any]:
        prediction = capture["prediction"]
        if prediction is None:
            # Without a trained model there is nothing to report yet, which is not a failure.
            return {"inspection_status": "Failed" if capture["ml_error"] else "Pending"}
        probabilities = prediction.get("probabilities") or {}
        raw = str(prediction.get("raw_prediction") or "").lower()
        classified = prediction.get("status") == "classified"
        return {
            "inspection_status": "Completed",
            "predicted_class": CATEGORY_NAMES.get(raw, raw) if classified else "Uncertain",
            "model_class_label": raw or None,
            "confidence_pct": prediction.get("confidence"),
            "dusty_score_pct": probabilities.get("dirty", probabilities.get("dusty")),
            "clean_score_pct": probabilities.get("clean"),
            "decision_threshold_pct": prediction.get("confidence_threshold"),
            "model_name": MODEL_NAMES.get(capture["ml_mode"], capture["ml_mode"]),
            "model_checkpoint": capture["model_path"],
            "model_checkpoint_sha256": capture["model_sha256"],
        }

    @staticmethod
    def _pose_fields(capture: Dict[str, Any]) -> Dict[str, Any]:
        valid = [p for p in capture["poses"] if p.valid and p.tvec_m is not None]
        if valid:
            # With several markers in view, record the one that fits the image best.
            best = min(
                valid,
                key=lambda p: (
                    p.reprojection_rms_px if p.reprojection_rms_px is not None else float("inf")
                ),
            )
            x, y, z = best.tvec_m
            return {
                "aruco_marker_id": best.marker_id,
                "position_x_m": x,
                "position_y_m": y,
                "position_z_m": z,
                "pose_validity": "Validated" if best.calibration_accepted else "Provisional",
            }
        markers = capture["detections"]
        return {
            "aruco_marker_id": markers[0].marker_id if markers else None,
            "pose_validity": "Unavailable",
        }

    # ---- reading ------------------------------------------------------------

    def _saved_records(self) -> List[Tuple[InspectionRecord, datetime]]:
        found = []
        for path in self._records_dir.glob("*/record.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                found.append(
                    (
                        InspectionRecord(**payload["record"]),
                        datetime.fromisoformat(payload["saved_at_utc"]),
                    )
                )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                logger.warning("Skipping unreadable inspection %s: %s", path.parent.name, exc)
        return sorted(found, key=lambda item: item[1])

    def _report_folders(self) -> List[Path]:
        if not self._root.is_dir():
            return []
        # The summary is written last, so its presence marks a finished report.
        return sorted(
            (
                folder
                for folder in self._root.iterdir()
                if _REPORT_ID.fullmatch(folder.name) and (folder / report.SUMMARY_CSV).is_file()
            ),
            key=lambda folder: folder.name,
            reverse=True,
        )

    @staticmethod
    def _reported_records(folder: Path) -> List[InspectionRecord]:
        try:
            with (folder / report.RECORDS_CSV).open(encoding="utf-8-sig", newline="") as handle:
                return [
                    InspectionRecord(
                        **{k: v for k, v in row.items() if k and v not in ("", None)},
                        report_id=folder.name,
                    )
                    for row in csv.DictReader(handle)
                ]
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("Skipping unreadable report records in %s: %s", folder.name, exc)
            return []

    @staticmethod
    def _report_summary(folder: Path, count: int) -> InspectionReportSummary:
        files = [
            InspectionReportFile(name=name, size_bytes=(folder / name).stat().st_size)
            for name in report.REPORT_FILES
            if (folder / name).is_file()
        ]
        return InspectionReportSummary(
            report_id=folder.name, inspection_count=count, files=files
        )

    def history(self) -> InspectionHistoryResponse:
        records: Dict[str, InspectionRecord] = {}
        reports = []
        for folder in self._report_folders():
            rows = self._reported_records(folder)
            reports.append(self._report_summary(folder, len(rows)))
            for row in rows:
                records.setdefault(row.inspection_id, row)
        pending = 0
        for record, _ in self._saved_records():
            known = records.get(record.inspection_id)
            record.report_id = known.report_id if known else None
            pending += known is None
            records[record.inspection_id] = record
        ordered = sorted(
            records.values(),
            key=lambda r: (r.inspection_timestamp_ist, r.inspection_id),
            reverse=True,
        )
        return InspectionHistoryResponse(
            inspections=ordered,
            statistics=report.statistics(ordered),
            reports=reports,
            not_yet_reported=pending,
            report_in_progress=self._report_lock.locked(),
        )

    def image_file(self, inspection_id: str) -> Path:
        record = next(
            (r for r in self.history().inspections if r.inspection_id == inspection_id), None
        )
        if record is None or not record.image_path:
            raise InspectionError(404, "No such inspection image.")
        path = report.resolve_image(
            self._repo_root, record, runtime_data_dir=self._runtime_data_dir
        )
        if path is None:
            raise InspectionError(404, "The image is missing or no longer matches its record.")
        return path

    def report_file(self, report_id: str, file_name: str) -> Path:
        # Both names are checked against fixed patterns, so no other file can be reached.
        if _REPORT_ID.fullmatch(report_id) and file_name in report.REPORT_FILES:
            path = self._root / report_id / file_name
            if path.is_file():
                return path
        raise InspectionError(404, "No such report file.")

    # ---- reports ------------------------------------------------------------

    def create_report(self) -> InspectionReportSummary:
        if not self._report_lock.acquire(blocking=False):
            raise InspectionError(409, "A report is already being created.")
        try:
            reported = {
                row.inspection_id
                for folder in self._report_folders()
                for row in self._reported_records(folder)
            }
            chosen = [
                item for item in self._saved_records() if item[0].inspection_id not in reported
            ]
            if not chosen:
                raise InspectionError(409, "There are no new inspections to report.")
            now = datetime.now(timezone.utc)
            folder = self._root / now.astimezone(report.IST).strftime("%Y%m%d_%H%M%S")
            try:
                folder.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                raise InspectionError(409, "A report was just created. Try again.") from None
            pdf_error = report.write_report(
                folder,
                repo_root=self._repo_root,
                runtime_data_dir=self._runtime_data_dir,
                records=[record for record, _ in chosen],
                times=[saved_at for _, saved_at in chosen],
                generated_at=now,
            )
            summary = self._report_summary(folder, len(chosen))
            summary.pdf_error = pdf_error
            logger.info("Created inspection report %s", folder.name)
            return summary
        finally:
            self._report_lock.release()


def _stored_image_path(image: Path, repo_root: Path, runtime_data_dir: Path) -> str:
    try:
        return image.relative_to(repo_root).as_posix()
    except ValueError:
        return image.relative_to(runtime_data_dir).as_posix()
