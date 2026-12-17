"""Tests for saved inspections, their history and the generated reports."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.main import create_app
from backend.schemas import InspectionRecord
from backend.services import inspection_report as report
from tests.test_backend_pipeline import (
    FakeStreamReader,
    _projected_pose_jpeg,
    _wait_until,
    _write_intrinsics,
)

IMU_HEADER = ["packet_sequence", "received_at_utc", *[f"c{n}" for n in range(18)]]
GPS_HEADER = [f"g{n}" for n in range(10)]


class FakeBinaryClassifier:
    """Stands in for the trained model and remembers the pictures it was given."""

    checkpoint_info = {"path": "C:/models/fake_best.pth", "sha256": "ab" * 32}
    dirty = 90.0
    fail = False

    def __init__(self, confidence_threshold: float = 0.7) -> None:
        self.threshold = confidence_threshold * 100

    def warmup(self) -> None:
        pass

    def classify_frame(self, frame) -> dict:
        if type(self).fail:
            raise RuntimeError("model broke")
        dirty = type(self).dirty
        best = max(dirty, 100 - dirty)
        raw = "dirty" if dirty >= 50 else "clean"
        sure = best >= self.threshold
        return {
            "predicted_class": raw if sure else None,
            "raw_prediction": raw,
            "confidence": best,
            "status": "classified" if sure else "uncertain",
            "probabilities": {"clean": 100 - dirty, "dirty": dirty},
            "dirty_probability": dirty,
            "confidence_threshold": self.threshold,
            "model_type": "solnet_binary",
            "inference_time_ms": 1.0,
        }


def _fake_print_pdf(html: str, target: Path) -> None:
    target.write_bytes(b"%PDF-1.4\n" + html.encode("utf-8"))


class TestInspections(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        config = self.root / "config" / "stream_config.json"
        config.parent.mkdir(parents=True)
        config.write_text(json.dumps({"stream_url": "http://127.0.0.1:8080/video"}), "utf-8")
        _write_intrinsics(self.root / "data" / "calibration" / "results", "run_pass")
        FakeBinaryClassifier.dirty = 90.0
        FakeBinaryClassifier.fail = False
        self.frames = [_projected_pose_jpeg(marker_id=2)]
        for target, value in (
            ("ml.inference.SolNetBinaryClassifier", FakeBinaryClassifier),
            ("backend.services.inspection_report._print_pdf", _fake_print_pdf),
        ):
            patcher = mock.patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.app = create_app(
            repo_root=self.root,
            reader_factory=lambda url, **kw: FakeStreamReader(url, frames=self.frames, **kw),
            gps_host="127.0.0.1",
            gps_port=0,
        )
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        self.inspections = self.root / "data" / "logs" / "inspections"

    def start(self, **overrides) -> None:
        body = {"calibration_run_id": "run_pass", "marker_size_m": 0.095, "ml_mode": "binary"}
        body.update(overrides)
        response = self.client.post("/api/pipeline/start", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(
            _wait_until(
                lambda: self.client.get("/api/pipeline/status").json()["detection"][
                    "frames_processed"
                ]
                > 2
            )
        )

    def save(self, **body) -> dict:
        response = self.client.post("/api/inspections", json=body)
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def history(self) -> dict:
        response = self.client.get("/api/inspections")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def report_rows(self, report_id: str, name: str) -> list[dict]:
        response = self.client.get(f"/api/inspections/reports/{report_id}/{name}")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.content.startswith(b"\xef\xbb\xbf"))
        return list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))

    # ---- saving ----

    def test_empty_history(self) -> None:
        body = self.history()
        self.assertEqual(body["inspections"], [])
        self.assertEqual(body["statistics"]["total"], 0)
        self.assertIsNone(body["statistics"]["average_confidence_pct"])
        self.assertEqual(body["reports"], [])

    def test_saving_needs_a_running_session(self) -> None:
        response = self.client.post("/api/inspections", json={})
        self.assertEqual(response.status_code, 409)
        self.assertFalse(self.inspections.exists())

    def test_saving_needs_a_live_picture(self) -> None:
        self.start()
        with mock.patch("tools.aruco_live.is_fresh", return_value=False):
            response = self.client.post("/api/inspections", json={})
        self.assertEqual(response.status_code, 503)
        self.assertFalse(self.inspections.exists())

    def test_saved_record_belongs_to_the_stored_frame(self) -> None:
        self.start()
        record = self.save(panel_id=" P-1 ", human_label="Clean", notes="streaks")
        self.assertEqual(record["panel_id"], "P-1")
        self.assertEqual(record["predicted_class"], "Dusty")
        self.assertEqual(record["model_class_label"], "dirty")
        self.assertEqual(record["confidence_pct"], 90.0)
        self.assertEqual(record["prediction_matches_label"], "No")
        self.assertEqual(record["model_checkpoint_sha256"], "ab" * 32)
        self.assertEqual(record["inspection_status"], "Completed")
        self.assertEqual(record["imu_status"], "Disconnected")
        self.assertEqual(record["gps_status"], "No position")
        self.assertEqual(record["aruco_marker_id"], 2)
        self.assertEqual(record["pose_validity"], "Validated")
        self.assertAlmostEqual(record["position_z_m"], 0.65, delta=0.02)

        stored = self.inspections / "records" / record["inspection_id"] / "image.jpg"
        self.assertEqual(stored.read_bytes(), self.frames[0])
        self.assertEqual(record["image_sha256"], hashlib.sha256(self.frames[0]).hexdigest())
        image = self.client.get(f"/api/inspections/{record['inspection_id']}/image")
        self.assertEqual(image.content, self.frames[0])

    def test_runtime_data_directory_persists_images_reports_and_downloads(self) -> None:
        runtime_temp = tempfile.TemporaryDirectory()
        self.addCleanup(runtime_temp.cleanup)
        runtime_dir = Path(runtime_temp.name)
        app = create_app(
            repo_root=self.root,
            runtime_data_dir=runtime_dir,
            calibration_results_dir=self.root / "data" / "calibration" / "results",
            reader_factory=lambda url, **kw: FakeStreamReader(url, frames=self.frames, **kw),
            gps_host="127.0.0.1",
            gps_port=0,
        )
        with TestClient(app) as client:
            started = client.post(
                "/api/pipeline/start",
                json={"calibration_run_id": "run_pass", "ml_mode": "none"},
            )
            self.assertEqual(started.status_code, 200, started.text)
            self.assertTrue(
                _wait_until(
                    lambda: client.get("/api/pipeline/status").json()["detection"][
                        "frames_processed"
                    ]
                    > 2
                )
            )

            saved = client.post("/api/inspections", json={})
            self.assertEqual(saved.status_code, 201, saved.text)
            record = saved.json()
            image_path = (
                runtime_dir / record["image_path"]
            )
            self.assertEqual(image_path.read_bytes(), self.frames[0])
            self.assertEqual(
                client.get(f"/api/inspections/{record['inspection_id']}/image").content,
                self.frames[0],
            )

            created = client.post("/api/inspections/reports")
            self.assertEqual(created.status_code, 201, created.text)
            report_id = created.json()["report_id"]
            records_path = (
                runtime_dir
                / "logs"
                / "inspections"
                / report_id
                / report.RECORDS_CSV
            )
            self.assertTrue(records_path.is_file())
            downloaded = client.get(
                f"/api/inspections/reports/{report_id}/{report.RECORDS_CSV}"
            )
            self.assertEqual(downloaded.status_code, 200)
            self.assertIn(record["inspection_id"], downloaded.text)

    def test_changed_image_is_not_served(self) -> None:
        self.start()
        record = self.save()
        stored = self.inspections / "records" / record["inspection_id"] / "image.jpg"
        stored.write_bytes(b"something else")
        image = self.client.get(f"/api/inspections/{record['inspection_id']}/image")
        self.assertEqual(image.status_code, 404)

    def test_two_saves_never_share_a_folder(self) -> None:
        self.start()
        ids = {self.save()["inspection_id"] for _ in range(3)}
        self.assertEqual(len(ids), 3)

    def test_uncertain_result_is_not_turned_into_a_class(self) -> None:
        FakeBinaryClassifier.dirty = 55.0
        self.start()
        self.assertEqual(self.save()["predicted_class"], "Uncertain")

    def test_without_a_model_there_is_no_prediction(self) -> None:
        self.start(ml_mode="none")
        record = self.save()
        self.assertIsNone(record["predicted_class"])
        self.assertIsNone(record["confidence_pct"])
        self.assertEqual(record["inspection_status"], "Pending")

    def test_untrained_demo_output_is_never_stored(self) -> None:
        self.start()
        self.app.state.vision_pipeline._ml_mode = "demo"
        self.assertIsNone(self.save()["predicted_class"])
        self.app.state.vision_pipeline._ml_mode = "binary"
        self.app.state.vision_pipeline._ml_model_trained = False
        self.assertIsNone(self.save()["predicted_class"])

    def test_model_error_is_recorded_as_failed(self) -> None:
        self.start()
        FakeBinaryClassifier.fail = True
        record = self.save()
        self.assertEqual(record["inspection_status"], "Failed")
        self.assertIsNone(record["predicted_class"])

    def test_invalid_input_is_refused(self) -> None:
        for body in ({"human_label": "Damaged"}, {"panel_id": "x" * 65}, {"extra": 1}):
            self.assertEqual(self.client.post("/api/inspections", json=body).status_code, 422)

    # ---- reports ----

    def _write_logs(self, around: datetime) -> None:
        def write(path: Path, header: list[str], rows: list[list[str]]) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            text = "\n".join(",".join(row) for row in [header, *rows])
            path.write_text(text + "\n1,broken", "utf-8")

        near, far = around.isoformat(), (around - timedelta(minutes=5)).isoformat()
        values = ["0.11971009"] * 18
        logs = self.root / "data" / "logs"
        write(logs / "imu" / "imu_x.csv", IMU_HEADER, [["1", far, *values], ["2", near, *values]])
        gps = ["fix", "12.345678901", "77.5", "750", "0", "4", "", "1", near, "gps"]
        write(logs / "gps" / "gps_ws_x.csv", GPS_HEADER, [gps])

    def test_report_contents(self) -> None:
        self.start()
        self.save(panel_id="=1+1", human_label="Clean", notes="<b>dust</b>")
        self.save(panel_id="P-2", human_label="Dusty", possible_damage=True)
        self._write_logs(datetime.now(timezone.utc))
        response = self.client.post("/api/inspections/reports")
        self.assertEqual(response.status_code, 201, response.text)
        body = response.json()
        self.assertIsNone(body["pdf_error"])
        self.assertEqual(body["inspection_count"], 2)
        self.assertEqual({f["name"] for f in body["files"]}, set(report.REPORT_FILES))

        records = self.report_rows(body["report_id"], report.RECORDS_CSV)
        self.assertEqual([r["panel_id"] for r in records], ["'=1+1", "P-2"])
        self.assertEqual([r["predicted_class"] for r in records], ["Dusty", "Dusty"])

        summary = {
            (r["metric"], r["basis"]): r["value"]
            for r in self.report_rows(body["report_id"], report.SUMMARY_CSV)
        }
        self.assertEqual(summary["Dusty count", "Model prediction"], "2")
        self.assertEqual(summary["Damaged count", "Model prediction"], "")
        self.assertEqual(summary["Possible damage reported", "Operator observation"], "1")
        basis = "2 inspections with a human label and a model result"
        self.assertEqual(summary["Accuracy", basis], "50.0")
        self.assertEqual(summary["Recall (Dusty)", basis], "100.0")

        telemetry = self.report_rows(body["report_id"], report.TELEMETRY_CSV)
        self.assertEqual(sorted(r["record_type"] for r in telemetry), ["GPS", "IMU"])
        by_type = {r["record_type"]: r for r in telemetry}
        self.assertEqual(by_type["IMU"]["packet_sequence"], "2")
        self.assertEqual(by_type["IMU"]["source_row"], "3")
        self.assertEqual(by_type["IMU"]["accel_x_m_s2"], "0.11971009")
        self.assertEqual(by_type["GPS"]["gps_latitude_deg"], "12.345678901")
        self.assertEqual(by_type["GPS"]["gps_provider"], "gps")

        pdf = self.client.get(f"/api/inspections/reports/{body['report_id']}/{report.REPORT_PDF}")
        self.assertEqual(pdf.headers["content-type"], "application/pdf")
        self.assertIn(body["report_id"], pdf.headers["content-disposition"])
        page = pdf.content.decode("utf-8", "replace")
        self.assertIn("&lt;b&gt;dust&lt;/b&gt;", page)
        self.assertNotIn("<b>dust</b>", page)

    def test_report_covers_each_inspection_once_and_is_never_changed(self) -> None:
        self.start()
        self.assertEqual(self.client.post("/api/inspections/reports").status_code, 409)
        first = self.save(panel_id="P-1")
        report_id = self.client.post("/api/inspections/reports").json()["report_id"]
        folder = self.inspections / report_id
        before = {path.name: path.read_bytes() for path in folder.iterdir()}

        self.assertEqual(self.client.post("/api/inspections/reports").status_code, 409)
        second = self.save(panel_id="P-2")
        history = self.history()
        self.assertEqual(history["not_yet_reported"], 1)
        linked = {r["inspection_id"]: r["report_id"] for r in history["inspections"]}
        self.assertEqual(linked[first["inspection_id"]], report_id)
        self.assertIsNone(linked[second["inspection_id"]])
        self.assertEqual(history["statistics"]["total"], 2)
        self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, before)

    def test_missing_pdf_still_gives_the_csv_files(self) -> None:
        self.start()
        self.save()
        with mock.patch(
            "backend.services.inspection_report._print_pdf", side_effect=RuntimeError("no browser")
        ):
            body = self.client.post("/api/inspections/reports").json()
        self.assertEqual(body["pdf_error"], "no browser")
        self.assertNotIn(report.REPORT_PDF, {f["name"] for f in body["files"]})
        self.assertEqual(len(body["files"]), 3)

    def test_only_report_files_can_be_downloaded(self) -> None:
        self.start()
        record = self.save()
        report_id = self.client.post("/api/inspections/reports").json()["report_id"]
        secret = self.inspections / report_id / "secret.txt"
        secret.write_text("x", "utf-8")
        for path in (
            f"{report_id}/secret.txt",
            f"{report_id}/..%2Frecords",
            f"..%2F{report_id}/{report.RECORDS_CSV}",
            f"records/{record['inspection_id']}",
            f"20200101_000000/{report.RECORDS_CSV}",
        ):
            response = self.client.get(f"/api/inspections/reports/{path}")
            self.assertEqual(response.status_code, 404, path)

    def test_damaged_files_do_not_break_the_history(self) -> None:
        self.start()
        self.save()
        broken = self.inspections / "records" / "SUPRA-broken"
        broken.mkdir()
        (broken / "record.json").write_text("{not json", "utf-8")
        unfinished = self.inspections / "20260101_000000"
        unfinished.mkdir()
        history = self.history()
        self.assertEqual(len(history["inspections"]), 1)
        self.assertEqual(history["reports"], [])


class TestReportCalculations(unittest.TestCase):
    @staticmethod
    def record(predicted: str | None, label: str | None = None, **extra) -> InspectionRecord:
        return InspectionRecord(
            inspection_id="x",
            inspection_timestamp_ist="2026-12-16 15:00:00",
            predicted_class=predicted,
            human_verified_label=label,
            **extra,
        )

    def test_scores(self) -> None:
        records = [
            *[self.record("Clean", "Clean")] * 3,
            *[self.record("Dusty", "Dusty")] * 2,
            self.record("Clean", "Dusty"),
            self.record("Dusty"),
        ]
        scores = report.performance(records)
        self.assertAlmostEqual(scores["Accuracy"], 5 / 6)
        self.assertEqual(scores["Precision (Dusty)"], 1.0)
        self.assertAlmostEqual(scores["Recall (Dusty)"], 2 / 3)
        self.assertAlmostEqual(scores["F1-score (Dusty)"], 0.8)

    def test_scores_need_labels_and_avoid_division_by_zero(self) -> None:
        self.assertEqual(report.performance([self.record("Dusty")]), {})
        scores = report.performance([self.record("Clean", "Clean")])
        self.assertEqual(scores["Accuracy"], 1.0)
        self.assertIsNone(scores["Precision (Dusty)"])
        self.assertIsNone(scores["F1-score (Dusty)"])

    def test_damage_count_needs_a_model_that_can_find_damage(self) -> None:
        self.assertIsNone(report.statistics([self.record("Clean")]).damaged)
        record = self.record("Clean", model_name=report.THREE_CLASS_MODEL)
        self.assertEqual(report.statistics([record]).damaged, 0)

    def test_a_person_outranks_the_model_in_the_advice(self) -> None:
        advice = report._recommendation(self.record("Clean", "Dusty"))
        self.assertIn("Clean the panel.", advice)
        self.assertIn("missed", advice)
        self.assertIn("confirm", report._recommendation(self.record("Clean")))


@unittest.skipUnless(
    os.name == "nt" and report.find_pdf_browser(), "needs an installed Edge or Chrome"
)
class TestRealPdf(unittest.TestCase):
    def test_browser_prints_a_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "out.pdf"
            report._print_pdf("<!doctype html><p>SUPRA</p>", target)
            self.assertTrue(target.read_bytes().startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
