"""Tests for the Phase 1 SUPRA-UAV FastAPI backend foundation."""

from __future__ import annotations

import json
import platform
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import APP_NAME, __version__
from backend.main import app, create_app


def _intrinsics_payload(
    *,
    quality_status: str = "PASS",
    rms: float = 0.31,
    warnings: list[str] | None = None,
    quality_checks: list[dict[str, str]] | None = None,
) -> dict:
    return {
        "schema": "supra.camera_intrinsics",
        "schema_version": 1,
        "image_width": 1280,
        "image_height": 720,
        "camera_matrix": [
            [950.0, 0.0, 640.0],
            [0.0, 950.0, 360.0],
            [0.0, 0.0, 1.0],
        ],
        "dist_coeffs": [0.1, -0.2, 0.0, 0.0, 0.0],
        "dist_model": "k1k2p1p2",
        "rms_reprojection_error_px": rms,
        "views_used": 30,
        "metadata": {
            "calibration_date": "2026-12-14T10:00:00",
            "session_dir": r"C:\Users\SecretOperator\Desktop\session",
            "quality_status": quality_status,
            "warnings": warnings if warnings is not None else [],
            "quality_checks": quality_checks if quality_checks is not None else [],
        },
    }


class TestBackendHealthAndDocs(unittest.TestCase):
    def test_health_endpoint_returns_200_and_runtime_info(self) -> None:
        with TestClient(app) as client:
            self.assertTrue(app.state.lifespan_active)
            response = client.get("/api/health")
        self.assertFalse(app.state.lifespan_active)

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["application"], APP_NAME)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["backend_version"], __version__)
        self.assertEqual(body["python_version"], platform.python_version())

        self.assertTrue(body["opencv"]["available"])
        self.assertTrue(body["opencv"]["aruco_available"])
        self.assertIsInstance(body["opencv"]["version"], str)

        self.assertTrue(body["pytorch"]["available"])
        self.assertIsInstance(body["pytorch"]["version"], str)
        self.assertIsInstance(body["pytorch"]["cuda_available"], bool)

    def test_health_handles_unavailable_dependencies_gracefully(self) -> None:
        real_import = __import__

        def fake_import_module(name: str, package=None):
            if name in ("cv2", "torch"):
                raise ImportError(f"Simulated missing {name}")
            return real_import(name, package)

        test_app = create_app()
        with mock.patch("backend.routers.health.importlib.import_module", side_effect=fake_import_module):
            with TestClient(test_app) as client:
                response = client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertFalse(body["opencv"]["available"])
        self.assertIsNone(body["opencv"]["version"])
        self.assertFalse(body["opencv"]["aruco_available"])
        self.assertFalse(body["pytorch"]["available"])
        self.assertIsNone(body["pytorch"]["version"])
        self.assertFalse(body["pytorch"]["cuda_available"])

    def test_openapi_and_docs_available(self) -> None:
        with TestClient(app) as client:
            openapi_resp = client.get("/openapi.json")
            docs_resp = client.get("/docs")

        self.assertEqual(openapi_resp.status_code, 200)
        self.assertEqual(docs_resp.status_code, 200)
        spec = openapi_resp.json()
        self.assertIn("/api/health", spec["paths"])
        self.assertIn("/api/config", spec["paths"])
        self.assertIn("/api/calibrations", spec["paths"])


class TestBackendConfigEndpoint(unittest.TestCase):
    def test_reads_existing_repo_stream_config(self) -> None:
        with TestClient(app) as client:
            response = client.get("/api/config")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["configured"])
        self.assertEqual(body["config_path"], "config/stream_config.json")
        # Compare with the repo config itself (its phone IP changes between networks;
        # utf-8-sig because PowerShell may save it with a BOM).
        config_file = Path(__file__).resolve().parents[1] / "config" / "stream_config.json"
        expected_url = json.loads(config_file.read_text(encoding="utf-8-sig"))["stream_url"]
        self.assertEqual(body["stream_url"], expected_url)
        self.assertFalse(body["auth_configured"])

    def test_handles_missing_and_empty_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_cfg = root / "config" / "stream_config.json"
            test_app = create_app(repo_root=root, stream_config_path=missing_cfg)
            with TestClient(test_app) as client:
                resp_missing = client.get("/api/config")

            self.assertEqual(resp_missing.status_code, 200)
            body_missing = resp_missing.json()
            self.assertEqual(body_missing["status"], "missing")
            self.assertFalse(body_missing["configured"])
            self.assertIsNone(body_missing["stream_url"])

            missing_cfg.parent.mkdir(parents=True, exist_ok=True)
            missing_cfg.write_text("", encoding="utf-8")
            with TestClient(test_app) as client:
                resp_empty = client.get("/api/config")

            self.assertEqual(resp_empty.status_code, 200)
            body_empty = resp_empty.json()
            self.assertEqual(body_empty["status"], "missing")
            self.assertFalse(body_empty["configured"])

    def test_redacts_all_credentials_and_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config" / "stream_config.json"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(
                json.dumps(
                    {
                        "stream_url": "http://uav_user:SuperSecretPass99@192.168.1.50:8080/video?token=SecretTok",
                        "api_key": "TopSecretApiKey",
                        "reader": {
                            "connect_timeout_s": 4.5,
                            "read_timeout_s": 2.5,
                            "username": "camera_admin",
                            "password": "AnotherPassword",
                        },
                    }
                ),
                encoding="utf-8",
            )
            test_app = create_app(repo_root=root, stream_config_path=cfg_path)
            with TestClient(test_app) as client:
                response = client.get("/api/config")

            self.assertEqual(response.status_code, 200)
            raw_text = response.text
            for secret in (
                "uav_user",
                "SuperSecretPass99",
                "SecretTok",
                "TopSecretApiKey",
                "camera_admin",
                "AnotherPassword",
            ):
                self.assertNotIn(secret, raw_text)

            body = response.json()
            self.assertEqual(body["status"], "ok")
            self.assertTrue(body["configured"])
            self.assertTrue(body["auth_configured"])
            self.assertEqual(body["stream_url"], "http://192.168.1.50:8080/video?token=%2A%2A%2A")
            self.assertEqual(body["reader"]["connect_timeout_s"], 4.5)
            self.assertEqual(body["reader"]["read_timeout_s"], 2.5)

    def test_handles_invalid_json_and_placeholder_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config" / "stream_config.json"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text('{"stream_url": "http://user:LeakInBadJson@host', encoding="utf-8")

            test_app = create_app(repo_root=root, stream_config_path=cfg_path)
            with TestClient(test_app) as client:
                bad_resp = client.get("/api/config")

            self.assertEqual(bad_resp.status_code, 200)
            self.assertNotIn("LeakInBadJson", bad_resp.text)
            self.assertEqual(bad_resp.json()["status"], "invalid")
            self.assertFalse(bad_resp.json()["configured"])

            cfg_path.write_text(json.dumps({"stream_url": "http://PHONE_IP:8080/video"}), encoding="utf-8")
            with TestClient(test_app) as client:
                ph_resp = client.get("/api/config")

            self.assertEqual(ph_resp.status_code, 200)
            self.assertEqual(ph_resp.json()["status"], "ok")
            self.assertFalse(ph_resp.json()["configured"])


class TestBackendCalibrationsEndpoint(unittest.TestCase):
    def test_reads_repo_calibration_results_and_flags_provisional_failed(self) -> None:
        with TestClient(app) as client:
            response = client.get("/api/calibrations")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["directory_exists"])
        self.assertEqual(body["results_dir"], "data/calibration/results")
        # These five failed runs are tracked in Git; other runs, such as the accepted k3, may exist.
        tracked = {
            "20261211_115747_run1",
            "20261211_122924_run1",
            "20261211_143955_20261211_145152",
            "20261211_143955_20261211_145210",
            "20261212_180800_20261212_181749",
        }
        runs = {run["run_id"]: run for run in body["runs"]}
        self.assertLessEqual(tracked, set(runs))
        for run_id in tracked:
            self.assertTrue(runs[run_id]["failed"], run_id)
            self.assertTrue(runs[run_id]["provisional"], run_id)
            self.assertFalse(runs[run_id]["accepted"], run_id)
        self.assertEqual(body["total_runs"], len(runs))
        self.assertEqual(body["accepted_count"], sum(run["accepted"] for run in body["runs"]))
        self.assertEqual(body["failed_count"], sum(run["failed"] for run in body["runs"]))
        self.assertEqual(body["provisional_count"], sum(run["provisional"] for run in body["runs"]))

        latest = runs["20261212_180800_20261212_181749"]
        self.assertEqual(latest["quality_status"], "FAIL")
        self.assertFalse(latest["accepted"])
        self.assertTrue(latest["failed"])
        self.assertTrue(latest["provisional"])
        self.assertAlmostEqual(latest["rms_reprojection_error_px"], 0.5388733544328375, places=6)
        self.assertTrue(any("continuous-picture" in w for w in latest["warnings"]))
        self.assertIn("overall RMS reprojection error", latest["failed_checks"])
        self.assertNotIn("HP-VICTUS", response.text)

    def test_handles_missing_and_empty_results_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results_dir = root / "data" / "calibration" / "results"
            test_app = create_app(repo_root=root, calibration_results_dir=results_dir)

            with TestClient(test_app) as client:
                missing_resp = client.get("/api/calibrations")

            self.assertEqual(missing_resp.status_code, 200)
            missing_body = missing_resp.json()
            self.assertFalse(missing_body["directory_exists"])
            self.assertEqual(missing_body["total_runs"], 0)
            self.assertEqual(missing_body["runs"], [])

            results_dir.mkdir(parents=True, exist_ok=True)
            with TestClient(test_app) as client:
                empty_resp = client.get("/api/calibrations")

            self.assertEqual(empty_resp.status_code, 200)
            empty_body = empty_resp.json()
            self.assertTrue(empty_body["directory_exists"])
            self.assertEqual(empty_body["total_runs"], 0)
            self.assertEqual(empty_body["runs"], [])

    def test_classifies_pass_provisional_fail_missing_and_corrupt_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results_dir = root / "data" / "calibration" / "results"

            run_pass = results_dir / "20261214_04_pass"
            run_pass.mkdir(parents=True)
            (run_pass / "camera_intrinsics.json").write_text(
                json.dumps(_intrinsics_payload(quality_status="PASS", rms=0.22)),
                encoding="utf-8",
            )
            (run_pass / "calibration_report.md").write_text("# report", encoding="utf-8")

            run_warn = results_dir / "20261214_03_warn"
            run_warn.mkdir(parents=True)
            (run_warn / "camera_intrinsics.json").write_text(
                json.dumps(
                    _intrinsics_payload(
                        quality_status="PASS WITH WARNINGS",
                        rms=0.35,
                        warnings=["Principal point offset > 5%"],
                    )
                ),
                encoding="utf-8",
            )

            run_fail = results_dir / "20261214_02_fail"
            run_fail.mkdir(parents=True)
            (run_fail / "camera_intrinsics.json").write_text(
                json.dumps(
                    _intrinsics_payload(
                        quality_status="FAIL",
                        rms=0.95,
                        quality_checks=[{"name": "overall RMS", "status": "FAIL"}],
                    )
                ),
                encoding="utf-8",
            )

            run_missing = results_dir / "20261214_01_empty"
            run_missing.mkdir(parents=True)

            run_bad = results_dir / "20261214_00_corrupt"
            run_bad.mkdir(parents=True)
            (run_bad / "camera_intrinsics.json").write_text("{not json", encoding="utf-8")

            test_app = create_app(repo_root=root, calibration_results_dir=results_dir)
            with TestClient(test_app) as client:
                response = client.get("/api/calibrations")

            self.assertEqual(response.status_code, 200)
            self.assertNotIn("SecretOperator", response.text)
            body = response.json()
            self.assertEqual(body["total_runs"], 5)
            self.assertEqual(body["accepted_count"], 1)
            self.assertEqual(body["provisional_count"], 2)
            self.assertEqual(body["failed_count"], 2)

            by_id = {run["run_id"]: run for run in body["runs"]}
            self.assertTrue(by_id["20261214_04_pass"]["accepted"])
            self.assertFalse(by_id["20261214_04_pass"]["provisional"])
            self.assertFalse(by_id["20261214_04_pass"]["failed"])
            self.assertTrue(by_id["20261214_04_pass"]["has_report"])

            self.assertFalse(by_id["20261214_03_warn"]["accepted"])
            self.assertTrue(by_id["20261214_03_warn"]["provisional"])
            self.assertFalse(by_id["20261214_03_warn"]["failed"])
            self.assertEqual(by_id["20261214_03_warn"]["warnings"], ["Principal point offset > 5%"])

            self.assertTrue(by_id["20261214_02_fail"]["failed"])
            self.assertTrue(by_id["20261214_02_fail"]["provisional"])
            self.assertEqual(by_id["20261214_02_fail"]["failed_checks"], ["overall RMS"])

            self.assertEqual(by_id["20261214_01_empty"]["quality_status"], "MISSING")
            self.assertFalse(by_id["20261214_01_empty"]["has_intrinsics"])

            self.assertEqual(by_id["20261214_00_corrupt"]["quality_status"], "INVALID")
            self.assertTrue(by_id["20261214_00_corrupt"]["failed"])
            self.assertIsNotNone(by_id["20261214_00_corrupt"]["error"])


if __name__ == "__main__":
    unittest.main()
