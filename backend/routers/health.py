"""API route handlers for system health, configuration, and calibration inspection."""

from __future__ import annotations

import importlib
import json
import math
import os
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from fastapi import APIRouter, Request

from backend import APP_NAME, __version__
from backend.schemas import (
    CalibrationRunSummary,
    CalibrationsResponse,
    DependencyStatus,
    HealthResponse,
    ReaderSettingsResponse,
    StreamConfigResponse,
)

router = APIRouter(prefix="/api", tags=["System"])

_ALLOWED_DIST_LENGTHS = {4, 5, 8, 12, 14}
_SENSITIVE_KEYS = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "secret",
        "token",
        "api_key",
        "apikey",
        "auth",
        "authorization",
        "credential",
        "credentials",
        "username",
        "user",
        "key",
    }
)


def _probe_opencv() -> DependencyStatus:
    try:
        cv2 = importlib.import_module("cv2")
    except Exception:
        return DependencyStatus(available=False, version=None, aruco_available=False)
    aruco = getattr(cv2, "aruco", None)
    aruco_ok = aruco is not None and hasattr(aruco, "ArucoDetector")
    return DependencyStatus(
        available=True,
        version=str(getattr(cv2, "__version__", "") or "") or None,
        aruco_available=aruco_ok,
    )


def _probe_pytorch() -> DependencyStatus:
    try:
        torch = importlib.import_module("torch")
    except Exception:
        return DependencyStatus(available=False, version=None, cuda_available=False)
    cuda_ok = False
    try:
        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False
    return DependencyStatus(
        available=True,
        version=str(getattr(torch, "__version__", "") or "") or None,
        cuda_available=cuda_ok,
    )


def _format_display_path(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.name


def _sanitize_stream_url(raw_url: str) -> Tuple[Optional[str], bool, Optional[str]]:
    """Strip embedded URL credentials and sensitive query values."""
    cleaned = raw_url.strip()
    if not cleaned:
        return None, False, "stream_url is empty."
    try:
        parts = urlsplit(cleaned)
        port = parts.port
    except ValueError:
        return None, False, "stream_url is malformed."

    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        return None, False, "stream_url must use http:// or https:// with a valid host."

    had_auth = parts.username is not None or parts.password is not None
    host = parts.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port is not None else host

    sanitized_query = parts.query
    if parts.query:
        query_pairs = parse_qsl(parts.query, keep_blank_values=True)
        safe_pairs = []
        for k, v in query_pairs:
            if k.lower() in _SENSITIVE_KEYS:
                if v:
                    had_auth = True
                safe_pairs.append((k, "***"))
            else:
                safe_pairs.append((k, v))
        sanitized_query = urlencode(safe_pairs)

    sanitized_url = urlunsplit((parts.scheme, netloc, parts.path, sanitized_query, ""))
    return sanitized_url, had_auth, None


def _safe_float(value: Any, default: float) -> Optional[float]:
    if value is None:
        return default
    if isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num <= 0:
        return None
    return num


def _has_sensitive_data(obj: Any) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in _SENSITIVE_KEYS and v not in (None, "", False):
                return True
            if _has_sensitive_data(v):
                return True
    elif isinstance(obj, list):
        return any(_has_sensitive_data(item) for item in obj)
    return False


def _read_stream_config(config_path: Path, repo_root: Path) -> StreamConfigResponse:
    display_path = _format_display_path(config_path, repo_root)
    environment_url = os.environ.get("SUPRA_STREAM_URL", "").strip()
    if environment_url:
        data = {
            "stream_url": environment_url,
            "reader": {
                "username": os.environ.get("SUPRA_STREAM_USERNAME"),
                "password": os.environ.get("SUPRA_STREAM_PASSWORD"),
            },
        }
    else:
        if not config_path.is_file():
            return StreamConfigResponse(
                status="missing",
                configured=False,
                config_path=display_path,
                error="Stream configuration file not found.",
            )
        try:
            if config_path.stat().st_size == 0:
                return StreamConfigResponse(
                    status="missing",
                    configured=False,
                    config_path=display_path,
                    error="Stream configuration file is empty.",
                )
            raw_text = config_path.read_text(encoding="utf-8-sig")
            data = json.loads(raw_text)
        except (OSError, ValueError):
            return StreamConfigResponse(
                status="invalid",
                configured=False,
                config_path=display_path,
                error="Stream configuration could not be parsed as valid JSON.",
            )

    if not isinstance(data, dict):
        return StreamConfigResponse(
            status="invalid",
            configured=False,
            config_path=display_path,
            error="Stream configuration root must be a JSON object.",
        )

    auth_configured = _has_sensitive_data(data)

    raw_reader = data.get("reader")
    reader_cfg = ReaderSettingsResponse()
    if raw_reader is not None:
        if not isinstance(raw_reader, dict):
            return StreamConfigResponse(
                status="invalid",
                configured=False,
                config_path=display_path,
                auth_configured=auth_configured,
                error="Stream configuration 'reader' section must be a JSON object.",
            )
        timeouts: Dict[str, float] = {}
        defaults = {
            "connect_timeout_s": 5.0,
            "read_timeout_s": 3.0,
            "reconnect_delay_s": 1.0,
            "max_reconnect_delay_s": 10.0,
        }
        for key, default_val in defaults.items():
            parsed_val = _safe_float(raw_reader.get(key), default_val)
            if parsed_val is None:
                return StreamConfigResponse(
                    status="invalid",
                    configured=False,
                    config_path=display_path,
                    auth_configured=auth_configured,
                    error=f"Invalid numeric setting for reader.{key}.",
                )
            timeouts[key] = parsed_val
        reader_cfg = ReaderSettingsResponse(**timeouts)

    raw_url = data.get("stream_url")
    if raw_url is None:
        return StreamConfigResponse(
            status="ok",
            configured=False,
            config_path=display_path,
            stream_url=None,
            auth_configured=auth_configured,
            reader=reader_cfg,
        )
    if not isinstance(raw_url, str):
        return StreamConfigResponse(
            status="invalid",
            configured=False,
            config_path=display_path,
            auth_configured=auth_configured,
            reader=reader_cfg,
            error="stream_url must be a string.",
        )

    sanitized_url, url_had_auth, url_err = _sanitize_stream_url(raw_url)
    auth_configured = auth_configured or url_had_auth
    if url_err is not None or sanitized_url is None:
        return StreamConfigResponse(
            status="invalid",
            configured=False,
            config_path=display_path,
            stream_url=None,
            auth_configured=auth_configured,
            reader=reader_cfg,
            error=url_err,
        )

    is_placeholder = "phone_ip" in sanitized_url.lower()
    return StreamConfigResponse(
        status="ok",
        configured=not is_placeholder,
        config_path=display_path,
        stream_url=sanitized_url,
        auth_configured=auth_configured,
        reader=reader_cfg,
    )


def _validate_intrinsics_payload(data: Any) -> Optional[str]:
    """Validate supra.camera_intrinsics schema without requiring OpenCV."""
    if not isinstance(data, dict) or data.get("schema") != "supra.camera_intrinsics":
        return "File is not a supra.camera_intrinsics JSON document."
    if data.get("schema_version") != 1:
        return f"Unsupported schema_version: {data.get('schema_version')!r}."
    try:
        width = int(data["image_width"])
        height = int(data["image_height"])
        matrix = data["camera_matrix"]
        dist = data["dist_coeffs"]
    except (KeyError, TypeError, ValueError):
        return "Missing or invalid camera intrinsics fields."
    if width <= 0 or height <= 0:
        return "Image dimensions must be positive."
    if (
        not isinstance(matrix, list)
        or len(matrix) != 3
        or any(not isinstance(row, list) or len(row) != 3 for row in matrix)
    ):
        return "camera_matrix must be a 3x3 matrix."
    try:
        flat_k = [float(v) for row in matrix for v in row]
        flat_d = [float(v) for v in dist]
    except (TypeError, ValueError):
        return "camera_matrix and dist_coeffs must contain numbers."
    if not all(math.isfinite(v) for v in flat_k + flat_d):
        return "Intrinsics contain non-finite values."
    if flat_k[0] <= 0 or flat_k[4] <= 0 or abs(flat_k[8] - 1.0) > 1e-9:
        return "camera_matrix does not match pinhole form."
    if flat_k[3] != 0 or flat_k[6] != 0 or flat_k[7] != 0:
        return "camera_matrix does not match pinhole form."
    if len(flat_d) not in _ALLOWED_DIST_LENGTHS:
        return f"dist_coeffs has invalid length {len(flat_d)}."
    return None


def _inspect_calibration_run(run_dir: Path, repo_root: Path) -> CalibrationRunSummary:
    intrinsics_file = run_dir / "camera_intrinsics.json"
    report_file = run_dir / "calibration_report.md"
    errors_file = run_dir / "per_image_errors.csv"

    has_intrinsics = intrinsics_file.is_file()
    has_report = report_file.is_file()
    has_per_image_errors = errors_file.is_file()

    if not has_intrinsics:
        return CalibrationRunSummary(
            run_id=run_dir.name,
            intrinsics_path=None,
            has_intrinsics=False,
            has_report=has_report,
            has_per_image_errors=has_per_image_errors,
            quality_status="MISSING",
            accepted=False,
            failed=False,
            provisional=False,
            error="camera_intrinsics.json not found.",
        )

    display_intrinsics = _format_display_path(intrinsics_file, repo_root)
    try:
        data = json.loads(intrinsics_file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return CalibrationRunSummary(
            run_id=run_dir.name,
            intrinsics_path=display_intrinsics,
            has_intrinsics=True,
            has_report=has_report,
            has_per_image_errors=has_per_image_errors,
            quality_status="INVALID",
            accepted=False,
            failed=True,
            provisional=False,
            error="camera_intrinsics.json could not be parsed as valid JSON.",
        )

    validation_err = _validate_intrinsics_payload(data)
    if validation_err is not None:
        return CalibrationRunSummary(
            run_id=run_dir.name,
            intrinsics_path=display_intrinsics,
            has_intrinsics=True,
            has_report=has_report,
            has_per_image_errors=has_per_image_errors,
            quality_status="INVALID",
            accepted=False,
            failed=True,
            provisional=False,
            error=validation_err,
        )

    meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    quality_status = str(meta.get("quality_status") or "UNKNOWN")
    accepted = quality_status == "PASS"
    failed = quality_status == "FAIL"
    provisional = not accepted

    raw_warnings = meta.get("warnings")
    warnings: List[str] = (
        [str(w) for w in raw_warnings if w is not None]
        if isinstance(raw_warnings, list)
        else []
    )

    raw_checks = meta.get("quality_checks")
    failed_checks: List[str] = []
    if isinstance(raw_checks, list):
        for chk in raw_checks:
            if isinstance(chk, dict) and chk.get("status") == "FAIL":
                name = chk.get("name")
                if name:
                    failed_checks.append(str(name))

    rms_raw = data.get("rms_reprojection_error_px")
    rms_val = None
    if isinstance(rms_raw, (int, float)) and not isinstance(rms_raw, bool) and math.isfinite(rms_raw):
        rms_val = float(rms_raw)

    views_raw = data.get("views_used")
    views_val = int(views_raw) if isinstance(views_raw, int) and not isinstance(views_raw, bool) else None

    dist_model = str(data["dist_model"]) if isinstance(data.get("dist_model"), str) else None
    cal_date = str(meta["calibration_date"]) if isinstance(meta.get("calibration_date"), str) else None

    return CalibrationRunSummary(
        run_id=run_dir.name,
        intrinsics_path=display_intrinsics,
        has_intrinsics=True,
        has_report=has_report,
        has_per_image_errors=has_per_image_errors,
        quality_status=quality_status,
        accepted=accepted,
        failed=failed,
        provisional=provisional,
        rms_reprojection_error_px=rms_val,
        image_width=int(data["image_width"]),
        image_height=int(data["image_height"]),
        views_used=views_val,
        dist_model=dist_model,
        calibration_date=cal_date,
        warnings=warnings,
        failed_checks=failed_checks,
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check backend health and runtime dependencies",
)
def get_health() -> HealthResponse:
    """Return API status, Python version, and OpenCV/PyTorch availability."""
    opencv_status = _probe_opencv()
    pytorch_status = _probe_pytorch()
    return HealthResponse(
        application=APP_NAME,
        status="ok",
        backend_version=__version__,
        python_version=platform.python_version(),
        opencv=opencv_status,
        pytorch=pytorch_status,
    )


@router.get(
    "/config",
    response_model=StreamConfigResponse,
    summary="Inspect sanitized stream configuration",
)
def get_config(request: Request) -> StreamConfigResponse:
    """Safely read the configured stream without exposing credentials."""
    config_path: Path = request.app.state.stream_config_path
    repo_root: Path = request.app.state.repo_root
    return _read_stream_config(config_path, repo_root)


@router.get(
    "/calibrations",
    response_model=CalibrationsResponse,
    summary="List available camera calibration runs",
)
def get_calibrations(request: Request) -> CalibrationsResponse:
    """Inspect data/calibration/results/ and report quality status and warnings."""
    results_dir: Path = request.app.state.calibration_results_dir
    repo_root: Path = request.app.state.repo_root
    display_dir = _format_display_path(results_dir, repo_root)

    if not results_dir.is_dir():
        return CalibrationsResponse(
            results_dir=display_dir,
            directory_exists=False,
            total_runs=0,
            accepted_count=0,
            provisional_count=0,
            failed_count=0,
            runs=[],
        )

    run_dirs = sorted(
        (entry for entry in results_dir.iterdir() if entry.is_dir()),
        key=lambda entry: entry.name,
        reverse=True,
    )
    runs = [_inspect_calibration_run(run_dir, repo_root) for run_dir in run_dirs]

    return CalibrationsResponse(
        results_dir=display_dir,
        directory_exists=True,
        total_runs=len(runs),
        accepted_count=sum(1 for run in runs if run.accepted),
        provisional_count=sum(1 for run in runs if run.provisional),
        failed_count=sum(1 for run in runs if run.failed),
        runs=runs,
    )
