"""FastAPI application entrypoint for the SUPRA-UAV monitoring backend."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
from typing import Any, Callable, Optional

import anyio
from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend import APP_NAME, __version__
from backend.routers import (
    health_router,
    inspections_router,
    pipeline_router,
    telemetry_router,
    video_router,
)
from backend.services import ImuService, InspectionService, VisionPipelineService
from supra_core.telemetry import gps_websocket
from supra_core.telemetry.service import TelemetryService
from supra_core.telemetry.state import TelemetryState

REPO_ROOT = Path(__file__).resolve().parent.parent

logger = logging.getLogger("supra.backend")


def _environment_path(name: str, default: Path) -> Path:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser() if value else default


def _environment_origins() -> tuple[str, ...]:
    return tuple(
        origin.strip().rstrip("/")
        for origin in os.environ.get("SUPRA_CORS_ORIGINS", "").split(",")
        if origin.strip()
    )


def create_app(
    *,
    repo_root: Optional[Path] = None,
    runtime_data_dir: Optional[Path] = None,
    stream_config_path: Optional[Path] = None,
    calibration_results_dir: Optional[Path] = None,
    cors_origins: Optional[tuple[str, ...]] = None,
    reader_factory: Optional[Callable[..., Any]] = None,
    gps_host: str = "0.0.0.0",
    gps_port: int = 8766,
    gps_ingress: Optional[str] = None,
    gps_stale_after_seconds: float = 30.0,
) -> FastAPI:
    """Create and configure the SUPRA-UAV FastAPI application."""
    resolved_root = Path(repo_root) if repo_root is not None else REPO_ROOT
    resolved_data_dir = (
        Path(runtime_data_dir).expanduser()
        if runtime_data_dir is not None
        else _environment_path("SUPRA_RUNTIME_DIR", resolved_root / "data")
    )
    resolved_config = (
        Path(stream_config_path)
        if stream_config_path is not None
        else _environment_path(
            "SUPRA_STREAM_CONFIG",
            resolved_root / "config" / "stream_config.json",
        )
    )
    resolved_calibrations = (
        Path(calibration_results_dir)
        if calibration_results_dir is not None
        else _environment_path(
            "SUPRA_CALIBRATION_RESULTS_DIR",
            resolved_data_dir / "calibration" / "results",
        )
    )
    resolved_origins = cors_origins if cors_origins is not None else _environment_origins()
    if "*" in resolved_origins:
        raise ValueError("SUPRA_CORS_ORIGINS must contain explicit origins, not '*'.")
    resolved_gps_ingress = (
        gps_ingress or os.environ.get("SUPRA_GPS_INGRESS", "listener").strip().lower()
    )
    if resolved_gps_ingress not in {"listener", "websocket"}:
        raise ValueError("SUPRA_GPS_INGRESS must be 'listener' or 'websocket'.")
    resolved_gps_host = os.environ.get("SUPRA_GPS_HOST", gps_host)
    if gps_port == 8766:
        try:
            gps_port = int(os.environ.get("SUPRA_GPS_PORT", gps_port))
        except ValueError as exc:
            raise ValueError("SUPRA_GPS_PORT must be an integer.") from exc

    pipeline_service = VisionPipelineService(
        repo_root=resolved_root,
        runtime_data_dir=resolved_data_dir,
        stream_config_path=resolved_config,
        calibration_results_dir=resolved_calibrations,
        reader_factory=reader_factory,
    )
    imu_service = ImuService(repo_root=resolved_root, runtime_data_dir=resolved_data_dir)
    gps_state = TelemetryState(gps_stale_after_seconds=gps_stale_after_seconds)
    gps_telemetry_service = TelemetryService(
        gps_receiver_module=gps_websocket,
        gps_host=resolved_gps_host,
        gps_port=gps_port,
        gps_log_dir=resolved_data_dir / "logs" / "gps",
        state=gps_state,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.started_at_utc = datetime.now(timezone.utc).isoformat()
        application.state.imu_service.prepare()
        try:
            await application.state.gps_telemetry_service.start(
                gps_external_ingress=resolved_gps_ingress == "websocket"
            )
            application.state.lifespan_active = True
            logger.info("%s backend v%s initialized", APP_NAME, __version__)
            yield
        finally:
            try:
                application.state.vision_pipeline.stop()
            except Exception:
                logger.exception("Error stopping vision pipeline during lifespan shutdown")
            try:
                await application.state.gps_telemetry_service.close()
            except Exception:
                logger.exception("Error closing GPS telemetry service during lifespan shutdown")
            try:
                await anyio.to_thread.run_sync(application.state.imu_service.close)
            except Exception:
                logger.exception("Error closing IMU service during lifespan shutdown")
            application.state.lifespan_active = False
            logger.info("%s backend v%s shutdown complete", APP_NAME, __version__)

    application = FastAPI(
        title=f"{APP_NAME} UAV Monitoring API",
        description=(
            "FastAPI foundation for the SUPRA-UAV solar-panel inspection, "
            "ArUco pose estimation, and telemetry monitoring platform."
        ),
        version=__version__,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    if resolved_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=list(resolved_origins),
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    application.state.repo_root = resolved_root
    application.state.runtime_data_dir = resolved_data_dir
    application.state.stream_config_path = resolved_config
    application.state.calibration_results_dir = resolved_calibrations
    application.state.cors_origins = resolved_origins
    application.state.gps_ingress = resolved_gps_ingress
    application.state.vision_pipeline = pipeline_service
    application.state.imu_service = imu_service
    application.state.gps_telemetry_service = gps_telemetry_service
    application.state.gps_state = gps_state
    application.state.inspection_service = InspectionService(
        repo_root=resolved_root,
        runtime_data_dir=resolved_data_dir,
        pipeline=pipeline_service,
        imu_service=imu_service,
        gps_state=gps_state,
    )
    application.state.lifespan_active = False

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        if isinstance(exc, StarletteHTTPException):
            return await http_exception_handler(request, exc)
        logger.exception("Unhandled backend error: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
        )

    application.include_router(health_router)
    application.include_router(pipeline_router)
    application.include_router(telemetry_router)
    application.include_router(video_router)
    application.include_router(inspections_router)
    return application


app = create_app()
