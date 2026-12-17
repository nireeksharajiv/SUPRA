"""FastAPI application entrypoint for the SUPRA-UAV monitoring backend."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import Any, Callable, Optional

import anyio
from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import JSONResponse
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
DEFAULT_STREAM_CONFIG_PATH = REPO_ROOT / "config" / "stream_config.json"
DEFAULT_CALIBRATION_RESULTS_DIR = REPO_ROOT / "data" / "calibration" / "results"

logger = logging.getLogger("supra.backend")


def create_app(
    *,
    repo_root: Optional[Path] = None,
    stream_config_path: Optional[Path] = None,
    calibration_results_dir: Optional[Path] = None,
    reader_factory: Optional[Callable[..., Any]] = None,
    gps_host: str = "0.0.0.0",
    gps_port: int = 8766,
    gps_stale_after_seconds: float = 30.0,
) -> FastAPI:
    """Create and configure the SUPRA-UAV FastAPI application."""
    resolved_root = Path(repo_root) if repo_root is not None else REPO_ROOT
    resolved_config = (
        Path(stream_config_path)
        if stream_config_path is not None
        else resolved_root / "config" / "stream_config.json"
    )
    resolved_calibrations = (
        Path(calibration_results_dir)
        if calibration_results_dir is not None
        else resolved_root / "data" / "calibration" / "results"
    )

    pipeline_service = VisionPipelineService(
        repo_root=resolved_root,
        stream_config_path=resolved_config,
        calibration_results_dir=resolved_calibrations,
        reader_factory=reader_factory,
    )
    imu_service = ImuService(repo_root=resolved_root)
    gps_state = TelemetryState(gps_stale_after_seconds=gps_stale_after_seconds)
    gps_telemetry_service = TelemetryService(
        gps_receiver_module=gps_websocket,
        gps_host=gps_host,
        gps_port=gps_port,
        gps_log_dir=resolved_root / "data" / "logs" / "gps",
        state=gps_state,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.started_at_utc = datetime.now(timezone.utc).isoformat()
        application.state.imu_service.prepare()
        try:
            await application.state.gps_telemetry_service.start()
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

    application.state.repo_root = resolved_root
    application.state.stream_config_path = resolved_config
    application.state.calibration_results_dir = resolved_calibrations
    application.state.vision_pipeline = pipeline_service
    application.state.imu_service = imu_service
    application.state.gps_telemetry_service = gps_telemetry_service
    application.state.gps_state = gps_state
    application.state.inspection_service = InspectionService(
        repo_root=resolved_root,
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
