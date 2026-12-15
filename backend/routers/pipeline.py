"""API route handlers for controlling and inspecting the vision pipeline."""

from __future__ import annotations

import anyio
from fastapi import APIRouter, Body, HTTPException, Request

from backend.schemas import PipelineStartRequest, PipelineStatusResponse
from backend.services.vision_pipeline import PipelineError, VisionPipelineService

router = APIRouter(prefix="/api/pipeline", tags=["Pipeline"])


def _get_service(request: Request) -> VisionPipelineService:
    return request.app.state.vision_pipeline


@router.get(
    "/status",
    response_model=PipelineStatusResponse,
    summary="Inspect live vision pipeline status, ArUco, pose, and ML telemetry",
)
def get_pipeline_status(request: Request) -> PipelineStatusResponse:
    service = _get_service(request)
    return service.get_status()


@router.post(
    "/start",
    response_model=PipelineStatusResponse,
    summary="Start the SUPRA-UAV vision pipeline",
)
async def start_pipeline(
    request: Request,
    payload: PipelineStartRequest = Body(default_factory=PipelineStartRequest),
) -> PipelineStatusResponse:
    service = _get_service(request)
    stream_config_path = request.app.state.stream_config_path
    calibration_results_dir = request.app.state.calibration_results_dir
    try:
        return await anyio.to_thread.run_sync(
            lambda: service.start(
                payload,
                stream_config_path=stream_config_path,
                calibration_results_dir=calibration_results_dir,
            )
        )
    except PipelineError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.post(
    "/stop",
    response_model=PipelineStatusResponse,
    summary="Stop the SUPRA-UAV vision pipeline cleanly",
)
async def stop_pipeline(request: Request) -> PipelineStatusResponse:
    service = _get_service(request)
    return await anyio.to_thread.run_sync(service.stop)
