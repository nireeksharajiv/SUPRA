"""API and WebSocket route handlers for Android IMU telemetry ingestion."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Query, Request, WebSocket, WebSocketDisconnect

from backend.schemas import ImuHistoryResponse, ImuLatestResponse, ImuStatusResponse
from backend.services.imu_service import ImuService

logger = logging.getLogger("supra.backend.telemetry")

router = APIRouter(tags=["Telemetry"])


def _get_imu_service(request: Request) -> ImuService:
    return request.app.state.imu_service


@router.websocket("/ws/telemetry")
async def imu_telemetry_websocket(websocket: WebSocket) -> None:
    """Ingest Android IMU JSON packets over FastAPI's ASGI WebSocket server."""
    service: ImuService = websocket.app.state.imu_service
    await websocket.accept()
    session = service.open_connection()
    try:
        while True:
            event = await websocket.receive()
            msg_type = event.get("type")
            if msg_type == "websocket.disconnect":
                break
            if event.get("text") is not None:
                await service.handle_payload(event["text"], session)
            elif event.get("bytes") is not None:
                await service.handle_payload(event["bytes"], session)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        service.record_connection_error(f"{type(exc).__name__}: {exc}")
        logger.warning("Unexpected IMU WebSocket error: %s", exc)
    finally:
        service.close_connection(session)


@router.get(
    "/api/imu/status",
    response_model=ImuStatusResponse,
    summary="Inspect IMU WebSocket connection, sequence stats, and CSV status",
)
def get_imu_status(request: Request) -> ImuStatusResponse:
    service = _get_imu_service(request)
    return service.get_status()


@router.get(
    "/api/imu/latest",
    response_model=ImuLatestResponse,
    summary="Retrieve the latest accepted raw IMU telemetry packet",
)
def get_imu_latest(request: Request) -> ImuLatestResponse:
    service = _get_imu_service(request)
    return service.get_latest()


@router.get(
    "/api/imu/history",
    response_model=ImuHistoryResponse,
    summary="Retrieve recent accepted raw IMU telemetry packets from memory",
)
def get_imu_history(
    request: Request,
    limit: int = Query(default=100, ge=1, le=500),
) -> ImuHistoryResponse:
    service = _get_imu_service(request)
    return service.get_history(limit=limit)
