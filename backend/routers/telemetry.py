"""API and WebSocket route handlers for Android IMU telemetry ingestion."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Query, Request, WebSocket, WebSocketDisconnect

from backend.schemas import ImuHistoryResponse, ImuLatestResponse, ImuStatusResponse
from backend.services.imu_service import ImuService
from supra_core.telemetry.state import TelemetryState

logger = logging.getLogger("supra.backend.telemetry")

router = APIRouter(tags=["Telemetry"])


def _check_websocket_origin(websocket: WebSocket) -> bool:
    allowed_origins: tuple[str, ...] = websocket.app.state.cors_origins
    origin = websocket.headers.get("origin")
    return not allowed_origins or origin is None or origin in allowed_origins


def _get_imu_service(request: Request) -> ImuService:
    return request.app.state.imu_service


@router.websocket("/ws/telemetry")
async def imu_telemetry_websocket(websocket: WebSocket) -> None:
    """Ingest Android IMU JSON packets over FastAPI's ASGI WebSocket server."""
    if not _check_websocket_origin(websocket):
        await websocket.close(code=1008)
        return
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


@router.websocket("/ws/gps")
async def gps_telemetry_websocket(websocket: WebSocket) -> None:
    """Ingest Android GPS JSON packets through the public FastAPI listener."""
    if not _check_websocket_origin(websocket):
        await websocket.close(code=1008)
        return
    service = websocket.app.state.gps_telemetry_service
    state: TelemetryState = websocket.app.state.gps_state
    if not service.accepts_external_gps:
        await websocket.close(code=1013)
        return
    if not state.can_accept_connection("gps"):
        await websocket.close(code=1013)
        return

    state.set_connection("gps", True)
    try:
        await websocket.accept()
        while True:
            event = await websocket.receive()
            if event.get("type") == "websocket.disconnect":
                break
            if event.get("text") is not None:
                service.handle_gps_payload(event["text"])
            elif event.get("bytes") is not None:
                service.handle_gps_payload(event["bytes"])
    except WebSocketDisconnect:
        pass
    finally:
        state.set_connection("gps", False)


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


@router.get(
    "/api/gps/status",
    summary="Inspect GPS receiver connection, fix validity, and freshness",
)
def get_gps_status(request: Request) -> dict:
    """Return the GPS receiver status and its latest diagnostic reading."""
    return request.app.state.gps_state.get_gps_status()


@router.get(
    "/api/gps/latest",
    summary="Retrieve the latest GPS fix and freshness metadata",
)
def get_gps_latest(request: Request) -> dict:
    """Return a stable latest-fix shape, with null position before a valid fix."""
    status = request.app.state.gps_state.get_gps_status()
    latest = status["latest"] or {}
    return {
        "available": bool(latest.get("fix_valid")),
        "latitude": latest.get("latitude"),
        "longitude": latest.get("longitude"),
        "altitude_m": latest.get("altitude_m"),
        "accuracy_m": latest.get("accuracy_m"),
        "speed_mps": latest.get("speed_mps"),
        "fix_status": latest.get("fix_status"),
        "connection_status": status["connection_status"],
        "receiver_status": status["receiver_status"],
        "status": status["status"],
        "last_update_timestamp_utc": status["last_update_timestamp_utc"],
        "data_age_seconds": status["data_age_seconds"],
        "packet_fresh": status["packet_fresh"],
        "is_fresh": status["is_fresh"],
        "is_stale": status["is_stale"],
        "error": status["error"],
    }
