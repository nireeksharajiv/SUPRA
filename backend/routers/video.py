"""API route handlers for JPEG snapshot and MJPEG video streaming."""

from __future__ import annotations

import asyncio
from typing import AsyncIterator

import anyio
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response, StreamingResponse

from backend.services.vision_pipeline import PipelineError, VisionPipelineService

router = APIRouter(prefix="/api/video", tags=["Video"])


def _get_service(request: Request) -> VisionPipelineService:
    return request.app.state.vision_pipeline


@router.get(
    "/snapshot",
    summary="Fetch the latest raw or annotated JPEG frame",
    responses={
        200: {"content": {"image/jpeg": {}}},
        409: {"description": "Pipeline is not running."},
        503: {"description": "No usable frame received yet."},
    },
)
def get_snapshot(
    request: Request,
    annotated: bool = Query(default=True, description="Return annotated preview or raw JPEG."),
) -> Response:
    service = _get_service(request)
    try:
        jpeg, seq = service.get_snapshot(annotated=annotated)
    except PipelineError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-store",
            "X-Frame-Seq": str(seq),
        },
    )


@router.get(
    "/mjpeg",
    summary="Stream multipart MJPEG frames from the active vision pipeline",
    responses={
        200: {"content": {"multipart/x-mixed-replace; boundary=frame": {}}},
        409: {"description": "Pipeline is not running."},
    },
)
async def stream_mjpeg(
    request: Request,
    annotated: bool = Query(default=True, description="Stream annotated preview or raw frames."),
) -> StreamingResponse:
    service = _get_service(request)
    if not service.is_running:
        raise HTTPException(status_code=409, detail="Vision pipeline is not running.")

    async def frame_generator() -> AsyncIterator[bytes]:
        last_seq = 0
        try:
            while service.is_running:
                if await request.is_disconnected():
                    break
                frame_pair = await anyio.to_thread.run_sync(
                    lambda: service.wait_for_frame(last_seq, annotated=annotated, timeout=0.25)
                )
                if frame_pair is None:
                    continue
                jpeg, seq = frame_pair
                last_seq = seq
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                )
                yield header + jpeg + b"\r\n"
        except asyncio.CancelledError:
            return

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )
