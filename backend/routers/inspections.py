"""API route handlers for saved inspections and their downloadable reports."""

from __future__ import annotations

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import FileResponse

from backend.schemas import (
    InspectionCreateRequest,
    InspectionHistoryResponse,
    InspectionRecord,
    InspectionReportSummary,
)
from backend.services.inspection_service import InspectionError, InspectionService
from backend.services.vision_pipeline import PipelineError

router = APIRouter(prefix="/api/inspections", tags=["Inspections"])


def _get_service(request: Request) -> InspectionService:
    return request.app.state.inspection_service


@router.get(
    "",
    response_model=InspectionHistoryResponse,
    summary="List saved inspections, their statistics and the generated reports",
)
def get_history(request: Request) -> InspectionHistoryResponse:
    return _get_service(request).history()


@router.post(
    "",
    response_model=InspectionRecord,
    status_code=201,
    summary="Save the current camera view as an inspection",
)
def save_inspection(
    request: Request,
    payload: InspectionCreateRequest = Body(default_factory=InspectionCreateRequest),
) -> InspectionRecord:
    try:
        return _get_service(request).save_current_view(payload)
    except (InspectionError, PipelineError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.post(
    "/reports",
    response_model=InspectionReportSummary,
    status_code=201,
    summary="Create the PDF and CSV report for inspections not yet in a report",
)
def create_report(request: Request) -> InspectionReportSummary:
    try:
        return _get_service(request).create_report()
    except InspectionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.get("/reports/{report_id}/{file_name}", summary="Download one file of a report")
def download_report_file(request: Request, report_id: str, file_name: str) -> FileResponse:
    try:
        path = _get_service(request).report_file(report_id, file_name)
    except InspectionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    media_type = "application/pdf" if path.suffix == ".pdf" else "text/csv; charset=utf-8"
    # The report ID keeps downloads of different reports apart.
    return FileResponse(
        path, media_type=media_type, filename=f"{path.stem}_{report_id}{path.suffix}"
    )


@router.get("/{inspection_id}/image", summary="Fetch the source image of an inspection")
def get_inspection_image(request: Request, inspection_id: str) -> FileResponse:
    try:
        path = _get_service(request).image_file(inspection_id)
    except InspectionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
