"""API routers for the SUPRA-UAV backend."""

from backend.routers.health import router as health_router
from backend.routers.inspections import router as inspections_router
from backend.routers.pipeline import router as pipeline_router
from backend.routers.telemetry import router as telemetry_router
from backend.routers.video import router as video_router

__all__ = [
    "health_router",
    "inspections_router",
    "pipeline_router",
    "telemetry_router",
    "video_router",
]
