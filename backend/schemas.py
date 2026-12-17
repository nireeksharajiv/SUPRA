"""Pydantic v2 response schemas for the SUPRA-UAV FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DependencyStatus(BaseModel):
    """Availability and version metadata for an optional/runtime library."""

    model_config = ConfigDict(extra="forbid")

    available: bool
    version: Optional[str] = None
    aruco_available: Optional[bool] = None
    cuda_available: Optional[bool] = None


class HealthResponse(BaseModel):
    """API health and runtime environment readiness response."""

    model_config = ConfigDict(extra="forbid")

    application: str = Field(..., description="Application name.")
    status: Literal["ok", "degraded"] = Field(..., description="API status.")
    backend_version: str = Field(..., description="Backend semantic version.")
    python_version: str = Field(..., description="Active Python interpreter version.")
    opencv: DependencyStatus = Field(..., description="OpenCV and cv2.aruco availability.")
    pytorch: DependencyStatus = Field(..., description="PyTorch and CUDA availability.")


class ReaderSettingsResponse(BaseModel):
    """Non-sensitive MJPEG StreamReader configuration parameters."""

    model_config = ConfigDict(extra="forbid")

    connect_timeout_s: float = 5.0
    read_timeout_s: float = 3.0
    reconnect_delay_s: float = 1.0
    max_reconnect_delay_s: float = 10.0


class StreamConfigResponse(BaseModel):
    """Sanitized stream configuration returned by GET /api/config."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "missing", "invalid"]
    configured: bool
    config_path: str
    stream_url: Optional[str] = None
    auth_configured: bool = False
    reader: ReaderSettingsResponse = Field(default_factory=ReaderSettingsResponse)
    error: Optional[str] = None


class CalibrationRunSummary(BaseModel):
    """Summary of one calibration run under data/calibration/results/."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    intrinsics_path: Optional[str] = None
    has_intrinsics: bool
    has_report: bool
    has_per_image_errors: bool
    quality_status: str
    accepted: bool
    failed: bool
    provisional: bool
    rms_reprojection_error_px: Optional[float] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    views_used: Optional[int] = None
    dist_model: Optional[str] = None
    calibration_date: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    failed_checks: List[str] = Field(default_factory=list)
    error: Optional[str] = None


class CalibrationsResponse(BaseModel):
    """Summary of available camera calibration runs."""

    model_config = ConfigDict(extra="forbid")

    results_dir: str
    directory_exists: bool
    total_runs: int
    accepted_count: int
    provisional_count: int
    failed_count: int
    runs: List[CalibrationRunSummary] = Field(default_factory=list)


class PipelineStartRequest(BaseModel):
    """Configuration payload for starting the SUPRA vision pipeline."""

    model_config = ConfigDict(extra="forbid")

    calibration_run_id: Optional[str] = Field(
        default=None,
        description="Calibration run folder name inside data/calibration/results/.",
    )
    calibration_path: Optional[str] = Field(
        default=None,
        description="Relative path to camera_intrinsics.json inside data/calibration/results/.",
    )
    allow_provisional: bool = Field(
        default=False,
        description="Allow calibrations whose quality_status is not PASS.",
    )
    dictionary: str = Field(
        default="DICT_4X4_50",
        description="OpenCV ArUco predefined dictionary name.",
    )
    ids: Optional[List[int]] = Field(
        default=None,
        description="Optional allowlist of ArUco marker IDs.",
    )
    marker_size_m: float = Field(
        default=0.095,
        gt=0.0,
        description="Physical outer black-square marker side length in metres.",
    )
    ml_mode: Literal["none", "3class", "demo", "binary"] = Field(
        default="none",
        description="ML inference mode ('none', '3class', 'demo', or 'binary').",
    )
    ml_interval_s: float = Field(
        default=1.0,
        ge=0.0,
        description="Minimum interval between ML inference cycles in seconds.",
    )
    ml_threshold: Optional[float] = Field(
        default=None,
        ge=0.5,
        le=1.0,
        description="Confidence threshold in [0.5, 1.0] for 'binary' ML mode.",
    )
    record_pose_csv: bool = Field(
        default=False,
        description="Record per-frame camera-relative pose logs to data/logs/pose/.",
    )
    preview_width: int = Field(
        default=960,
        ge=0,
        description="Width in pixels for annotated preview frames (0 keeps full size).",
    )

    @field_validator("ids")
    @classmethod
    def _validate_ids(cls, value: Optional[List[int]]) -> Optional[List[int]]:
        if value is not None and any(marker_id < 0 for marker_id in value):
            raise ValueError("ids must contain non-negative integers.")
        return value

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> "PipelineStartRequest":
        if self.ml_threshold is not None and self.ml_mode != "binary":
            raise ValueError("ml_threshold is only supported when ml_mode is 'binary'.")
        if self.record_pose_csv and not (self.calibration_run_id or self.calibration_path):
            raise ValueError("record_pose_csv requires calibration_run_id or calibration_path.")
        return self


class PipelineConfigSnapshot(BaseModel):
    """Sanitized active pipeline configuration (no credentials)."""

    model_config = ConfigDict(extra="forbid")

    stream_url: Optional[str] = None
    dictionary: str = "DICT_4X4_50"
    allowed_ids: Optional[List[int]] = None
    marker_size_m: float = 0.095
    preview_width: int = 960
    calibration_run_id: Optional[str] = None
    calibration_path: Optional[str] = None
    allow_provisional: bool = False
    ml_mode: Literal["none", "3class", "demo", "binary"] = "none"
    ml_interval_s: float = 1.0
    ml_threshold: Optional[float] = None
    record_pose_csv: bool = False
    pose_csv_path: Optional[str] = None


class StreamMetricsSnapshot(BaseModel):
    """Latest StreamReader connection and framing telemetry."""

    model_config = ConfigDict(extra="forbid")

    state: str = "IDLE"
    is_connected: bool = False
    received_fps: float = 0.0
    frames_received: int = 0
    bytes_received: int = 0
    connects: int = 0
    disconnects: int = 0
    connect_attempts: int = 0
    bad_frames: int = 0
    resyncs: int = 0
    last_error: Optional[str] = None


class MarkerDetectionItem(BaseModel):
    """Single detected ArUco marker in pixel coordinates."""

    model_config = ConfigDict(extra="forbid")

    marker_id: int
    corners_px: List[List[float]]
    center_px: List[float]
    mean_side_px: float
    area_px: float


class MarkerPoseItem(BaseModel):
    """Camera-relative marker pose (T_C_M), never global UAV position."""

    model_config = ConfigDict(extra="forbid")

    marker_id: int
    status: str
    valid: bool
    pose_frame: Literal["camera_relative_marker"] = "camera_relative_marker"
    calibration_accepted: bool
    provisional: bool
    marker_size_m: float
    tvec_m: Optional[List[float]] = None
    rvec: Optional[List[float]] = None
    distance_m: Optional[float] = None
    tilt_deg: Optional[float] = None
    reprojection_rms_px: Optional[float] = None
    reprojection_max_px: Optional[float] = None
    ambiguity_ratio: Optional[float] = None
    detail: str = ""


class DetectionSummarySnapshot(BaseModel):
    """ArUco detection loop counters and current-frame markers."""

    model_config = ConfigDict(extra="forbid")

    frames_processed: int = 0
    frames_skipped: int = 0
    decode_failures: int = 0
    frames_with_markers: int = 0
    frames_without_markers: int = 0
    rejected_candidates_total: int = 0
    processing_fps: float = 0.0
    mean_processing_fps: Optional[float] = None
    detect_ms_mean: Optional[float] = None
    detect_ms_max: Optional[float] = None
    last_frame_seq: Optional[int] = None
    current_ids: List[int] = Field(default_factory=list)
    current_detections: List[MarkerDetectionItem] = Field(default_factory=list)
    per_id: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


class PoseSummarySnapshot(BaseModel):
    """Camera-relative ArUco pose estimation telemetry."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    pose_frame: Literal["camera_relative_marker"] = "camera_relative_marker"
    note: str = "Camera-relative marker pose (T_C_M), not global UAV position."
    calibration_run_id: Optional[str] = None
    quality_status: Optional[str] = None
    calibration_accepted: bool = False
    provisional: bool = False
    current_frame_size_ok: bool = True
    frames_with_pose_attempt: int = 0
    pose_ms_mean: Optional[float] = None
    status_counts: Dict[str, int] = Field(default_factory=dict)
    frames_refused_size_mismatch: int = 0
    last_size_mismatch: str = ""
    current_poses: List[MarkerPoseItem] = Field(default_factory=list)
    per_id: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


class MlStatusSnapshot(BaseModel):
    """Asynchronous solar-panel ML worker telemetry."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["none", "3class", "demo", "binary"] = "none"
    enabled: bool = False
    available: bool = False
    running: bool = False
    model_trained: bool = False
    experimental: bool = False
    unavailable_reason: Optional[str] = None
    last_frame_seq: int = 0
    inferences_completed: int = 0
    inference_errors: int = 0
    frames_skipped_total: int = 0
    inference_interval_s: float = 1.0
    last_error: Optional[str] = None
    latest_result: Optional[Dict[str, Any]] = None


class PipelineStatusResponse(BaseModel):
    """Unified status response for GET /api/pipeline/status and start/stop actions."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["idle", "starting", "running", "stopping", "error"]
    running: bool
    started_at_utc: Optional[str] = None
    has_frame: bool = False
    last_error: Optional[str] = None
    config: Optional[PipelineConfigSnapshot] = None
    stream: StreamMetricsSnapshot = Field(default_factory=StreamMetricsSnapshot)
    detection: DetectionSummarySnapshot = Field(default_factory=DetectionSummarySnapshot)
    pose: PoseSummarySnapshot = Field(default_factory=PoseSummarySnapshot)
    ml: MlStatusSnapshot = Field(default_factory=MlStatusSnapshot)


class ImuVectorReading(BaseModel):
    """Single 3-axis IMU sensor reading (raw phone sensor frame)."""

    model_config = ConfigDict(extra="forbid")

    timestamp_ns: int
    values: List[float]
    accuracy: int
    bias: Optional[List[float]] = None


class ImuPacketSnapshot(BaseModel):
    """Validated Android IMU telemetry packet (raw sensor frame only)."""

    model_config = ConfigDict(extra="forbid")

    packet_sequence: int
    received_at_utc: str
    accelerometer: ImuVectorReading
    gyroscope: ImuVectorReading
    magnetometer: ImuVectorReading
    note: str = (
        "Raw IMU sensor telemetry (accelerometer, gyroscope, magnetometer); "
        "does not provide global UAV positioning."
    )


class ImuStatusResponse(BaseModel):
    """IMU WebSocket ingestion connection, sequence, and CSV logging status."""

    model_config = ConfigDict(extra="forbid")

    connected: bool = False
    active_clients: int = 0
    last_connected_at_utc: Optional[str] = None
    last_disconnected_at_utc: Optional[str] = None
    last_packet_at_utc: Optional[str] = None
    last_sequence: Optional[int] = None
    packets_received: int = 0
    packets_accepted: int = 0
    packets_invalid: int = 0
    packets_duplicate: int = 0
    packets_missing: int = 0
    history_size: int = 0
    history_capacity: int = 500
    csv_logging_enabled: bool = True
    csv_active: bool = False
    csv_path: Optional[str] = None
    csv_rows_written: int = 0
    last_error: Optional[str] = None
    note: str = "Raw IMU sensor telemetry only; does not provide global UAV positioning."


class ImuLatestResponse(BaseModel):
    """Latest accepted IMU packet snapshot."""

    model_config = ConfigDict(extra="forbid")

    has_telemetry: bool = False
    connected: bool = False
    latest: Optional[ImuPacketSnapshot] = None
    note: str = "Raw IMU sensor telemetry only; does not provide global UAV positioning."


class ImuHistoryResponse(BaseModel):
    """Bounded in-memory history of recent accepted IMU packets."""

    model_config = ConfigDict(extra="forbid")

    connected: bool = False
    total_buffered: int = 0
    returned_count: int = 0
    items: List[ImuPacketSnapshot] = Field(default_factory=list)
    note: str = "Raw IMU sensor telemetry only; does not provide global UAV positioning."


class InspectionCreateRequest(BaseModel):
    """What the operator adds when saving the current camera view as an inspection."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    panel_id: str = Field(default="", max_length=64)
    human_label: Optional[Literal["Clean", "Dusty"]] = None
    possible_damage: bool = False
    notes: str = Field(default="", max_length=500)


class InspectionRecord(BaseModel):
    """One inspection. Null means the value is unavailable, never zero."""

    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    inspection_id: str
    inspection_timestamp_ist: str
    source_type: str = ""
    image_filename: Optional[str] = None
    image_path: Optional[str] = None
    image_sha256: Optional[str] = None
    image_capture_time: Optional[str] = None
    panel_id: Optional[str] = None
    predicted_class: Optional[str] = None
    model_class_label: Optional[str] = None
    confidence_pct: Optional[float] = None
    dusty_score_pct: Optional[float] = None
    clean_score_pct: Optional[float] = None
    decision_threshold_pct: Optional[float] = None
    model_name: Optional[str] = None
    model_checkpoint: Optional[str] = None
    model_checkpoint_sha256: Optional[str] = None
    human_verified_label: Optional[str] = None
    human_label_source: Optional[str] = None
    prediction_matches_label: Optional[str] = None
    camera_status: Optional[str] = None
    frame_number: Optional[int] = None
    aruco_marker_id: Optional[int] = None
    position_x_m: Optional[float] = None
    position_y_m: Optional[float] = None
    position_z_m: Optional[float] = None
    pose_validity: Optional[str] = None
    inspection_status: str = "Completed"
    possible_physical_defect_visual_review: Optional[str] = None
    observations: Optional[str] = None
    observation_source: Optional[str] = None
    imu_status: Optional[str] = None
    gps_status: Optional[str] = None
    report_id: Optional[str] = None


class InspectionReportFile(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    size_bytes: int


class InspectionReportSummary(BaseModel):
    model_config = ConfigDict(extra="ignore")

    report_id: str
    inspection_count: int
    files: List[InspectionReportFile] = Field(default_factory=list)
    pdf_error: Optional[str] = None


class InspectionStatistics(BaseModel):
    """Counts over the listed inspections. Metrics need human labels, otherwise they are null."""

    model_config = ConfigDict(extra="ignore")

    total: int = 0
    completed: int = 0
    not_completed: int = 0
    identified_panels: int = 0
    clean: int = 0
    dusty: int = 0
    damaged: Optional[int] = None
    uncertain: int = 0
    no_prediction: int = 0
    possible_damage_reported: int = 0
    average_confidence_pct: Optional[float] = None
    labelled: int = 0
    labelled_correct: int = 0


class InspectionHistoryResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    inspections: List[InspectionRecord] = Field(default_factory=list)
    statistics: InspectionStatistics = Field(default_factory=InspectionStatistics)
    reports: List[InspectionReportSummary] = Field(default_factory=list)
    not_yet_reported: int = 0
    report_in_progress: bool = False
