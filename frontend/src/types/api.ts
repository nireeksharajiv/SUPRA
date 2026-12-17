/**
 * TypeScript interfaces mirroring SUPRA-UAV backend Pydantic v2 schemas
 * (`backend/schemas.py`) and FastAPI router contracts.
 */

export interface DependencyStatus {
  available: boolean
  version: string | null
  aruco_available: boolean | null
  cuda_available: boolean | null
}

export type HealthStatus = 'ok' | 'degraded'

export interface HealthResponse {
  application: string
  status: HealthStatus
  backend_version: string
  python_version: string
  opencv: DependencyStatus
  pytorch: DependencyStatus
}

export interface ReaderSettingsResponse {
  connect_timeout_s: number
  read_timeout_s: number
  reconnect_delay_s: number
  max_reconnect_delay_s: number
}

export type StreamConfigStatus = 'ok' | 'missing' | 'invalid'

export interface StreamConfigResponse {
  status: StreamConfigStatus
  configured: boolean
  config_path: string
  stream_url: string | null
  auth_configured: boolean
  reader: ReaderSettingsResponse
  error: string | null
}

export interface CalibrationRunSummary {
  run_id: string
  intrinsics_path: string | null
  has_intrinsics: boolean
  has_report: boolean
  has_per_image_errors: boolean
  quality_status: string
  accepted: boolean
  failed: boolean
  provisional: boolean
  rms_reprojection_error_px: number | null
  image_width: number | null
  image_height: number | null
  views_used: number | null
  dist_model: string | null
  calibration_date: string | null
  warnings: string[]
  failed_checks: string[]
  error: string | null
}

export interface CalibrationsResponse {
  results_dir: string
  directory_exists: boolean
  total_runs: number
  accepted_count: number
  provisional_count: number
  failed_count: number
  runs: CalibrationRunSummary[]
}

export type MlMode = 'none' | '3class' | 'demo' | 'binary'

export interface PipelineStartRequest {
  calibration_run_id?: string | null
  calibration_path?: string | null
  allow_provisional?: boolean
  dictionary?: string
  ids?: number[] | null
  marker_size_m?: number
  ml_mode?: MlMode
  ml_interval_s?: number
  ml_threshold?: number | null
  record_pose_csv?: boolean
  preview_width?: number
}

export interface PipelineConfigSnapshot {
  stream_url: string | null
  dictionary: string
  allowed_ids: number[] | null
  marker_size_m: number
  preview_width: number
  calibration_run_id: string | null
  calibration_path: string | null
  allow_provisional: boolean
  ml_mode: MlMode
  ml_interval_s: number
  ml_threshold: number | null
  record_pose_csv: boolean
  pose_csv_path: string | null
}

export interface StreamMetricsSnapshot {
  state: string
  is_connected: boolean
  received_fps: number
  frames_received: number
  bytes_received: number
  connects: number
  disconnects: number
  connect_attempts: number
  bad_frames: number
  resyncs: number
  last_error: string | null
}

export interface MarkerDetectionItem {
  marker_id: number
  corners_px: number[][]
  center_px: number[]
  mean_side_px: number
  area_px: number
}

export interface MarkerDetectionPerIdStats {
  frames_seen: number
  detection_rate: number
  mean_side_px: number | null
}

export interface DetectionSummarySnapshot {
  frames_processed: number
  frames_skipped: number
  decode_failures: number
  frames_with_markers: number
  frames_without_markers: number
  rejected_candidates_total: number
  processing_fps: number
  mean_processing_fps: number | null
  detect_ms_mean: number | null
  detect_ms_max: number | null
  last_frame_seq: number | null
  current_ids: number[]
  current_detections: MarkerDetectionItem[]
  per_id: Record<string, MarkerDetectionPerIdStats>
}

export type PoseFrame = 'camera_relative_marker'

export interface MarkerPoseItem {
  marker_id: number
  status: string
  valid: boolean
  pose_frame: PoseFrame
  calibration_accepted: boolean
  provisional: boolean
  marker_size_m: number
  tvec_m: number[] | null
  rvec: number[] | null
  distance_m: number | null
  tilt_deg: number | null
  reprojection_rms_px: number | null
  reprojection_max_px: number | null
  ambiguity_ratio: number | null
  detail: string
}

export interface MarkerPosePerIdStats {
  valid: number
  invalid: number
  mean_distance_m: number | null
  distance_sd_m: number | null
}

export interface PoseSummarySnapshot {
  enabled: boolean
  pose_frame: PoseFrame
  note: string
  calibration_run_id: string | null
  quality_status: string | null
  calibration_accepted: boolean
  provisional: boolean
  current_frame_size_ok: boolean
  frames_with_pose_attempt: number
  pose_ms_mean: number | null
  status_counts: Record<string, number>
  frames_refused_size_mismatch: number
  last_size_mismatch: string
  current_poses: MarkerPoseItem[]
  per_id: Record<string, MarkerPosePerIdStats>
}

export type MlPredictionStatus = 'classified' | 'uncertain' | 'untrained_demo'

export interface MlPredictionSnapshot {
  predicted_class: string | null
  raw_prediction: string
  confidence: number
  status: MlPredictionStatus
  model_trained: boolean
  inference_time_ms: number
  probabilities: Record<string, number>
  model_type?: string
  positive_class?: string
  dirty_probability?: number
  confidence_threshold?: number
  confidence_scale?: string
  preprocess_ms?: number
  experimental?: boolean
  scope?: string
}

export interface MlLatestResult {
  frame_seq: number
  frame_part_index: number
  frame_arrival_time: number
  frame_arrival_mono: number
  frames_in_read: number
  frames_skipped_before: number
  prediction: MlPredictionSnapshot
  worker_time: number
  clock: string
  inference_started_mono: number
  inference_finished_mono: number
  frame_age_at_start_ms: number
  decode_ms: number
  classify_ms: number
  model_inference_ms: number | null
  arrival_to_result_ms: number
  /** Seconds since the result was produced, measured when status was read. */
  result_age_s?: number | null
}

export interface MlStatusSnapshot {
  mode: MlMode
  enabled: boolean
  available: boolean
  running: boolean
  model_trained: boolean
  experimental: boolean
  unavailable_reason: string | null
  last_frame_seq: number
  inferences_completed: number
  inference_errors: number
  frames_skipped_total: number
  inference_interval_s: number
  last_error: string | null
  latest_result: MlLatestResult | null
}

export type PipelineLifecycleStatus = 'idle' | 'starting' | 'running' | 'stopping' | 'error'

export interface PipelineStatusResponse {
  status: PipelineLifecycleStatus
  running: boolean
  started_at_utc: string | null
  has_frame: boolean
  last_error: string | null
  config: PipelineConfigSnapshot | null
  stream: StreamMetricsSnapshot
  detection: DetectionSummarySnapshot
  pose: PoseSummarySnapshot
  ml: MlStatusSnapshot
}

export interface ImuVectorReading {
  timestamp_ns: number
  values: number[]
  accuracy: number
  bias: number[] | null
}

export interface ImuPacketSnapshot {
  packet_sequence: number
  received_at_utc: string
  accelerometer: ImuVectorReading
  gyroscope: ImuVectorReading
  magnetometer: ImuVectorReading
  note: string
}

export interface ImuStatusResponse {
  connected: boolean
  active_clients: number
  last_connected_at_utc: string | null
  last_disconnected_at_utc: string | null
  last_packet_at_utc: string | null
  last_sequence: number | null
  packets_received: number
  packets_accepted: number
  packets_invalid: number
  packets_duplicate: number
  packets_missing: number
  history_size: number
  history_capacity: number
  csv_logging_enabled: boolean
  csv_active: boolean
  csv_path: string | null
  csv_rows_written: number
  last_error: string | null
  note: string
}

export interface ImuLatestResponse {
  has_telemetry: boolean
  connected: boolean
  latest: ImuPacketSnapshot | null
  note: string
}

export interface ImuHistoryResponse {
  connected: boolean
  total_buffered: number
  returned_count: number
  items: ImuPacketSnapshot[]
  note: string
}

export interface GpsLatestResponse {
  available: boolean
  latitude: number | null
  longitude: number | null
  altitude_m: number | null
  accuracy_m: number | null
  /** Ground speed in m/s; null when the phone does not report it. */
  speed_mps?: number | null
  fix_status: string | null
  connection_status: string
  receiver_status: string
  status: string
  last_update_timestamp_utc: string | null
  data_age_seconds: number | null
  packet_fresh: boolean
  is_fresh: boolean
  is_stale: boolean
}

export interface FastApiValidationErrorItem {
  loc: Array<string | number>
  msg: string
  type: string
}

export interface ApiErrorPayload {
  detail?: string | FastApiValidationErrorItem[]
}

export interface InspectionCreateRequest {
  panel_id?: string
  human_label?: 'Clean' | 'Dusty' | null
  possible_damage?: boolean
  notes?: string
}

/** Null means the value is unavailable, never zero. */
export interface InspectionRecord {
  inspection_id: string
  inspection_timestamp_ist: string
  source_type: string
  image_filename: string | null
  image_sha256: string | null
  panel_id: string | null
  predicted_class: string | null
  model_class_label: string | null
  confidence_pct: number | null
  dusty_score_pct: number | null
  model_name: string | null
  human_verified_label: string | null
  prediction_matches_label: string | null
  frame_number: number | null
  aruco_marker_id: number | null
  position_x_m: number | null
  position_y_m: number | null
  position_z_m: number | null
  pose_validity: string | null
  inspection_status: string
  possible_physical_defect_visual_review: string | null
  observations: string | null
  observation_source: string | null
  report_id: string | null
}

export interface InspectionStatistics {
  total: number
  completed: number
  not_completed: number
  identified_panels: number
  clean: number
  dusty: number
  damaged: number | null
  uncertain: number
  no_prediction: number
  possible_damage_reported: number
  average_confidence_pct: number | null
  labelled: number
  labelled_correct: number
}

export interface InspectionReportSummary {
  report_id: string
  inspection_count: number
  files: Array<{ name: string; size_bytes: number }>
  pdf_error: string | null
}

export interface InspectionHistoryResponse {
  inspections: InspectionRecord[]
  statistics: InspectionStatistics
  reports: InspectionReportSummary[]
  not_yet_reported: number
  report_in_progress: boolean
}
