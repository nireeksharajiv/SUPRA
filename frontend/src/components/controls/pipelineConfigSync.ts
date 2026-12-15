import type {
  MlMode,
  PipelineLifecycleStatus,
  PipelineStartRequest,
  PipelineStatusResponse,
} from '../../types/api'

export interface PipelineControlsState {
  calibrationRunId: string
  allowProvisional: boolean
  dictionary: string
  markerSizeText: string
  mlMode: MlMode
  mlIntervalText: string
  mlThresholdText: string
  recordPoseCsv: boolean
}

export interface PipelineSyncState {
  controls: PipelineControlsState
  lastBackendSignature: string | null
  userEditedWhileIdle: boolean
}

export type BuildStartPayloadResult =
  | { ok: true; payload: PipelineStartRequest }
  | { ok: false; error: string }

export function createDefaultControlsState(): PipelineControlsState {
  return {
    calibrationRunId: '',
    allowProvisional: false,
    dictionary: 'DICT_4X4_50',
    markerSizeText: '0.095',
    mlMode: 'none',
    mlIntervalText: '1.0',
    mlThresholdText: '',
    recordPoseCsv: false,
  }
}

export function createInitialPipelineSyncState(): PipelineSyncState {
  return {
    controls: createDefaultControlsState(),
    lastBackendSignature: null,
    userEditedWhileIdle: false,
  }
}

export function isPipelineActiveStatus(status: PipelineLifecycleStatus | undefined): boolean {
  return status === 'starting' || status === 'running' || status === 'stopping'
}

export function formatPipelineInterval(intervalS: number): string {
  if (!Number.isFinite(intervalS) || intervalS < 0) {
    return '1.0'
  }
  return Number.isInteger(intervalS) ? intervalS.toFixed(1) : String(intervalS)
}

export function controlsStateFromPipeline(
  pipeline: PipelineStatusResponse,
): PipelineControlsState | null {
  const cfg = pipeline.config
  const fallbackRunId = pipeline.pose.enabled ? (pipeline.pose.calibration_run_id ?? '') : ''

  if (!cfg) {
    if (!pipeline.pose.enabled) {
      return null
    }
    return {
      ...createDefaultControlsState(),
      calibrationRunId: fallbackRunId,
    }
  }

  const calibrationRunId = cfg.calibration_run_id ?? fallbackRunId
  return {
    calibrationRunId,
    allowProvisional: Boolean(cfg.allow_provisional),
    dictionary: cfg.dictionary || 'DICT_4X4_50',
    markerSizeText: String(cfg.marker_size_m),
    mlMode: cfg.ml_mode ?? 'none',
    mlIntervalText: formatPipelineInterval(cfg.ml_interval_s),
    mlThresholdText:
      cfg.ml_threshold !== null && cfg.ml_threshold !== undefined ? String(cfg.ml_threshold) : '',
    recordPoseCsv: calibrationRunId.length > 0 ? Boolean(cfg.record_pose_csv) : false,
  }
}

export function getPipelineConfigSignature(pipeline: PipelineStatusResponse): string | null {
  const cfg = pipeline.config
  if (!cfg && !pipeline.pose.enabled) {
    return null
  }
  return JSON.stringify({
    startedAt: pipeline.started_at_utc,
    config: cfg
      ? {
          dictionary: cfg.dictionary,
          allowed_ids: cfg.allowed_ids,
          marker_size_m: cfg.marker_size_m,
          preview_width: cfg.preview_width,
          calibration_run_id: cfg.calibration_run_id,
          calibration_path: cfg.calibration_path,
          allow_provisional: cfg.allow_provisional,
          ml_mode: cfg.ml_mode,
          ml_interval_s: cfg.ml_interval_s,
          ml_threshold: cfg.ml_threshold,
          record_pose_csv: cfg.record_pose_csv,
        }
      : null,
    poseCalibrationRunId: pipeline.pose.enabled ? pipeline.pose.calibration_run_id : null,
  })
}

export function reconcileControlsWithPipeline(
  prev: PipelineSyncState,
  pipeline: PipelineStatusResponse | null,
): PipelineSyncState {
  if (!pipeline) {
    return prev
  }

  const hydrated = controlsStateFromPipeline(pipeline)
  const signature = getPipelineConfigSignature(pipeline)
  if (!hydrated || signature === null) {
    return prev
  }

  const active = isPipelineActiveStatus(pipeline.status)
  const signatureChanged = signature !== prev.lastBackendSignature

  if (active) {
    if (!signatureChanged && !prev.userEditedWhileIdle) {
      return prev
    }
    return {
      controls: hydrated,
      lastBackendSignature: signature,
      userEditedWhileIdle: false,
    }
  }

  // Pipeline is idle or error: hydrate only on initial backend config discovery
  // (or an external config change when the user hasn't edited local controls).
  if (!prev.userEditedWhileIdle && signatureChanged) {
    return {
      controls: hydrated,
      lastBackendSignature: signature,
      userEditedWhileIdle: false,
    }
  }

  return prev
}

export function applyUserControlsEdit(
  prev: PipelineSyncState,
  updater: (controls: PipelineControlsState) => PipelineControlsState,
): PipelineSyncState {
  return {
    controls: updater(prev.controls),
    lastBackendSignature: prev.lastBackendSignature,
    userEditedWhileIdle: true,
  }
}

export function buildPipelineStartPayload(
  controls: PipelineControlsState,
  backendPipeline?: PipelineStatusResponse | null,
): BuildStartPayloadResult {
  const parsedInterval = Number(controls.mlIntervalText)
  if (!Number.isFinite(parsedInterval) || parsedInterval < 0) {
    return { ok: false, error: 'ML interval must be a number >= 0 seconds.' }
  }

  const parsedMarkerSize = Number(controls.markerSizeText)
  if (!Number.isFinite(parsedMarkerSize) || parsedMarkerSize <= 0) {
    return { ok: false, error: 'Marker size must be greater than 0 metres.' }
  }

  let parsedThreshold: number | null = null
  if (controls.mlMode === 'binary' && controls.mlThresholdText.trim().length > 0) {
    const candidate = Number(controls.mlThresholdText)
    if (!Number.isFinite(candidate) || candidate < 0.5 || candidate > 1.0) {
      return { ok: false, error: 'Binary ML threshold must be between 0.50 and 1.00.' }
    }
    parsedThreshold = candidate
  }

  const effectiveCalibrationId =
    controls.calibrationRunId.trim().length > 0 ? controls.calibrationRunId.trim() : null

  if (controls.recordPoseCsv && effectiveCalibrationId === null) {
    return {
      ok: false,
      error: 'Recording pose CSV requires selecting a calibration run.',
    }
  }

  const backendCfg = backendPipeline?.config
  const customCalibrationPath =
    effectiveCalibrationId !== null &&
    backendCfg?.calibration_run_id === effectiveCalibrationId &&
    backendCfg.calibration_path &&
    backendCfg.calibration_path !== `${effectiveCalibrationId}/camera_intrinsics.json`
      ? backendCfg.calibration_path
      : null

  const payload: PipelineStartRequest = {
    ...(customCalibrationPath
      ? { calibration_path: customCalibrationPath }
      : { calibration_run_id: effectiveCalibrationId }),
    allow_provisional: controls.allowProvisional,
    dictionary: controls.dictionary,
    marker_size_m: parsedMarkerSize,
    ml_mode: controls.mlMode,
    ml_interval_s: parsedInterval,
    ml_threshold: controls.mlMode === 'binary' ? parsedThreshold : null,
    record_pose_csv: effectiveCalibrationId !== null ? controls.recordPoseCsv : false,
  }

  return { ok: true, payload }
}
