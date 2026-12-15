import assert from 'node:assert/strict'
import test from 'node:test'
import {
  applyUserControlsEdit,
  buildPipelineStartPayload,
  controlsStateFromPipeline,
  createDefaultControlsState,
  createInitialPipelineSyncState,
  reconcileControlsWithPipeline,
} from '../src/components/controls/pipelineConfigSync.ts'
import type { PipelineStatusResponse } from '../src/types/api.ts'

function makePipelineStatus(overrides: Partial<PipelineStatusResponse> = {}): PipelineStatusResponse {
  return {
    status: 'idle',
    running: false,
    started_at_utc: null,
    has_frame: false,
    last_error: null,
    config: null,
    stream: {
      state: 'IDLE',
      is_connected: false,
      received_fps: 0,
      frames_received: 0,
      bytes_received: 0,
      connects: 0,
      disconnects: 0,
      connect_attempts: 0,
      bad_frames: 0,
      resyncs: 0,
      last_error: null,
    },
    detection: {
      frames_processed: 0,
      frames_skipped: 0,
      decode_failures: 0,
      frames_with_markers: 0,
      frames_without_markers: 0,
      rejected_candidates_total: 0,
      processing_fps: 0,
      mean_processing_fps: null,
      detect_ms_mean: null,
      detect_ms_max: null,
      last_frame_seq: null,
      current_ids: [],
      current_detections: [],
      per_id: {},
    },
    pose: {
      enabled: false,
      pose_frame: 'camera_relative_marker',
      note: 'Camera-relative marker pose (T_C_M), not global UAV position.',
      calibration_run_id: null,
      quality_status: null,
      calibration_accepted: false,
      provisional: false,
      current_frame_size_ok: true,
      frames_with_pose_attempt: 0,
      pose_ms_mean: null,
      status_counts: {},
      frames_refused_size_mismatch: 0,
      last_size_mismatch: '',
      current_poses: [],
      per_id: {},
    },
    ml: {
      mode: 'none',
      enabled: false,
      available: false,
      running: false,
      model_trained: false,
      experimental: false,
      unavailable_reason: null,
      last_frame_seq: 0,
      inferences_completed: 0,
      inference_errors: 0,
      frames_skipped_total: 0,
      inference_interval_s: 1.0,
      last_error: null,
      latest_result: null,
    },
    ...overrides,
  }
}

test('hydrates controls on initial load when backend pipeline is already running', () => {
  const runningPipeline = makePipelineStatus({
    status: 'running',
    running: true,
    started_at_utc: '2026-12-15T18:23:38+00:00',
    config: {
      stream_url: 'http://172.16.10.97:4747/video',
      dictionary: 'DICT_4X4_50',
      allowed_ids: null,
      marker_size_m: 0.095,
      preview_width: 960,
      calibration_run_id: '20261215_162610_20261215_175303',
      calibration_path: '20261215_162610_20261215_175303/camera_intrinsics.json',
      allow_provisional: false,
      ml_mode: 'none',
      ml_interval_s: 1.0,
      ml_threshold: null,
      record_pose_csv: true,
      pose_csv_path: 'data/logs/pose/pose_20261215_235338.csv',
    },
    pose: {
      ...makePipelineStatus().pose,
      enabled: true,
      calibration_run_id: '20261215_162610_20261215_175303',
      quality_status: 'PASS',
      calibration_accepted: true,
      provisional: false,
    },
  })

  const initial = createInitialPipelineSyncState()
  const synced = reconcileControlsWithPipeline(initial, runningPipeline)

  assert.equal(synced.controls.calibrationRunId, '20261215_162610_20261215_175303')
  assert.equal(synced.controls.recordPoseCsv, true)
  assert.equal(synced.controls.markerSizeText, '0.095')
  assert.equal(synced.controls.dictionary, 'DICT_4X4_50')
  assert.equal(synced.controls.mlMode, 'none')
  assert.equal(synced.controls.allowProvisional, false)
  assert.equal(synced.userEditedWhileIdle, false)
})

test('preserves active settings when stopping pipeline and protects user edits during idle polling', () => {
  const runningPipeline = makePipelineStatus({
    status: 'running',
    running: true,
    started_at_utc: '2026-12-15T18:23:38+00:00',
    config: {
      stream_url: 'http://172.16.10.97:4747/video',
      dictionary: 'DICT_5X5_50',
      allowed_ids: null,
      marker_size_m: 0.12,
      preview_width: 960,
      calibration_run_id: '20261215_162610_20261215_175303',
      calibration_path: '20261215_162610_20261215_175303/camera_intrinsics.json',
      allow_provisional: true,
      ml_mode: 'binary',
      ml_interval_s: 2.5,
      ml_threshold: 0.8,
      record_pose_csv: true,
      pose_csv_path: 'data/logs/pose/pose_20261215_235338.csv',
    },
    pose: {
      ...makePipelineStatus().pose,
      enabled: true,
      calibration_run_id: '20261215_162610_20261215_175303',
    },
  })

  let state = reconcileControlsWithPipeline(createInitialPipelineSyncState(), runningPipeline)

  // Stopping transitions backend to idle while keeping the previous config snapshot.
  const stoppedPipeline = makePipelineStatus({
    ...runningPipeline,
    status: 'idle',
    running: false,
    pose: { ...makePipelineStatus().pose, enabled: false },
  })
  state = reconcileControlsWithPipeline(state, stoppedPipeline)
  assert.equal(state.controls.calibrationRunId, '20261215_162610_20261215_175303')
  assert.equal(state.controls.recordPoseCsv, true)
  assert.equal(state.controls.dictionary, 'DICT_5X5_50')
  assert.equal(state.controls.markerSizeText, '0.12')
  assert.equal(state.controls.mlMode, 'binary')
  assert.equal(state.controls.mlThresholdText, '0.8')

  // User modifies settings while idle; subsequent idle polls must NOT overwrite them.
  state = applyUserControlsEdit(state, (prev) => ({
    ...prev,
    calibrationRunId: 'other_run',
    markerSizeText: '0.080',
    recordPoseCsv: false,
  }))
  state = reconcileControlsWithPipeline(state, stoppedPipeline)
  assert.equal(state.controls.calibrationRunId, 'other_run')
  assert.equal(state.controls.markerSizeText, '0.080')
  assert.equal(state.controls.recordPoseCsv, false)
  assert.equal(state.userEditedWhileIdle, true)

  // External start to running becomes authoritative again.
  const externalRun = makePipelineStatus({
    ...runningPipeline,
    started_at_utc: '2026-12-15T18:30:00+00:00',
  })
  state = reconcileControlsWithPipeline(state, externalRun)
  assert.equal(state.controls.calibrationRunId, '20261215_162610_20261215_175303')
  assert.equal(state.controls.recordPoseCsv, true)
  assert.equal(state.userEditedWhileIdle, false)
})

test('does not overwrite controls when backend starts idle with null config', () => {
  const idleEmpty = makePipelineStatus({ status: 'idle', config: null })
  let state = createInitialPipelineSyncState()
  state = applyUserControlsEdit(state, (prev) => ({
    ...prev,
    calibrationRunId: '20261215_162610_20261215_175303',
    recordPoseCsv: true,
  }))
  state = reconcileControlsWithPipeline(state, idleEmpty)

  assert.equal(state.controls.calibrationRunId, '20261215_162610_20261215_175303')
  assert.equal(state.controls.recordPoseCsv, true)
  assert.equal(controlsStateFromPipeline(idleEmpty), null)
})

test('builds start payload accurately and validates invalid combinations', () => {
  const validControls = {
    ...createDefaultControlsState(),
    calibrationRunId: '20261215_162610_20261215_175303',
    allowProvisional: false,
    dictionary: 'DICT_4X4_50',
    markerSizeText: '0.095',
    mlMode: 'binary' as const,
    mlIntervalText: '1.5',
    mlThresholdText: '0.75',
    recordPoseCsv: true,
  }
  const ok = buildPipelineStartPayload(validControls)
  assert.equal(ok.ok, true)
  if (ok.ok) {
    assert.deepEqual(ok.payload, {
      calibration_run_id: '20261215_162610_20261215_175303',
      allow_provisional: false,
      dictionary: 'DICT_4X4_50',
      marker_size_m: 0.095,
      ml_mode: 'binary',
      ml_interval_s: 1.5,
      ml_threshold: 0.75,
      record_pose_csv: true,
    })
  }

  const badCsv = buildPipelineStartPayload({
    ...createDefaultControlsState(),
    calibrationRunId: '',
    recordPoseCsv: true,
  })
  assert.equal(badCsv.ok, false)

  const badMarker = buildPipelineStartPayload({
    ...createDefaultControlsState(),
    markerSizeText: '-0.05',
  })
  assert.equal(badMarker.ok, false)
})
