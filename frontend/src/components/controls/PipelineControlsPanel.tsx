import { useId, useState } from 'react'
import {
  AlertTriangle,
  Play,
  Sliders,
  Square,
  X,
} from 'lucide-react'
import type {
  CalibrationsResponse,
  MlMode,
  PipelineStartRequest,
  PipelineStatusResponse,
  StreamConfigResponse,
} from '../../types/api'
import { DashboardPanel } from '../common/DashboardPanel'
import { StatusBadge } from '../common/StatusBadge'
import { derivePipelineStatus, formatIsoTimestamp } from '../common/statusHelpers'

const ARUCO_DICTIONARIES = [
  'DICT_4X4_50',
  'DICT_4X4_100',
  'DICT_5X5_50',
  'DICT_6X6_50',
] as const

const ML_MODE_OPTIONS: ReadonlyArray<{ value: MlMode; label: string }> = [
  { value: 'none', label: 'None (Disabled)' },
  { value: '3class', label: '3-Class Solar (Requires checkpoint)' },
  { value: 'demo', label: 'Untrained Demo (Testing only)' },
  { value: 'binary', label: 'Binary SolNet (Experimental clean/dirty)' },
]

export interface PipelineControlsPanelProps {
  pipeline: PipelineStatusResponse | null
  pipelineError: string | null
  config: StreamConfigResponse | null
  configError: string | null
  calibrations: CalibrationsResponse | null
  calibrationsError: string | null
  isStarting: boolean
  isStopping: boolean
  actionError: string | null
  onClearActionError: () => void
  selectedCalibrationRunId: string
  onSelectCalibrationRunId: (runId: string) => void
  onStartPipeline: (payload: PipelineStartRequest) => Promise<PipelineStatusResponse | null>
  onStopPipeline: () => Promise<PipelineStatusResponse | null>
}

export function PipelineControlsPanel({
  pipeline,
  pipelineError,
  config,
  configError,
  calibrations,
  calibrationsError,
  isStarting,
  isStopping,
  actionError,
  onClearActionError,
  selectedCalibrationRunId,
  onSelectCalibrationRunId,
  onStartPipeline,
  onStopPipeline,
}: PipelineControlsPanelProps) {
  const calibSelectId = useId()
  const allowProvisionalId = useId()
  const mlModeSelectId = useId()
  const mlIntervalId = useId()
  const mlThresholdId = useId()
  const dictSelectId = useId()
  const markerSizeId = useId()
  const recordCsvId = useId()

  const [allowProvisional, setAllowProvisional] = useState(false)
  const [mlMode, setMlMode] = useState<MlMode>('none')
  const [mlIntervalText, setMlIntervalText] = useState('1.0')
  const [mlThresholdText, setMlThresholdText] = useState('')
  const [dictionary, setDictionary] = useState<string>('DICT_4X4_50')
  const [markerSizeText, setMarkerSizeText] = useState('0.095')
  const [recordPoseCsv, setRecordPoseCsv] = useState(false)
  const [formValidationError, setFormValidationError] = useState<string | null>(null)

  const pipelineStatus = pipeline?.status ?? 'idle'
  const pipelineIndicator = derivePipelineStatus(pipeline, pipelineError)
  const isBusy = isStarting || isStopping
  const canStart =
    !isBusy && pipelineStatus !== 'running' && pipelineStatus !== 'starting' && pipelineStatus !== 'stopping'
  const canStop =
    !isBusy && (pipelineStatus === 'running' || pipelineStatus === 'starting' || pipelineStatus === 'error')

  const runs = calibrations?.runs ?? []
  const selectedRun = runs.find((run) => run.run_id === selectedCalibrationRunId) ?? null
  const calibrationIsNonPass = selectedRun !== null && !selectedRun.accepted

  const handleStart = async () => {
    setFormValidationError(null)
    onClearActionError()

    const parsedInterval = Number(mlIntervalText)
    if (!Number.isFinite(parsedInterval) || parsedInterval < 0) {
      setFormValidationError('ML interval must be a number >= 0 seconds.')
      return
    }

    const parsedMarkerSize = Number(markerSizeText)
    if (!Number.isFinite(parsedMarkerSize) || parsedMarkerSize <= 0) {
      setFormValidationError('Marker size must be greater than 0 metres.')
      return
    }

    let parsedThreshold: number | null = null
    if (mlMode === 'binary' && mlThresholdText.trim().length > 0) {
      const candidate = Number(mlThresholdText)
      if (!Number.isFinite(candidate) || candidate < 0.5 || candidate > 1.0) {
        setFormValidationError('Binary ML threshold must be between 0.50 and 1.00.')
        return
      }
      parsedThreshold = candidate
    }

    const effectiveCalibrationId =
      selectedCalibrationRunId.trim().length > 0 ? selectedCalibrationRunId : null

    if (recordPoseCsv && effectiveCalibrationId === null) {
      setFormValidationError('Recording pose CSV requires selecting a calibration run.')
      return
    }

    const payload: PipelineStartRequest = {
      calibration_run_id: effectiveCalibrationId,
      allow_provisional: allowProvisional,
      dictionary,
      marker_size_m: parsedMarkerSize,
      ml_mode: mlMode,
      ml_interval_s: parsedInterval,
      ml_threshold: mlMode === 'binary' ? parsedThreshold : null,
      record_pose_csv: effectiveCalibrationId !== null ? recordPoseCsv : false,
    }

    await onStartPipeline(payload)
  }

  return (
    <DashboardPanel
      title="System Controls"
      subtitle="Pipeline lifecycle, calibration & ML selection"
      icon={<Sliders className="h-4 w-4" />}
      headerExtra={
        <StatusBadge
          label={pipelineIndicator.label}
          tone={pipelineIndicator.tone}
          showDot
          title={pipelineIndicator.detail}
        />
      }
    >
      {/* Start / Stop Action Row */}
      <div className="grid grid-cols-2 gap-2.5">
        <button
          type="button"
          onClick={() => {
            void handleStart()
          }}
          disabled={!canStart}
          aria-busy={isStarting}
          className="inline-flex items-center justify-center gap-2 rounded-lg border border-emerald-500/45 bg-emerald-500/15 px-3 py-2.5 text-xs font-semibold tracking-wider text-emerald-200 uppercase transition hover:bg-emerald-500/25 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <Play className="h-3.5 w-3.5 fill-current" />
          <span>{isStarting ? 'Starting...' : 'Start Pipeline'}</span>
        </button>

        <button
          type="button"
          onClick={() => {
            setFormValidationError(null)
            onClearActionError()
            void onStopPipeline()
          }}
          disabled={!canStop}
          aria-busy={isStopping}
          className="inline-flex items-center justify-center gap-2 rounded-lg border border-rose-500/45 bg-rose-500/15 px-3 py-2.5 text-xs font-semibold tracking-wider text-rose-200 uppercase transition hover:bg-rose-500/25 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <Square className="h-3.5 w-3.5 fill-current" />
          <span>{isStopping ? 'Stopping...' : 'Stop Pipeline'}</span>
        </button>
      </div>

      {/* Active Lifecycle Info */}
      <div className="mt-3 rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-3 py-2 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-[#8295AD]">Lifecycle State</span>
          <span className="font-mono font-semibold text-[#EAF4FF] uppercase">
            {pipelineStatus}
            {pipeline?.started_at_utc ? ` · since ${formatIsoTimestamp(pipeline.started_at_utc)}` : ''}
          </span>
        </div>
        {pipeline?.config?.pose_csv_path ? (
          <div className="mt-1 truncate font-mono text-[11px] text-[#8295AD]">
            Pose CSV: <span className="text-[#EAF4FF]">{pipeline.config.pose_csv_path}</span>
          </div>
        ) : null}
      </div>

      {/* Stream Config Accuracy Warning */}
      {config && (!config.configured || config.status !== 'ok') ? (
        <div
          role="status"
          className="mt-3 flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <div>
            <p className="font-semibold">Camera URL unconfirmed</p>
            <p className="mt-0.5 text-[11px] text-amber-200/85">
              {config.error ??
                'config/stream_config.json uses a missing URL or PHONE_IP placeholder. Pipeline startup will fail until configured.'}
            </p>
          </div>
        </div>
      ) : null}

      {/* API & Validation Errors */}
      {formValidationError || actionError || pipeline?.last_error || configError || calibrationsError ? (
        <div
          role="alert"
          className="mt-3 space-y-1.5 rounded-lg border border-rose-500/45 bg-rose-500/12 px-3 py-2.5 text-xs text-rose-200"
        >
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-start gap-2">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
              <div className="space-y-1 break-words">
                {formValidationError ? <p>{formValidationError}</p> : null}
                {actionError ? <p>{actionError}</p> : null}
                {pipeline?.last_error ? <p>Pipeline: {pipeline.last_error}</p> : null}
                {configError ? <p>Config: {configError}</p> : null}
                {calibrationsError ? <p>Calibrations: {calibrationsError}</p> : null}
              </div>
            </div>
            {actionError || formValidationError ? (
              <button
                type="button"
                onClick={() => {
                  setFormValidationError(null)
                  onClearActionError()
                }}
                aria-label="Dismiss error message"
                className="rounded p-0.5 text-rose-300 hover:bg-rose-500/20"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            ) : null}
          </div>
        </div>
      ) : null}

      {/* Configuration Form */}
      <div className="mt-4 space-y-3.5">
        {/* Calibration Run Selector */}
        <div>
          <label
            htmlFor={calibSelectId}
            className="block text-[11px] font-medium tracking-wider text-[#8295AD] uppercase"
          >
            Camera Calibration Run
          </label>
          <select
            id={calibSelectId}
            value={selectedCalibrationRunId}
            onChange={(e) => {
              const next = e.target.value
              onSelectCalibrationRunId(next)
              if (next.length === 0) {
                setRecordPoseCsv(false)
              }
            }}
            disabled={!canStart}
            className="mt-1.5 w-full rounded-lg border border-slate-700/80 bg-[#050A14] px-3 py-2 text-xs text-[#EAF4FF] focus:border-[#00E5FF] focus:outline-none disabled:opacity-55"
          >
            <option value="">None (ArUco detection only — no pose estimation)</option>
            {runs.map((run) => (
              <option key={run.run_id} value={run.run_id}>
                {run.run_id} [{run.quality_status}
                {run.rms_reprojection_error_px !== null
                  ? ` · RMS ${run.rms_reprojection_error_px.toFixed(2)}px`
                  : ''}
                ]
              </option>
            ))}
          </select>

          <label
            htmlFor={allowProvisionalId}
            className="mt-2 flex cursor-pointer items-center gap-2 text-xs text-[#EAF4FF]"
          >
            <input
              id={allowProvisionalId}
              type="checkbox"
              checked={allowProvisional}
              onChange={(e) => setAllowProvisional(e.target.checked)}
              disabled={!canStart}
              className="h-3.5 w-3.5 rounded border-slate-600 bg-[#050A14] accent-[#00E5FF]"
            />
            <span>Allow provisional / failed calibration</span>
          </label>

          {calibrationIsNonPass ? (
            <div className="mt-2 flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
              <div>
                <p className="font-semibold">
                  Provisional Calibration Warning ({selectedRun.quality_status})
                </p>
                <p className="mt-0.5 text-amber-200/85">
                  {selectedRun.error ??
                    (selectedRun.failed_checks.length > 0
                      ? `Failed checks: ${selectedRun.failed_checks.join(', ')}.`
                      : selectedRun.warnings[0] ?? 'Calibration did not pass quality criteria.')}
                  {!allowProvisional
                    ? ' Enable "Allow provisional / failed calibration" to override.'
                    : ' Provisional override enabled — treat pose metrics as unverified.'}
                </p>
              </div>
            </div>
          ) : null}
        </div>

        {/* ML Mode Selector */}
        <div>
          <label
            htmlFor={mlModeSelectId}
            className="block text-[11px] font-medium tracking-wider text-[#8295AD] uppercase"
          >
            ML Inspection Mode
          </label>
          <select
            id={mlModeSelectId}
            value={mlMode}
            onChange={(e) => setMlMode(e.target.value as MlMode)}
            disabled={!canStart}
            className="mt-1.5 w-full rounded-lg border border-slate-700/80 bg-[#050A14] px-3 py-2 text-xs text-[#EAF4FF] focus:border-[#00E5FF] focus:outline-none disabled:opacity-55"
          >
            {ML_MODE_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>

          {mlMode === 'demo' ? (
            <p className="mt-1.5 text-[11px] text-amber-300">
              Demo mode runs an untrained classifier head explicitly marked untrained.
            </p>
          ) : null}
          {mlMode === 'binary' ? (
            <p className="mt-1.5 text-[11px] text-sky-300">
              Experimental SolNet binary classifier (Clean vs Dirty only; missing checkpoints gracefully disable ML).
            </p>
          ) : null}
          {mlMode === '3class' ? (
            <p className="mt-1.5 text-[11px] text-[#8295AD]">
              Requires a trained 3-class checkpoint on the backend; disables ML safely if missing.
            </p>
          ) : null}
        </div>

        {/* Compact Tuning Row */}
        <div className="grid grid-cols-2 gap-2.5">
          <div>
            <label
              htmlFor={dictSelectId}
              className="block text-[11px] font-medium tracking-wider text-[#8295AD] uppercase"
            >
              ArUco Dict
            </label>
            <select
              id={dictSelectId}
              value={dictionary}
              onChange={(e) => setDictionary(e.target.value)}
              disabled={!canStart}
              className="mt-1 w-full rounded-lg border border-slate-700/80 bg-[#050A14] px-2.5 py-1.5 text-xs text-[#EAF4FF] focus:border-[#00E5FF] focus:outline-none disabled:opacity-55"
            >
              {ARUCO_DICTIONARIES.map((dictName) => (
                <option key={dictName} value={dictName}>
                  {dictName}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label
              htmlFor={markerSizeId}
              className="block text-[11px] font-medium tracking-wider text-[#8295AD] uppercase"
            >
              Marker Size (m)
            </label>
            <input
              id={markerSizeId}
              type="number"
              min="0.001"
              step="0.001"
              value={markerSizeText}
              onChange={(e) => setMarkerSizeText(e.target.value)}
              disabled={!canStart}
              className="mt-1 w-full rounded-lg border border-slate-700/80 bg-[#050A14] px-2.5 py-1.5 font-mono text-xs text-[#EAF4FF] focus:border-[#00E5FF] focus:outline-none disabled:opacity-55"
            />
          </div>

          <div>
            <label
              htmlFor={mlIntervalId}
              className="block text-[11px] font-medium tracking-wider text-[#8295AD] uppercase"
            >
              ML Interval (s)
            </label>
            <input
              id={mlIntervalId}
              type="number"
              min="0"
              step="0.1"
              value={mlIntervalText}
              onChange={(e) => setMlIntervalText(e.target.value)}
              disabled={!canStart || mlMode === 'none'}
              className="mt-1 w-full rounded-lg border border-slate-700/80 bg-[#050A14] px-2.5 py-1.5 font-mono text-xs text-[#EAF4FF] focus:border-[#00E5FF] focus:outline-none disabled:opacity-45"
            />
          </div>

          <div>
            <label
              htmlFor={mlThresholdId}
              className="block text-[11px] font-medium tracking-wider text-[#8295AD] uppercase"
            >
              Binary Thresh
            </label>
            <input
              id={mlThresholdId}
              type="number"
              min="0.5"
              max="1.0"
              step="0.05"
              placeholder="0.50-1.00"
              value={mlThresholdText}
              onChange={(e) => setMlThresholdText(e.target.value)}
              disabled={!canStart || mlMode !== 'binary'}
              className="mt-1 w-full rounded-lg border border-slate-700/80 bg-[#050A14] px-2.5 py-1.5 font-mono text-xs text-[#EAF4FF] placeholder:text-[#8295AD]/60 focus:border-[#00E5FF] focus:outline-none disabled:opacity-45"
            />
          </div>
        </div>

        <label
          htmlFor={recordCsvId}
          className={`flex items-center gap-2 text-xs ${
            selectedCalibrationRunId.length === 0 ? 'text-[#8295AD]/70' : 'text-[#EAF4FF]'
          }`}
        >
          <input
            id={recordCsvId}
            type="checkbox"
            checked={recordPoseCsv}
            onChange={(e) => setRecordPoseCsv(e.target.checked)}
            disabled={!canStart || selectedCalibrationRunId.length === 0}
            className="h-3.5 w-3.5 rounded border-slate-600 bg-[#050A14] accent-[#00E5FF]"
          />
          <span>Record camera-relative pose CSV (requires calibration)</span>
        </label>
      </div>
    </DashboardPanel>
  )
}
