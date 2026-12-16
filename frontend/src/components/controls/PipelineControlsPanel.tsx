import { useId, useState } from 'react'
import { Play, Square, X } from 'lucide-react'
import type {
  CalibrationsResponse,
  MlMode,
  PipelineStartRequest,
  PipelineStatusResponse,
  StreamConfigResponse,
} from '../../types/api'
import {
  isWithinLimits,
  OPERATOR_LIMITS,
  type OperatorSettings,
  type UpdateOperatorSettings,
} from '../../lib/operatorSettings'
import { Card } from '../common/DashboardPanel'
import { Disclosure } from '../common/Disclosure'
import { StatusPill } from '../common/StatusBadge'
import { derivePipelineStatus, formatIsoTimestamp } from '../common/statusHelpers'
import {
  buildPipelineStartPayload,
  isPipelineActiveStatus,
  type PipelineControlsState,
} from './pipelineConfigSync'

const LABEL_CLASS = 'mb-1 block text-label font-medium text-ink-2'

const ARUCO_DICTIONARIES = [
  'DICT_4X4_50',
  'DICT_4X4_100',
  'DICT_5X5_50',
  'DICT_6X6_50',
] as const

const ML_MODE_OPTIONS: ReadonlyArray<{ value: MlMode; label: string }> = [
  { value: 'none', label: 'Off' },
  { value: '3class', label: '3-class model (needs trained checkpoint)' },
  { value: 'demo', label: 'Demo — untrained, testing only' },
  { value: 'binary', label: 'Binary soiling — experimental' },
]

const ML_MODE_HELP: Record<MlMode, string | null> = {
  none: null,
  '3class': 'Needs a trained 3-class model on the backend. Without one, classification stays off.',
  demo: 'Runs an untrained model for testing. Its output means nothing about the panel.',
  binary: 'Tells clean from dirty panels only. It cannot detect damage.',
}

const GUIDANCE_FIELDS = [
  { name: 'targetDistanceM', label: 'Target distance (m)', step: '0.05', optional: true },
  { name: 'targetTolM', label: 'Distance tolerance (m)', step: '0.01', optional: false },
  { name: 'centerTolDeg', label: 'Centring tolerance (°)', step: '0.5', optional: false },
] as const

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
  controls: PipelineControlsState
  onUpdateControls: (updater: (prev: PipelineControlsState) => PipelineControlsState) => void
  onSelectCalibrationRunId: (runId: string) => void
  onStartPipeline: (payload: PipelineStartRequest) => Promise<PipelineStatusResponse | null>
  onStopPipeline: () => Promise<PipelineStatusResponse | null>
  operatorSettings: OperatorSettings
  onUpdateOperatorSettings: UpdateOperatorSettings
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
  controls,
  onUpdateControls,
  onSelectCalibrationRunId,
  onStartPipeline,
  onStopPipeline,
  operatorSettings,
  onUpdateOperatorSettings,
}: PipelineControlsPanelProps) {
  const calibSelectId = useId()
  const calibWarningId = useId()
  const allowProvisionalId = useId()
  const mlModeSelectId = useId()
  const mlHelpId = useId()
  const mlIntervalId = useId()
  const mlThresholdId = useId()
  const mlThresholdHelpId = useId()
  const dictSelectId = useId()
  const markerSizeId = useId()
  const recordCsvId = useId()

  const [formValidationError, setFormValidationError] = useState<string | null>(null)

  const {
    calibrationRunId: selectedCalibrationRunId,
    allowProvisional,
    mlMode,
    mlIntervalText,
    mlThresholdText,
    dictionary,
    markerSizeText,
    recordPoseCsv,
  } = controls

  const pipelineStatus = pipeline?.status ?? 'idle'
  const pipelineIndicator = derivePipelineStatus(
    pipelineError ? null : pipeline,
    pipelineError,
  )
  const isBusy = isStarting || isStopping
  const isBackendUnreachable = Boolean(pipelineError && !pipeline)
  const isActive = isPipelineActiveStatus(pipelineStatus)
  const canStart = !isBusy && !isBackendUnreachable && pipeline !== null && !isActive
  const canStop =
    !isBusy &&
    !isBackendUnreachable &&
    (pipelineStatus === 'running' || pipelineStatus === 'starting' || pipelineStatus === 'error')

  const runs = calibrations?.runs ?? []
  const selectedRun = runs.find((run) => run.run_id === selectedCalibrationRunId) ?? null
  const hasMissingSelectedRunOption = selectedCalibrationRunId.length > 0 && selectedRun === null
  const hasCustomDictionaryOption =
    dictionary.length > 0 && !ARUCO_DICTIONARIES.some((name) => name === dictionary)
  const calibrationIsNonPass = selectedRun !== null && !selectedRun.accepted

  const activeConfig = pipeline?.config ?? null
  const activeCalibrationId =
    pipeline?.pose.calibration_run_id ?? activeConfig?.calibration_run_id ?? null

  const handleStart = async () => {
    setFormValidationError(null)
    onClearActionError()

    const built = buildPipelineStartPayload(controls, pipeline)
    if (!built.ok) {
      setFormValidationError(built.error)
      return
    }

    await onStartPipeline(built.payload)
  }

  const hasError = Boolean(
    formValidationError ||
      actionError ||
      pipelineError ||
      pipeline?.last_error ||
      configError ||
      calibrationsError,
  )

  return (
    <Card
      title="Session"
      description={
        !pipelineError && pipeline?.running && pipeline.started_at_utc
          ? `Running since ${formatIsoTimestamp(pipeline.started_at_utc).slice(0, 5)}${
              pipeline.stream.is_connected
                ? ''
                : ` · camera ${(pipeline.stream.state || 'connecting').toLowerCase()}`
            }`
          : undefined
      }
      action={
        <StatusPill
          label={pipelineIndicator.label}
          tone={pipelineIndicator.tone}
          title={pipelineIndicator.detail}
        />
      }
    >
      <div className="grid grid-cols-2 gap-3">
        <button
          type="button"
          onClick={() => {
            void handleStart()
          }}
          disabled={!canStart}
          aria-busy={isStarting}
          className="btn btn-primary"
        >
          <Play aria-hidden="true" className="h-4 w-4 shrink-0" />
          {isStarting ? 'Starting…' : 'Start session'}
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
          className="btn btn-danger"
        >
          <Square aria-hidden="true" className="h-4 w-4 shrink-0" />
          {isStopping ? 'Stopping…' : 'Stop session'}
        </button>
      </div>

      {!pipelineError && isActive && activeConfig ? (
        <dl aria-label="Active session settings" className="text-caption break-words">
          <div>
            <dt className="inline text-ink-2">Calibration: </dt>
            <dd className="inline">
              {activeCalibrationId
                ? `${activeCalibrationId} (${
                    pipeline?.pose.enabled
                      ? `${pipeline.pose.quality_status ?? 'unknown'} · ${
                          pipeline.pose.calibration_accepted ? 'accepted' : 'provisional'
                        }`
                      : 'pose starting'
                  })`
                : 'none (markers only)'}
            </dd>
          </div>
          <div>
            <dt className="inline text-ink-2">Settings: </dt>
            <dd className="inline">
              {activeConfig.dictionary} · {activeConfig.marker_size_m.toFixed(3)} m · ML:{' '}
              {activeConfig.ml_mode}
            </dd>
          </div>
          <div>
            <dt className="inline text-ink-2">Position CSV: </dt>
            <dd className="inline break-all">
              {activeConfig.record_pose_csv
                ? `recording · ${activeConfig.pose_csv_path ?? 'pending'}`
                : 'off'}
            </dd>
          </div>
        </dl>
      ) : null}

      {hasError ? (
        <div role="alert" className="note note-error flex items-start justify-between gap-2">
          <div className="min-w-0 space-y-1">
            {formValidationError ? <p>{formValidationError}</p> : null}
            {actionError ? <p>{actionError}</p> : null}
            {pipelineError ? <p>Session status: {pipelineError}</p> : null}
            {pipeline?.last_error ? <p>Session: {pipeline.last_error}</p> : null}
            {configError ? <p>Camera configuration: {configError}</p> : null}
            {calibrationsError ? <p>Calibrations: {calibrationsError}</p> : null}
          </div>
          {actionError || formValidationError ? (
            <button
              type="button"
              onClick={() => {
                setFormValidationError(null)
                onClearActionError()
              }}
              aria-label="Dismiss error message"
              className="flex h-10 w-10 shrink-0 items-center justify-center rounded-[10px]"
            >
              <X aria-hidden="true" className="h-4 w-4" />
            </button>
          ) : null}
        </div>
      ) : null}

      {config && (!config.configured || config.status !== 'ok') ? (
        <div role="status" className="note note-warning">
          <p className="font-semibold">Camera address not confirmed</p>
          <p>
            {config.error ??
              'Set the camera address in config/stream_config.json before starting a session.'}
          </p>
        </div>
      ) : null}

      <div>
        <label htmlFor={calibSelectId} className={LABEL_CLASS}>
          Camera calibration
        </label>
        <select
          id={calibSelectId}
          value={selectedCalibrationRunId}
          onChange={(e) => onSelectCalibrationRunId(e.target.value)}
          disabled={!canStart}
          aria-describedby={calibrationIsNonPass ? calibWarningId : undefined}
          className="field"
        >
          <option value="">None — detect markers only (no distance)</option>
          {hasMissingSelectedRunOption ? (
            <option value={selectedCalibrationRunId}>
              {selectedCalibrationRunId}
              {pipeline?.pose.calibration_run_id === selectedCalibrationRunId &&
              pipeline.pose.quality_status
                ? ` · ${pipeline.pose.quality_status}`
                : ' (active on backend)'}
            </option>
          ) : null}
          {runs.map((run) => (
            <option key={run.run_id} value={run.run_id}>
              {run.run_id} · {run.quality_status}
              {run.rms_reprojection_error_px !== null
                ? ` · RMS ${run.rms_reprojection_error_px.toFixed(2)} px`
                : ''}
            </option>
          ))}
        </select>

        {calibrationIsNonPass ? (
          <>
            <label
              htmlFor={allowProvisionalId}
              className="mt-1 flex min-h-10 items-center gap-2 text-label text-ink"
            >
              <input
                id={allowProvisionalId}
                type="checkbox"
                checked={allowProvisional}
                onChange={(e) => {
                  const checked = e.target.checked
                  onUpdateControls((prev) => ({ ...prev, allowProvisional: checked }))
                }}
                disabled={!canStart}
                className="h-5 w-5 shrink-0 accent-accent"
              />
              Use this provisional calibration anyway
            </label>
            <p id={calibWarningId} className="note note-warning">
              {selectedRun.error ??
                (selectedRun.failed_checks.length > 0
                  ? `This calibration failed: ${selectedRun.failed_checks.join(', ')}.`
                  : (selectedRun.warnings[0] ?? 'This calibration did not pass its quality checks.'))}{' '}
              {allowProvisional
                ? 'Treat distances as unverified.'
                : 'Tick the box above to use it.'}
            </p>
          </>
        ) : null}
      </div>

      <div>
        <label htmlFor={mlModeSelectId} className={LABEL_CLASS}>
          Panel inspection mode
        </label>
        <select
          id={mlModeSelectId}
          value={mlMode}
          onChange={(e) => {
            const next = e.target.value as MlMode
            onUpdateControls((prev) => ({ ...prev, mlMode: next }))
          }}
          disabled={!canStart}
          aria-describedby={ML_MODE_HELP[mlMode] ? mlHelpId : undefined}
          className="field"
        >
          {ML_MODE_OPTIONS.map((opt) => (
            <option key={opt.value} value={opt.value}>
              {opt.label}
            </option>
          ))}
        </select>
        {ML_MODE_HELP[mlMode] ? (
          <p id={mlHelpId} className="mt-1 text-caption text-ink-2">
            {ML_MODE_HELP[mlMode]}
          </p>
        ) : null}
      </div>

      <Disclosure title="Advanced settings">
        <div className="flex flex-col gap-4">
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label htmlFor={dictSelectId} className={LABEL_CLASS}>
                ArUco dictionary
              </label>
              <select
                id={dictSelectId}
                value={dictionary}
                onChange={(e) => {
                  const next = e.target.value
                  onUpdateControls((prev) => ({ ...prev, dictionary: next }))
                }}
                disabled={!canStart}
                className="field"
              >
                {hasCustomDictionaryOption ? <option value={dictionary}>{dictionary}</option> : null}
                {ARUCO_DICTIONARIES.map((dictName) => (
                  <option key={dictName} value={dictName}>
                    {dictName}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor={markerSizeId} className={LABEL_CLASS}>
                Marker size (m)
              </label>
              <input
                id={markerSizeId}
                type="number"
                min="0.001"
                step="0.001"
                value={markerSizeText}
                onChange={(e) => {
                  const next = e.target.value
                  onUpdateControls((prev) => ({ ...prev, markerSizeText: next }))
                }}
                disabled={!canStart}
                className="field"
              />
            </div>
            <div>
              <label htmlFor={mlIntervalId} className={LABEL_CLASS}>
                ML interval (s)
              </label>
              <input
                id={mlIntervalId}
                type="number"
                min="0"
                step="0.1"
                value={mlIntervalText}
                onChange={(e) => {
                  const next = e.target.value
                  onUpdateControls((prev) => ({ ...prev, mlIntervalText: next }))
                }}
                disabled={!canStart || mlMode === 'none'}
                className="field"
              />
            </div>
            <div>
              <label htmlFor={mlThresholdId} className={LABEL_CLASS}>
                Binary threshold
              </label>
              <input
                id={mlThresholdId}
                type="number"
                min="0.5"
                max="1.0"
                step="0.05"
                value={mlThresholdText}
                onChange={(e) => {
                  const next = e.target.value
                  onUpdateControls((prev) => ({ ...prev, mlThresholdText: next }))
                }}
                disabled={!canStart || mlMode !== 'binary'}
                aria-describedby={mlThresholdHelpId}
                className="field"
              />
              <p id={mlThresholdHelpId} className="mt-1 text-caption text-ink-2">
                0.50–1.00; blank uses the default
              </p>
            </div>
          </div>

          <label
            htmlFor={recordCsvId}
            className={`flex min-h-10 items-center gap-2 text-label ${
              selectedCalibrationRunId.length === 0 ? 'text-ink-2' : 'text-ink'
            }`}
          >
            <input
              id={recordCsvId}
              type="checkbox"
              checked={recordPoseCsv}
              onChange={(e) => {
                const checked = e.target.checked
                onUpdateControls((prev) => ({ ...prev, recordPoseCsv: checked }))
              }}
              disabled={!canStart || selectedCalibrationRunId.length === 0}
              className="h-5 w-5 shrink-0 accent-accent"
            />
            Record marker positions to CSV (needs a calibration)
          </label>
          {!isActive && activeConfig?.pose_csv_path ? (
            <p className="text-caption break-all text-ink-2">
              Last recording: <span className="font-mono">{activeConfig.pose_csv_path}</span>
            </p>
          ) : null}

          <fieldset className="min-w-0 border-t border-line pt-3">
            <legend className="float-left w-full text-label font-semibold text-ink">
              Guidance preferences
            </legend>
            <p className="clear-both mb-3 text-caption text-ink-2">
              Set by you for the on-screen guidance and saved in this browser. These are not
              measurements.
            </p>
            <div className="grid grid-cols-2 gap-3">
              {GUIDANCE_FIELDS.map((field) => (
                <OperatorField
                  key={field.name}
                  {...field}
                  settings={operatorSettings}
                  onUpdate={onUpdateOperatorSettings}
                />
              ))}
            </div>
          </fieldset>
        </div>
      </Disclosure>
    </Card>
  )
}

interface OperatorFieldProps {
  name: keyof OperatorSettings
  label: string
  step: string
  optional: boolean
  settings: OperatorSettings
  onUpdate: UpdateOperatorSettings
}

/** Keeps the typed text locally and saves it only while it is valid. */
function OperatorField({ name, label, step, optional, settings, onUpdate }: OperatorFieldProps) {
  const inputId = useId()
  const helpId = useId()
  const saved = settings[name]
  const [text, setText] = useState(saved === null ? '' : String(saved))
  const { min, max } = OPERATOR_LIMITS[name]
  const isEmpty = text.trim().length === 0
  const isValid = isEmpty ? optional : isWithinLimits(name, Number(text))

  return (
    <div>
      <label htmlFor={inputId} className={LABEL_CLASS}>
        {label}
      </label>
      <input
        id={inputId}
        type="number"
        min={min}
        max={max}
        step={step}
        value={text}
        onChange={(e) => {
          const next = e.target.value
          setText(next)
          if (next.trim().length === 0) {
            // A cleared number input is also reported while the text is not a number yet
            if (optional && !e.target.validity.badInput) {
              onUpdate({ [name]: null })
            }
          } else if (isWithinLimits(name, Number(next))) {
            onUpdate({ [name]: Number(next) })
          }
        }}
        aria-invalid={!isValid}
        aria-describedby={helpId}
        className="field"
      />
      <p id={helpId} className={`mt-1 text-caption ${isValid ? 'text-ink-2' : 'text-danger-ink'}`}>
        {isValid ? `${min}–${max}${optional ? '; blank for none' : ''}` : `Enter ${min}–${max}`}
      </p>
    </div>
  )
}
