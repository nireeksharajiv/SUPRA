import { Check, Minus } from 'lucide-react'
import type { CalibrationRunSummary, CalibrationsResponse } from '../../types/api'
import { StatusPill, type StatusTone } from '../common/StatusBadge'
import { formatMetric } from '../common/statusHelpers'

export interface CalibrationDiagnosticsPanelProps {
  calibrations: CalibrationsResponse | null
  calibrationsError: string | null
  calibrationsLoading: boolean
  activeCalibrationRunId: string | null
  selectedCalibrationRunId: string
  onSelectCalibrationRunId: (runId: string) => void
  canSelectRun: boolean
}

function getCalibrationStatus(run: CalibrationRunSummary): { label: string; tone: StatusTone } {
  if (run.accepted) {
    return { label: run.quality_status || 'PASS', tone: 'ok' }
  }
  if (run.failed) {
    return { label: run.quality_status || 'FAIL', tone: 'error' }
  }
  if (run.provisional) {
    return { label: `${run.quality_status || 'UNKNOWN'} (provisional)`, tone: 'warning' }
  }
  return { label: run.quality_status || 'MISSING', tone: 'neutral' }
}

export function CalibrationDiagnosticsPanel({
  calibrations,
  calibrationsError,
  calibrationsLoading,
  activeCalibrationRunId,
  selectedCalibrationRunId,
  onSelectCalibrationRunId,
  canSelectRun,
}: CalibrationDiagnosticsPanelProps) {
  const runs = calibrations?.runs ?? []
  let emptyText: string | null = null
  if (!calibrations) {
    emptyText = calibrationsLoading
      ? 'Reading calibration results…'
      : 'Calibration data is not available.'
  } else if (runs.length === 0) {
    emptyText = calibrations.directory_exists
      ? 'No calibration runs found.'
      : 'The calibration results folder does not exist yet.'
  }

  return (
    <div className="flex flex-col gap-4">
      {calibrationsError ? (
        <p role="alert" className="note note-error">
          {calibrationsError}
        </p>
      ) : null}
      {calibrations ? (
        <p className="font-mono text-caption break-all text-ink-2">
          {calibrations.results_dir} · {calibrations.accepted_count} passed ·{' '}
          {calibrations.provisional_count} provisional · {calibrations.failed_count} failed
        </p>
      ) : null}
      {emptyText ? <p className="text-ink-2">{emptyText}</p> : null}

      <ul className="flex flex-col gap-3">
        {runs.map((run) => {
          const status = getCalibrationStatus(run)
          const isSelected = run.run_id === selectedCalibrationRunId
          const isActive = run.run_id === activeCalibrationRunId
          const details: Array<[string, string]> = [
            ['RMS error', formatMetric(run.rms_reprojection_error_px, 3, ' px')],
            [
              'Image size',
              run.image_width && run.image_height ? `${run.image_width}×${run.image_height}` : '—',
            ],
            ['Views', String(run.views_used ?? '—')],
            ['Model', run.dist_model ?? '—'],
            ['Date', run.calibration_date ?? '—'],
          ]
          const artifacts: Array<[string, boolean]> = [
            ['Intrinsics', run.has_intrinsics],
            ['Report', run.has_report],
            ['Per-image CSV', run.has_per_image_errors],
          ]

          return (
            <li
              key={run.run_id}
              className={`rounded-[10px] border p-3 ${
                isSelected || isActive ? 'border-accent bg-surface' : 'border-line bg-surface-alt'
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="min-w-0 font-mono text-caption font-semibold break-all">
                  {run.run_id}
                </h3>
                <div className="flex flex-wrap items-center gap-2">
                  {isActive ? <StatusPill label="In use" tone="accent" /> : null}
                  <StatusPill label={status.label} tone={status.tone} />
                  <button
                    type="button"
                    onClick={() => onSelectCalibrationRunId(run.run_id)}
                    disabled={!canSelectRun || !run.has_intrinsics}
                    aria-pressed={isSelected}
                    aria-label={`Use calibration ${run.run_id}`}
                    className="btn btn-secondary"
                  >
                    {isSelected ? 'Selected' : 'Use'}
                  </button>
                </div>
              </div>

              <dl className="mt-2 flex flex-wrap gap-x-6 gap-y-1 font-mono text-caption">
                {details.map(([label, value]) => (
                  <div key={label}>
                    <dt className="inline text-ink-2">{label}: </dt>
                    <dd className="inline">{value}</dd>
                  </div>
                ))}
              </dl>

              <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-caption text-ink-2">
                {artifacts.map(([label, present]) => (
                  <li key={label} className="inline-flex items-center gap-1">
                    {present ? (
                      <Check aria-hidden="true" className="h-4 w-4 text-sage-ink" />
                    ) : (
                      <Minus aria-hidden="true" className="h-4 w-4" />
                    )}
                    {label}
                    {present ? '' : ' missing'}
                  </li>
                ))}
              </ul>

              {run.error || run.failed_checks.length > 0 ? (
                <p className="note note-error mt-2">
                  {run.error ?? `Failed checks: ${run.failed_checks.join(', ')}`}
                </p>
              ) : null}
              {run.warnings.length > 0 ? (
                <ul className="note note-warning mt-2">
                  {run.warnings.map((warning) => (
                    <li key={warning}>{warning}</li>
                  ))}
                </ul>
              ) : null}
            </li>
          )
        })}
      </ul>
    </div>
  )
}
