import { AlertTriangle, CheckCircle2, Ruler } from 'lucide-react'
import type { CalibrationRunSummary, CalibrationsResponse } from '../../types/api'
import { DashboardPanel } from '../common/DashboardPanel'
import { StatusBadge, type StatusTone } from '../common/StatusBadge'

export interface CalibrationDiagnosticsPanelProps {
  calibrations: CalibrationsResponse | null
  calibrationsError: string | null
  calibrationsLoading: boolean
  activeCalibrationRunId: string | null
  selectedCalibrationRunId: string
  onSelectCalibrationRunId?: (runId: string) => void
  canSelectRun?: boolean
}

function getCalibrationBadge(run: CalibrationRunSummary): { label: string; tone: StatusTone } {
  if (run.accepted) {
    return { label: run.quality_status || 'PASS', tone: 'success' }
  }
  if (run.failed) {
    return { label: run.quality_status || 'FAIL', tone: 'error' }
  }
  if (run.provisional) {
    return { label: `${run.quality_status || 'UNKNOWN'} (PROVISIONAL)`, tone: 'warning' }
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
  canSelectRun = false,
}: CalibrationDiagnosticsPanelProps) {
  const runs = calibrations?.runs ?? []

  return (
    <DashboardPanel
      title="Calibration Diagnostics"
      subtitle={calibrations?.results_dir ?? 'data/calibration/results/'}
      icon={<Ruler className="h-4 w-4" />}
      headerExtra={
        calibrations ? (
          <div className="flex flex-wrap items-center gap-1.5">
            <StatusBadge label={`${calibrations.accepted_count} PASS`} tone="success" />
            <StatusBadge label={`${calibrations.provisional_count} PROV`} tone="warning" />
            <StatusBadge label={`${calibrations.failed_count} FAIL`} tone="error" />
          </div>
        ) : (
          <StatusBadge
            label={calibrationsLoading ? 'SCANNING' : 'UNAVAILABLE'}
            tone="neutral"
          />
        )
      }
    >
      {calibrationsError ? (
        <div
          role="alert"
          className="mb-3 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200"
        >
          {calibrationsError}
        </div>
      ) : null}

      {!calibrations && !calibrationsError ? (
        <div className="rounded-lg border border-dashed border-slate-700/70 bg-[#050A14]/40 px-4 py-8 text-center text-xs text-[#8295AD]">
          {calibrationsLoading ? 'Inspecting calibration results directory...' : 'No calibration metadata available.'}
        </div>
      ) : runs.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-700/70 bg-[#050A14]/40 px-4 py-8 text-center text-xs text-[#8295AD]">
          {calibrations?.directory_exists
            ? 'No calibration runs found under results directory.'
            : 'Calibration results directory does not exist yet.'}
        </div>
      ) : (
        <div className="max-h-[340px] space-y-2.5 overflow-y-auto pr-0.5">
          {runs.map((run) => {
            const badge = getCalibrationBadge(run)
            const isSelected = run.run_id === selectedCalibrationRunId
            const isActiveInPipeline = run.run_id === activeCalibrationRunId

            return (
              <article
                key={run.run_id}
                className={`rounded-lg border p-3 text-xs transition ${
                  isSelected || isActiveInPipeline
                    ? 'border-[#00E5FF]/45 bg-[#050A14]/85'
                    : 'border-slate-700/70 bg-[#050A14]/65'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-2">
                    <span className="truncate font-mono text-xs font-semibold text-[#EAF4FF]">
                      {run.run_id}
                    </span>
                    {isActiveInPipeline ? (
                      <StatusBadge label="ACTIVE" tone="cyan" />
                    ) : isSelected ? (
                      <StatusBadge label="SELECTED" tone="cyan" />
                    ) : null}
                  </div>

                  <div className="flex items-center gap-2">
                    <StatusBadge label={badge.label} tone={badge.tone} />
                    {onSelectCalibrationRunId ? (
                      <button
                        type="button"
                        onClick={() => onSelectCalibrationRunId(run.run_id)}
                        disabled={!canSelectRun || !run.has_intrinsics}
                        className="rounded border border-[#00E5FF]/30 bg-[#0B1326] px-2 py-0.5 text-[10px] font-medium text-[#00E5FF] transition hover:bg-[#00E5FF]/15 disabled:cursor-not-allowed disabled:opacity-40"
                      >
                        {isSelected ? 'Selected' : 'Use'}
                      </button>
                    ) : null}
                  </div>
                </div>

                {/* Numeric Calibration Details */}
                <div className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 font-mono text-[11px] text-[#8295AD] sm:grid-cols-4">
                  <div>
                    RMS Err:{' '}
                    <span className="text-[#EAF4FF]">
                      {run.rms_reprojection_error_px !== null
                        ? `${run.rms_reprojection_error_px.toFixed(3)} px`
                        : '--'}
                    </span>
                  </div>
                  <div>
                    Size:{' '}
                    <span className="text-[#EAF4FF]">
                      {run.image_width && run.image_height
                        ? `${run.image_width}×${run.image_height}`
                        : '--'}
                    </span>
                  </div>
                  <div>
                    Views: <span className="text-[#EAF4FF]">{run.views_used ?? '--'}</span>
                  </div>
                  <div className="truncate">
                    Model: <span className="text-[#EAF4FF]">{run.dist_model ?? '--'}</span>
                  </div>
                </div>

                {/* Artifacts Presence */}
                <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-[#8295AD]">
                  <span className="inline-flex items-center gap-1">
                    <CheckCircle2
                      className={`h-3 w-3 ${run.has_intrinsics ? 'text-emerald-400' : 'text-slate-600'}`}
                    />
                    intrinsics
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <CheckCircle2
                      className={`h-3 w-3 ${run.has_report ? 'text-emerald-400' : 'text-slate-600'}`}
                    />
                    report
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <CheckCircle2
                      className={`h-3 w-3 ${run.has_per_image_errors ? 'text-emerald-400' : 'text-slate-600'}`}
                    />
                    per-image CSV
                  </span>
                  {run.calibration_date ? (
                    <span className="font-mono text-[10px]">Date: {run.calibration_date}</span>
                  ) : null}
                </div>

                {/* Explicit Failed Checks / Warnings / Parse Errors */}
                {run.error || run.failed_checks.length > 0 || run.warnings.length > 0 ? (
                  <div className="mt-2.5 space-y-1.5 rounded-md border border-amber-500/35 bg-amber-500/8 px-2.5 py-2 text-[11px]">
                    {run.error ? (
                      <p className="flex items-start gap-1.5 text-rose-300">
                        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                        <span>{run.error}</span>
                      </p>
                    ) : null}
                    {run.failed_checks.length > 0 ? (
                      <p className="text-rose-300">
                        <strong>Failed checks:</strong> {run.failed_checks.join(', ')}
                      </p>
                    ) : null}
                    {run.warnings.length > 0 ? (
                      <ul className="list-disc space-y-0.5 pl-4 text-amber-200">
                        {run.warnings.map((warning, idx) => (
                          <li key={idx}>{warning}</li>
                        ))}
                      </ul>
                    ) : null}
                  </div>
                ) : null}
              </article>
            )
          })}
        </div>
      )}
    </DashboardPanel>
  )
}
