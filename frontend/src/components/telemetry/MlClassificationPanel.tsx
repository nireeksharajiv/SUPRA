import { AlertTriangle, BrainCircuit, FlaskConical } from 'lucide-react'
import type { MlStatusSnapshot } from '../../types/api'
import { DashboardPanel } from '../common/DashboardPanel'
import { StatusBadge, type StatusTone } from '../common/StatusBadge'
import { formatMetric } from '../common/statusHelpers'

export interface MlClassificationPanelProps {
  ml: MlStatusSnapshot | null
  pipelineRunning: boolean
  pipelineError: string | null
}

const THREE_CLASS_DEFINITIONS = [
  { key: 'clean', label: 'Clean' },
  { key: 'damaged', label: 'Damaged' },
  { key: 'dusty', label: 'Dusty' },
] as const

const BINARY_CLASS_DEFINITIONS = [
  { key: 'clean', label: 'Clean' },
  { key: 'dirty', label: 'Dirty (Binary Only)' },
] as const

export function MlClassificationPanel({
  ml,
  pipelineRunning,
  pipelineError,
}: MlClassificationPanelProps) {
  const mode = ml?.mode ?? 'none'
  const prediction = ml?.latest_result?.prediction ?? null
  const isExperimentalBinary = mode === 'binary' || Boolean(ml?.experimental)
  const isUntrainedDemo = mode === 'demo' || prediction?.status === 'untrained_demo'

  let badgeLabel = 'DISABLED'
  let badgeTone: StatusTone = 'neutral'

  if (ml) {
    if (mode === 'none') {
      badgeLabel = 'MODE: NONE'
      badgeTone = 'neutral'
    } else if (!ml.available) {
      badgeLabel = 'UNAVAILABLE'
      badgeTone = 'warning'
    } else if (isExperimentalBinary) {
      badgeLabel = ml.running ? 'BINARY (EXPERIMENTAL)' : 'BINARY READY'
      badgeTone = 'cyan'
    } else if (isUntrainedDemo) {
      badgeLabel = 'UNTRAINED DEMO'
      badgeTone = 'warning'
    } else if (ml.model_trained) {
      badgeLabel = ml.running ? 'MODEL ACTIVE' : 'MODEL LOADED'
      badgeTone = 'success'
    }
  }

  const activeTaxonomy = isExperimentalBinary
    ? BINARY_CLASS_DEFINITIONS
    : THREE_CLASS_DEFINITIONS

  const displayPredictedClass = (() => {
    if (!prediction) {
      return '--'
    }
    if (prediction.status === 'untrained_demo') {
      return `Untrained (${prediction.raw_prediction})`
    }
    if (prediction.predicted_class) {
      return prediction.predicted_class.toUpperCase()
    }
    return `UNCERTAIN (${prediction.raw_prediction})`
  })()

  return (
    <DashboardPanel
      title="ML Classification"
      subtitle="Solar panel condition classifier (SUPRA / SolNet)"
      icon={<BrainCircuit className="h-4 w-4" />}
      headerExtra={<StatusBadge label={badgeLabel} tone={badgeTone} showDot={Boolean(ml?.running)} />}
    >
      {/* Supported Classes Header */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-3 py-2 text-xs">
        <span className="text-[11px] font-medium tracking-wider text-[#8295AD] uppercase">
          Supported 3-Class Scope:
        </span>
        <div className="flex flex-wrap gap-1.5">
          {THREE_CLASS_DEFINITIONS.map((cls) => (
            <span
              key={cls.key}
              className="rounded border border-slate-700 bg-[#0B1326] px-2 py-0.5 text-[11px] text-[#EAF4FF]"
            >
              {cls.label}
            </span>
          ))}
        </div>
      </div>

      {/* Mode & Availability Warnings */}
      {ml && ml.mode !== 'none' && !ml.available ? (
        <div
          role="status"
          className="mt-3 flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2.5 text-xs text-amber-200"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <div>
            <p className="font-semibold">ML disabled — trained checkpoint unavailable</p>
            <p className="mt-0.5 text-[11px] text-amber-200/85">
              {ml.unavailable_reason ?? 'No valid checkpoint available on backend.'}
            </p>
          </div>
        </div>
      ) : null}

      {isUntrainedDemo ? (
        <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-500/45 bg-amber-500/12 px-3 py-2 text-xs text-amber-200">
          <FlaskConical className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <span>
            <strong className="font-semibold">UNTRAINED DEMO MODE:</strong> Classifier weights are
            untrained. Predictions are non-diagnostic and must not be trusted.
          </span>
        </div>
      ) : null}

      {isExperimentalBinary ? (
        <div className="mt-3 flex items-start gap-2 rounded-lg border border-[#00E5FF]/35 bg-[#00E5FF]/8 px-3 py-2 text-xs text-[#EAF4FF]">
          <FlaskConical className="mt-0.5 h-4 w-4 shrink-0 text-[#00E5FF]" />
          <span>
            <strong className="font-semibold text-[#00E5FF]">EXPERIMENTAL BINARY MODE:</strong>{' '}
            SolNet detects Clean vs Dirty soiling only; it does not classify Damaged panels.
          </span>
        </div>
      ) : null}

      {ml?.last_error || (pipelineError && !ml) ? (
        <div className="mt-3 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
          {ml?.last_error ?? pipelineError}
        </div>
      ) : null}

      {/* Prediction Readout */}
      <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-3 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Prediction</div>
          <div className="mt-0.5 truncate font-mono text-xs font-semibold text-[#00E5FF]">
            {displayPredictedClass}
          </div>
        </div>

        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-3 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Confidence</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-[#EAF4FF] tabular-nums">
            {prediction ? `${prediction.confidence.toFixed(1)}%` : '--'}
          </div>
        </div>

        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-3 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Model Trained</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-[#EAF4FF]">
            {ml ? (ml.model_trained ? 'YES' : 'NO') : '--'}
          </div>
        </div>

        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-3 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Inferences / Lat</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-[#EAF4FF] tabular-nums">
            {ml
              ? `${ml.inferences_completed} · ${formatMetric(
                  ml.latest_result?.model_inference_ms,
                  1,
                  ' ms',
                )}`
              : '0 · --'}
          </div>
        </div>
      </div>

      {/* Class Probability Bars */}
      <div className="mt-3 space-y-2 rounded-lg border border-slate-700/60 bg-[#050A14]/55 p-3">
        {activeTaxonomy.map((cls) => {
          const prob = prediction?.probabilities?.[cls.key]
          const hasProb = prob !== undefined && Number.isFinite(prob)
          const clamped = hasProb ? Math.max(0, Math.min(100, prob)) : 0
          const isWinner =
            prediction?.predicted_class?.toLowerCase() === cls.key &&
            prediction.status === 'classified'

          return (
            <div key={cls.key} className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className={isWinner ? 'font-semibold text-[#00E5FF]' : 'text-[#EAF4FF]'}>
                  {cls.label}
                </span>
                <span className="font-mono text-[11px] text-[#8295AD] tabular-nums">
                  {hasProb ? `${prob.toFixed(1)}%` : '--'}
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    isWinner ? 'bg-[#00E5FF]' : 'bg-[#2563EB]/75'
                  }`}
                  style={{ width: `${clamped}%` }}
                />
              </div>
            </div>
          )
        })}

        {!prediction ? (
          <p className="pt-1 text-[11px] text-[#8295AD]">
            {pipelineRunning && ml?.available
              ? 'Waiting for first ML worker inference cycle...'
              : 'No inference output available. No scores are fabricated.'}
          </p>
        ) : null}
      </div>
    </DashboardPanel>
  )
}
