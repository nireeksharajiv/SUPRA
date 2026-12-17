import type { ReactNode } from 'react'
import { AlertTriangle, CheckCircle2, CircleHelp, CloudFog } from 'lucide-react'
import type { MlPredictionSnapshot, MlStatusSnapshot } from '../../types/api'
import { Card } from '../common/DashboardPanel'
import { formatMetric } from '../common/statusHelpers'
import { StatusPill, type StatusTone } from '../common/StatusBadge'
import { SaveInspectionForm } from './SaveInspectionForm'

export interface PanelInspectionCardProps {
  ml: MlStatusSnapshot | null
  pipelineRunning: boolean
  cameraConnected: boolean
  pipelineError: string | null
  onInspectionSaved: () => void
}

interface ClassDisplay {
  key: string
  label: string
  tileClass: string
  barClass: string
  Icon: typeof CheckCircle2
}

const CLEAN: ClassDisplay = {
  key: 'clean',
  label: 'Clean',
  tileClass: 'bg-sage-tint text-sage-ink',
  barClass: 'bg-sage-ink',
  Icon: CheckCircle2,
}

const THREE_CLASS: ClassDisplay[] = [
  CLEAN,
  {
    key: 'dusty',
    label: 'Dust',
    tileClass: 'bg-amber-tint text-amber-ink',
    barClass: 'bg-amber-ink',
    Icon: CloudFog,
  },
  {
    key: 'damaged',
    label: 'Damaged',
    tileClass: 'bg-danger-tint text-danger-ink',
    barClass: 'bg-danger',
    Icon: AlertTriangle,
  },
]

const BINARY: ClassDisplay[] = [
  CLEAN,
  {
    key: 'dirty',
    label: 'Dirty (soiling)',
    tileClass: 'bg-amber-tint text-amber-ink',
    barClass: 'bg-amber-ink',
    Icon: CloudFog,
  },
]

/** The backend reports percentages. Any other declared scale is not displayed. */
function readPercent(value: number | undefined, prediction: MlPredictionSnapshot): number | null {
  const scale = prediction.confidence_scale
  if (scale !== undefined && scale !== 'percent') {
    return null
  }
  return value !== undefined && Number.isFinite(value) ? value : null
}

function Message({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-[10px] bg-sand px-4 py-4">
      <p className="text-body text-ink">{title}</p>
      {children ? (
        <p className="mt-1 text-caption [overflow-wrap:anywhere] text-ink-2">{children}</p>
      ) : null}
    </div>
  )
}

function ProbabilityBars({
  classes,
  prediction,
}: {
  classes: ClassDisplay[]
  prediction: MlPredictionSnapshot
}) {
  return (
    <ul aria-label="Class probabilities" className="flex flex-col gap-3">
      {classes.map((item) => {
        const percent = readPercent(prediction.probabilities[item.key], prediction)
        const isWinner =
          prediction.status === 'classified' &&
          prediction.predicted_class?.toLowerCase() === item.key
        return (
          <li key={item.key}>
            <div className="flex justify-between gap-2 text-label">
              <span className={isWinner ? 'font-semibold text-ink' : 'text-ink-2'}>
                {item.label}
              </span>
              <span className="text-ink-2 tabular-nums">
                {percent === null ? '—' : `${percent.toFixed(0)}%`}
              </span>
            </div>
            {percent === null ? null : (
              <div aria-hidden="true" className="mt-1 h-2 overflow-hidden rounded-full bg-sand">
                <div
                  className={`h-full rounded-full ${isWinner ? item.barClass : 'bg-ink-3'}`}
                  style={{ width: `${Math.max(0, Math.min(100, percent))}%` }}
                />
              </div>
            )}
          </li>
        )
      })}
    </ul>
  )
}

export function PanelInspectionCard({
  ml,
  pipelineRunning,
  cameraConnected,
  pipelineError,
  onInspectionSaved,
}: PanelInspectionCardProps) {
  const mode = ml?.mode ?? 'none'
  const prediction = ml?.latest_result?.prediction ?? null
  const isUnavailable = !ml || mode === 'none' || !ml.available
  const isDemo = mode === 'demo' || prediction?.status === 'untrained_demo'
  const isBinary = !isDemo && (mode === 'binary' || Boolean(ml?.experimental))
  const classes = isBinary ? BINARY : THREE_CLASS
  const findClass = (key: string | null | undefined) =>
    classes.find((item) => item.key === key?.toLowerCase())

  let pillLabel = 'Model loaded'
  let pillTone: StatusTone = 'neutral'
  if (isUnavailable) {
    pillLabel = 'Unavailable'
  } else if (isDemo) {
    pillLabel = 'Demo'
    pillTone = 'warning'
  } else if (isBinary) {
    pillLabel = 'Experimental'
    pillTone = 'warning'
  } else if (ml.running) {
    pillLabel = 'Model active'
    pillTone = 'ok'
  }

  let announcement = ''
  let content: ReactNode

  if (pipelineError) {
    content = (
      <Message title="Classification unavailable — backend not reachable.">{pipelineError}</Message>
    )
  } else if (isUnavailable) {
    content = (
      <Message title="Classification unavailable — model not trained or enabled.">
        {ml?.unavailable_reason}
      </Message>
    )
  } else if (!pipelineRunning) {
    content = <Message title="Start a session to classify the panel." />
  } else if (!cameraConnected) {
    // The backend keeps its last result while the stream reconnects.
    content = <Message title="Classification paused — camera not connected." />
  } else if (isDemo) {
    content = (
      <Message title="Demo mode — not a diagnosis">
        {prediction ? `Untrained output: ${prediction.raw_prediction}. ` : ''}
        The classifier is untrained; results must not be trusted.
      </Message>
    )
  } else if (!prediction) {
    content = <Message title="Waiting for the first result…" />
  } else {
    const isClassified = prediction.status === 'classified'
    const winner = isClassified ? findClass(prediction.predicted_class) : undefined
    const label =
      winner?.label ?? (isClassified ? prediction.predicted_class : null) ?? 'Uncertain'
    const confidence = readPercent(prediction.confidence, prediction)
    const Icon = winner?.Icon ?? CircleHelp
    announcement = `Panel result: ${label}`

    content = (
      <>
        <div
          className={`flex items-center gap-4 rounded-[10px] px-4 py-4 ${
            winner?.tileClass ?? 'bg-neutral-tint text-ink-2'
          }`}
        >
          <Icon aria-hidden="true" className="h-9 w-9 shrink-0" />
          <div className="min-w-0">
            <p className="text-result font-semibold">{label}</p>
            {!isClassified ? (
              <p className="text-label">
                Leaning {findClass(prediction.raw_prediction)?.label ?? prediction.raw_prediction},
                below the confidence threshold
              </p>
            ) : confidence !== null ? (
              <p className="text-label font-medium tabular-nums">
                Confidence {confidence.toFixed(0)}%
              </p>
            ) : null}
          </div>
        </div>
        <ProbabilityBars classes={classes} prediction={prediction} />
        <p className="text-caption text-ink-2 tabular-nums">
          Model: {prediction.model_type ?? mode} · {ml.inferences_completed} inferences ·{' '}
          {formatMetric(ml.latest_result?.model_inference_ms, 0, ' ms')} · result{' '}
          {formatMetric(ml.latest_result?.result_age_s, 1, ' s')} old
        </p>
      </>
    )
  }

  return (
    <Card title="Panel inspection" action={<StatusPill label={pillLabel} tone={pillTone} />}>
      <p aria-live="polite" className="sr-only">
        {announcement}
      </p>
      {content}
      {isBinary && !isUnavailable ? (
        <p className="text-caption text-ink-2">
          Experimental: detects soiling only. Cannot detect damage.
        </p>
      ) : null}
      {ml?.last_error ? <p className="note note-error">{ml.last_error}</p> : null}
      <SaveInspectionForm
        canSave={pipelineRunning && cameraConnected && !pipelineError}
        onSaved={onInspectionSaved}
      />
    </Card>
  )
}
