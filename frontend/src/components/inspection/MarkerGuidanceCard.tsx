import { useState, type ReactNode } from 'react'
import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  CheckCircle2,
  ChevronsDown,
  ChevronsUp,
} from 'lucide-react'
import {
  deriveMarkerGuidance,
  type GuidanceState,
  type MarkerGuidance,
} from '../../lib/markerGuidance'
import type { OperatorSettings } from '../../lib/operatorSettings'
import type { PipelineStatusResponse } from '../../types/api'
import { Card } from '../common/DashboardPanel'
import { StatTile } from '../common/StatTile'

export interface MarkerGuidanceCardProps {
  pipeline: PipelineStatusResponse | null
  pipelineError: string | null
  settings: OperatorSettings
}

type TrackingState = Extract<GuidanceState, { kind: 'tracking' }>

/** Re-derives only when an input changes, feeding back the last state for hysteresis. */
function useGuidance(inputs: MarkerGuidanceCardProps): GuidanceState {
  const { pipeline, pipelineError, settings } = inputs
  const [cache, setCache] = useState(() => ({
    pipeline,
    pipelineError,
    settings,
    state: deriveMarkerGuidance(pipeline, pipelineError, settings),
  }))
  if (
    cache.pipeline === pipeline &&
    cache.pipelineError === pipelineError &&
    cache.settings === settings
  ) {
    return cache.state
  }
  const state = deriveMarkerGuidance(pipeline, pipelineError, settings, cache.state)
  setCache({ pipeline, pipelineError, settings, state })
  return state
}

const DIAGRAM_RANGE_DEG = 15

function CentringDiagram({
  guidance,
  toleranceDeg,
}: {
  guidance: MarkerGuidance
  toleranceDeg: number
}) {
  const half = 60
  const reach = 50
  const scale = reach / DIAGRAM_RANGE_DEG
  const clamp = (deg: number) =>
    Math.max(-DIAGRAM_RANGE_DEG, Math.min(DIAGRAM_RANGE_DEG, deg)) * scale
  const dotX = half + clamp(guidance.angXDeg)
  const dotY = half + clamp(guidance.angYDeg)
  const isClamped =
    Math.abs(guidance.angXDeg) > DIAGRAM_RANGE_DEG || Math.abs(guidance.angYDeg) > DIAGRAM_RANGE_DEG
  const tolerance = toleranceDeg * scale
  const direction = (Math.atan2(guidance.angYDeg, guidance.angXDeg) * 180) / Math.PI
  const markerClass =
    guidance.horizontal === 'centred' && guidance.vertical === 'centred'
      ? 'fill-sage-ink'
      : 'fill-accent'

  return (
    <svg viewBox="0 0 120 120" aria-hidden="true" className="h-[120px] w-[120px] shrink-0">
      <rect x="1" y="1" width="118" height="118" rx="10" className="fill-surface-alt stroke-line" />
      <path d="M60 10V110M10 60H110" className="stroke-line-strong" />
      <rect
        x={half - tolerance}
        y={half - tolerance}
        width={tolerance * 2}
        height={tolerance * 2}
        rx="3"
        strokeDasharray="3 3"
        className="fill-none stroke-ink-2"
      />
      {isClamped ? (
        <path
          d="M7 0L-5 -6V6Z"
          transform={`translate(${dotX} ${dotY}) rotate(${direction})`}
          className={markerClass}
        />
      ) : (
        <circle cx={dotX} cy={dotY} r="5" className={markerClass} />
      )}
    </svg>
  )
}

interface GuidanceLine {
  key: string
  icon: ReactNode
  /** Contains no live numbers, so announcements change only with the direction. */
  instruction: string
  amount: string
}

function guidanceLines(guidance: MarkerGuidance): GuidanceLine[] {
  const iconClass = 'h-5 w-5 shrink-0'
  const lines: GuidanceLine[] = []
  const add = (key: string, icon: ReactNode, instruction: string, amount = '') => {
    lines.push({ key, icon, instruction, amount })
  }

  if (guidance.horizontal === 'right') {
    add('x', <ArrowRight className={iconClass} />, 'Adjust right')
  } else if (guidance.horizontal === 'left') {
    add('x', <ArrowLeft className={iconClass} />, 'Adjust left')
  }
  if (guidance.vertical === 'down') {
    add('y', <ArrowDown className={iconClass} />, 'Adjust down (in camera view)')
  } else if (guidance.vertical === 'up') {
    add('y', <ArrowUp className={iconClass} />, 'Adjust up (in camera view)')
  }
  if (guidance.depthErrorM !== null) {
    const amount = ` (${Math.abs(guidance.depthErrorM).toFixed(2)} m)`
    if (guidance.depth === 'forward') {
      add('z', <ChevronsUp className={iconClass} />, 'Move forward', amount)
    } else if (guidance.depth === 'back') {
      add('z', <ChevronsDown className={iconClass} />, 'Move back', amount)
    }
  }
  return lines
}

function describeState(state: Exclude<GuidanceState, TrackingState>): {
  message: string
  detail: string | null
} {
  switch (state.kind) {
    case 'unavailable-backend':
      return { message: 'Marker data unavailable — backend not reachable.', detail: state.detail }
    case 'idle':
      return { message: 'Start a session to search for solar panel markers.', detail: null }
    case 'camera-disconnected':
      return { message: 'Marker data paused — camera not connected.', detail: state.detail }
    case 'pose-disabled':
      return {
        message:
          'Distance unavailable — no camera calibration selected. Markers can still be detected.',
        detail:
          state.detectedIds.length > 0
            ? `Detected: ${state.detectedIds.map((id) => `ID ${id}`).join(', ')}`
            : null,
      }
    case 'size-mismatch':
      return {
        message:
          "Distance unavailable — the camera resolution doesn't match the selected calibration.",
        detail: state.detail,
      }
    case 'searching':
      return { message: 'Searching for solar panel markers.', detail: null }
    case 'pose-invalid':
      return {
        message: `Marker ${state.markerId} detected — distance not reliable (${state.reason}).`,
        detail: null,
      }
  }
}

function announce(state: GuidanceState): string {
  if (state.kind !== 'tracking') {
    return describeState(state).message
  }
  const { guidance, markerId } = state
  if (guidance === null) {
    return `Marker ${markerId}. Position not available`
  }
  return guidance.onTarget
    ? `Marker ${markerId}. Centred, hold position`
    : `Marker ${markerId}. ${guidanceLines(guidance)
        .map((line) => line.instruction)
        .join(', ')}`
}

function offsetTile(value: number, positive: string, negative: string) {
  const centimetres = Math.round(Math.abs(value) * 100)
  return {
    value: centimetres,
    caption: centimetres === 0 ? 'on centre' : value > 0 ? positive : negative,
  }
}

function TrackingReadout({
  state,
  toleranceDeg,
}: {
  state: TrackingState
  toleranceDeg: number
}) {
  const { guidance, position, others } = state

  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <p className="text-label font-medium text-ink-2">Marker ID {state.markerId}</p>
          <p className="text-hero-sm font-semibold text-ink tabular-nums sm:text-hero">
            {state.distanceM.toFixed(2)} m
          </p>
          <p className="mt-1 text-caption text-ink-2">Camera-to-marker distance</p>
        </div>
        {guidance ? <CentringDiagram guidance={guidance} toleranceDeg={toleranceDeg} /> : null}
      </div>

      {guidance === null ? (
        <p className="text-caption text-ink-2">Position data is not available for this marker.</p>
      ) : guidance.onTarget ? (
        <p className="flex items-center gap-2 rounded-[10px] bg-sage-tint px-3 py-2 font-semibold text-sage-ink">
          <CheckCircle2 aria-hidden="true" className="h-5 w-5 shrink-0" />
          Marker centred — hold position
        </p>
      ) : (
        <ul
          aria-label="Guidance"
          className="flex flex-col gap-1 rounded-[10px] bg-accent-tint px-3 py-2 font-semibold text-accent-strong"
        >
          {guidanceLines(guidance).map((line) => (
            <li key={line.key} className="flex items-center gap-2 tabular-nums">
              <span aria-hidden="true">{line.icon}</span>
              {line.instruction}
              {line.amount}
            </li>
          ))}
        </ul>
      )}

      {position ? (
        <dl aria-label="Position in camera view" className="grid grid-cols-3 gap-2">
          <StatTile
            label="Horizontal"
            unit="cm"
            {...offsetTile(position.x, 'right of centre', 'left of centre')}
          />
          <StatTile
            label="Vertical"
            unit="cm"
            {...offsetTile(position.y, 'below centre', 'above centre')}
          />
          <StatTile label="Depth" unit="m" value={position.z.toFixed(2)} caption="ahead" />
        </dl>
      ) : null}

      <div className="flex flex-col gap-1 text-caption text-ink-2">
        {others.length > 0 ? (
          <p>
            Also visible:{' '}
            {others
              .map((marker) =>
                marker.distanceM === null
                  ? `ID ${marker.markerId}`
                  : `ID ${marker.markerId} (${marker.distanceM.toFixed(2)} m)`,
              )
              .join(', ')}
          </p>
        ) : null}
        {guidance ? <p>Directions are relative to the camera view.</p> : null}
        {guidance?.depth === 'no-target' ? (
          <p>Set a target distance in Session settings to get forward/back guidance.</p>
        ) : null}
      </div>
    </>
  )
}

function StateMessage({ state }: { state: Exclude<GuidanceState, TrackingState> }) {
  const { message, detail } = describeState(state)
  return (
    <div className="rounded-[10px] bg-sand px-4 py-4">
      <p className="text-body text-ink">{message}</p>
      {detail ? (
        <p className="mt-1 text-caption [overflow-wrap:anywhere] text-ink-2">{detail}</p>
      ) : null}
    </div>
  )
}

export function MarkerGuidanceCard({
  pipeline,
  pipelineError,
  settings,
}: MarkerGuidanceCardProps) {
  const state = useGuidance({ pipeline, pipelineError, settings })
  const pose = pipeline?.pose
  const isUnverified =
    !pipelineError &&
    Boolean(pipeline?.running && pose?.enabled && (pose.provisional || !pose.calibration_accepted))

  return (
    <Card title="Marker distance">
      <p aria-live="polite" className="sr-only">
        {announce(state)}
      </p>

      {state.kind === 'tracking' ? (
        <TrackingReadout state={state} toleranceDeg={settings.centerTolDeg} />
      ) : (
        <StateMessage state={state} />
      )}

      {isUnverified ? (
        <p className="note note-warning">Provisional calibration — distances not yet verified.</p>
      ) : null}
      <p title={pose?.note} className="text-caption text-ink-2">
        Camera-relative estimate, not drone position
      </p>
    </Card>
  )
}
