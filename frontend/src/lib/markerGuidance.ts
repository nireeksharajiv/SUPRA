import type { MarkerPoseItem, PipelineStatusResponse } from '../types/api'
import type { OperatorSettings } from './operatorSettings'

/**
 * Pure derivation of the marker distance card. No React, clock or randomness.
 *
 * Geometry comes only from valid backend poses (`tvec_m`, `distance_m`), never
 * from pixel size. tvec is camera-relative: +X right, +Y down, +Z forward.
 * Directions are in the camera's view; the camera-to-drone mounting is unknown.
 */

/** An axis leaves "centred" above the tolerance and returns below tolerance minus this. */
export const CENTER_HYSTERESIS_DEG = 1

export type HorizontalHint = 'centred' | 'left' | 'right'
export type VerticalHint = 'centred' | 'up' | 'down'
export type DepthHint = 'on-target' | 'forward' | 'back' | 'no-target'

export interface MarkerGuidance {
  angXDeg: number
  angYDeg: number
  horizontal: HorizontalHint
  vertical: VerticalHint
  depth: DepthHint
  /** z minus the operator target, in metres; null without a target. */
  depthErrorM: number | null
  /** Both angles are in tolerance and depth is on target (or no target is set). */
  onTarget: boolean
}

export interface VisibleMarker {
  markerId: number
  distanceM: number | null
}

export type GuidanceState =
  | { kind: 'unavailable-backend'; detail: string | null }
  | { kind: 'idle' }
  | { kind: 'camera-disconnected'; detail: string | null }
  | { kind: 'pose-disabled'; detectedIds: number[] }
  | { kind: 'size-mismatch'; detail: string | null }
  | { kind: 'searching' }
  | { kind: 'pose-invalid'; markerId: number; reason: string }
  | {
      kind: 'tracking'
      markerId: number
      distanceM: number
      position: { x: number; y: number; z: number } | null
      guidance: MarkerGuidance | null
      others: VisibleMarker[]
    }

const POSE_STATUS_WORDS: Record<string, string> = {
  high_reprojection_error: 'pose fit too poor',
  pnp_failed: 'pose could not be solved',
  behind_camera: 'invalid geometry',
  invalid_corners: 'marker outline unclear',
}

export function describePoseStatus(status: string): string {
  return POSE_STATUS_WORDS[status] ?? status.replaceAll('_', ' ')
}

function toDegrees(radians: number): number {
  return (radians * 180) / Math.PI
}

/** Returns -1, 0 or 1, holding the previous side inside the hysteresis band. */
function offsetSide(angleDeg: number, toleranceDeg: number, wasOffset: boolean): -1 | 0 | 1 {
  const limit = wasOffset ? Math.max(0, toleranceDeg - CENTER_HYSTERESIS_DEG) : toleranceDeg
  if (Math.abs(angleDeg) <= limit) {
    return 0
  }
  return angleDeg > 0 ? 1 : -1
}

function readPosition(tvec: number[] | null): { x: number; y: number; z: number } | null {
  if (!tvec || tvec.length < 3) {
    return null
  }
  const [x, y, z] = tvec
  return Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) && z > 0
    ? { x, y, z }
    : null
}

function hasDistance(
  pose: MarkerPoseItem | undefined,
): pose is MarkerPoseItem & { distance_m: number } {
  return Boolean(pose?.valid) && pose?.distance_m != null && Number.isFinite(pose.distance_m)
}

function deriveGuidance(
  position: { x: number; y: number; z: number },
  settings: OperatorSettings,
  previous: MarkerGuidance | null,
): MarkerGuidance {
  const angXDeg = toDegrees(Math.atan2(position.x, position.z))
  const angYDeg = toDegrees(Math.atan2(position.y, position.z))
  const tolerance = settings.centerTolDeg
  const sideX = offsetSide(
    angXDeg,
    tolerance,
    previous !== null && previous.horizontal !== 'centred',
  )
  const sideY = offsetSide(angYDeg, tolerance, previous !== null && previous.vertical !== 'centred')

  let depth: DepthHint = 'no-target'
  let depthErrorM: number | null = null
  if (settings.targetDistanceM !== null) {
    depthErrorM = position.z - settings.targetDistanceM
    if (depthErrorM > settings.targetTolM) {
      depth = 'forward'
    } else if (depthErrorM < -settings.targetTolM) {
      depth = 'back'
    } else {
      depth = 'on-target'
    }
  }

  return {
    angXDeg,
    angYDeg,
    horizontal: sideX === 0 ? 'centred' : sideX > 0 ? 'right' : 'left',
    vertical: sideY === 0 ? 'centred' : sideY > 0 ? 'down' : 'up',
    depth,
    depthErrorM,
    onTarget: sideX === 0 && sideY === 0 && (depth === 'on-target' || depth === 'no-target'),
  }
}

/**
 * `previous` supplies the hysteresis state. It is ignored when the primary
 * marker changes.
 *
 * Any polling error counts as unavailable: the polling hook keeps its last data
 * after a failure, and an old distance must not look live. The same applies to
 * `camera-disconnected`, because the backend keeps its last detections while
 * the stream reconnects.
 */
export function deriveMarkerGuidance(
  pipeline: PipelineStatusResponse | null,
  pipelineError: string | null,
  settings: OperatorSettings,
  previous: GuidanceState | null = null,
): GuidanceState {
  if (pipelineError !== null) {
    return { kind: 'unavailable-backend', detail: pipelineError }
  }
  if (!pipeline?.running) {
    return { kind: 'idle' }
  }
  const { pose, detection, stream } = pipeline
  if (!stream.is_connected) {
    return { kind: 'camera-disconnected', detail: stream.last_error }
  }
  if (!pose.enabled) {
    return { kind: 'pose-disabled', detectedIds: detection.current_ids }
  }
  if (!pose.current_frame_size_ok) {
    return { kind: 'size-mismatch', detail: pose.last_size_mismatch || null }
  }

  const detections = detection.current_detections
  if (detections.length === 0) {
    return { kind: 'searching' }
  }

  // Poses are index-aligned with detections only when the lengths agree.
  const poses = pose.current_poses
  if (poses.length !== detections.length) {
    return {
      kind: 'pose-invalid',
      markerId: detections[0].marker_id,
      reason: 'no matching pose data',
    }
  }

  let primaryIndex = -1
  let primary: (MarkerPoseItem & { distance_m: number }) | null = null
  for (const [index, candidate] of poses.entries()) {
    if (!hasDistance(candidate)) {
      continue
    }
    if (
      primary === null ||
      candidate.distance_m < primary.distance_m ||
      (candidate.distance_m === primary.distance_m && candidate.marker_id < primary.marker_id)
    ) {
      primary = candidate
      primaryIndex = index
    }
  }

  if (primary === null) {
    return {
      kind: 'pose-invalid',
      markerId: detections[0].marker_id,
      reason: poses[0].valid ? 'no distance reported' : describePoseStatus(poses[0].status),
    }
  }

  const position = readPosition(primary.tvec_m)
  const previousGuidance =
    previous?.kind === 'tracking' && previous.markerId === primary.marker_id
      ? previous.guidance
      : null

  return {
    kind: 'tracking',
    markerId: primary.marker_id,
    distanceM: primary.distance_m,
    position,
    guidance: position ? deriveGuidance(position, settings, previousGuidance) : null,
    others: detections.flatMap((det, index) => {
      if (index === primaryIndex) {
        return []
      }
      const other = poses[index]
      return [{ markerId: det.marker_id, distanceM: hasDistance(other) ? other.distance_m : null }]
    }),
  }
}
