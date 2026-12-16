import type { MarkerDetectionItem, MarkerPoseItem, PipelineStatusResponse } from '../../types/api'
import { StatTile } from '../common/StatTile'
import { StatusPill } from '../common/StatusBadge'
import { formatMetric } from '../common/statusHelpers'

export interface ArucoDetectionPanelProps {
  pipeline: PipelineStatusResponse | null
}

function formatVector(vec: number[] | null | undefined): string {
  if (!vec || vec.length === 0) {
    return '—'
  }
  return `[${vec.map((v) => (Number.isFinite(v) ? v.toFixed(3) : '—')).join(', ')}] m`
}

function MarkerRow({
  detection,
  pose,
}: {
  detection: MarkerDetectionItem
  pose: MarkerPoseItem | undefined
}) {
  const details: Array<[string, string]> = [
    ['Centre', `${detection.center_px.map((n) => n.toFixed(1)).join(', ')} px`],
    ['Side', `${detection.mean_side_px.toFixed(1)} px`],
    ['Area', `${detection.area_px.toFixed(0)} px²`],
    [
      'Corners',
      `${detection.corners_px.map((pt) => `(${pt.map((n) => n.toFixed(0)).join(', ')})`).join(' ')} px`,
    ],
  ]
  if (pose) {
    details.push(
      ['Distance (camera)', pose.valid ? formatMetric(pose.distance_m, 3, ' m') : 'rejected'],
      ['tvec_m (camera)', pose.valid ? formatVector(pose.tvec_m) : 'rejected'],
      ['Tilt', pose.valid ? formatMetric(pose.tilt_deg, 1, '°') : 'rejected'],
      ['Reprojection RMS', formatMetric(pose.reprojection_rms_px, 2, ' px')],
      ['Ambiguity', formatMetric(pose.ambiguity_ratio, 2)],
    )
  }

  return (
    <li className="rounded-[10px] bg-surface-alt p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-label font-semibold">Marker {detection.marker_id}</span>
        {pose ? (
          <StatusPill
            label={
              pose.valid
                ? pose.provisional
                  ? 'Pose valid (provisional)'
                  : 'Pose valid'
                : pose.status
            }
            tone={!pose.valid ? 'error' : pose.provisional ? 'warning' : 'ok'}
          />
        ) : null}
      </div>
      <dl className="mt-2 grid grid-cols-1 gap-x-6 gap-y-1 font-mono text-caption sm:grid-cols-2 lg:grid-cols-3">
        {details.map(([label, value]) => (
          <div key={label}>
            <dt className="inline text-ink-2">{label}: </dt>
            <dd className="inline tabular-nums">{value}</dd>
          </div>
        ))}
      </dl>
      {pose?.detail ? <p className="mt-2 text-caption text-amber-ink">{pose.detail}</p> : null}
    </li>
  )
}

export function ArucoDetectionPanel({ pipeline }: ArucoDetectionPanelProps) {
  if (!pipeline) {
    return <p className="text-ink-2">Marker data is not available.</p>
  }
  const { detection, pose, running } = pipeline
  const detections = detection.current_detections
  // The backend builds poses in detection order; pair them only when the lengths agree.
  const poses = pose.current_poses.length === detections.length ? pose.current_poses : []

  return (
    <div className="flex flex-col gap-4">
      {running && !pipeline.stream.is_connected ? (
        <p className="note note-warning">Not live. The camera is not connected.</p>
      ) : null}
      {!pose.current_frame_size_ok || pose.frames_refused_size_mismatch > 0 ? (
        <p role="alert" className="note note-error">
          Frame size mismatch ({pose.frames_refused_size_mismatch} frames refused).{' '}
          {pose.last_size_mismatch}
        </p>
      ) : null}

      <dl className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">
        <StatTile variant="technical" label="Markers in frame" value={detections.length} />
        <StatTile variant="technical" label="Frames processed" value={detection.frames_processed} />
        <StatTile
          variant="technical"
          label="Frames with markers"
          value={detection.frames_with_markers}
        />
        <StatTile variant="technical" label="Frames skipped" value={detection.frames_skipped} />
        <StatTile
          variant="technical"
          label="Mean detection time"
          value={formatMetric(detection.detect_ms_mean, 1, ' ms')}
        />
        <StatTile
          variant="technical"
          label="Mean pose time"
          value={formatMetric(pose.pose_ms_mean, 1, ' ms')}
        />
        <div className="col-span-2">
          <StatTile
            variant="technical"
            label="Pose estimation"
            value={
              pose.enabled
                ? `${pose.calibration_run_id ?? 'custom'} · ${pose.quality_status ?? 'unknown'}${
                    pose.calibration_accepted ? '' : ' (provisional)'
                  }`
                : 'Off (no calibration)'
            }
          />
        </div>
      </dl>

      {detections.length === 0 ? (
        <p className="text-ink-2">
          {running ? 'No markers in the current frame.' : 'No session is running.'}
        </p>
      ) : (
        <ul className="flex flex-col gap-2">
          {detections.map((item, index) => (
            <MarkerRow
              key={`${item.marker_id}-${index}`}
              detection={item}
              pose={poses[index]}
            />
          ))}
        </ul>
      )}
      <p className="text-caption text-ink-2">{pose.note}</p>
    </div>
  )
}
