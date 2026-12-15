import { AlertTriangle, Crosshair, Info } from 'lucide-react'
import type { MarkerPoseItem, PipelineStatusResponse } from '../../types/api'
import { DashboardPanel } from '../common/DashboardPanel'
import { StatusBadge } from '../common/StatusBadge'
import { formatMetric } from '../common/statusHelpers'

export interface ArucoDetectionPanelProps {
  pipeline: PipelineStatusResponse | null
  pipelineError: string | null
}

function formatVector(vec: number[] | null | undefined, digits = 3, unit = ''): string {
  if (!vec || vec.length === 0) {
    return '--'
  }
  const formatted = vec.map((v) => (Number.isFinite(v) ? v.toFixed(digits) : '--')).join(', ')
  return `[${formatted}]${unit}`
}

export function ArucoDetectionPanel({
  pipeline,
  pipelineError,
}: ArucoDetectionPanelProps) {
  const detection = pipeline?.detection
  const pose = pipeline?.pose
  const isRunning = Boolean(pipeline?.running)
  const detections = detection?.current_detections ?? []
  const currentIds = detection?.current_ids ?? []
  const poses = pose?.current_poses ?? []

  // Group poses by marker_id in order in case duplicate marker IDs appear
  const posesByMarkerId = new Map<number, MarkerPoseItem[]>()
  for (const item of poses) {
    const existing = posesByMarkerId.get(item.marker_id)
    if (existing) {
      existing.push(item)
    } else {
      posesByMarkerId.set(item.marker_id, [item])
    }
  }
  const usedPoseCounts = new Map<number, number>()

  return (
    <DashboardPanel
      title="ArUco Detection & Pose"
      subtitle="Fiducial detection & camera-relative T_C_M pose"
      icon={<Crosshair className="h-4 w-4" />}
      headerExtra={
        <StatusBadge
          label={`${detections.length} Detected`}
          tone={detections.length > 0 ? 'cyan' : 'neutral'}
          showDot={isRunning}
        />
      }
    >
      {/* Mandatory Camera-Relative Disclaimer */}
      <div className="mb-3 flex items-start gap-2 rounded-lg border border-[#00E5FF]/25 bg-[#00E5FF]/8 px-3 py-2 text-[11px] text-[#EAF4FF]">
        <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#00E5FF]" />
        <span>
          <strong className="font-semibold text-[#00E5FF]">CAMERA-RELATIVE POSE ONLY:</strong>{' '}
          {pose?.note ??
            'Estimated marker pose (T_C_M) relative to the camera frame — NOT global UAV position.'}
        </span>
      </div>

      {pipelineError && !pipeline ? (
        <div className="mb-3 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
          {pipelineError}
        </div>
      ) : null}

      {/* Size mismatch warning if calibration dimensions differ from frame */}
      {pose && (!pose.current_frame_size_ok || pose.frames_refused_size_mismatch > 0) ? (
        <div
          role="alert"
          className="mb-3 flex items-start gap-2 rounded-lg border border-rose-500/45 bg-rose-500/12 px-3 py-2 text-xs text-rose-200"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <div>
            <p className="font-semibold">
              Frame size mismatch ({pose.frames_refused_size_mismatch} refused)
            </p>
            {pose.last_size_mismatch ? (
              <p className="mt-0.5 text-[11px] text-rose-200/85">{pose.last_size_mismatch}</p>
            ) : null}
          </div>
        </div>
      ) : null}

      {/* Counters */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-2.5 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Count</div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-[#00E5FF] tabular-nums">
            {detections.length}
          </div>
        </div>

        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-2.5 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Processed</div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-[#EAF4FF] tabular-nums">
            {detection?.frames_processed ?? 0}
          </div>
        </div>

        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-2.5 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Frames w/ ID</div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-[#EAF4FF] tabular-nums">
            {detection?.frames_with_markers ?? 0}
          </div>
        </div>

        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-2.5 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Mean Detect</div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-[#EAF4FF] tabular-nums">
            {formatMetric(detection?.detect_ms_mean, 1, ' ms')}
          </div>
        </div>
      </div>

      {/* Active Marker IDs */}
      <div className="mt-3 flex flex-wrap items-center gap-2 rounded-lg border border-slate-700/50 bg-[#050A14]/50 px-3 py-2 text-xs">
        <span className="text-[11px] font-medium tracking-wider text-[#8295AD] uppercase">
          Marker IDs:
        </span>
        {currentIds.length > 0 ? (
          currentIds.map((markerId) => (
            <span
              key={markerId}
              className="rounded border border-[#00E5FF]/40 bg-[#00E5FF]/12 px-2 py-0.5 font-mono text-xs font-semibold text-[#00E5FF]"
            >
              ID {markerId}
            </span>
          ))
        ) : (
          <span className="text-[#8295AD]">
            {isRunning ? 'No markers in current frame' : 'Pipeline idle'}
          </span>
        )}
      </div>

      {/* Pose calibration status line */}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="text-[#8295AD]">
          Pose Estimation:{' '}
          <strong className="text-[#EAF4FF]">
            {pose?.enabled ? `Enabled (${pose.calibration_run_id ?? 'custom'})` : 'Disabled'}
          </strong>
        </span>
        {pose?.enabled ? (
          <StatusBadge
            label={
              pose.calibration_accepted
                ? `${pose.quality_status ?? 'PASS'} Accepted`
                : `PROVISIONAL (${pose.quality_status ?? 'NON-PASS'})`
            }
            tone={pose.calibration_accepted ? 'success' : 'warning'}
          />
        ) : null}
      </div>

      {/* Detailed Marker & Camera-Relative Pose List */}
      <div className="mt-3 max-h-64 space-y-2 overflow-y-auto pr-0.5">
        {detections.length === 0 ? (
          <div className="rounded-lg border border-dashed border-slate-700/70 bg-[#050A14]/40 px-4 py-6 text-center text-xs text-[#8295AD]">
            {isRunning
              ? 'Waiting for ArUco markers in live stream frames.'
              : 'Start the vision pipeline to inspect live ArUco detections and camera-relative pose.'}
          </div>
        ) : (
          detections.map((det, idx) => {
            const poseCandidates = posesByMarkerId.get(det.marker_id) ?? []
            const poseOffset = usedPoseCounts.get(det.marker_id) ?? 0
            usedPoseCounts.set(det.marker_id, poseOffset + 1)
            const matchedPose = poseCandidates[poseOffset]

            return (
              <div
                key={`${det.marker_id}-${idx}`}
                className="rounded-lg border border-slate-700/70 bg-[#050A14]/75 p-3 text-xs"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-sm font-semibold text-[#00E5FF]">
                      Marker #{det.marker_id}
                    </span>
                    <span className="font-mono text-[11px] text-[#8295AD]">
                      center ({det.center_px.map((n) => n.toFixed(1)).join(', ')}) px
                    </span>
                  </div>
                  {matchedPose ? (
                    <StatusBadge
                      label={
                        matchedPose.valid
                          ? matchedPose.provisional
                            ? 'POSE VALID (PROVISIONAL)'
                            : 'POSE VALID'
                          : matchedPose.status.toUpperCase()
                      }
                      tone={
                        !matchedPose.valid
                          ? 'error'
                          : matchedPose.provisional
                            ? 'warning'
                            : 'success'
                      }
                    />
                  ) : null}
                </div>

                <div className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 font-mono text-[11px] text-[#8295AD] sm:grid-cols-3">
                  <div>
                    Side: <span className="text-[#EAF4FF]">{det.mean_side_px.toFixed(1)} px</span>
                  </div>
                  <div>
                    Area: <span className="text-[#EAF4FF]">{det.area_px.toFixed(0)} px²</span>
                  </div>
                  {matchedPose ? (
                    <div>
                      Distance (cam):{' '}
                      <span className="text-[#00E5FF]">
                        {formatMetric(matchedPose.distance_m, 3, ' m')}
                      </span>
                    </div>
                  ) : null}
                </div>

                {matchedPose ? (
                  <div className="mt-2 border-t border-slate-800 pt-2 font-mono text-[11px] text-[#8295AD]">
                    <div className="flex flex-wrap gap-x-4 gap-y-1">
                      <span>
                        tvec_m (cam):{' '}
                        <span className="text-[#EAF4FF]">
                          {formatVector(matchedPose.tvec_m, 3, ' m')}
                        </span>
                      </span>
                      {matchedPose.tilt_deg !== null ? (
                        <span>
                          Tilt:{' '}
                          <span className="text-[#EAF4FF]">
                            {matchedPose.tilt_deg.toFixed(1)}°
                          </span>
                        </span>
                      ) : null}
                      {matchedPose.reprojection_rms_px !== null ? (
                        <span>
                          Reproj RMS:{' '}
                          <span className="text-[#EAF4FF]">
                            {matchedPose.reprojection_rms_px.toFixed(2)} px
                          </span>
                        </span>
                      ) : null}
                      {matchedPose.ambiguity_ratio !== null ? (
                        <span>
                          Ambiguity:{' '}
                          <span className="text-[#EAF4FF]">
                            {matchedPose.ambiguity_ratio.toFixed(2)}
                          </span>
                        </span>
                      ) : null}
                    </div>
                    {matchedPose.detail ? (
                      <p className="mt-1 font-sans text-[11px] text-amber-300">
                        {matchedPose.detail}
                      </p>
                    ) : null}
                  </div>
                ) : null}
              </div>
            )
          })
        )}
      </div>
    </DashboardPanel>
  )
}
