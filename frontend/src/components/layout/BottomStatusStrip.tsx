import { Clock, Cpu, Radio, Server, Video } from 'lucide-react'
import type {
  HealthResponse,
  ImuStatusResponse,
  PipelineStatusResponse,
  StreamConfigResponse,
} from '../../types/api'
import { StatusBadge } from '../common/StatusBadge'
import {
  deriveBackendStatus,
  deriveCameraStatus,
  deriveImuStatus,
  derivePipelineStatus,
  formatIsoTimestamp,
} from '../common/statusHelpers'

export interface BottomStatusStripProps {
  health: HealthResponse | null
  healthError: string | null
  healthLoading: boolean
  config: StreamConfigResponse | null
  pipeline: PipelineStatusResponse | null
  pipelineError: string | null
  imuStatus: ImuStatusResponse | null
  imuError: string | null
  lastUpdatedAt: string | null
}

export function BottomStatusStrip({
  health,
  healthError,
  healthLoading,
  config,
  pipeline,
  pipelineError,
  imuStatus,
  imuError,
  lastUpdatedAt,
}: BottomStatusStripProps) {
  const backend = deriveBackendStatus(health, healthError, healthLoading)
  const pipelineInd = derivePipelineStatus(pipeline, pipelineError)
  const camera = deriveCameraStatus(pipeline, config)
  const imu = deriveImuStatus(imuStatus, imuError)

  return (
    <footer className="border-t border-[#00E5FF]/15 bg-[#050A14]/95 px-4 py-2.5 text-xs text-[#8295AD] sm:px-6">
      <div className="mx-auto flex max-w-[1680px] flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
          <div className="flex items-center gap-2">
            <Server className="h-3.5 w-3.5 text-[#00E5FF]" aria-hidden="true" />
            <span>Backend:</span>
            <StatusBadge label={backend.label} tone={backend.tone} />
          </div>

          <div className="flex items-center gap-2">
            <Cpu className="h-3.5 w-3.5 text-[#00E5FF]" aria-hidden="true" />
            <span>Pipeline:</span>
            <StatusBadge label={pipelineInd.label} tone={pipelineInd.tone} />
          </div>

          <div className="flex items-center gap-2">
            <Video className="h-3.5 w-3.5 text-[#00E5FF]" aria-hidden="true" />
            <span>Camera:</span>
            <StatusBadge label={camera.label} tone={camera.tone} />
          </div>

          <div className="flex items-center gap-2">
            <Radio className="h-3.5 w-3.5 text-[#00E5FF]" aria-hidden="true" />
            <span>IMU:</span>
            <StatusBadge label={imu.label} tone={imu.tone} />
          </div>
        </div>

        <div className="flex items-center gap-2 font-mono text-[11px] tabular-nums">
          <Clock className="h-3.5 w-3.5 text-[#8295AD]" aria-hidden="true" />
          <span>Last successful update:</span>
          <span className="font-semibold text-[#EAF4FF]">
            {lastUpdatedAt ? formatIsoTimestamp(lastUpdatedAt) : 'Never'}
          </span>
        </div>
      </div>
    </footer>
  )
}
