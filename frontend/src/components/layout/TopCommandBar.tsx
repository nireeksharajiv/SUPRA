import { useEffect, useState } from 'react'
import {
  Activity,
  Camera,
  Clock,
  Compass,
  Radar,
  RefreshCw,
  Server,
} from 'lucide-react'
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
  deriveSystemHealthStatus,
} from '../common/statusHelpers'

export interface TopCommandBarProps {
  health: HealthResponse | null
  healthError: string | null
  healthLoading: boolean
  config: StreamConfigResponse | null
  pipeline: PipelineStatusResponse | null
  imuStatus: ImuStatusResponse | null
  imuError: string | null
  isRefreshing: boolean
  onRefreshAll: () => void
}

export function TopCommandBar({
  health,
  healthError,
  healthLoading,
  config,
  pipeline,
  imuStatus,
  imuError,
  isRefreshing,
  onRefreshAll,
}: TopCommandBarProps) {
  const [now, setNow] = useState<Date>(() => new Date())

  useEffect(() => {
    const timer = globalThis.setInterval(() => {
      setNow(new Date())
    }, 1000)
    return () => {
      globalThis.clearInterval(timer)
    }
  }, [])

  const backendIndicator = deriveBackendStatus(health, healthError, healthLoading)
  const cameraIndicator = deriveCameraStatus(pipeline, config)
  const imuIndicator = deriveImuStatus(imuStatus, imuError)
  const healthIndicator = deriveSystemHealthStatus(health, healthError)

  const localTimeText = now.toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  })
  const localDateText = now.toLocaleDateString([], {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
  })

  return (
    <header className="sticky top-0 z-30 border-b border-[#00E5FF]/20 bg-[#050A14]/90 px-4 py-3 backdrop-blur-xl sm:px-6">
      <div className="mx-auto flex max-w-[1680px] flex-col gap-3 xl:flex-row xl:items-center xl:justify-between">
        {/* Branding & Title */}
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-[#00E5FF]/35 bg-gradient-to-br from-[#00E5FF]/20 to-[#2563EB]/20 text-[#00E5FF] shadow-[0_0_20px_rgba(0,229,255,0.18)]">
              <Radar className="h-5 w-5" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-[0.14em] text-[#EAF4FF] uppercase sm:text-lg">
                  SUPRA-UAV
                </h1>
                <span className="hidden rounded border border-[#2563EB]/50 bg-[#2563EB]/15 px-1.5 py-0.5 text-[10px] font-semibold tracking-wider text-sky-300 uppercase sm:inline-block">
                  GCS
                </span>
              </div>
              <p className="truncate text-xs text-[#8295AD]">
                Autonomous UAV Intelligence Platform
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onRefreshAll}
            disabled={isRefreshing}
            aria-label="Refresh all dashboard telemetry"
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#00E5FF]/25 bg-[#101D32] px-2.5 py-1.5 text-xs font-medium text-[#EAF4FF] transition hover:border-[#00E5FF]/50 hover:bg-[#101D32]/90 disabled:cursor-not-allowed disabled:opacity-60 xl:hidden"
          >
            <RefreshCw className={`h-3.5 w-3.5 text-[#00E5FF] ${isRefreshing ? 'animate-spin' : ''}`} />
            <span>Sync</span>
          </button>
        </div>

        {/* Status Readouts & Local Clock */}
        <div className="flex flex-wrap items-center gap-2 sm:gap-2.5">
          <div className="flex items-center gap-1.5 rounded-lg border border-slate-700/60 bg-[#0B1326]/90 px-2.5 py-1.5">
            <Server className="h-3.5 w-3.5 text-[#8295AD]" aria-hidden="true" />
            <span className="text-[11px] font-medium text-[#8295AD]">Backend</span>
            <StatusBadge
              label={backendIndicator.label}
              tone={backendIndicator.tone}
              showDot
              title={backendIndicator.detail}
            />
          </div>

          <div className="flex items-center gap-1.5 rounded-lg border border-slate-700/60 bg-[#0B1326]/90 px-2.5 py-1.5">
            <Camera className="h-3.5 w-3.5 text-[#8295AD]" aria-hidden="true" />
            <span className="text-[11px] font-medium text-[#8295AD]">Camera</span>
            <StatusBadge
              label={cameraIndicator.label}
              tone={cameraIndicator.tone}
              showDot
              title={cameraIndicator.detail}
            />
          </div>

          <div className="flex items-center gap-1.5 rounded-lg border border-slate-700/60 bg-[#0B1326]/90 px-2.5 py-1.5">
            <Compass className="h-3.5 w-3.5 text-[#8295AD]" aria-hidden="true" />
            <span className="text-[11px] font-medium text-[#8295AD]">IMU</span>
            <StatusBadge
              label={imuIndicator.label}
              tone={imuIndicator.tone}
              showDot
              title={imuIndicator.detail}
            />
          </div>

          <div className="flex items-center gap-1.5 rounded-lg border border-slate-700/60 bg-[#0B1326]/90 px-2.5 py-1.5">
            <Activity className="h-3.5 w-3.5 text-[#8295AD]" aria-hidden="true" />
            <span className="text-[11px] font-medium text-[#8295AD]">Health</span>
            <StatusBadge
              label={healthIndicator.label}
              tone={healthIndicator.tone}
              title={healthIndicator.detail}
            />
          </div>

          <div className="flex items-center gap-2 rounded-lg border border-[#00E5FF]/20 bg-[#0B1326]/90 px-3 py-1.5 font-mono text-xs tabular-nums">
            <Clock className="h-3.5 w-3.5 text-[#00E5FF]" aria-hidden="true" />
            <span className="text-[#8295AD]">{localDateText}</span>
            <span className="font-semibold text-[#EAF4FF]">{localTimeText}</span>
          </div>

          <button
            type="button"
            onClick={onRefreshAll}
            disabled={isRefreshing}
            aria-label="Refresh all dashboard telemetry"
            className="hidden items-center gap-1.5 rounded-lg border border-[#00E5FF]/25 bg-[#101D32] px-3 py-1.5 text-xs font-medium text-[#EAF4FF] transition hover:border-[#00E5FF]/55 hover:bg-[#101D32]/90 disabled:cursor-not-allowed disabled:opacity-60 xl:inline-flex"
          >
            <RefreshCw className={`h-3.5 w-3.5 text-[#00E5FF] ${isRefreshing ? 'animate-spin' : ''}`} />
            <span>Refresh</span>
          </button>
        </div>
      </div>
    </header>
  )
}
