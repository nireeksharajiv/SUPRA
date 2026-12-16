import { useState } from 'react'
import { Activity, Camera, Compass, RefreshCw, Server } from 'lucide-react'
import type {
  HealthResponse,
  ImuStatusResponse,
  PipelineStatusResponse,
  StreamConfigResponse,
} from '../../types/api'
import { StatusPill } from '../common/StatusBadge'
import {
  deriveBackendStatus,
  deriveCameraStatus,
  deriveImuStatus,
  deriveSystemHealthStatus,
  formatIsoTimestamp,
  latestIsoTimestamp,
} from '../common/statusHelpers'

export interface TopCommandBarProps {
  health: HealthResponse | null
  healthError: string | null
  healthLoading: boolean
  config: StreamConfigResponse | null
  pipeline: PipelineStatusResponse | null
  imuStatus: ImuStatusResponse | null
  imuError: string | null
  updateTimestamps: Array<string | null>
  onRefreshAll: () => Promise<void>
}

const ICON_CLASS = 'h-4 w-4'

export function TopCommandBar({
  health,
  healthError,
  healthLoading,
  config,
  pipeline,
  imuStatus,
  imuError,
  updateTimestamps,
  onRefreshAll,
}: TopCommandBarProps) {
  // Tracks only operator-requested refreshes, so 1 s polling never spins the icon.
  const [isRefreshing, setIsRefreshing] = useState(false)
  const indicators = [
    {
      key: 'backend',
      icon: <Server className={ICON_CLASS} />,
      status: deriveBackendStatus(health, healthError, healthLoading),
    },
    {
      key: 'camera',
      icon: <Camera className={ICON_CLASS} />,
      status: deriveCameraStatus(pipeline, config),
    },
    {
      key: 'imu',
      icon: <Compass className={ICON_CLASS} />,
      status: deriveImuStatus(imuStatus, imuError),
    },
    {
      key: 'system',
      icon: <Activity className={ICON_CLASS} />,
      status: deriveSystemHealthStatus(health, healthError),
    },
  ]
  const lastUpdatedAt = latestIsoTimestamp(updateTimestamps)

  const handleRefresh = async () => {
    setIsRefreshing(true)
    try {
      await onRefreshAll()
    } finally {
      setIsRefreshing(false)
    }
  }

  return (
    <header className="sticky top-0 z-30 border-b border-line bg-surface px-4 sm:px-6">
      <div className="mx-auto flex min-h-16 max-w-[1600px] flex-wrap items-center justify-between gap-x-6 gap-y-2 py-2">
        <div>
          <h1 className="text-brand font-semibold text-ink">SUPRA UAV</h1>
          <p className="text-caption text-ink-2">Solar panel inspection</p>
        </div>

        <ul aria-label="System status" className="order-last flex w-full flex-wrap items-center gap-2 xl:order-none xl:ml-auto xl:w-auto">
          {indicators.map(({ key, icon, status }) => (
            <li key={key} className="flex">
              <StatusPill
                label={status.label}
                tone={status.tone}
                icon={icon}
                title={`${status.label}: ${status.detail}`}
                collapseLabel
              />
            </li>
          ))}
        </ul>

        <div className="flex items-center gap-3">
          <span className="text-caption text-ink-2 tabular-nums">
            {lastUpdatedAt ? `Updated ${formatIsoTimestamp(lastUpdatedAt)}` : 'Not updated yet'}
          </span>
          <button
            type="button"
            onClick={() => {
              void handleRefresh()
            }}
            disabled={isRefreshing}
            aria-label="Refresh all data"
            title="Refresh all data"
            className="btn btn-secondary btn-icon"
          >
            <RefreshCw
              aria-hidden="true"
              className={`h-4 w-4 ${isRefreshing ? 'animate-spin' : ''}`}
            />
          </button>
        </div>
      </div>
    </header>
  )
}
