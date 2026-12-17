import { useCallback, useState } from 'react'
import { fetchInspections } from './api/endpoints'
import { latestIsoTimestamp } from './components/common/statusHelpers'
import { PipelineControlsPanel } from './components/controls/PipelineControlsPanel'
import {
  applyUserControlsEdit,
  createInitialPipelineSyncState,
  reconcileControlsWithPipeline,
  type PipelineControlsState,
  type PipelineSyncState,
} from './components/controls/pipelineConfigSync'
import { InspectionHistorySection } from './components/inspection/InspectionHistorySection'
import { MarkerGuidanceCard } from './components/inspection/MarkerGuidanceCard'
import { PanelInspectionCard } from './components/inspection/PanelInspectionCard'
import { DiagnosticsSection } from './components/layout/DiagnosticsSection'
import { TopCommandBar } from './components/layout/TopCommandBar'
import { GpsTelemetryPanel } from './components/telemetry/GpsTelemetryPanel'
import { ImuSummaryCard } from './components/telemetry/ImuSummaryCard'
import { LiveVisionPanel } from './components/video/LiveVisionPanel'
import { usePolling, type UsePollingResult } from './hooks/usePolling'
import { useSupraDashboard } from './hooks/useSupraDashboard'
import { useOperatorSettings } from './lib/operatorSettings'
import type { PipelineStatusResponse } from './types/api'

const INSPECTIONS_INTERVAL_MS = 10_000
const inspectionsFetcher = (signal: AbortSignal) => fetchInspections({ signal })

/**
 * Polling keeps its last data after a failed request. Readouts must not present
 * that as live, so they receive null while the latest request is failing.
 */
function currentData<T>(result: UsePollingResult<T>): T | null {
  return result.error ? null : result.data
}

function App() {
  const dashboard = useSupraDashboard()
  const inspections = usePolling({
    fetcher: inspectionsFetcher,
    intervalMs: INSPECTIONS_INTERVAL_MS,
  })
  const [operatorSettings, updateOperatorSettings] = useOperatorSettings()
  const [syncState, setSyncState] = useState<PipelineSyncState>(createInitialPipelineSyncState)
  const [lastPipelineSnapshot, setLastPipelineSnapshot] = useState<PipelineStatusResponse | null>(
    null,
  )

  const pipelineData = dashboard.pipeline.data
  if (pipelineData !== lastPipelineSnapshot) {
    setLastPipelineSnapshot(pipelineData)
    setSyncState((prev) => reconcileControlsWithPipeline(prev, pipelineData))
  }

  const controlsState = syncState.controls
  const selectedCalibrationRunId = controlsState.calibrationRunId

  const handleUpdateControls = useCallback(
    (updater: (prev: PipelineControlsState) => PipelineControlsState) => {
      setSyncState((prev) => {
        const reconciled = reconcileControlsWithPipeline(prev, pipelineData)
        return applyUserControlsEdit(reconciled, updater)
      })
    },
    [pipelineData],
  )

  const handleSelectCalibrationRunId = useCallback(
    (runId: string) => {
      handleUpdateControls((prev) => ({
        ...prev,
        calibrationRunId: runId,
        recordPoseCsv: runId.trim().length > 0 ? prev.recordPoseCsv : false,
      }))
    },
    [handleUpdateControls],
  )

  const pipeline = currentData(dashboard.pipeline)
  const health = currentData(dashboard.health)
  const config = currentData(dashboard.config)
  const imuStatus = currentData(dashboard.imuStatus)
  const imuLatest = currentData(dashboard.imuLatest)
  const imuHistory = currentData(dashboard.imuHistory)

  const pipelineStatus = pipelineData?.status ?? 'idle'
  const canEditControls =
    !dashboard.isMutatingPipeline &&
    pipelineStatus !== 'running' &&
    pipelineStatus !== 'starting' &&
    pipelineStatus !== 'stopping'

  const updateTimestamps = [
    dashboard.health.lastUpdatedAt,
    dashboard.config.lastUpdatedAt,
    dashboard.calibrations.lastUpdatedAt,
    dashboard.pipeline.lastUpdatedAt,
    dashboard.imuStatus.lastUpdatedAt,
    dashboard.imuLatest.lastUpdatedAt,
    dashboard.imuHistory.lastUpdatedAt,
    dashboard.gpsLatest.lastUpdatedAt,
  ]

  return (
    <div className="min-h-screen bg-canvas">
      <TopCommandBar
        health={health}
        healthError={dashboard.health.error}
        healthLoading={dashboard.health.isLoading}
        config={dashboard.pipeline.error ? null : config}
        pipeline={pipeline}
        imuStatus={imuStatus}
        imuError={dashboard.imuStatus.error}
        updateTimestamps={updateTimestamps}
        onRefreshAll={dashboard.refreshAll}
      />

      <main className="mx-auto flex max-w-[1600px] flex-col gap-4 px-4 py-4 sm:gap-6 sm:px-6 sm:py-6">
        <div className="grid grid-cols-1 gap-4 sm:gap-6 lg:grid-cols-12">
          <div className="min-w-0 lg:col-span-7 xl:col-span-8">
            <LiveVisionPanel
              pipeline={pipeline}
              pipelineError={dashboard.pipeline.error}
              config={config}
            />
          </div>
          <div className="grid min-w-0 grid-cols-1 gap-4 sm:grid-cols-2 sm:gap-6 lg:col-span-5 lg:grid-cols-1 lg:content-start xl:col-span-4">
            <MarkerGuidanceCard
              pipeline={pipeline}
              pipelineError={dashboard.pipeline.error}
              settings={operatorSettings}
            />
            <PanelInspectionCard
              ml={pipeline?.ml ?? null}
              pipelineRunning={Boolean(pipeline?.running)}
              cameraConnected={Boolean(pipeline?.stream.is_connected)}
              pipelineError={dashboard.pipeline.error}
              onInspectionSaved={inspections.refresh}
            />
          </div>
        </div>

        <div className="grid grid-cols-1 items-start gap-4 sm:grid-cols-2 sm:gap-6 lg:grid-cols-3">
          <div className="min-w-0 sm:col-span-2 lg:col-span-1">
            <PipelineControlsPanel
              pipeline={pipelineData}
              pipelineError={dashboard.pipeline.error}
              config={dashboard.config.data}
              configError={dashboard.config.error}
              calibrations={dashboard.calibrations.data}
              calibrationsError={dashboard.calibrations.error}
              isStarting={dashboard.isStartingPipeline}
              isStopping={dashboard.isStoppingPipeline}
              actionError={dashboard.pipelineActionError}
              onClearActionError={dashboard.clearPipelineActionError}
              controls={controlsState}
              onUpdateControls={handleUpdateControls}
              onSelectCalibrationRunId={handleSelectCalibrationRunId}
              onStartPipeline={dashboard.startPipeline}
              onStopPipeline={dashboard.stopPipeline}
              operatorSettings={operatorSettings}
              onUpdateOperatorSettings={updateOperatorSettings}
            />
          </div>
          <ImuSummaryCard
            imuStatus={imuStatus}
            imuStatusError={dashboard.imuStatus.error}
            imuLatest={imuLatest}
            imuHistory={imuHistory}
          />
          <GpsTelemetryPanel
            gpsLatest={currentData(dashboard.gpsLatest)}
            gpsLatestError={dashboard.gpsLatest.error}
          />
        </div>

        <InspectionHistorySection
          history={inspections.data}
          error={inspections.error}
          onChanged={inspections.refresh}
        />

        <DiagnosticsSection
          pipeline={pipeline}
          pipelineError={dashboard.pipeline.error}
          health={health}
          healthError={dashboard.health.error}
          config={config}
          configError={dashboard.config.error}
          lastUpdatedAt={latestIsoTimestamp(updateTimestamps)}
          // This panel gets cached data too: it labels it as possibly stale after a failed request.
          imu={{
            imuStatus: dashboard.imuStatus.data,
            imuStatusError: dashboard.imuStatus.error,
            imuStatusUpdatedAt: dashboard.imuStatus.lastUpdatedAt,
            imuLatest: dashboard.imuLatest.data,
            imuLatestError: dashboard.imuLatest.error,
            imuLatestUpdatedAt: dashboard.imuLatest.lastUpdatedAt,
            imuHistory: dashboard.imuHistory.data,
            imuHistoryError: dashboard.imuHistory.error,
            imuHistoryUpdatedAt: dashboard.imuHistory.lastUpdatedAt,
          }}
          calibration={{
            calibrations: dashboard.calibrations.data,
            calibrationsError: dashboard.calibrations.error,
            calibrationsLoading: dashboard.calibrations.isLoading,
            activeCalibrationRunId: pipeline?.pose.calibration_run_id ?? null,
            selectedCalibrationRunId,
            onSelectCalibrationRunId: handleSelectCalibrationRunId,
            canSelectRun: canEditControls,
          }}
        />
      </main>
    </div>
  )
}

export default App
