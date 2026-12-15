import { useCallback, useState } from 'react'
import { latestIsoTimestamp } from './components/common/statusHelpers'
import { PipelineControlsPanel } from './components/controls/PipelineControlsPanel'
import {
  applyUserControlsEdit,
  createInitialPipelineSyncState,
  reconcileControlsWithPipeline,
  type PipelineControlsState,
  type PipelineSyncState,
} from './components/controls/pipelineConfigSync'
import type { PipelineStatusResponse } from './types/api'
import { BottomStatusStrip } from './components/layout/BottomStatusStrip'
import { TopCommandBar } from './components/layout/TopCommandBar'
import { ArucoDetectionPanel } from './components/telemetry/ArucoDetectionPanel'
import { CalibrationDiagnosticsPanel } from './components/telemetry/CalibrationDiagnosticsPanel'
import { ImuTelemetryPanel } from './components/telemetry/ImuTelemetryPanel'
import { MlClassificationPanel } from './components/telemetry/MlClassificationPanel'
import { LiveVisionPanel } from './components/video/LiveVisionPanel'
import { useSupraDashboard } from './hooks/useSupraDashboard'

function App() {
  const dashboard = useSupraDashboard()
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

  const pipelineStatus = pipelineData?.status ?? 'idle'
  const canEditControls =
    !dashboard.isMutatingPipeline &&
    pipelineStatus !== 'running' &&
    pipelineStatus !== 'starting' &&
    pipelineStatus !== 'stopping'

  const lastUpdatedAt = latestIsoTimestamp([
    dashboard.health.lastUpdatedAt,
    dashboard.config.lastUpdatedAt,
    dashboard.calibrations.lastUpdatedAt,
    dashboard.pipeline.lastUpdatedAt,
    dashboard.imuStatus.lastUpdatedAt,
    dashboard.imuLatest.lastUpdatedAt,
    dashboard.imuHistory.lastUpdatedAt,
  ])

  const isRefreshingAny =
    dashboard.health.isRefreshing ||
    dashboard.config.isRefreshing ||
    dashboard.calibrations.isRefreshing ||
    dashboard.pipeline.isRefreshing ||
    dashboard.imuStatus.isRefreshing ||
    dashboard.imuLatest.isRefreshing ||
    dashboard.imuHistory.isRefreshing

  return (
    <div className="supra-grid-bg flex min-h-screen flex-col bg-[#050A14] text-[#EAF4FF]">
      <TopCommandBar
        health={dashboard.health.data}
        healthError={dashboard.health.error}
        healthLoading={dashboard.health.isLoading}
        config={dashboard.config.data}
        pipeline={dashboard.pipeline.data}
        imuStatus={dashboard.imuStatus.data}
        imuError={dashboard.imuStatus.error}
        isRefreshing={isRefreshingAny}
        onRefreshAll={() => {
          void dashboard.refreshAll()
        }}
      />

      <main className="mx-auto flex w-full max-w-[1680px] flex-1 flex-col gap-5 px-4 py-5 sm:px-6">
        {/* Main Vision & Controls Grid */}
        <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
          <div className="min-w-0 xl:col-span-8">
            <LiveVisionPanel
              pipeline={dashboard.pipeline.data}
              pipelineError={dashboard.pipeline.error}
              config={dashboard.config.data}
            />
          </div>

          <div className="min-w-0 xl:col-span-4">
            <PipelineControlsPanel
              pipeline={dashboard.pipeline.data}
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
            />
          </div>
        </div>

        {/* Telemetry & Diagnostics Grid */}
        <section
          aria-label="Telemetry and Diagnostics"
          className="grid grid-cols-1 gap-5 lg:grid-cols-2"
        >
          <ArucoDetectionPanel
            pipeline={dashboard.pipeline.data}
            pipelineError={dashboard.pipeline.error}
          />

          <ImuTelemetryPanel
            imuStatus={dashboard.imuStatus.data}
            imuStatusError={dashboard.imuStatus.error}
            imuStatusUpdatedAt={dashboard.imuStatus.lastUpdatedAt}
            imuLatest={dashboard.imuLatest.data}
            imuLatestError={dashboard.imuLatest.error}
            imuLatestUpdatedAt={dashboard.imuLatest.lastUpdatedAt}
            imuHistory={dashboard.imuHistory.data}
            imuHistoryError={dashboard.imuHistory.error}
            imuHistoryUpdatedAt={dashboard.imuHistory.lastUpdatedAt}
          />

          <MlClassificationPanel
            ml={dashboard.pipeline.data?.ml ?? null}
            pipelineRunning={Boolean(dashboard.pipeline.data?.running)}
            pipelineError={dashboard.pipeline.error}
          />

          <CalibrationDiagnosticsPanel
            calibrations={dashboard.calibrations.data}
            calibrationsError={dashboard.calibrations.error}
            calibrationsLoading={dashboard.calibrations.isLoading}
            activeCalibrationRunId={dashboard.pipeline.data?.pose.calibration_run_id ?? null}
            selectedCalibrationRunId={selectedCalibrationRunId}
            onSelectCalibrationRunId={handleSelectCalibrationRunId}
            canSelectRun={canEditControls}
          />
        </section>
      </main>

      <BottomStatusStrip
        health={dashboard.health.data}
        healthError={dashboard.health.error}
        healthLoading={dashboard.health.isLoading}
        config={dashboard.config.data}
        pipeline={dashboard.pipeline.data}
        pipelineError={dashboard.pipeline.error}
        imuStatus={dashboard.imuStatus.data}
        imuError={dashboard.imuStatus.error}
        lastUpdatedAt={lastUpdatedAt}
      />
    </div>
  )
}

export default App
