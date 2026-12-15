import { useCallback, useEffect, useRef, useState } from 'react'
import { formatApiError, isAbortError } from '../api/client'
import {
  fetchCalibrations,
  fetchHealth,
  fetchImuHistory,
  fetchImuLatest,
  fetchImuStatus,
  fetchPipelineStatus,
  fetchStreamConfig,
  startPipeline,
  stopPipeline,
} from '../api/endpoints'
import type {
  CalibrationsResponse,
  HealthResponse,
  ImuHistoryResponse,
  ImuLatestResponse,
  ImuStatusResponse,
  PipelineStartRequest,
  PipelineStatusResponse,
  StreamConfigResponse,
} from '../types/api'
import { usePolling, type UsePollingResult } from './usePolling'

export const DEFAULT_HEALTH_INTERVAL_MS = 10_000
export const DEFAULT_CONFIG_INTERVAL_MS = 15_000
export const DEFAULT_CALIBRATIONS_INTERVAL_MS = 15_000
export const DEFAULT_PIPELINE_INTERVAL_MS = 1_000
export const DEFAULT_IMU_STATUS_INTERVAL_MS = 1_000
export const DEFAULT_IMU_LATEST_INTERVAL_MS = 1_000

export interface UseSupraDashboardOptions {
  enabled?: boolean
  healthIntervalMs?: number
  configIntervalMs?: number
  calibrationsIntervalMs?: number
  pipelineIntervalMs?: number
  imuStatusIntervalMs?: number
  imuLatestIntervalMs?: number
  pollCalibrations?: boolean
  pollImuLatest?: boolean
  imuHistoryDefaultLimit?: number
}

export interface ImuHistoryState {
  data: ImuHistoryResponse | null
  error: string | null
  isLoading: boolean
  refresh: (limit?: number) => Promise<ImuHistoryResponse | null>
}

export interface UseSupraDashboardResult {
  health: UsePollingResult<HealthResponse>
  config: UsePollingResult<StreamConfigResponse>
  calibrations: UsePollingResult<CalibrationsResponse>
  pipeline: UsePollingResult<PipelineStatusResponse>
  imuStatus: UsePollingResult<ImuStatusResponse>
  imuLatest: UsePollingResult<ImuLatestResponse>
  imuHistory: ImuHistoryState
  startPipeline: (payload?: PipelineStartRequest) => Promise<PipelineStatusResponse | null>
  stopPipeline: () => Promise<PipelineStatusResponse | null>
  isStartingPipeline: boolean
  isStoppingPipeline: boolean
  isMutatingPipeline: boolean
  pipelineActionError: string | null
  clearPipelineActionError: () => void
  refreshAll: () => Promise<void>
  isInitialLoading: boolean
  hasAnyError: boolean
}

export function useSupraDashboard(
  options: UseSupraDashboardOptions = {},
): UseSupraDashboardResult {
  const {
    enabled = true,
    healthIntervalMs = DEFAULT_HEALTH_INTERVAL_MS,
    configIntervalMs = DEFAULT_CONFIG_INTERVAL_MS,
    calibrationsIntervalMs = DEFAULT_CALIBRATIONS_INTERVAL_MS,
    pipelineIntervalMs = DEFAULT_PIPELINE_INTERVAL_MS,
    imuStatusIntervalMs = DEFAULT_IMU_STATUS_INTERVAL_MS,
    imuLatestIntervalMs = DEFAULT_IMU_LATEST_INTERVAL_MS,
    pollCalibrations = true,
    pollImuLatest = true,
    imuHistoryDefaultLimit = 100,
  } = options

  const mountedRef = useRef<boolean>(false)
  const pipelineActionInFlightRef = useRef<boolean>(false)
  const pipelineActionControllerRef = useRef<AbortController | null>(null)
  const imuHistoryControllerRef = useRef<AbortController | null>(null)

  const [isStartingPipeline, setIsStartingPipeline] = useState(false)
  const [isStoppingPipeline, setIsStoppingPipeline] = useState(false)
  const [pipelineActionError, setPipelineActionError] = useState<string | null>(null)

  const [imuHistoryData, setImuHistoryData] = useState<ImuHistoryResponse | null>(null)
  const [imuHistoryError, setImuHistoryError] = useState<string | null>(null)
  const [imuHistoryLoading, setImuHistoryLoading] = useState(false)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      pipelineActionInFlightRef.current = false
      pipelineActionControllerRef.current?.abort()
      pipelineActionControllerRef.current = null
      imuHistoryControllerRef.current?.abort()
      imuHistoryControllerRef.current = null
    }
  }, [])

  const healthFetcher = useCallback((signal: AbortSignal) => fetchHealth({ signal }), [])
  const configFetcher = useCallback((signal: AbortSignal) => fetchStreamConfig({ signal }), [])
  const calibrationsFetcher = useCallback(
    (signal: AbortSignal) => fetchCalibrations({ signal }),
    [],
  )
  const pipelineFetcher = useCallback(
    (signal: AbortSignal) => fetchPipelineStatus({ signal }),
    [],
  )
  const imuStatusFetcher = useCallback((signal: AbortSignal) => fetchImuStatus({ signal }), [])
  const imuLatestFetcher = useCallback((signal: AbortSignal) => fetchImuLatest({ signal }), [])

  const health = usePolling<HealthResponse>({
    fetcher: healthFetcher,
    intervalMs: healthIntervalMs,
    enabled,
  })

  const config = usePolling<StreamConfigResponse>({
    fetcher: configFetcher,
    intervalMs: configIntervalMs,
    enabled,
  })

  const calibrations = usePolling<CalibrationsResponse>({
    fetcher: calibrationsFetcher,
    intervalMs: calibrationsIntervalMs,
    enabled: enabled && pollCalibrations,
  })

  const pipeline = usePolling<PipelineStatusResponse>({
    fetcher: pipelineFetcher,
    intervalMs: pipelineIntervalMs,
    enabled,
  })

  const imuStatus = usePolling<ImuStatusResponse>({
    fetcher: imuStatusFetcher,
    intervalMs: imuStatusIntervalMs,
    enabled,
  })

  const shouldPollImuLatest =
    enabled &&
    pollImuLatest &&
    (Boolean(imuStatus.data?.connected) || (imuStatus.data?.packets_accepted ?? 0) > 0)

  const imuLatest = usePolling<ImuLatestResponse>({
    fetcher: imuLatestFetcher,
    intervalMs: imuLatestIntervalMs,
    enabled: shouldPollImuLatest,
  })

  const refreshImuHistory = useCallback(
    async (limit = imuHistoryDefaultLimit): Promise<ImuHistoryResponse | null> => {
      imuHistoryControllerRef.current?.abort()
      const controller = new AbortController()
      imuHistoryControllerRef.current = controller

      if (mountedRef.current) {
        setImuHistoryLoading(true)
      }

      try {
        const result = await fetchImuHistory(limit, { signal: controller.signal })
        if (!mountedRef.current || controller.signal.aborted) {
          return null
        }
        setImuHistoryData(result)
        setImuHistoryError(null)
        return result
      } catch (err) {
        if (isAbortError(err) || controller.signal.aborted || !mountedRef.current) {
          return null
        }
        setImuHistoryError(formatApiError(err))
        return null
      } finally {
        if (imuHistoryControllerRef.current === controller) {
          imuHistoryControllerRef.current = null
        }
        if (mountedRef.current) {
          setImuHistoryLoading(false)
        }
      }
    },
    [imuHistoryDefaultLimit],
  )

  const { setData: setPipelineData, refresh: refreshPipeline } = pipeline
  const { refresh: refreshHealth } = health
  const { refresh: refreshConfig } = config
  const { refresh: refreshCalibrations } = calibrations
  const { refresh: refreshImuStatus } = imuStatus
  const { refresh: refreshImuLatest } = imuLatest

  const triggerStartPipeline = useCallback(
    async (payload?: PipelineStartRequest): Promise<PipelineStatusResponse | null> => {
      if (pipelineActionInFlightRef.current) {
        return null
      }
      pipelineActionInFlightRef.current = true
      pipelineActionControllerRef.current?.abort()
      const controller = new AbortController()
      pipelineActionControllerRef.current = controller

      setIsStartingPipeline(true)
      setPipelineActionError(null)

      try {
        const updated = await startPipeline(payload, { signal: controller.signal })
        if (!mountedRef.current || controller.signal.aborted) {
          return null
        }
        setPipelineData(updated)
        return updated
      } catch (err) {
        if (isAbortError(err) || controller.signal.aborted || !mountedRef.current) {
          return null
        }
        setPipelineActionError(formatApiError(err))
        void refreshPipeline()
        return null
      } finally {
        if (pipelineActionControllerRef.current === controller) {
          pipelineActionControllerRef.current = null
        }
        pipelineActionInFlightRef.current = false
        if (mountedRef.current) {
          setIsStartingPipeline(false)
        }
      }
    },
    [refreshPipeline, setPipelineData],
  )

  const triggerStopPipeline = useCallback(async (): Promise<PipelineStatusResponse | null> => {
    if (pipelineActionInFlightRef.current) {
      return null
    }
    pipelineActionInFlightRef.current = true
    pipelineActionControllerRef.current?.abort()
    const controller = new AbortController()
    pipelineActionControllerRef.current = controller

    setIsStoppingPipeline(true)
    setPipelineActionError(null)

    try {
      const updated = await stopPipeline({ signal: controller.signal })
      if (!mountedRef.current || controller.signal.aborted) {
        return null
      }
      setPipelineData(updated)
      return updated
    } catch (err) {
      if (isAbortError(err) || controller.signal.aborted || !mountedRef.current) {
        return null
      }
      setPipelineActionError(formatApiError(err))
      void refreshPipeline()
      return null
    } finally {
      if (pipelineActionControllerRef.current === controller) {
        pipelineActionControllerRef.current = null
      }
      pipelineActionInFlightRef.current = false
      if (mountedRef.current) {
        setIsStoppingPipeline(false)
      }
    }
  }, [refreshPipeline, setPipelineData])

  const clearPipelineActionError = useCallback(() => {
    setPipelineActionError(null)
  }, [])

  const refreshAll = useCallback(async (): Promise<void> => {
    const tasks: Promise<unknown>[] = [
      refreshHealth(),
      refreshConfig(),
      refreshPipeline(),
      refreshImuStatus(),
    ]
    if (pollCalibrations) {
      tasks.push(refreshCalibrations())
    }
    if (shouldPollImuLatest) {
      tasks.push(refreshImuLatest())
    }
    await Promise.all(tasks)
  }, [
    pollCalibrations,
    refreshCalibrations,
    refreshConfig,
    refreshHealth,
    refreshImuLatest,
    refreshImuStatus,
    refreshPipeline,
    shouldPollImuLatest,
  ])

  const isInitialLoading =
    health.isLoading ||
    config.isLoading ||
    pipeline.isLoading ||
    imuStatus.isLoading ||
    (pollCalibrations && calibrations.isLoading)

  const hasAnyError = Boolean(
    health.error ||
      config.error ||
      (pollCalibrations && calibrations.error) ||
      pipeline.error ||
      imuStatus.error ||
      imuLatest.error ||
      imuHistoryError ||
      pipelineActionError,
  )

  return {
    health,
    config,
    calibrations,
    pipeline,
    imuStatus,
    imuLatest,
    imuHistory: {
      data: imuHistoryData,
      error: imuHistoryError,
      isLoading: imuHistoryLoading,
      refresh: refreshImuHistory,
    },
    startPipeline: triggerStartPipeline,
    stopPipeline: triggerStopPipeline,
    isStartingPipeline,
    isStoppingPipeline,
    isMutatingPipeline: isStartingPipeline || isStoppingPipeline,
    pipelineActionError,
    clearPipelineActionError,
    refreshAll,
    isInitialLoading,
    hasAnyError,
  }
}
