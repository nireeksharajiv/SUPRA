import type {
  CalibrationsResponse,
  GpsLatestResponse,
  HealthResponse,
  ImuHistoryResponse,
  ImuLatestResponse,
  ImuStatusResponse,
  PipelineStartRequest,
  PipelineStatusResponse,
  StreamConfigResponse,
} from '../types/api'
import { buildApiUrl, requestJson, type ApiCallOptions } from './client'

export const PIPELINE_START_TIMEOUT_MS = 20_000
export const PIPELINE_STOP_TIMEOUT_MS = 15_000

export function fetchHealth(options?: ApiCallOptions): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health', options)
}

export function fetchStreamConfig(options?: ApiCallOptions): Promise<StreamConfigResponse> {
  return requestJson<StreamConfigResponse>('/api/config', options)
}

export function fetchCalibrations(options?: ApiCallOptions): Promise<CalibrationsResponse> {
  return requestJson<CalibrationsResponse>('/api/calibrations', options)
}

export function fetchPipelineStatus(options?: ApiCallOptions): Promise<PipelineStatusResponse> {
  return requestJson<PipelineStatusResponse>('/api/pipeline/status', options)
}

export function startPipeline(
  payload?: PipelineStartRequest,
  options?: ApiCallOptions,
): Promise<PipelineStatusResponse> {
  return requestJson<PipelineStatusResponse>('/api/pipeline/start', {
    ...options,
    method: 'POST',
    body: payload,
    timeoutMs: options?.timeoutMs ?? PIPELINE_START_TIMEOUT_MS,
  })
}

export function stopPipeline(options?: ApiCallOptions): Promise<PipelineStatusResponse> {
  return requestJson<PipelineStatusResponse>('/api/pipeline/stop', {
    ...options,
    method: 'POST',
    timeoutMs: options?.timeoutMs ?? PIPELINE_STOP_TIMEOUT_MS,
  })
}

export function fetchImuStatus(options?: ApiCallOptions): Promise<ImuStatusResponse> {
  return requestJson<ImuStatusResponse>('/api/imu/status', options)
}

export function fetchImuLatest(options?: ApiCallOptions): Promise<ImuLatestResponse> {
  return requestJson<ImuLatestResponse>('/api/imu/latest', options)
}

export function fetchImuHistory(
  limit = 100,
  options?: ApiCallOptions,
): Promise<ImuHistoryResponse> {
  return requestJson<ImuHistoryResponse>('/api/imu/history', {
    ...options,
    query: { limit },
  })
}

export function fetchGpsLatest(options?: ApiCallOptions): Promise<GpsLatestResponse> {
  return requestJson<GpsLatestResponse>('/api/gps/latest', options)
}

export interface VideoStreamUrlOptions {
  annotated?: boolean
  cacheBust?: string | number
}

export function getVideoSnapshotUrl(options: VideoStreamUrlOptions = {}): string {
  return buildApiUrl('/api/video/snapshot', {
    annotated: options.annotated ?? true,
    t: options.cacheBust,
  })
}

export function getVideoMjpegUrl(options: VideoStreamUrlOptions = {}): string {
  return buildApiUrl('/api/video/mjpeg', {
    annotated: options.annotated ?? true,
    t: options.cacheBust,
  })
}

export function getTelemetryWebSocketPath(): string {
  return '/ws/telemetry'
}
