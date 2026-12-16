import type {
  HealthResponse,
  ImuStatusResponse,
  PipelineStatusResponse,
  StreamConfigResponse,
} from '../../types/api'
import type { StatusTone } from './StatusBadge'

export interface DerivedStatusIndicator {
  label: string
  tone: StatusTone
  detail: string
}

export function deriveBackendStatus(
  data: HealthResponse | null,
  error: string | null,
  isLoading: boolean,
): DerivedStatusIndicator {
  if (error) {
    return { label: 'Backend offline', tone: 'error', detail: error }
  }
  if (!data) {
    return {
      label: isLoading ? 'Connecting…' : 'Backend unknown',
      tone: 'neutral',
      detail: 'Checking FastAPI health endpoint',
    }
  }
  return {
    label: data.status === 'ok' ? 'Backend online' : 'Backend degraded',
    tone: data.status === 'ok' ? 'ok' : 'warning',
    detail: `${data.application} API v${data.backend_version} (${data.status}) · Python ${data.python_version}`,
  }
}

export function deriveSystemHealthStatus(
  data: HealthResponse | null,
  error: string | null,
): DerivedStatusIndicator {
  if (error || !data) {
    return {
      label: error ? 'System unreachable' : 'Checking system…',
      tone: error ? 'error' : 'neutral',
      detail: error ?? 'Inspecting OpenCV and PyTorch availability',
    }
  }
  const cvReady = data.opencv.available && Boolean(data.opencv.aruco_available)
  const torchReady = data.pytorch.available
  if (data.status === 'ok' && cvReady && torchReady) {
    return {
      label: 'System healthy',
      tone: 'ok',
      detail: `OpenCV ${data.opencv.version ?? '?'} · PyTorch ${data.pytorch.version ?? '?'}`,
    }
  }
  if (data.status === 'ok' && cvReady) {
    return {
      label: 'PyTorch missing',
      tone: 'warning',
      detail: 'OpenCV ArUco ready; PyTorch unavailable',
    }
  }
  return {
    label: 'System degraded',
    tone: 'warning',
    detail: `OpenCV=${String(data.opencv.available)} · PyTorch=${String(data.pytorch.available)}`,
  }
}

export function deriveCameraStatus(
  pipeline: PipelineStatusResponse | null,
  config: StreamConfigResponse | null,
): DerivedStatusIndicator {
  if (pipeline?.running) {
    if (pipeline.stream.is_connected && pipeline.has_frame) {
      return {
        label: `Camera live · ${pipeline.stream.received_fps.toFixed(0)} fps`,
        tone: 'ok',
        detail: `${pipeline.stream.frames_received} frames received`,
      }
    }
    return {
      label: 'Camera connecting',
      tone: 'warning',
      detail: pipeline.stream.last_error ?? `Waiting for a usable frame (${pipeline.stream.state || 'connecting'})`,
    }
  }
  if (!config) {
    return { label: 'Camera unknown', tone: 'neutral', detail: 'Stream configuration unavailable' }
  }
  if (config.status === 'missing' || config.status === 'invalid') {
    return {
      label: 'Camera config error',
      tone: 'error',
      detail: config.error ?? 'Stream configuration requires repair',
    }
  }
  if (!config.configured) {
    return {
      label: 'Camera URL not set',
      tone: 'warning',
      detail: 'Camera URL missing or PHONE_IP placeholder in config/stream_config.json',
    }
  }
  return {
    label: 'Camera idle',
    tone: 'neutral',
    detail: config.stream_url ?? 'Stream configured',
  }
}

export function derivePipelineStatus(
  pipeline: PipelineStatusResponse | null,
  error: string | null,
): DerivedStatusIndicator {
  if (error && !pipeline) {
    return { label: 'Unreachable', tone: 'error', detail: error }
  }
  if (!pipeline) {
    return { label: 'Unknown', tone: 'neutral', detail: 'Awaiting pipeline status' }
  }
  switch (pipeline.status) {
    case 'running':
      return { label: 'Running', tone: 'ok', detail: pipeline.started_at_utc ?? 'Active' }
    case 'starting':
      return { label: 'Starting…', tone: 'accent', detail: 'Initializing vision subsystems' }
    case 'stopping':
      return { label: 'Stopping…', tone: 'warning', detail: 'Shutting down workers cleanly' }
    case 'error':
      return { label: 'Error', tone: 'error', detail: pipeline.last_error ?? 'Pipeline error' }
    case 'idle':
    default:
      return { label: 'Idle', tone: 'neutral', detail: 'Vision pipeline stopped' }
  }
}

export function deriveImuStatus(
  imuStatus: ImuStatusResponse | null,
  error: string | null,
): DerivedStatusIndicator {
  if (error) {
    return {
      label: 'IMU unreachable',
      tone: 'error',
      detail: imuStatus ? `${error} (cached status may be stale)` : error,
    }
  }
  if (!imuStatus) {
    return { label: 'IMU unknown', tone: 'neutral', detail: 'Awaiting IMU service status' }
  }
  if (imuStatus.connected) {
    return {
      label: 'IMU connected',
      tone: 'ok',
      detail: `${imuStatus.active_clients} client(s) · ${imuStatus.packets_accepted} packets accepted`,
    }
  }
  return {
    label: 'IMU disconnected',
    tone: 'neutral',
    detail:
      imuStatus.packets_accepted > 0
        ? `No active WebSocket client (${imuStatus.packets_accepted} buffered/logged earlier)`
        : 'Awaiting client on /ws/telemetry',
  }
}

export function formatIsoTimestamp(iso: string | null | undefined): string {
  if (!iso) {
    return '--'
  }
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) {
    return '--'
  }
  return date.toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  })
}

export function latestIsoTimestamp(values: Array<string | null | undefined>): string | null {
  let latestMs = -1
  let latestIso: string | null = null
  for (const val of values) {
    if (!val) {
      continue
    }
    const ms = Date.parse(val)
    if (!Number.isNaN(ms) && ms > latestMs) {
      latestMs = ms
      latestIso = val
    }
  }
  return latestIso
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return '0 B'
  }
  if (bytes < 1024) {
    return `${bytes} B`
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export function formatMetric(value: number | null | undefined, digits = 2, suffix = ''): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return '--'
  }
  return `${value.toFixed(digits)}${suffix}`
}
