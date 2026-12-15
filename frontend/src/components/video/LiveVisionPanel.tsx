import { useEffect, useRef, useState } from 'react'
import {
  AlertTriangle,
  Camera,
  CameraOff,
  Eye,
  EyeOff,
  ImageDown,
  RefreshCw,
} from 'lucide-react'
import { formatApiError, isAbortError } from '../../api/client'
import { getVideoMjpegUrl, getVideoSnapshotUrl } from '../../api/endpoints'
import type {
  ApiErrorPayload,
  PipelineStatusResponse,
  StreamConfigResponse,
} from '../../types/api'
import { DashboardPanel } from '../common/DashboardPanel'
import { StatusBadge } from '../common/StatusBadge'
import {
  deriveCameraStatus,
  formatBytes,
  formatMetric,
} from '../common/statusHelpers'

export interface LiveVisionPanelProps {
  pipeline: PipelineStatusResponse | null
  pipelineError: string | null
  config: StreamConfigResponse | null
}

export function LiveVisionPanel({
  pipeline,
  pipelineError,
  config,
}: LiveVisionPanelProps) {
  const [annotated, setAnnotated] = useState(true)
  const [streamRetryCount, setStreamRetryCount] = useState(0)
  const [failedStreamUrl, setFailedStreamUrl] = useState<string | null>(null)
  const [snapshotBusy, setSnapshotBusy] = useState(false)
  const [snapshotNotice, setSnapshotNotice] = useState<string | null>(null)
  const [snapshotError, setSnapshotError] = useState<string | null>(null)

  const mountedRef = useRef(false)
  const snapshotAbortRef = useRef<AbortController | null>(null)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      snapshotAbortRef.current?.abort()
      snapshotAbortRef.current = null
    }
  }, [])

  const isRunning = Boolean(pipeline?.running)
  const hasFrame = Boolean(pipeline?.has_frame)
  const streamSessionKey = `${pipeline?.started_at_utc ?? 'stopped'}-${streamRetryCount}`
  const mjpegUrl =
    isRunning && hasFrame
      ? getVideoMjpegUrl({ annotated, cacheBust: streamSessionKey })
      : null
  const streamHasError = mjpegUrl !== null && failedStreamUrl === mjpegUrl

  const cameraIndicator = deriveCameraStatus(pipeline, config)

  const handleCaptureSnapshot = async () => {
    if (!isRunning || snapshotBusy) {
      return
    }
    snapshotAbortRef.current?.abort()
    const controller = new AbortController()
    snapshotAbortRef.current = controller

    setSnapshotBusy(true)
    setSnapshotError(null)
    setSnapshotNotice(null)

    const snapshotUrl = getVideoSnapshotUrl({ annotated, cacheBust: Date.now() })

    try {
      const response = await fetch(snapshotUrl, {
        method: 'GET',
        signal: controller.signal,
        headers: { Accept: 'image/jpeg' },
      })
      if (!response.ok) {
        let message = `HTTP ${response.status}`
        try {
          const parsed = (await response.json()) as ApiErrorPayload
          if (typeof parsed.detail === 'string' && parsed.detail.trim().length > 0) {
            message = `HTTP ${response.status}: ${parsed.detail}`
          }
        } catch {
          // Keep HTTP status fallback when body is not JSON
        }
        if (mountedRef.current) {
          setSnapshotError(message)
        }
        return
      }

      const blob = await response.blob()
      if (!mountedRef.current || controller.signal.aborted) {
        return
      }

      const seqHeader = response.headers.get('X-Frame-Seq')
      const modeTag = annotated ? 'annotated' : 'raw'
      const filename = `supra_${modeTag}_frame_${seqHeader ?? Date.now()}.jpg`

      const objectUrl = URL.createObjectURL(blob)
      const anchor = document.createElement('a')
      anchor.href = objectUrl
      anchor.download = filename
      document.body.appendChild(anchor)
      anchor.click()
      document.body.removeChild(anchor)
      URL.revokeObjectURL(objectUrl)

      setSnapshotNotice(
        `Saved ${modeTag} snapshot${seqHeader ? ` (seq #${seqHeader})` : ''}`,
      )
    } catch (err) {
      if (isAbortError(err) || !mountedRef.current) {
        return
      }
      setSnapshotError(formatApiError(err))
    } finally {
      if (snapshotAbortRef.current === controller) {
        snapshotAbortRef.current = null
      }
      if (mountedRef.current) {
        setSnapshotBusy(false)
      }
    }
  }

  let offlineHeading = 'CAMERA OFFLINE'
  let offlineReason =
    'Vision pipeline is idle. Start the pipeline after confirming a reachable MJPEG camera URL.'

  if (pipelineError && !pipeline) {
    offlineHeading = 'CAMERA STATUS UNAVAILABLE'
    offlineReason = pipelineError
  } else if (isRunning && !hasFrame) {
    offlineHeading = 'CAMERA OFFLINE · AWAITING STREAM FRAME'
    offlineReason =
      pipeline?.stream.last_error ??
      `StreamReader state: ${pipeline?.stream.state ?? 'CONNECTING'}. No decoded JPEG frame has arrived yet.`
  } else if (config && config.status !== 'ok') {
    offlineReason =
      config.error ?? `Stream configuration status is ${config.status.toUpperCase()}.`
  } else if (config && !config.configured) {
    offlineReason =
      'Camera URL has not been confirmed (missing or PHONE_IP placeholder in config/stream_config.json).'
  } else if (config?.stream_url) {
    offlineReason = `Configured source (${config.stream_url}) is idle. Press Start Pipeline to connect.`
  }

  const streamStats = pipeline?.stream
  const detectionStats = pipeline?.detection

  return (
    <DashboardPanel
      title="Live Vision Feed"
      subtitle={
        pipeline?.config?.stream_url ??
        config?.stream_url ??
        'MJPEG stream output · Raw vs Annotated overlay'
      }
      icon={<Camera className="h-4 w-4" />}
      headerExtra={
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge
            label={cameraIndicator.label}
            tone={cameraIndicator.tone}
            showDot
            title={cameraIndicator.detail}
          />

          <div
            role="group"
            aria-label="Stream overlay mode"
            className="inline-flex rounded-lg border border-slate-700/80 bg-[#050A14]/80 p-0.5"
          >
            <button
              type="button"
              onClick={() => {
                setAnnotated(true)
                setFailedStreamUrl(null)
              }}
              aria-pressed={annotated}
              className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
                annotated
                  ? 'bg-[#00E5FF]/15 text-[#00E5FF] border border-[#00E5FF]/35'
                  : 'text-[#8295AD] hover:text-[#EAF4FF]'
              }`}
            >
              <Eye className="h-3 w-3" />
              <span>Annotated</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setAnnotated(false)
                setFailedStreamUrl(null)
              }}
              aria-pressed={!annotated}
              className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
                !annotated
                  ? 'bg-[#2563EB]/25 text-[#EAF4FF] border border-[#2563EB]/50'
                  : 'text-[#8295AD] hover:text-[#EAF4FF]'
              }`}
            >
              <EyeOff className="h-3 w-3" />
              <span>Raw</span>
            </button>
          </div>

          <button
            type="button"
            onClick={() => {
              void handleCaptureSnapshot()
            }}
            disabled={!isRunning || snapshotBusy}
            title={
              isRunning
                ? 'Download current JPEG snapshot from /api/video/snapshot'
                : 'Start the vision pipeline before capturing a snapshot'
            }
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#00E5FF]/30 bg-[#0B1326] px-2.5 py-1 text-[11px] font-medium text-[#EAF4FF] transition hover:border-[#00E5FF]/60 hover:bg-[#101D32] disabled:cursor-not-allowed disabled:opacity-45"
          >
            <ImageDown className="h-3.5 w-3.5 text-[#00E5FF]" />
            <span>{snapshotBusy ? 'Capturing...' : 'Snapshot'}</span>
          </button>
        </div>
      }
    >
      {/* Video Viewport */}
      <div className="relative flex aspect-video w-full items-center justify-center overflow-hidden rounded-lg border border-[#00E5FF]/20 bg-[#050A14]">
        {/* Subtle aerospace corner brackets */}
        <span
          aria-hidden="true"
          className="pointer-events-none absolute top-2 left-2 z-10 h-3 w-3 border-t-2 border-l-2 border-[#00E5FF]/45"
        />
        <span
          aria-hidden="true"
          className="pointer-events-none absolute top-2 right-2 z-10 h-3 w-3 border-t-2 border-r-2 border-[#00E5FF]/45"
        />
        <span
          aria-hidden="true"
          className="pointer-events-none absolute bottom-2 left-2 z-10 h-3 w-3 border-b-2 border-l-2 border-[#00E5FF]/45"
        />
        <span
          aria-hidden="true"
          className="pointer-events-none absolute bottom-2 right-2 z-10 h-3 w-3 border-b-2 border-r-2 border-[#00E5FF]/45"
        />

        {mjpegUrl && !streamHasError ? (
          <>
            <img
              src={mjpegUrl}
              alt={`SUPRA-UAV ${annotated ? 'annotated' : 'raw'} MJPEG live camera feed`}
              onLoad={() => {
                if (failedStreamUrl !== null) {
                  setFailedStreamUrl(null)
                }
              }}
              onError={() => {
                setFailedStreamUrl(mjpegUrl)
              }}
              className="h-full w-full object-contain"
            />
            <div className="pointer-events-none absolute top-3 left-4 flex items-center gap-2 rounded border border-[#00E5FF]/30 bg-[#050A14]/75 px-2 py-0.5 font-mono text-[11px] text-[#00E5FF] backdrop-blur-sm">
              <span>{annotated ? 'ANNOTATED FEED' : 'RAW FEED'}</span>
              {detectionStats?.last_frame_seq ? (
                <span className="text-[#EAF4FF]">· SEQ #{detectionStats.last_frame_seq}</span>
              ) : null}
            </div>
          </>
        ) : (
          <div className="flex max-w-md flex-col items-center px-6 text-center">
            <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-full border border-slate-700/80 bg-[#0B1326] text-[#8295AD]">
              {streamHasError ? (
                <AlertTriangle className="h-5 w-5 text-amber-400" />
              ) : (
                <CameraOff className="h-5 w-5 text-[#8295AD]" />
              )}
            </div>
            <p className="font-mono text-sm font-semibold tracking-[0.16em] text-[#EAF4FF] uppercase">
              {streamHasError ? 'MJPEG STREAM INTERRUPTED' : offlineHeading}
            </p>
            <p className="mt-2 text-xs leading-relaxed text-[#8295AD]">
              {streamHasError
                ? 'Live /api/video/mjpeg stream ended or failed to load in browser.'
                : offlineReason}
            </p>
            {streamHasError ? (
              <button
                type="button"
                onClick={() => {
                  setFailedStreamUrl(null)
                  setStreamRetryCount((count) => count + 1)
                }}
                className="mt-4 inline-flex items-center gap-1.5 rounded-lg border border-[#00E5FF]/35 bg-[#101D32] px-3 py-1.5 text-xs font-medium text-[#00E5FF] transition hover:bg-[#00E5FF]/15"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                <span>Retry MJPEG Stream</span>
              </button>
            ) : null}
          </div>
        )}
      </div>

      {/* Snapshot feedback alerts */}
      {snapshotError ? (
        <div
          role="alert"
          className="mt-3 flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300"
        >
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>Snapshot failed: {snapshotError}</span>
        </div>
      ) : null}
      {snapshotNotice ? (
        <div className="mt-3 rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-300">
          {snapshotNotice}
        </div>
      ) : null}

      {/* Stream & Frame Telemetry Metrics */}
      <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-6">
        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-3 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Stream State</div>
          <div className="mt-0.5 truncate font-mono text-xs font-semibold text-[#EAF4FF]">
            {streamStats?.state ?? 'IDLE'}
          </div>
        </div>

        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-3 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Received FPS</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-[#00E5FF] tabular-nums">
            {isRunning ? formatMetric(streamStats?.received_fps, 1) : '--'}
          </div>
        </div>

        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-3 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Process FPS</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-[#EAF4FF] tabular-nums">
            {isRunning ? formatMetric(detectionStats?.processing_fps, 1) : '--'}
          </div>
        </div>

        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-3 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Frame Seq</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-[#EAF4FF] tabular-nums">
            {detectionStats?.last_frame_seq ?? '--'}
          </div>
        </div>

        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-3 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Frames / Data</div>
          <div className="mt-0.5 truncate font-mono text-xs font-semibold text-[#EAF4FF] tabular-nums">
            {streamStats ? `${streamStats.frames_received} (${formatBytes(streamStats.bytes_received)})` : '0 (0 B)'}
          </div>
        </div>

        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-3 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Bad / Decode Err</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-[#EAF4FF] tabular-nums">
            {streamStats ? `${streamStats.bad_frames} / ${detectionStats?.decode_failures ?? 0}` : '0 / 0'}
          </div>
        </div>
      </div>
    </DashboardPanel>
  )
}
