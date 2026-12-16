import { useEffect, useRef, useState } from 'react'
import {
  AlertTriangle,
  CameraOff,
  Eye,
  EyeOff,
  ImageDown,
  RefreshCw,
  X,
} from 'lucide-react'
import { formatApiError, isAbortError } from '../../api/client'
import { getVideoMjpegUrl, getVideoSnapshotUrl } from '../../api/endpoints'
import type {
  ApiErrorPayload,
  PipelineStatusResponse,
  StreamConfigResponse,
} from '../../types/api'
import { Card } from '../common/DashboardPanel'
import { StatusPill } from '../common/StatusBadge'

const VIEW_OPTIONS = [
  { value: true, label: 'Annotated', Icon: Eye },
  { value: false, label: 'Raw', Icon: EyeOff },
] as const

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

  const isConnected = Boolean(pipeline?.stream.is_connected)

  useEffect(() => {
    if (snapshotNotice === null) {
      return
    }
    const timer = globalThis.setTimeout(() => setSnapshotNotice(null), 4_000)
    return () => globalThis.clearTimeout(timer)
  }, [snapshotNotice])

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
        `Saved ${modeTag} snapshot${seqHeader ? ` (frame #${seqHeader})` : ''}`,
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

  let offlineHeading = 'Camera is idle. Start a session to connect.'
  let offlineReason: string | null = null

  if (pipelineError && !pipeline) {
    offlineHeading = 'Camera status unavailable'
    offlineReason = pipelineError
  } else if (isRunning && !hasFrame) {
    offlineHeading = 'Waiting for the first frame…'
    offlineReason =
      pipeline?.stream.last_error ?? `Stream state: ${pipeline?.stream.state ?? 'CONNECTING'}`
  } else if (config && config.status !== 'ok') {
    offlineHeading = 'Camera configuration needs attention'
    offlineReason = config.error ?? `Stream configuration is ${config.status}.`
  } else if (config && !config.configured) {
    offlineHeading = 'Camera URL is not configured'
    offlineReason = 'Set the camera address in config/stream_config.json.'
  } else if (config?.stream_url) {
    offlineReason = `Configured source: ${config.stream_url}`
  }

  const selectView = (nextAnnotated: boolean) => {
    setAnnotated(nextAnnotated)
    setFailedStreamUrl(null)
  }
  const lastFrameSeq = pipeline?.detection.last_frame_seq
  const streamError = pipeline?.stream.last_error

  return (
    <Card
      title="Live camera"
      description={annotated ? 'Annotated view' : 'Raw view'}
      action={
        <>
          <div
            role="group"
            aria-label="Camera view"
            className="inline-flex rounded-[10px] bg-sand p-1"
          >
            {VIEW_OPTIONS.map(({ value, label, Icon }) => (
              <button
                key={label}
                type="button"
                onClick={() => selectView(value)}
                aria-pressed={annotated === value}
                className={`inline-flex min-h-10 items-center gap-2 rounded-lg px-3 text-label font-medium transition-colors ${
                  annotated === value
                    ? 'bg-surface text-accent-strong shadow-card'
                    : 'text-ink-2 hover:text-ink'
                }`}
              >
                <Icon aria-hidden="true" className="h-4 w-4" />
                {label}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={() => {
              void handleCaptureSnapshot()
            }}
            disabled={!isRunning || snapshotBusy}
            title={
              isRunning
                ? 'Download the current frame as a JPEG'
                : 'Start a session before taking a snapshot'
            }
            className="btn btn-secondary"
          >
            <ImageDown aria-hidden="true" className="h-4 w-4" />
            {snapshotBusy ? 'Capturing…' : 'Snapshot'}
          </button>
        </>
      }
    >
      <div className="relative flex aspect-video max-h-[calc(100vh-120px)] w-full items-center justify-center overflow-hidden rounded-xl bg-ink">
        {mjpegUrl && !streamHasError ? (
          <>
            <img
              src={mjpegUrl}
              alt={`Live ${annotated ? 'annotated' : 'raw'} camera view`}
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
            <div className="pointer-events-none absolute bottom-3 left-3">
              {isConnected ? (
                <span className="inline-flex items-center gap-2 rounded-full bg-surface px-3 py-1 text-caption font-medium text-ink">
                  <span aria-hidden="true" className="live-dot h-2 w-2 rounded-full bg-sage-ink" />
                  Live
                </span>
              ) : (
                <StatusPill label="Not live — camera reconnecting" tone="warning" />
              )}
            </div>
          </>
        ) : (
          <div className="flex max-w-md flex-col items-center gap-2 px-4 text-center text-canvas">
            {streamHasError ? (
              <AlertTriangle aria-hidden="true" className="h-6 w-6" />
            ) : (
              <CameraOff aria-hidden="true" className="h-6 w-6" />
            )}
            <p className="text-body font-semibold">
              {streamHasError ? 'Live stream interrupted' : offlineHeading}
            </p>
            {streamHasError ? (
              <button
                type="button"
                onClick={() => {
                  setFailedStreamUrl(null)
                  setStreamRetryCount((count) => count + 1)
                }}
                className="btn btn-secondary"
              >
                <RefreshCw aria-hidden="true" className="h-4 w-4" />
                Retry
              </button>
            ) : offlineReason ? (
              <p className="text-caption [overflow-wrap:anywhere] text-line">{offlineReason}</p>
            ) : null}
          </div>
        )}
      </div>

      {isRunning && hasFrame ? (
        <p className="text-caption [overflow-wrap:anywhere] text-ink-2 tabular-nums">
          {isConnected
            ? `${pipeline?.stream.received_fps.toFixed(0)} fps received`
            : `Camera connection lost${streamError ? `: ${streamError}` : ''}`}
          {lastFrameSeq != null ? ` · ${isConnected ? 'frame' : 'last frame'} #${lastFrameSeq}` : ''}
        </p>
      ) : null}

      {snapshotError ? (
        <div role="alert" className="note note-error flex items-center justify-between gap-2">
          <span>Snapshot failed: {snapshotError}</span>
          <button
            type="button"
            onClick={() => setSnapshotError(null)}
            aria-label="Dismiss snapshot error"
            className="flex h-10 w-10 shrink-0 items-center justify-center rounded-[10px]"
          >
            <X aria-hidden="true" className="h-4 w-4" />
          </button>
        </div>
      ) : null}
      {snapshotNotice ? (
        <p role="status" className="note note-ok">
          {snapshotNotice}
        </p>
      ) : null}
    </Card>
  )
}
