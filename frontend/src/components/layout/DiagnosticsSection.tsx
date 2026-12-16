import { useId, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import type {
  HealthResponse,
  MlStatusSnapshot,
  PipelineStatusResponse,
  StreamConfigResponse,
} from '../../types/api'
import { Disclosure } from '../common/Disclosure'
import { StatTile } from '../common/StatTile'
import { formatBytes, formatIsoTimestamp, formatMetric } from '../common/statusHelpers'
import { ArucoDetectionPanel } from '../telemetry/ArucoDetectionPanel'
import {
  CalibrationDiagnosticsPanel,
  type CalibrationDiagnosticsPanelProps,
} from '../telemetry/CalibrationDiagnosticsPanel'
import { ImuTelemetryPanel, type ImuTelemetryPanelProps } from '../telemetry/ImuTelemetryPanel'

export interface DiagnosticsSectionProps {
  pipeline: PipelineStatusResponse | null
  pipelineError: string | null
  health: HealthResponse | null
  healthError: string | null
  config: StreamConfigResponse | null
  configError: string | null
  lastUpdatedAt: string | null
  imu: ImuTelemetryPanelProps
  calibration: CalibrationDiagnosticsPanelProps
}

type Metric = [label: string, value: string | number]

function MetricGrid({ metrics }: { metrics: Metric[] }) {
  return (
    <dl className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">
      {metrics.map(([label, value]) => (
        <StatTile key={label} variant="technical" label={label} value={value} />
      ))}
    </dl>
  )
}

function Unavailable({ error }: { error: string | null }) {
  return <p className="note note-neutral">{error ?? 'Waiting for data from the backend.'}</p>
}

function CameraMetrics({ pipeline }: { pipeline: PipelineStatusResponse }) {
  const { stream, detection, running } = pipeline
  return (
    <div className="flex flex-col gap-3">
      <MetricGrid
        metrics={[
          ['Stream state', stream.state || '—'],
          ['Received fps', running ? formatMetric(stream.received_fps, 1) : '—'],
          ['Processing fps', running ? formatMetric(detection.processing_fps, 1) : '—'],
          ['Last frame number', detection.last_frame_seq ?? '—'],
          ['Frames / data', `${stream.frames_received} (${formatBytes(stream.bytes_received)})`],
          ['Bad / decode errors', `${stream.bad_frames} / ${detection.decode_failures}`],
          ['Connects / disconnects', `${stream.connects} / ${stream.disconnects}`],
          ['Resyncs', stream.resyncs],
        ]}
      />
      {stream.last_error ? <p className="note note-error">{stream.last_error}</p> : null}
    </div>
  )
}

function MlMetrics({ ml }: { ml: MlStatusSnapshot }) {
  return (
    <MetricGrid
      metrics={[
        ['Mode', ml.mode],
        ['Model trained', ml.model_trained ? 'yes' : 'no'],
        ['Inferences completed', ml.inferences_completed],
        ['Inference errors', ml.inference_errors],
        ['Model inference time', formatMetric(ml.latest_result?.model_inference_ms, 1, ' ms')],
        ['Frame to result', formatMetric(ml.latest_result?.arrival_to_result_ms, 1, ' ms')],
        ['Frames skipped', ml.frames_skipped_total],
        ['Interval', formatMetric(ml.inference_interval_s, 1, ' s')],
      ]}
    />
  )
}

function yesNo(value: boolean | null): string {
  return value === null ? 'unknown' : value ? 'yes' : 'no'
}

function BackendMetrics({
  health,
  config,
  lastUpdatedAt,
}: {
  health: HealthResponse
  config: StreamConfigResponse | null
  lastUpdatedAt: string | null
}) {
  const metrics: Metric[] = [
    ['Backend', `${health.backend_version} (${health.status})`],
    ['Python', health.python_version],
    ['OpenCV', health.opencv.version ?? 'missing'],
    ['ArUco available', yesNo(health.opencv.aruco_available)],
    ['PyTorch', health.pytorch.version ?? 'missing'],
    ['CUDA available', yesNo(health.pytorch.cuda_available)],
    ['Last updated', formatIsoTimestamp(lastUpdatedAt)],
  ]
  if (config) {
    metrics.push(
      ['Stream config', config.config_path],
      ['Stream URL', config.stream_url ?? 'not set'],
      ['Stream login configured', yesNo(config.auth_configured)],
    )
  }
  return <MetricGrid metrics={metrics} />
}

const TABS = [
  { id: 'camera', label: 'Camera stream' },
  { id: 'markers', label: 'Markers & pose' },
  { id: 'calibration', label: 'Calibration' },
  { id: 'imu', label: 'IMU' },
  { id: 'ml', label: 'ML' },
  { id: 'backend', label: 'Backend' },
] as const

type TabId = (typeof TABS)[number]['id']

function DiagnosticsTabs({
  pipeline,
  pipelineError,
  health,
  healthError,
  config,
  configError,
  lastUpdatedAt,
  imu,
  calibration,
}: DiagnosticsSectionProps) {
  const baseId = useId()
  const [active, setActive] = useState<TabId>('camera')
  const tabRefs = useRef(new Map<TabId, HTMLButtonElement>())

  const handleKeyDown = (event: KeyboardEvent) => {
    const index = TABS.findIndex((tab) => tab.id === active)
    const targets: Record<string, number> = {
      ArrowRight: (index + 1) % TABS.length,
      ArrowLeft: (index - 1 + TABS.length) % TABS.length,
      Home: 0,
      End: TABS.length - 1,
    }
    const next = targets[event.key]
    if (next === undefined) {
      return
    }
    event.preventDefault()
    setActive(TABS[next].id)
    tabRefs.current.get(TABS[next].id)?.focus()
  }

  const panels: Record<TabId, () => ReactNode> = {
    camera: () =>
      pipeline ? <CameraMetrics pipeline={pipeline} /> : <Unavailable error={pipelineError} />,
    markers: () =>
      pipeline ? (
        <ArucoDetectionPanel pipeline={pipeline} />
      ) : (
        <Unavailable error={pipelineError} />
      ),
    calibration: () => <CalibrationDiagnosticsPanel {...calibration} />,
    imu: () => <ImuTelemetryPanel {...imu} />,
    ml: () => (pipeline ? <MlMetrics ml={pipeline.ml} /> : <Unavailable error={pipelineError} />),
    backend: () =>
      health ? (
        <BackendMetrics health={health} config={config} lastUpdatedAt={lastUpdatedAt} />
      ) : (
        <Unavailable error={healthError ?? configError} />
      ),
  }

  return (
    <div>
      <div
        role="tablist"
        aria-label="Diagnostics"
        onKeyDown={handleKeyDown}
        className="flex flex-wrap gap-1 border-b border-line pb-2"
      >
        {TABS.map((tab) => {
          const selected = tab.id === active
          return (
            <button
              key={tab.id}
              ref={(node) => {
                if (node) {
                  tabRefs.current.set(tab.id, node)
                } else {
                  tabRefs.current.delete(tab.id)
                }
              }}
              type="button"
              role="tab"
              id={`${baseId}-tab-${tab.id}`}
              aria-selected={selected}
              aria-controls={`${baseId}-panel`}
              tabIndex={selected ? 0 : -1}
              onClick={() => setActive(tab.id)}
              className={`min-h-10 rounded-[10px] px-3 text-label font-medium transition-colors ${
                selected ? 'bg-accent-tint text-accent-strong' : 'text-ink-2 hover:bg-sand'
              }`}
            >
              {tab.label}
            </button>
          )
        })}
      </div>
      <div
        role="tabpanel"
        id={`${baseId}-panel`}
        aria-labelledby={`${baseId}-tab-${active}`}
        tabIndex={0}
        className="pt-4"
      >
        {panels[active]()}
      </div>
    </div>
  )
}

export function DiagnosticsSection(props: DiagnosticsSectionProps) {
  return (
    <Disclosure
      variant="card"
      title="Diagnostics & technical details"
      description="Stream, pose, calibration, sensor and backend data"
    >
      <DiagnosticsTabs {...props} />
    </Disclosure>
  )
}
