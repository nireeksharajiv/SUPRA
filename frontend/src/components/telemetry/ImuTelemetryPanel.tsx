import { AlertTriangle, Compass, Info } from 'lucide-react'
import type {
  ImuHistoryResponse,
  ImuLatestResponse,
  ImuPacketSnapshot,
  ImuStatusResponse,
  ImuVectorReading,
} from '../../types/api'
import { DashboardPanel } from '../common/DashboardPanel'
import { StatusBadge } from '../common/StatusBadge'
import { deriveImuStatus, formatIsoTimestamp, latestIsoTimestamp } from '../common/statusHelpers'

export interface ImuTelemetryPanelProps {
  imuStatus: ImuStatusResponse | null
  imuStatusError: string | null
  imuStatusUpdatedAt?: string | null
  imuLatest: ImuLatestResponse | null
  imuLatestError: string | null
  imuLatestUpdatedAt?: string | null
  imuHistory?: ImuHistoryResponse | null
  imuHistoryError?: string | null
  imuHistoryUpdatedAt?: string | null
}

const AXIS_COLORS = ['#00E5FF', '#38BDF8', '#F59E0B'] as const
const AXIS_LABELS = ['X', 'Y', 'Z'] as const

interface TriAxisSparklineProps {
  title: string
  unit: string
  samples: ImuPacketSnapshot[]
  accessor: (packet: ImuPacketSnapshot) => ImuVectorReading
  emptyMessage?: string
}

function buildPolylinePoints(
  values: number[],
  minVal: number,
  maxVal: number,
  width: number,
  height: number,
): string {
  if (values.length < 2) {
    return ''
  }
  const padY = 6
  const usableHeight = Math.max(1, height - padY * 2)
  const span = Math.max(1e-6, maxVal - minVal)
  return values
    .map((val, idx) => {
      const x = (idx / (values.length - 1)) * width
      const normalized = (val - minVal) / span
      const y = height - padY - normalized * usableHeight
      return `${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')
}

function TriAxisSparkline({
  title,
  unit,
  samples,
  accessor,
  emptyMessage = 'Awaiting live /ws/telemetry samples',
}: TriAxisSparklineProps) {
  const width = 280
  const height = 74

  const series: [number[], number[], number[]] = [[], [], []]
  for (const sample of samples) {
    const vec = accessor(sample).values
    if (
      vec.length >= 3 &&
      Number.isFinite(vec[0]) &&
      Number.isFinite(vec[1]) &&
      Number.isFinite(vec[2])
    ) {
      series[0].push(vec[0])
      series[1].push(vec[1])
      series[2].push(vec[2])
    }
  }

  const allValues = [...series[0], ...series[1], ...series[2]].filter(Number.isFinite)
  const hasChartData = series[0].length >= 2 && allValues.length >= 6

  let minVal = -1
  let maxVal = 1
  if (hasChartData) {
    minVal = Math.min(...allValues)
    maxVal = Math.max(...allValues)
    if (Math.abs(maxVal - minVal) < 1e-4) {
      minVal -= 0.5
      maxVal += 0.5
    }
  }

  return (
    <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/70 p-2.5">
      <div className="mb-1.5 flex items-center justify-between gap-2 text-[11px]">
        <span className="font-medium text-[#EAF4FF]">
          {title} <span className="text-[#8295AD]">({unit})</span>
        </span>
        <div className="flex items-center gap-2 font-mono text-[10px]">
          {AXIS_LABELS.map((axis, idx) => (
            <span key={axis} className="inline-flex items-center gap-1 text-[#8295AD]">
              <span
                aria-hidden="true"
                className="h-1.5 w-1.5 rounded-full"
                style={{ backgroundColor: AXIS_COLORS[idx] }}
              />
              {axis}
            </span>
          ))}
        </div>
      </div>

      {hasChartData ? (
        <svg
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={`${title} 3-axis time series`}
          className="h-[74px] w-full overflow-visible"
        >
          <line
            x1={0}
            y1={height / 2}
            x2={width}
            y2={height / 2}
            stroke="rgba(130, 149, 173, 0.2)"
            strokeDasharray="3 3"
            strokeWidth={1}
          />
          {series.map((axisValues, idx) => (
            <polyline
              key={AXIS_LABELS[idx]}
              fill="none"
              stroke={AXIS_COLORS[idx]}
              strokeWidth={1.6}
              strokeLinejoin="round"
              strokeLinecap="round"
              points={buildPolylinePoints(axisValues, minVal, maxVal, width, height)}
            />
          ))}
        </svg>
      ) : (
        <div className="flex h-[74px] items-center justify-center rounded border border-dashed border-slate-800 px-2 text-center text-[11px] text-[#8295AD]">
          {emptyMessage}
        </div>
      )}
    </div>
  )
}

interface SensorTripletCardProps {
  label: string
  unit: string
  reading: ImuVectorReading | undefined
}

function SensorTripletCard({ label, unit, reading }: SensorTripletCardProps) {
  const values = reading?.values
  return (
    <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/70 p-3">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold text-[#EAF4FF]">{label}</span>
        <span className="font-mono text-[10px] text-[#8295AD]">
          {reading ? `acc=${reading.accuracy} · ${unit}` : unit}
        </span>
      </div>

      <div className="mt-2 grid grid-cols-3 gap-2 font-mono">
        {AXIS_LABELS.map((axis, idx) => {
          const val = values && idx < values.length ? values[idx] : undefined
          return (
            <div
              key={axis}
              className="rounded border border-slate-800 bg-[#0B1326]/80 px-2 py-1.5"
            >
              <div
                className="text-[10px] font-semibold"
                style={{ color: AXIS_COLORS[idx] }}
              >
                {axis}
              </div>
              <div className="mt-0.5 truncate text-xs font-semibold text-[#EAF4FF] tabular-nums">
                {val !== undefined && Number.isFinite(val) ? val.toFixed(3) : '--'}
              </div>
            </div>
          )
        })}
      </div>

      {reading?.bias && reading.bias.length >= 3 ? (
        <div className="mt-1.5 font-mono text-[10px] text-[#8295AD]">
          Bias: [{reading.bias.slice(0, 3).map((b) => b.toFixed(2)).join(', ')}]
        </div>
      ) : null}
    </div>
  )
}

export function ImuTelemetryPanel({
  imuStatus,
  imuStatusError,
  imuStatusUpdatedAt = null,
  imuLatest,
  imuLatestError,
  imuLatestUpdatedAt = null,
  imuHistory = null,
  imuHistoryError = null,
  imuHistoryUpdatedAt = null,
}: ImuTelemetryPanelProps) {
  const imuIndicator = deriveImuStatus(imuStatus, imuStatusError)
  const fetchError = imuStatusError ?? imuLatestError ?? imuHistoryError

  const latestPacket = imuLatest?.has_telemetry ? imuLatest.latest : null
  const samples = imuHistory?.items ?? (latestPacket ? [latestPacket] : [])
  const latestPollAt = latestIsoTimestamp([
    imuStatusUpdatedAt,
    imuLatestUpdatedAt,
    imuHistoryUpdatedAt,
  ])
  const lastPacketAt = imuStatus?.last_packet_at_utc ?? latestPacket?.received_at_utc ?? null
  const isSensorConnected = Boolean(!imuStatusError && imuStatus?.connected)

  let traceEmptyMessage = 'Awaiting live /ws/telemetry samples'
  if (imuHistoryError && samples.length === 0) {
    traceEmptyMessage = 'History unavailable (backend unreachable)'
  } else if (samples.length === 1) {
    traceEmptyMessage = 'Waiting for at least 2 packets for trace'
  } else if (imuStatus && !imuStatus.connected && samples.length === 0) {
    traceEmptyMessage = 'No buffered IMU history'
  }

  return (
    <DashboardPanel
      title="IMU Telemetry"
      subtitle="Android WebSocket /ws/telemetry (acc, gyro, mag)"
      icon={<Compass className="h-4 w-4" />}
      headerExtra={
        <StatusBadge
          label={imuIndicator.label}
          tone={imuIndicator.tone}
          showDot
          title={imuIndicator.detail}
        />
      }
    >
      {/* Mandatory Raw-IMU Disclaimer */}
      <div className="mb-3 flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/8 px-3 py-2 text-[11px] text-amber-100">
        <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
        <span>
          <strong className="font-semibold text-amber-300">RAW SENSOR FRAME ONLY:</strong>{' '}
          {imuStatus?.note ??
            imuLatest?.note ??
            imuHistory?.note ??
            'Raw accelerometer, gyroscope, and magnetometer values do NOT provide fused UAV attitude or global positioning.'}
        </span>
      </div>

      {fetchError ? (
        <div
          role="alert"
          className="mb-3 flex items-start gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <div>
            <p className="font-semibold">IMU telemetry backend unreachable</p>
            <p className="mt-0.5 text-[11px] text-rose-200/85">
              {fetchError}
              {latestPacket ? ' · Showing last cached reading below (may be stale).' : ''}
            </p>
          </div>
        </div>
      ) : null}

      {!fetchError && imuStatus?.last_error ? (
        <div
          role="alert"
          className="mb-3 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200"
        >
          {imuStatus.last_error}
        </div>
      ) : null}

      {!fetchError && !latestPacket ? (
        <div className="mb-3 rounded-lg border border-dashed border-slate-700/70 bg-[#050A14]/45 px-3 py-2 text-xs text-[#8295AD]">
          {isSensorConnected
            ? 'WebSocket sensor client connected — waiting for first valid IMU packet.'
            : 'No IMU telemetry received yet. Connect an Android IMU client to /ws/telemetry.'}
        </div>
      ) : null}

      {!fetchError && !isSensorConnected && latestPacket ? (
        <div className="mb-3 rounded-lg border border-slate-700/70 bg-[#050A14]/55 px-3 py-2 text-[11px] text-[#8295AD]">
          Sensor disconnected — showing last received packet ({formatIsoTimestamp(lastPacketAt)}
          {imuStatus?.last_disconnected_at_utc
            ? ` · disconnected at ${formatIsoTimestamp(imuStatus.last_disconnected_at_utc)}`
            : ''}
          ).
        </div>
      ) : null}

      {/* Packet Stats Grid */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-2.5 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Accepted</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-[#00E5FF] tabular-nums">
            {imuStatus ? `${imuStatus.packets_accepted} / ${imuStatus.packets_received}` : '0 / 0'}
          </div>
        </div>

        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-2.5 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Dropped</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-[#EAF4FF] tabular-nums">
            {imuStatus?.packets_missing ?? 0}
          </div>
        </div>

        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-2.5 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Duplicate</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-[#EAF4FF] tabular-nums">
            {imuStatus?.packets_duplicate ?? 0}
          </div>
        </div>

        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-2.5 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Invalid</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-[#EAF4FF] tabular-nums">
            {imuStatus?.packets_invalid ?? 0}
          </div>
        </div>

        <div className="rounded-lg border border-slate-700/60 bg-[#050A14]/65 px-2.5 py-2">
          <div className="text-[10px] tracking-wider text-[#8295AD] uppercase">Last Seq</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-[#EAF4FF] tabular-nums">
            {imuStatus?.last_sequence ?? '--'}
          </div>
        </div>
      </div>

      {/* Tri-Axis Cards */}
      <div className="mt-3 grid grid-cols-1 gap-2.5 lg:grid-cols-3">
        <SensorTripletCard
          label="Accelerometer"
          unit="m/s²"
          reading={latestPacket?.accelerometer}
        />
        <SensorTripletCard
          label="Gyroscope"
          unit="rad/s"
          reading={latestPacket?.gyroscope}
        />
        <SensorTripletCard
          label="Magnetometer"
          unit="µT"
          reading={latestPacket?.magnetometer}
        />
      </div>

      {/* Lightweight SVG Sparklines */}
      <div className="mt-3 grid grid-cols-1 gap-2.5 md:grid-cols-3">
        <TriAxisSparkline
          title="Accelerometer Trace"
          unit="m/s²"
          samples={samples}
          accessor={(pkt) => pkt.accelerometer}
          emptyMessage={traceEmptyMessage}
        />
        <TriAxisSparkline
          title="Gyroscope Trace"
          unit="rad/s"
          samples={samples}
          accessor={(pkt) => pkt.gyroscope}
          emptyMessage={traceEmptyMessage}
        />
        <TriAxisSparkline
          title="Magnetometer Trace"
          unit="µT"
          samples={samples}
          accessor={(pkt) => pkt.magnetometer}
          emptyMessage={traceEmptyMessage}
        />
      </div>

      {/* Footer metadata */}
      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-[11px] text-[#8295AD]">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span>
            Sensor:{' '}
            <span className="font-mono text-[#EAF4FF]">
              {imuStatusError
                ? 'Backend unreachable'
                : imuStatus
                  ? imuStatus.connected
                    ? `Connected (${imuStatus.active_clients})`
                    : 'Disconnected'
                  : '--'}
            </span>
          </span>
          <span>
            Last packet:{' '}
            <span className="font-mono text-[#EAF4FF]">
              {formatIsoTimestamp(lastPacketAt)}
            </span>
          </span>
          <span>
            Updated:{' '}
            <span className="font-mono text-[#EAF4FF]">
              {formatIsoTimestamp(latestPollAt)}
            </span>
          </span>
          <span>
            History:{' '}
            <span className="font-mono text-[#EAF4FF]">
              {imuHistory
                ? `${imuHistory.returned_count} / ${imuHistory.total_buffered}`
                : imuStatus
                  ? `${imuStatus.history_size} / ${imuStatus.history_capacity}`
                  : '--'}
            </span>
          </span>
        </div>
        <span>
          CSV Log:{' '}
          <span className="font-mono text-[#EAF4FF]">
            {imuStatus?.csv_active
              ? `Active (${imuStatus.csv_rows_written} rows · ${imuStatus.csv_path ?? ''})`
              : imuStatus?.csv_logging_enabled
                ? 'Idle (lazy open on first accepted packet)'
                : 'Disabled'}
          </span>
        </span>
      </div>
    </DashboardPanel>
  )
}
