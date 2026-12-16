import type {
  ImuHistoryResponse,
  ImuLatestResponse,
  ImuPacketSnapshot,
  ImuStatusResponse,
  ImuVectorReading,
} from '../../types/api'
import { StatTile } from '../common/StatTile'
import { formatIsoTimestamp, latestIsoTimestamp } from '../common/statusHelpers'

const AXES = [
  {
    label: 'X',
    text: 'text-accent-strong',
    legend: 'bg-accent-strong',
    stroke: 'stroke-accent-strong',
  },
  { label: 'Y', text: 'text-sage-ink', legend: 'bg-sage-ink', stroke: 'stroke-sage-ink' },
  { label: 'Z', text: 'text-amber-ink', legend: 'bg-amber-ink', stroke: 'stroke-amber-ink' },
] as const

interface TriAxisSparklineProps {
  title: string
  unit: string
  packets: ImuPacketSnapshot[]
  accessor: (packet: ImuPacketSnapshot) => ImuVectorReading
  emptyMessage: string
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
  packets,
  accessor,
  emptyMessage,
}: TriAxisSparklineProps) {
  const width = 280
  const height = 74

  const series: [number[], number[], number[]] = [[], [], []]
  for (const packet of packets) {
    const vec = accessor(packet).values
    if (vec.length >= 3 && vec.slice(0, 3).every(Number.isFinite)) {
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
    <div className="min-w-0 rounded-[10px] bg-surface-alt p-3">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <span className="text-label font-medium text-ink">
          {title} <span className="text-ink-2">({unit})</span>
        </span>
        <div className="flex items-center gap-3 text-caption text-ink-2">
          {AXES.map((axis) => (
            <span key={axis.label} className="inline-flex items-center gap-1">
              <span aria-hidden="true" className={`h-0.5 w-3 ${axis.legend}`} />
              {axis.label}
            </span>
          ))}
        </div>
      </div>

      {hasChartData ? (
        <svg
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={`${title} 3-axis time series`}
          className="h-[74px] w-full"
          preserveAspectRatio="none"
        >
          <line
            x1={0}
            y1={height / 2}
            x2={width}
            y2={height / 2}
            className="stroke-line-strong"
            strokeDasharray="3 3"
            vectorEffect="non-scaling-stroke"
          />
          {series.map((axisValues, idx) => (
            <polyline
              key={AXES[idx].label}
              fill="none"
              className={AXES[idx].stroke}
              strokeWidth={1.6}
              strokeLinejoin="round"
              strokeLinecap="round"
              vectorEffect="non-scaling-stroke"
              points={buildPolylinePoints(axisValues, minVal, maxVal, width, height)}
            />
          ))}
        </svg>
      ) : (
        <p className="flex h-[74px] items-center justify-center text-caption text-ink-2">
          {emptyMessage}
        </p>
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
    <div className="min-w-0 rounded-[10px] bg-surface-alt p-3">
      <p className="text-label font-medium text-ink">
        {label} <span className="text-ink-2">({unit})</span>
      </p>
      <dl className="mt-1 grid grid-cols-3 gap-2 font-mono text-caption tabular-nums">
        {AXES.map((axis, idx) => {
          const val = values?.[idx]
          return (
            <div key={axis.label} className="min-w-0">
              <dt className={`font-semibold ${axis.text}`}>{axis.label}</dt>
              <dd>{val !== undefined && Number.isFinite(val) ? val.toFixed(3) : '—'}</dd>
            </div>
          )
        })}
      </dl>
      {reading?.bias && reading.bias.length >= 3 ? (
        <p className="mt-1 font-mono text-caption break-words text-ink-2">
          Bias: {reading.bias.slice(0, 3).map((b) => b.toFixed(2)).join(', ')}
        </p>
      ) : null}
    </div>
  )
}

export interface ImuRawValuesProps {
  imuStatus: ImuStatusResponse | null
  imuLatest: ImuLatestResponse | null
  imuHistory?: ImuHistoryResponse | null
  imuHistoryError?: string | null
}

export function ImuRawValues({
  imuStatus,
  imuLatest,
  imuHistory = null,
  imuHistoryError = null,
}: ImuRawValuesProps) {
  const latestPacket = imuLatest?.has_telemetry ? imuLatest.latest : null
  const packets = imuHistory?.items ?? (latestPacket ? [latestPacket] : [])

  let emptyMessage = 'Waiting for sensor data'
  if (imuHistoryError && packets.length === 0) {
    emptyMessage = 'History unavailable'
  } else if (packets.length === 1) {
    emptyMessage = 'Waiting for a second packet'
  } else if (imuStatus && !imuStatus.connected && packets.length === 0) {
    emptyMessage = 'No stored sensor history'
  }

  return (
    <div className="@container flex flex-col gap-3">
      {latestPacket && !imuStatus?.connected ? (
        <p className="note note-warning">
          Not live. Last packet received at{' '}
          {formatIsoTimestamp(imuStatus?.last_packet_at_utc ?? latestPacket.received_at_utc)}
          {imuStatus?.last_disconnected_at_utc
            ? ` · disconnected at ${formatIsoTimestamp(imuStatus.last_disconnected_at_utc)}`
            : ''}
          .
        </p>
      ) : null}
      {imuHistoryError ? <p className="note note-error">{imuHistoryError}</p> : null}
      <div className="grid grid-cols-1 gap-3 @2xl:grid-cols-3">
        <SensorTripletCard
          label="Accelerometer"
          unit="m/s²"
          reading={latestPacket?.accelerometer}
        />
        <SensorTripletCard label="Gyroscope" unit="rad/s" reading={latestPacket?.gyroscope} />
        <SensorTripletCard label="Magnetometer" unit="µT" reading={latestPacket?.magnetometer} />
      </div>
      <div className="grid grid-cols-1 gap-3 @2xl:grid-cols-3">
        <TriAxisSparkline
          title="Accelerometer"
          unit="m/s²"
          packets={packets}
          accessor={(pkt) => pkt.accelerometer}
          emptyMessage={emptyMessage}
        />
        <TriAxisSparkline
          title="Gyroscope"
          unit="rad/s"
          packets={packets}
          accessor={(pkt) => pkt.gyroscope}
          emptyMessage={emptyMessage}
        />
        <TriAxisSparkline
          title="Magnetometer"
          unit="µT"
          packets={packets}
          accessor={(pkt) => pkt.magnetometer}
          emptyMessage={emptyMessage}
        />
      </div>
    </div>
  )
}

export interface ImuTelemetryPanelProps extends ImuRawValuesProps {
  imuStatusError: string | null
  imuStatusUpdatedAt?: string | null
  imuLatestError: string | null
  imuLatestUpdatedAt?: string | null
  imuHistoryUpdatedAt?: string | null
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
  const fetchError = imuStatusError ?? imuLatestError ?? imuHistoryError
  const latestPacket = imuLatest?.has_telemetry ? imuLatest.latest : null
  const note = imuStatus?.note ?? imuLatest?.note ?? imuHistory?.note
  const latestPollAt = latestIsoTimestamp([
    imuStatusUpdatedAt,
    imuLatestUpdatedAt,
    imuHistoryUpdatedAt,
  ])
  const csvStatus = imuStatus?.csv_active
    ? `Active (${imuStatus.csv_rows_written} rows · ${imuStatus.csv_path ?? ''})`
    : imuStatus?.csv_logging_enabled
      ? 'Idle (opens on the first accepted packet)'
      : 'Disabled'

  return (
    <div className="flex flex-col gap-4">
      {fetchError ? (
        <div role="alert" className="note note-error">
          <p className="font-semibold">IMU data could not be updated</p>
          <p>
            {fetchError}
            {latestPacket ? ' · The last cached reading is shown below and may be stale.' : ''}
          </p>
        </div>
      ) : null}
      {!fetchError && imuStatus?.last_error ? (
        <p role="alert" className="note note-error">
          {imuStatus.last_error}
        </p>
      ) : null}
      {!fetchError && !latestPacket ? (
        <p className="note note-neutral">
          {imuStatus?.connected
            ? 'Sensor client connected. Waiting for the first valid IMU packet.'
            : 'No IMU data received yet. Connect an Android IMU client to /ws/telemetry.'}
        </p>
      ) : null}
      {imuStatus ? (
        <dl className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">
          <StatTile
            variant="technical"
            label="Sensor"
            value={
              imuStatusError
                ? 'Unreachable'
                : imuStatus.connected
                  ? `Connected (${imuStatus.active_clients})`
                  : 'Disconnected'
            }
          />
          <StatTile
            variant="technical"
            label="Accepted / received"
            value={`${imuStatus.packets_accepted} / ${imuStatus.packets_received}`}
          />
          <StatTile variant="technical" label="Missing" value={imuStatus.packets_missing} />
          <StatTile variant="technical" label="Duplicate" value={imuStatus.packets_duplicate} />
          <StatTile variant="technical" label="Invalid" value={imuStatus.packets_invalid} />
          <StatTile
            variant="technical"
            label="Last sequence"
            value={imuStatus.last_sequence ?? '—'}
          />
          <StatTile
            variant="technical"
            label="Last packet"
            value={formatIsoTimestamp(imuStatus.last_packet_at_utc ?? latestPacket?.received_at_utc)}
          />
          <StatTile variant="technical" label="Updated" value={formatIsoTimestamp(latestPollAt)} />
          <StatTile
            variant="technical"
            label="History"
            value={
              imuHistory
                ? `${imuHistory.returned_count} / ${imuHistory.total_buffered}`
                : `${imuStatus.history_size} / ${imuStatus.history_capacity}`
            }
          />
          <div className="col-span-2">
            <StatTile variant="technical" label="CSV log" value={csvStatus} />
          </div>
        </dl>
      ) : null}
      <ImuRawValues imuStatus={imuStatus} imuLatest={imuLatest} imuHistory={imuHistory} />
      {note ? <p className="text-caption text-ink-2">{note}</p> : null}
    </div>
  )
}
