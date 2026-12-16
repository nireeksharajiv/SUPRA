import { useEffect, useRef, useState } from 'react'
import { accuracyLines, packetRateHz, type RateReading } from '../../lib/imuSummary'
import type { ImuHistoryResponse, ImuLatestResponse, ImuStatusResponse } from '../../types/api'
import { Card } from '../common/DashboardPanel'
import { Disclosure } from '../common/Disclosure'
import { StatusPill, type StatusTone } from '../common/StatusBadge'
import { deriveImuStatus } from '../common/statusHelpers'
import { ImuRawValues } from './ImuTelemetryPanel'

export interface ImuSummaryCardProps {
  imuStatus: ImuStatusResponse | null
  imuStatusError: string | null
  imuLatest: ImuLatestResponse | null
  imuHistory: ImuHistoryResponse | null
}

interface PacketRate {
  hz: number | null
  /** Consecutive polls without any new packet. */
  idlePolls: number
}

const NO_RATE: PacketRate = { hz: null, idlePolls: 0 }

function usePacketRate(imuStatus: ImuStatusResponse | null): PacketRate {
  const previousRef = useRef<RateReading | null>(null)
  const [rate, setRate] = useState<PacketRate>(NO_RATE)

  useEffect(() => {
    if (!imuStatus?.connected) {
      previousRef.current = null
      return
    }
    const current = { packetsAccepted: imuStatus.packets_accepted, atMs: performance.now() }
    const hz = packetRateHz(previousRef.current, current)
    previousRef.current = current
    setRate((last) => ({ hz, idlePolls: hz === 0 ? last.idlePolls + 1 : 0 }))
  }, [imuStatus])

  return imuStatus?.connected ? rate : NO_RATE
}

function deriveFlow(
  imuStatus: ImuStatusResponse | null,
  rate: PacketRate,
): { label: string; tone: StatusTone } {
  if (!imuStatus?.connected) {
    return { label: 'Disconnected', tone: 'neutral' }
  }
  if (rate.idlePolls >= 2) {
    return { label: 'No new data', tone: 'warning' }
  }
  return rate.hz !== null && rate.hz > 0
    ? { label: 'Live', tone: 'ok' }
    : { label: 'Checking…', tone: 'neutral' }
}

function describeQuality(imuStatus: ImuStatusResponse | null): { text: string; ok: boolean } | null {
  if (!imuStatus || imuStatus.packets_received === 0) {
    return null
  }
  const { packets_missing: missing, packets_invalid: invalid, packets_duplicate: duplicate } =
    imuStatus
  if (missing + invalid + duplicate === 0) {
    return { text: 'No packet loss', ok: true }
  }
  return {
    text: `${missing} missing · ${invalid} invalid${duplicate > 0 ? ` · ${duplicate} duplicate` : ''}`,
    ok: false,
  }
}

export function ImuSummaryCard({
  imuStatus,
  imuStatusError,
  imuLatest,
  imuHistory,
}: ImuSummaryCardProps) {
  const rate = usePacketRate(imuStatus)
  const link = deriveImuStatus(imuStatus, imuStatusError)
  const flow = imuStatusError
    ? { label: 'Unreachable', tone: 'error' as const }
    : deriveFlow(imuStatus, rate)
  const quality = describeQuality(imuStatus)
  const accuracy = accuracyLines(imuLatest?.has_telemetry ? imuLatest.latest : null)

  const rows = [
    { label: 'Link', value: link.label.replace(/^IMU /, '').replace(/^./, (c) => c.toUpperCase()) },
    { label: 'Data rate', value: rate.hz === null ? '—' : `≈ ${rate.hz.toFixed(0)} Hz` },
    {
      label: 'Data quality',
      value: quality?.text ?? '—',
      className: quality ? (quality.ok ? 'text-sage-ink' : 'text-amber-ink') : '',
    },
  ]

  return (
    <Card
      title="Motion sensors (IMU)"
      action={<StatusPill label={flow.label} tone={flow.tone} title={link.detail} />}
    >
      {imuStatusError ? <p className="note note-error">{imuStatusError}</p> : null}
      <dl className="flex flex-col gap-2">
        {rows.map((row) => (
          <div key={row.label} className="flex flex-wrap justify-between gap-x-4">
            <dt className="text-label font-medium text-ink-2">{row.label}</dt>
            <dd className={`font-semibold tabular-nums ${row.className ?? ''}`}>{row.value}</dd>
          </div>
        ))}
      </dl>

      <div>
        <h3 className="text-label font-medium text-ink-2">
          Sensor accuracy{accuracy.length > 0 && !imuStatus?.connected ? ' (last reported)' : ''}
        </h3>
        {accuracy.length > 0 ? (
          <ul>
            {accuracy.map((line) => (
              <li key={line.label}>
                {line.label}: <span className="font-semibold">{line.value}</span>
              </li>
            ))}
          </ul>
        ) : (
          <p>—</p>
        )}
      </div>

      <p className="text-caption text-ink-2">Orientation: not available (raw sensor data only)</p>

      <Disclosure title="Raw sensor values">
        <ImuRawValues imuStatus={imuStatus} imuLatest={imuLatest} imuHistory={imuHistory} />
      </Disclosure>
    </Card>
  )
}
