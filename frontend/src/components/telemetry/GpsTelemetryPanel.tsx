import { useEffect, useState } from 'react'
import { Copy } from 'lucide-react'
import type { GpsLatestResponse } from '../../types/api'
import { Card } from '../common/DashboardPanel'
import { StatusPill, type StatusTone } from '../common/StatusBadge'
import { StatTile } from '../common/StatTile'
import { formatIsoTimestamp, formatMetric } from '../common/statusHelpers'

export interface GpsTelemetryPanelProps {
  gpsLatest: GpsLatestResponse | null
  gpsLatestError: string | null
}

interface Coordinates {
  latitude: number
  longitude: number
}

interface FixStatus {
  label: string
  tone: StatusTone
  caption: string | null
}

function readCoordinates(gps: GpsLatestResponse | null): Coordinates | null {
  return gps?.latitude != null && gps.longitude != null
    ? { latitude: gps.latitude, longitude: gps.longitude }
    : null
}

function deriveFixStatus(
  gps: GpsLatestResponse | null,
  error: string | null,
  hasCoordinates: boolean,
): FixStatus {
  if (error || gps?.status === 'error' || gps?.status === 'unavailable') {
    return { label: 'GPS unavailable', tone: 'error', caption: error }
  }
  const age = gps?.data_age_seconds != null ? `${gps.data_age_seconds.toFixed(0)} s` : null
  if (gps?.available && gps.is_fresh) {
    return { label: 'Live fix', tone: 'ok', caption: age ? `Updated ${age} ago` : null }
  }
  if (hasCoordinates) {
    return {
      label: 'Last known position (stale)',
      tone: 'warning',
      caption: age ? `${age} old` : null,
    }
  }
  if (gps?.connection_status === 'disconnected') {
    return { label: 'Waiting for phone GPS', tone: 'neutral', caption: null }
  }
  return { label: 'Searching for a fix', tone: 'neutral', caption: null }
}

function formatCoordinate(value: number, positive: string, negative: string): string {
  return `${Math.abs(value).toFixed(6)}° ${value < 0 ? negative : positive}`
}

export function GpsTelemetryPanel({ gpsLatest, gpsLatestError }: GpsTelemetryPanelProps) {
  const coordinates = readCoordinates(gpsLatest)
  const fix = deriveFixStatus(gpsLatest, gpsLatestError, coordinates !== null)
  const [copyNotice, setCopyNotice] = useState('')

  useEffect(() => {
    if (!copyNotice) {
      return
    }
    const timer = globalThis.setTimeout(() => setCopyNotice(''), 2_000)
    return () => globalThis.clearTimeout(timer)
  }, [copyNotice])

  const handleCopy = async ({ latitude, longitude }: Coordinates) => {
    try {
      await navigator.clipboard.writeText(`${latitude.toFixed(6)}, ${longitude.toFixed(6)}`)
      setCopyNotice('Copied')
    } catch {
      setCopyNotice('Copy failed')
    }
  }

  return (
    <Card title="Phone GPS">
      <div>
        <StatusPill label={fix.label} tone={fix.tone} />
        {fix.caption ? (
          <p className="mt-1 text-caption [overflow-wrap:anywhere] text-ink-2 tabular-nums">
            {fix.caption}
          </p>
        ) : null}
      </div>

      {coordinates ? (
        <>
          <dl className="flex flex-col gap-2">
            <StatTile label="Latitude" value={formatCoordinate(coordinates.latitude, 'N', 'S')} />
            <StatTile label="Longitude" value={formatCoordinate(coordinates.longitude, 'E', 'W')} />
            <div className="grid grid-cols-2 gap-2">
              <StatTile
                variant="technical"
                label="Altitude"
                value={formatMetric(gpsLatest?.altitude_m, 1, ' m')}
              />
              <StatTile
                variant="technical"
                label="Accuracy"
                value={
                  gpsLatest?.accuracy_m != null
                    ? `± ${formatMetric(gpsLatest.accuracy_m, 0, ' m')}`
                    : '—'
                }
              />
              <StatTile
                variant="technical"
                label="Speed"
                value={formatMetric(gpsLatest?.speed_mps, 1, ' m/s')}
              />
              <StatTile
                variant="technical"
                label="Received at"
                value={formatIsoTimestamp(gpsLatest?.last_update_timestamp_utc)}
              />
            </div>
          </dl>
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => {
                void handleCopy(coordinates)
              }}
              aria-label="Copy coordinates"
              title="Copy coordinates"
              className="btn btn-secondary btn-icon"
            >
              <Copy aria-hidden="true" className="h-4 w-4" />
            </button>
            <span aria-live="polite" className="text-caption text-ink-2">
              {copyNotice}
            </span>
          </div>
        </>
      ) : fix.tone !== 'error' ? (
        <p className="text-ink-2">No coordinates received yet.</p>
      ) : null}
    </Card>
  )
}
