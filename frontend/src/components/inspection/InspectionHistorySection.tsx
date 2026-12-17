import { useId, useState } from 'react'
import { ChevronDown, Download, FileText } from 'lucide-react'
import { formatApiError } from '../../api/client'
import {
  createInspectionReport,
  getInspectionImageUrl,
  getInspectionReportFileUrl,
} from '../../api/endpoints'
import type {
  InspectionHistoryResponse,
  InspectionRecord,
  InspectionReportSummary,
  InspectionStatistics,
} from '../../types/api'
import { Card } from '../common/DashboardPanel'
import { StatTile } from '../common/StatTile'
import { StatusPill, type StatusTone } from '../common/StatusBadge'
import { formatBytes } from '../common/statusHelpers'

export interface InspectionHistorySectionProps {
  history: InspectionHistoryResponse | null
  error: string | null
  onChanged: () => void
}

const INITIAL_ROWS = 8

const CLASS_TONES: Record<string, StatusTone> = {
  Clean: 'ok',
  Dusty: 'warning',
  Damaged: 'error',
}

const FILE_LABELS: Record<string, string> = {
  'supra_inspection_report.pdf': 'PDF report',
  'supra_inspection_records.csv': 'Inspection CSV',
  'supra_inspection_summary.csv': 'Summary CSV',
  'supra_sensor_telemetry.csv': 'Sensor CSV',
}

/** Report IDs are the creation time: YYYYMMDD_HHMMSS. */
function formatReportTime(reportId: string): string {
  return reportId.replace(/^(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)$/, '$1-$2-$3 $4:$5:$6')
}

function Statistics({ statistics }: { statistics: InspectionStatistics }) {
  const { total, clean, dusty, uncertain, damaged, labelled, labelled_correct } = statistics
  const share = (count: number) => (total > 0 ? `${((100 * count) / total).toFixed(0)}%` : undefined)
  return (
    <dl
      aria-label="Inspection statistics"
      className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6"
    >
      <StatTile
        label="Inspections"
        value={total}
        caption={`${statistics.identified_panels} identified ${
          statistics.identified_panels === 1 ? 'panel' : 'panels'
        }`}
      />
      <StatTile label="Clean" value={clean} caption={share(clean)} />
      <StatTile label="Dusty" value={dusty} caption={share(dusty)} />
      <StatTile label="Uncertain" value={uncertain} caption={share(uncertain)} />
      <StatTile
        label="Damaged"
        value={damaged ?? '—'}
        caption={
          damaged === null
            ? `Model can't detect it · ${statistics.possible_damage_reported} to check by hand`
            : share(damaged)
        }
      />
      <StatTile
        label="Model correct"
        value={labelled > 0 ? `${labelled_correct} of ${labelled}` : '—'}
        caption={labelled > 0 ? 'Checked by a person' : 'No human checks yet'}
      />
    </dl>
  )
}

function InspectionDetails({ record }: { record: InspectionRecord }) {
  const [imageFailed, setImageFailed] = useState(false)
  const { position_x_m: x, position_y_m: y, position_z_m: z } = record
  const facts: Array<[string, string]> = [
    ['Your own check', record.human_verified_label ?? 'Not checked'],
    ['Possible damage', record.possible_physical_defect_visual_review ?? 'None reported'],
    ['Notes', record.observations ?? 'None'],
    ['Notes by', record.observation_source ?? '—'],
    [
      'Marker position',
      x !== null && y !== null && z !== null
        ? `Marker ${record.aruco_marker_id}: x ${x.toFixed(3)}, y ${y.toFixed(3)}, z ${z.toFixed(3)} m (${record.pose_validity})`
        : 'Unavailable',
    ],
    [
      'Dusty score',
      record.dusty_score_pct === null ? 'Unavailable' : `${record.dusty_score_pct.toFixed(2)}%`,
    ],
    ['Model', record.model_name ?? 'Unavailable'],
    [
      'Source',
      record.frame_number === null
        ? record.source_type
        : `${record.source_type}, frame ${record.frame_number}`,
    ],
    ['Record', record.inspection_id],
    ['Report', record.report_id ? formatReportTime(record.report_id) : 'Not in a report yet'],
  ]
  return (
    <div className="grid gap-4 pt-2 pb-4 sm:grid-cols-[minmax(0,280px)_minmax(0,1fr)]">
      {imageFailed ? (
        <p className="note note-neutral self-start">
          The source image is missing or no longer matches its record.
        </p>
      ) : (
        <img
          src={getInspectionImageUrl(record.inspection_id)}
          alt={`Inspected view of ${record.panel_id ?? 'an unidentified panel'}`}
          onError={() => setImageFailed(true)}
          className="max-h-80 w-full rounded-[10px] bg-sand object-contain"
        />
      )}
      <dl className="grid content-start gap-x-4 gap-y-1 text-label sm:grid-cols-[140px_minmax(0,1fr)]">
        {facts.map(([label, value]) => (
          <div key={label} className="contents">
            <dt className="text-ink-2">{label}</dt>
            <dd className="mb-1 [overflow-wrap:anywhere] text-ink sm:mb-0">{value}</dd>
          </div>
        ))}
      </dl>
    </div>
  )
}

function InspectionRow({ record }: { record: InspectionRecord }) {
  const [open, setOpen] = useState(false)
  const detailsId = useId()
  const result = record.predicted_class
  const confidence =
    result && record.confidence_pct !== null ? ` · ${record.confidence_pct.toFixed(0)}%` : ''
  return (
    <li className="border-t border-line first:border-t-0">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={detailsId}
        onClick={() => setOpen((value) => !value)}
        className="flex min-h-12 w-full flex-wrap items-center gap-x-4 gap-y-1 py-2 text-left text-label hover:bg-surface-alt"
      >
        <span className="min-w-0 flex-1 basis-40 [overflow-wrap:anywhere]">
          <span className="block font-medium text-ink">
            {record.panel_id ?? 'Panel not identified'}
          </span>
          <span className="text-caption text-ink-2 tabular-nums">
            {record.inspection_timestamp_ist}
          </span>
        </span>
        {record.prediction_matches_label === 'No' && result !== 'Uncertain' ? <StatusPill label="Model was wrong" tone="error" /> : null}
        <StatusPill
          label={result ? `${result}${confidence}` : `No result (${record.inspection_status})`}
          tone={CLASS_TONES[result ?? ''] ?? 'neutral'}
        />
        <ChevronDown
          aria-hidden="true"
          className={`h-5 w-5 shrink-0 text-ink-2 transition-transform ${open ? 'rotate-180' : ''}`}
        />
      </button>
      <div id={detailsId} hidden={!open}>
        {open ? <InspectionDetails record={record} /> : null}
      </div>
    </li>
  )
}

function ReportRow({ report }: { report: InspectionReportSummary }) {
  return (
    <li className="flex flex-col gap-2 border-t border-line py-3 first:border-t-0">
      <p className="text-label text-ink">
        <span className="font-medium tabular-nums">{formatReportTime(report.report_id)}</span>
        <span className="text-ink-2">
          {' '}
          · {report.inspection_count} {report.inspection_count === 1 ? 'inspection' : 'inspections'}
        </span>
      </p>
      <div className="flex flex-wrap gap-2">
        {report.files.map((file) => (
          <a
            key={file.name}
            href={getInspectionReportFileUrl(report.report_id, file.name)}
            download
            className="btn btn-secondary"
          >
            <Download aria-hidden="true" className="h-4 w-4 shrink-0" />
            {FILE_LABELS[file.name] ?? file.name}
            <span className="text-caption font-normal text-ink-2">
              {formatBytes(file.size_bytes)}
            </span>
          </a>
        ))}
      </div>
    </li>
  )
}

export function InspectionHistorySection({
  history,
  error,
  onChanged,
}: InspectionHistorySectionProps) {
  const [showAll, setShowAll] = useState(false)
  const [isCreating, setIsCreating] = useState(false)
  const [message, setMessage] = useState<{ tone: string; text: string } | null>(null)

  const handleCreateReport = async () => {
    setIsCreating(true)
    setMessage(null)
    try {
      const report = await createInspectionReport()
      setMessage(
        report.pdf_error
          ? {
              tone: 'note-warning',
              text: `The CSV files are ready, but the PDF failed: ${report.pdf_error}`,
            }
          : { tone: 'note-ok', text: 'Report created. Download it below.' },
      )
    } catch (err) {
      setMessage({ tone: 'note-error', text: `No report created. ${formatApiError(err)}` })
    } finally {
      setIsCreating(false)
      onChanged()
    }
  }

  const waiting = history?.not_yet_reported ?? 0
  const busy = isCreating || Boolean(history?.report_in_progress)
  const inspections = history?.inspections ?? []
  const visible = showAll ? inspections : inspections.slice(0, INITIAL_ROWS)

  return (
    <Card
      title="Inspection history"
      description={
        waiting > 0 ? `${waiting} not in a report yet` : 'Saved inspections and their reports'
      }
      action={
        <button
          type="button"
          className="btn btn-primary"
          disabled={busy || waiting === 0 || Boolean(error)}
          onClick={handleCreateReport}
        >
          <FileText aria-hidden="true" className="h-4 w-4 shrink-0" />
          {busy ? 'Creating report…' : 'Create report'}
        </button>
      }
    >
      <div role="status">
        {message ? <p className={`note ${message.tone}`}>{message.text}</p> : null}
      </div>
      {error ? (
        <p className="note note-error">
          {history ? `This list may be out of date. ${error}` : error}
        </p>
      ) : null}
      {!history && !error ? <p className="note note-neutral">Loading inspections…</p> : null}
      {history ? (
        <>
          <Statistics statistics={history.statistics} />
          <div className="grid gap-6 lg:grid-cols-12">
            <div className="min-w-0 lg:col-span-7">
              <h3 className="mb-1 text-body font-semibold text-ink">Inspections</h3>
              {inspections.length === 0 ? (
                <p className="note note-neutral">
                  Nothing saved yet. Use “Save inspection” while a panel is in view.
                </p>
              ) : (
                <ul>
                  {visible.map((record) => (
                    <InspectionRow key={record.inspection_id} record={record} />
                  ))}
                </ul>
              )}
              {inspections.length > INITIAL_ROWS ? (
                <button
                  type="button"
                  className="btn btn-secondary mt-2"
                  onClick={() => setShowAll((value) => !value)}
                >
                  {showAll ? 'Show fewer' : `Show all ${inspections.length}`}
                </button>
              ) : null}
            </div>
            <div className="min-w-0 lg:col-span-5">
              <h3 className="mb-1 text-body font-semibold text-ink">Reports</h3>
              {history.reports.length === 0 ? (
                <p className="note note-neutral">No reports yet.</p>
              ) : (
                <>
                  <ul>
                    {history.reports.map((report) => (
                      <ReportRow key={report.report_id} report={report} />
                    ))}
                  </ul>
                  <p className="text-caption text-ink-2">
                    The sensor CSV can contain exact GPS coordinates. Take care before sharing it.
                  </p>
                </>
              )}
            </div>
          </div>
        </>
      ) : null}
    </Card>
  )
}
