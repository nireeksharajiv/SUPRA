export interface StatTileProps {
  label: string
  value: string | number
  unit?: string
  caption?: string
  /** `technical` uses the compact monospace style of the diagnostics area. */
  variant?: 'default' | 'technical'
}

export function StatTile({ label, value, unit, caption, variant = 'default' }: StatTileProps) {
  const technical = variant === 'technical'
  return (
    <div className="min-w-0 rounded-[10px] bg-surface-alt px-3 py-2">
      <dt className={technical ? 'text-caption text-ink-2' : 'text-label font-medium text-ink-2'}>
        {label}
      </dt>
      <dd
        className={
          technical
            ? 'font-mono text-caption [overflow-wrap:anywhere] text-ink tabular-nums'
            : 'text-value font-semibold text-ink tabular-nums'
        }
      >
        {value}
        {unit ? <span className="text-label font-medium text-ink-2"> {unit}</span> : null}
      </dd>
      {caption ? <dd className="text-caption text-ink-2">{caption}</dd> : null}
    </div>
  )
}
