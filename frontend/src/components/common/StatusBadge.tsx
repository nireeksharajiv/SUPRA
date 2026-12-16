import type { ReactNode } from 'react'

export type StatusTone = 'ok' | 'warning' | 'error' | 'neutral' | 'accent'

const TONE_CLASSES: Record<StatusTone, string> = {
  ok: 'bg-sage-tint text-sage-ink',
  warning: 'bg-amber-tint text-amber-ink',
  error: 'bg-danger-tint text-danger-ink',
  neutral: 'bg-neutral-tint text-ink-2',
  accent: 'bg-accent-tint text-accent-strong',
}

const DOT_CLASSES: Record<StatusTone, string> = {
  ok: 'bg-sage-ink',
  warning: 'bg-amber-ink',
  error: 'bg-danger',
  neutral: 'bg-ink-2',
  accent: 'bg-accent-strong',
}

export interface StatusPillProps {
  label: string
  tone?: StatusTone
  icon?: ReactNode
  title?: string
  /** Below 640 px show only the dot and icon; the label stays available to screen readers. */
  collapseLabel?: boolean
}

export function StatusPill({
  label,
  tone = 'neutral',
  icon,
  title,
  collapseLabel = false,
}: StatusPillProps) {
  return (
    <span
      title={title ?? (collapseLabel ? label : undefined)}
      className={`inline-flex min-h-7 items-center gap-2 rounded-full px-3 py-1 text-caption font-medium whitespace-nowrap ${TONE_CLASSES[tone]}`}
    >
      <span aria-hidden="true" className={`h-2 w-2 shrink-0 rounded-full ${DOT_CLASSES[tone]}`} />
      {icon ? (
        <span aria-hidden="true" className="shrink-0">
          {icon}
        </span>
      ) : null}
      <span className={collapseLabel ? 'sr-only sm:not-sr-only' : undefined}>{label}</span>
    </span>
  )
}
