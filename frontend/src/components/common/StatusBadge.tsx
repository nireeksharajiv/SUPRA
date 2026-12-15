import type { ReactNode } from 'react'

export type StatusTone = 'neutral' | 'cyan' | 'success' | 'warning' | 'error'

const TONE_CLASSES: Record<StatusTone, string> = {
  neutral: 'border-slate-600/50 bg-slate-800/60 text-[#8295AD]',
  cyan: 'border-[#00E5FF]/35 bg-[#00E5FF]/10 text-[#00E5FF]',
  success: 'border-emerald-500/40 bg-emerald-500/12 text-emerald-300',
  warning: 'border-amber-500/40 bg-amber-500/12 text-amber-300',
  error: 'border-rose-500/40 bg-rose-500/12 text-rose-300',
}

const DOT_CLASSES: Record<StatusTone, string> = {
  neutral: 'bg-[#8295AD]',
  cyan: 'bg-[#00E5FF]',
  success: 'bg-emerald-400',
  warning: 'bg-amber-400',
  error: 'bg-rose-400',
}

export interface StatusBadgeProps {
  label: string
  tone?: StatusTone
  showDot?: boolean
  icon?: ReactNode
  title?: string
  className?: string
}

export function StatusBadge({
  label,
  tone = 'neutral',
  showDot = false,
  icon,
  title,
  className = '',
}: StatusBadgeProps) {
  return (
    <span
      title={title}
      className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-[11px] font-medium tracking-wider uppercase whitespace-nowrap ${TONE_CLASSES[tone]} ${className}`}
    >
      {showDot ? (
        <span
          aria-hidden="true"
          className={`h-1.5 w-1.5 shrink-0 rounded-full ${DOT_CLASSES[tone]}`}
        />
      ) : null}
      {icon ? <span className="shrink-0">{icon}</span> : null}
      <span>{label}</span>
    </span>
  )
}
