import { useId, type ReactNode } from 'react'

export interface DashboardPanelProps {
  title: string
  subtitle?: string
  icon?: ReactNode
  headerExtra?: ReactNode
  children: ReactNode
  className?: string
  bodyClassName?: string
}

export function DashboardPanel({
  title,
  subtitle,
  icon,
  headerExtra,
  children,
  className = '',
  bodyClassName = '',
}: DashboardPanelProps) {
  const headingId = useId()

  return (
    <section
      aria-labelledby={headingId}
      className={`supra-panel flex min-w-0 flex-col rounded-xl ${className}`}
    >
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-[#00E5FF]/12 bg-[#0B1326]/70 px-4 py-3 rounded-t-xl">
        <div className="flex min-w-0 items-center gap-2.5">
          {icon ? (
            <span
              aria-hidden="true"
              className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-[#00E5FF]/25 bg-[#00E5FF]/10 text-[#00E5FF]"
            >
              {icon}
            </span>
          ) : null}
          <div className="min-w-0">
            <h2
              id={headingId}
              className="truncate text-sm font-semibold tracking-wide text-[#EAF4FF] uppercase"
            >
              {title}
            </h2>
            {subtitle ? (
              <p className="truncate text-[11px] text-[#8295AD]">{subtitle}</p>
            ) : null}
          </div>
        </div>
        {headerExtra ? <div className="flex shrink-0 flex-wrap items-center gap-2">{headerExtra}</div> : null}
      </header>
      <div className={`flex min-w-0 flex-1 flex-col p-4 ${bodyClassName}`}>{children}</div>
    </section>
  )
}
