import { useId, type ReactNode } from 'react'

export interface CardProps {
  title: string
  description?: string
  icon?: ReactNode
  action?: ReactNode
  children: ReactNode
  className?: string
}

export function Card({ title, description, icon, action, children, className = '' }: CardProps) {
  const headingId = useId()

  return (
    <section
      aria-labelledby={headingId}
      className={`flex min-w-0 flex-col rounded-2xl border border-line bg-surface p-4 shadow-card sm:p-6 ${className}`}
    >
      <header className="mb-4 flex flex-wrap items-center justify-between gap-x-4 gap-y-3">
        <div className="min-w-0">
          <h2 id={headingId} className="flex items-center gap-2 text-card font-semibold text-ink">
            {icon ? (
              <span aria-hidden="true" className="shrink-0 text-ink-2">
                {icon}
              </span>
            ) : null}
            {title}
          </h2>
          {description ? <p className="text-caption text-ink-2">{description}</p> : null}
        </div>
        {action ? <div className="flex flex-wrap items-center gap-2">{action}</div> : null}
      </header>
      <div className="flex min-w-0 flex-1 flex-col gap-4">{children}</div>
    </section>
  )
}
