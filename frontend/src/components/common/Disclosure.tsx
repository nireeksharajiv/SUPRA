import { useId, useState, type ReactNode } from 'react'
import { ChevronDown } from 'lucide-react'

export interface DisclosureProps {
  title: string
  description?: string
  children: ReactNode
  /** `card` renders a page-level card with an h2; `inline` sits inside another card. */
  variant?: 'inline' | 'card'
}

/** Children are not mounted while collapsed, so hidden sections never poll. */
export function Disclosure({
  title,
  description,
  children,
  variant = 'inline',
}: DisclosureProps) {
  const [open, setOpen] = useState(false)
  const regionId = useId()
  const isCard = variant === 'card'

  const button = (
    <button
      type="button"
      aria-expanded={open}
      aria-controls={regionId}
      onClick={() => setOpen((value) => !value)}
      className={`flex min-h-10 w-full items-center justify-between gap-3 rounded-[10px] text-left ${
        isCard ? 'text-card font-semibold text-ink' : 'text-label font-medium text-accent-strong'
      }`}
    >
      <span className="min-w-0">
        {title}
        {description ? (
          <span className="block text-caption font-normal text-ink-2">{description}</span>
        ) : null}
      </span>
      <ChevronDown
        aria-hidden="true"
        className={`h-5 w-5 shrink-0 transition-transform ${open ? 'rotate-180' : ''}`}
      />
    </button>
  )

  return (
    <div
      className={
        isCard
          ? 'min-w-0 rounded-2xl border border-line bg-surface p-4 shadow-card sm:px-6'
          : 'min-w-0 border-t border-line pt-2'
      }
    >
      {isCard ? <h2>{button}</h2> : button}
      <div id={regionId} hidden={!open}>
        {open ? (
          <div className="disclosure-region">
            <div className="min-h-0 min-w-0 overflow-hidden p-1 pt-3">{children}</div>
          </div>
        ) : null}
      </div>
    </div>
  )
}
