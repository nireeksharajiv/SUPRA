import { useId, useState, type FormEvent } from 'react'
import { Save } from 'lucide-react'
import { formatApiError } from '../../api/client'
import { saveInspection } from '../../api/endpoints'
import type { InspectionCreateRequest } from '../../types/api'

export interface SaveInspectionFormProps {
  canSave: boolean
  onSaved: () => void
}

const LABEL_CLASS = 'mb-1 block text-label font-medium text-ink'

type HumanLabel = '' | NonNullable<InspectionCreateRequest['human_label']>

/** The backend stores the current camera frame and classifies exactly that frame. */
export function SaveInspectionForm({ canSave, onSaved }: SaveInspectionFormProps) {
  const id = useId()
  const [panelId, setPanelId] = useState('')
  const [humanLabel, setHumanLabel] = useState<HumanLabel>('')
  const [notes, setNotes] = useState('')
  const [possibleDamage, setPossibleDamage] = useState(false)
  const [isSaving, setIsSaving] = useState(false)
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null)

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault()
    if (!canSave || isSaving) {
      return
    }
    setIsSaving(true)
    setMessage(null)
    try {
      const saved = await saveInspection({
        panel_id: panelId,
        human_label: humanLabel || null,
        notes,
        possible_damage: possibleDamage,
      })
      setMessage({
        ok: true,
        text: `Saved: ${saved.panel_id ?? 'panel not identified'}, ${
          saved.predicted_class ? `model says ${saved.predicted_class}` : 'no model result'
        }.`,
      })
      // These describe the saved panel and must not carry over to the next one.
      setPanelId('')
      setHumanLabel('')
      setNotes('')
      setPossibleDamage(false)
      onSaved()
    } catch (error) {
      setMessage({ ok: false, text: `Not saved. ${formatApiError(error)}` })
    } finally {
      setIsSaving(false)
    }
  }

  return (
    <form onSubmit={handleSubmit} className="flex flex-col gap-3 border-t border-line pt-4">
      <div className="grid grid-cols-[repeat(auto-fit,minmax(160px,1fr))] gap-3">
        <div className="min-w-0">
          <label htmlFor={`${id}-panel`} className={LABEL_CLASS}>
            Panel ID
          </label>
          <input
            id={`${id}-panel`}
            className="field"
            value={panelId}
            maxLength={64}
            autoComplete="off"
            placeholder="Optional"
            onChange={(event) => setPanelId(event.target.value)}
          />
        </div>
        <div className="min-w-0">
          <label htmlFor={`${id}-label`} className={LABEL_CLASS}>
            Your own check
          </label>
          <select
            id={`${id}-label`}
            className="field"
            value={humanLabel}
            onChange={(event) => setHumanLabel(event.target.value as HumanLabel)}
          >
            <option value="">Not checked</option>
            <option value="Clean">Clean</option>
            <option value="Dusty">Dusty</option>
          </select>
        </div>
      </div>
      <div>
        <label htmlFor={`${id}-notes`} className={LABEL_CLASS}>
          Notes
        </label>
        <input
          id={`${id}-notes`}
          className="field"
          value={notes}
          maxLength={500}
          autoComplete="off"
          placeholder="Optional"
          onChange={(event) => setNotes(event.target.value)}
        />
      </div>
      <label className="flex min-h-10 items-center gap-2 text-label text-ink">
        <input
          type="checkbox"
          className="h-5 w-5 shrink-0 accent-accent"
          checked={possibleDamage}
          onChange={(event) => setPossibleDamage(event.target.checked)}
        />
        I can see possible damage
      </label>
      <button type="submit" className="btn btn-primary" disabled={!canSave || isSaving}>
        <Save aria-hidden="true" className="h-4 w-4 shrink-0" />
        {isSaving ? 'Saving…' : 'Save inspection'}
      </button>
      {canSave ? null : (
        <p className="text-caption text-ink-2">Needs a running session with a live camera.</p>
      )}
      <div role="status">
        {message ? (
          <p className={`note ${message.ok ? 'note-ok' : 'note-error'}`}>{message.text}</p>
        ) : null}
      </div>
    </form>
  )
}
