import { useCallback, useState } from 'react'

/** Operator preferences for on-screen guidance. These are not sensor data. */
export interface OperatorSettings {
  /** null means no target is set, so no forward/back guidance is given. */
  targetDistanceM: number | null
  targetTolM: number
  centerTolDeg: number
}

export const OPERATOR_SETTINGS_KEY = 'supra.operatorSettings.v1'

export const OPERATOR_LIMITS = {
  targetDistanceM: { min: 0.2, max: 10 },
  targetTolM: { min: 0.01, max: 0.5 },
  // The lower bound stays above the 1 degree hysteresis band used by the guidance.
  centerTolDeg: { min: 1.5, max: 10 },
} as const

export const DEFAULT_OPERATOR_SETTINGS: OperatorSettings = {
  targetDistanceM: null,
  targetTolM: 0.05,
  centerTolDeg: 3,
}

export function isWithinLimits(key: keyof OperatorSettings, value: unknown): value is number {
  const { min, max } = OPERATOR_LIMITS[key]
  return typeof value === 'number' && Number.isFinite(value) && value >= min && value <= max
}

/** Accept only valid stored fields; anything else falls back to its default. */
export function parseOperatorSettings(raw: string | null): OperatorSettings {
  const result = { ...DEFAULT_OPERATOR_SETTINGS }
  if (!raw) {
    return result
  }
  try {
    const stored = JSON.parse(raw) as Partial<Record<keyof OperatorSettings, unknown>> | null
    if (stored === null || typeof stored !== 'object') {
      return result
    }
    for (const key of Object.keys(OPERATOR_LIMITS) as Array<keyof OperatorSettings>) {
      const value = stored[key]
      if (isWithinLimits(key, value)) {
        result[key] = value
      }
    }
  } catch {
    // Unreadable preferences: keep the defaults
  }
  return result
}

function loadSettings(): OperatorSettings {
  try {
    return parseOperatorSettings(globalThis.localStorage.getItem(OPERATOR_SETTINGS_KEY))
  } catch {
    return { ...DEFAULT_OPERATOR_SETTINGS }
  }
}

export type UpdateOperatorSettings = (patch: Partial<OperatorSettings>) => void

export function useOperatorSettings(): [OperatorSettings, UpdateOperatorSettings] {
  const [settings, setSettings] = useState(loadSettings)

  const update = useCallback<UpdateOperatorSettings>(
    (patch) => {
      const next = { ...settings, ...patch }
      setSettings(next)
      try {
        globalThis.localStorage.setItem(OPERATOR_SETTINGS_KEY, JSON.stringify(next))
      } catch {
        // Storage unavailable: the setting still applies until the page reloads
      }
    },
    [settings],
  )

  return [settings, update]
}
