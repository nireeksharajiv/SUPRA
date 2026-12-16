import type { ImuPacketSnapshot } from '../types/api'

export interface RateReading {
  packetsAccepted: number
  /** Local monotonic time from performance.now(). */
  atMs: number
}

const MAX_GAP_MS = 5_000

/** Packets per second between two polls, or null when the pair is not usable. */
export function packetRateHz(previous: RateReading | null, current: RateReading): number | null {
  if (!previous) {
    return null
  }
  const elapsedMs = current.atMs - previous.atMs
  const packets = current.packetsAccepted - previous.packetsAccepted
  if (elapsedMs <= 0 || elapsedMs > MAX_GAP_MS || packets < 0) {
    return null
  }
  return (packets * 1000) / elapsedMs
}

const ACCURACY_WORDS: Record<number, string> = {
  3: 'High',
  2: 'Medium',
  1: 'Low',
  0: 'Unreliable',
}

export function accuracyWord(code: number): string {
  return ACCURACY_WORDS[code] ?? `Unknown (${code})`
}

export interface AccuracyLine {
  label: string
  value: string
}

/** One line when all sensors agree, otherwise one line per sensor. */
export function accuracyLines(packet: ImuPacketSnapshot | null): AccuracyLine[] {
  if (!packet) {
    return []
  }
  const lines = [
    { label: 'Accelerometer', value: accuracyWord(packet.accelerometer.accuracy) },
    { label: 'Gyroscope', value: accuracyWord(packet.gyroscope.accuracy) },
    { label: 'Magnetometer', value: accuracyWord(packet.magnetometer.accuracy) },
  ]
  return lines.every((line) => line.value === lines[0].value)
    ? [{ label: 'All sensors', value: lines[0].value }]
    : lines
}
