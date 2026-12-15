import { useCallback, useEffect, useRef, useState } from 'react'
import { formatApiError, isAbortError } from '../api/client'

export interface UsePollingOptions<T> {
  fetcher: (signal: AbortSignal) => Promise<T>
  intervalMs: number
  enabled?: boolean
  immediate?: boolean
  initialData?: T | null
  resetDataWhenDisabled?: boolean
}

export interface UsePollingResult<T> {
  data: T | null
  error: string | null
  rawError: unknown
  isLoading: boolean
  isRefreshing: boolean
  lastUpdatedAt: string | null
  refresh: () => Promise<T | null>
  setData: (next: T | null) => void
}

export function usePolling<T>({
  fetcher,
  intervalMs,
  enabled = true,
  immediate = true,
  initialData = null,
  resetDataWhenDisabled = false,
}: UsePollingOptions<T>): UsePollingResult<T> {
  const [data, setDataState] = useState<T | null>(initialData)
  const [error, setError] = useState<string | null>(null)
  const [rawError, setRawError] = useState<unknown>(null)
  const [isLoading, setIsLoading] = useState<boolean>(enabled && immediate && initialData === null)
  const [isRefreshing, setIsRefreshing] = useState<boolean>(false)
  const [lastUpdatedAt, setLastUpdatedAt] = useState<string | null>(null)

  const mountedRef = useRef<boolean>(false)
  const fetcherRef = useRef(fetcher)
  const hasLoadedRef = useRef<boolean>(initialData !== null)
  const controllerRef = useRef<AbortController | null>(null)
  const inFlightPromiseRef = useRef<Promise<T | null> | null>(null)
  const inFlightTokenRef = useRef<number>(0)
  const generationRef = useRef<number>(0)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  useEffect(() => {
    fetcherRef.current = fetcher
  }, [fetcher])

  const executeFetch = useCallback((): Promise<T | null> => {
    if (!mountedRef.current) {
      return Promise.resolve(null)
    }
    if (inFlightPromiseRef.current !== null) {
      return inFlightPromiseRef.current
    }

    const runGeneration = generationRef.current
    const requestToken = ++inFlightTokenRef.current
    const controller = new AbortController()
    controllerRef.current = controller

    if (hasLoadedRef.current) {
      setIsRefreshing(true)
    } else {
      setIsLoading(true)
    }

    const promise: Promise<T | null> = (async () => {
      try {
        const result = await fetcherRef.current(controller.signal)
        if (
          !mountedRef.current ||
          controller.signal.aborted ||
          generationRef.current !== runGeneration
        ) {
          return null
        }
        hasLoadedRef.current = true
        setDataState(result)
        setError(null)
        setRawError(null)
        setLastUpdatedAt(new Date().toISOString())
        return result
      } catch (err) {
        if (
          isAbortError(err) ||
          controller.signal.aborted ||
          !mountedRef.current ||
          generationRef.current !== runGeneration
        ) {
          return null
        }
        setRawError(err)
        setError(formatApiError(err))
        return null
      } finally {
        if (controllerRef.current === controller) {
          controllerRef.current = null
        }
        if (inFlightTokenRef.current === requestToken) {
          inFlightPromiseRef.current = null
        }
        if (mountedRef.current && generationRef.current === runGeneration) {
          setIsLoading(false)
          setIsRefreshing(false)
        }
      }
    })()

    inFlightPromiseRef.current = promise
    return promise
  }, [])

  useEffect(() => {
    generationRef.current += 1
    const effectGeneration = generationRef.current
    let timerId: ReturnType<typeof globalThis.setTimeout> | undefined
    let disposed = false

    if (!enabled) {
      inFlightTokenRef.current += 1
      controllerRef.current?.abort()
      controllerRef.current = null
      inFlightPromiseRef.current = null
      if (resetDataWhenDisabled) {
        hasLoadedRef.current = false
      }
      void Promise.resolve().then(() => {
        if (!mountedRef.current || generationRef.current !== effectGeneration) {
          return
        }
        setIsLoading(false)
        setIsRefreshing(false)
        if (resetDataWhenDisabled) {
          setDataState(null)
          setError(null)
          setRawError(null)
          setLastUpdatedAt(null)
        }
      })
      return
    }

    const canSchedule = intervalMs > 0 && Number.isFinite(intervalMs)

    const scheduleNext = () => {
      if (disposed || !canSchedule || generationRef.current !== effectGeneration) {
        return
      }
      timerId = globalThis.setTimeout(() => {
        void runCycle()
      }, intervalMs)
    }

    const runCycle = async () => {
      if (disposed || generationRef.current !== effectGeneration) {
        return
      }
      await executeFetch()
      scheduleNext()
    }

    if (immediate) {
      void runCycle()
    } else {
      scheduleNext()
    }

    return () => {
      disposed = true
      generationRef.current += 1
      inFlightTokenRef.current += 1
      if (timerId !== undefined) {
        globalThis.clearTimeout(timerId)
      }
      controllerRef.current?.abort()
      controllerRef.current = null
      inFlightPromiseRef.current = null
    }
  }, [enabled, immediate, intervalMs, resetDataWhenDisabled, executeFetch])

  const setData = useCallback((next: T | null) => {
    hasLoadedRef.current = next !== null
    setDataState(next)
    if (next !== null) {
      setError(null)
      setRawError(null)
      setLastUpdatedAt(new Date().toISOString())
    }
  }, [])

  const refresh = useCallback((): Promise<T | null> => {
    return executeFetch()
  }, [executeFetch])

  const hiddenByDisable = !enabled && resetDataWhenDisabled

  return {
    data: hiddenByDisable ? null : data,
    error: hiddenByDisable ? null : error,
    rawError: hiddenByDisable ? null : rawError,
    isLoading: enabled ? isLoading : false,
    isRefreshing: enabled ? isRefreshing : false,
    lastUpdatedAt: hiddenByDisable ? null : lastUpdatedAt,
    refresh,
    setData,
  }
}
