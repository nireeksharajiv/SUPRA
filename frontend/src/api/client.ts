import type { ApiErrorPayload, FastApiValidationErrorItem } from '../types/api'

export const DEFAULT_REQUEST_TIMEOUT_MS = 10_000

export type ApiErrorKind = 'http' | 'timeout' | 'abort' | 'network' | 'parse'

export type QueryParamValue = string | number | boolean | null | undefined

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL?.trim().replace(/\/+$/, '') ?? ''

export interface RequestOptions {
  method?: 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE'
  body?: unknown
  query?: Record<string, QueryParamValue>
  headers?: HeadersInit
  timeoutMs?: number
  signal?: AbortSignal
}

export type ApiCallOptions = Pick<RequestOptions, 'headers' | 'timeoutMs' | 'signal'>

export class ApiClientError extends Error {
  readonly kind: ApiErrorKind
  readonly status: number | null
  readonly url: string
  readonly detail: unknown

  constructor(
    message: string,
    options: {
      kind: ApiErrorKind
      status: number | null
      url: string
      detail?: unknown
      cause?: unknown
    },
  ) {
    super(message, options.cause !== undefined ? { cause: options.cause } : undefined)
    this.name = 'ApiClientError'
    this.kind = options.kind
    this.status = options.status
    this.url = options.url
    this.detail = options.detail
  }
}

export function isAbortError(error: unknown): boolean {
  if (error instanceof ApiClientError) {
    return error.kind === 'abort'
  }
  return error instanceof DOMException && error.name === 'AbortError'
}

export function formatApiError(error: unknown): string {
  if (error instanceof ApiClientError) {
    return error.message
  }
  if (error instanceof Error && error.message.trim().length > 0) {
    return error.message
  }
  return 'Unexpected API error.'
}

export function buildApiUrl(path: string, query?: Record<string, QueryParamValue>): string {
  const url = `${API_BASE_URL}${path}`
  if (!query) {
    return url
  }
  const params = new URLSearchParams()
  for (const [key, value] of Object.entries(query)) {
    if (value !== undefined && value !== null) {
      params.append(key, String(value))
    }
  }
  const serialized = params.toString()
  if (serialized.length === 0) {
    return url
  }
  const separator = url.includes('?') ? '&' : '?'
  return `${url}${separator}${serialized}`
}

export function buildWebSocketUrl(path: string): string {
  if (!API_BASE_URL) {
    return path
  }
  const url = new URL(API_BASE_URL)
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
  url.pathname = `${url.pathname.replace(/\/+$/, '')}${path}`
  return url.toString()
}

function formatValidationItems(items: FastApiValidationErrorItem[]): string {
  const parts = items
    .map((item) => {
      const location = Array.isArray(item.loc) ? item.loc.map(String).join('.') : ''
      const message = typeof item.msg === 'string' ? item.msg : 'Invalid value'
      return location ? `${location}: ${message}` : message
    })
    .filter((part) => part.length > 0)
  return parts.join('; ')
}

function extractErrorDetail(
  parsedBody: unknown,
  rawText: string,
  statusText: string,
): { message: string; detail: unknown } {
  if (parsedBody !== null && typeof parsedBody === 'object' && 'detail' in parsedBody) {
    const payload = parsedBody as ApiErrorPayload
    if (typeof payload.detail === 'string' && payload.detail.trim().length > 0) {
      return { message: payload.detail.trim(), detail: payload.detail }
    }
    if (Array.isArray(payload.detail) && payload.detail.length > 0) {
      const formatted = formatValidationItems(payload.detail)
      if (formatted.length > 0) {
        return { message: formatted, detail: payload.detail }
      }
    }
  }

  const trimmed = rawText.trim()
  if (trimmed.length > 0) {
    const snippet = trimmed.length > 240 ? `${trimmed.slice(0, 240)}...` : trimmed
    return { message: snippet, detail: parsedBody ?? trimmed }
  }

  return {
    message: statusText.trim().length > 0 ? statusText.trim() : 'Request failed',
    detail: parsedBody,
  }
}

export async function requestJson<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const method = options.method ?? 'GET'
  const url = buildApiUrl(path, options.query)
  const timeoutMs = options.timeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS
  const externalSignal = options.signal

  const controller = new AbortController()
  let timedOut = false
  let abortedExternally = false
  let timeoutId: ReturnType<typeof globalThis.setTimeout> | undefined

  const handleExternalAbort = () => {
    abortedExternally = true
    controller.abort(externalSignal?.reason)
  }

  if (externalSignal) {
    if (externalSignal.aborted) {
      abortedExternally = true
      controller.abort(externalSignal.reason)
    } else {
      externalSignal.addEventListener('abort', handleExternalAbort, { once: true })
    }
  }

  if (timeoutMs > 0 && Number.isFinite(timeoutMs)) {
    timeoutId = globalThis.setTimeout(() => {
      timedOut = true
      controller.abort()
    }, timeoutMs)
  }

  const headers = new Headers(options.headers)
  if (!headers.has('Accept')) {
    headers.set('Accept', 'application/json')
  }

  let bodyPayload: string | undefined
  if (options.body !== undefined) {
    if (!headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json')
    }
    bodyPayload = JSON.stringify(options.body)
  }

  try {
    const response = await fetch(url, {
      method,
      headers,
      body: bodyPayload,
      signal: controller.signal,
    })

    const rawText = await response.text()
    let parsedBody: unknown = undefined
    let parseError: unknown = undefined

    if (rawText.trim().length > 0) {
      try {
        parsedBody = JSON.parse(rawText) as unknown
      } catch (err) {
        parseError = err
      }
    }

    if (!response.ok) {
      const { message, detail } = extractErrorDetail(parsedBody, rawText, response.statusText)
      throw new ApiClientError(`HTTP ${response.status}: ${message}`, {
        kind: 'http',
        status: response.status,
        url,
        detail,
      })
    }

    if (parseError !== undefined) {
      throw new ApiClientError(
        `Invalid JSON response from ${method} ${url}.`,
        {
          kind: 'parse',
          status: response.status,
          url,
          detail: rawText.slice(0, 240),
          cause: parseError,
        },
      )
    }

    if (parsedBody === undefined) {
      throw new ApiClientError(`Empty JSON response from ${method} ${url}.`, {
        kind: 'parse',
        status: response.status,
        url,
      })
    }

    return parsedBody as T
  } catch (error) {
    if (error instanceof ApiClientError) {
      throw error
    }
    if (abortedExternally) {
      throw new ApiClientError('Request cancelled.', {
        kind: 'abort',
        status: null,
        url,
        cause: error,
      })
    }
    if (timedOut) {
      throw new ApiClientError(`Request timed out after ${timeoutMs} ms (${method} ${url}).`, {
        kind: 'timeout',
        status: null,
        url,
        cause: error,
      })
    }
    if (error instanceof DOMException && error.name === 'AbortError') {
      throw new ApiClientError('Request cancelled.', {
        kind: 'abort',
        status: null,
        url,
        cause: error,
      })
    }
    const reason = error instanceof Error ? error.message : String(error)
    throw new ApiClientError(`Network error calling ${method} ${url}: ${reason}`, {
      kind: 'network',
      status: null,
      url,
      cause: error,
    })
  } finally {
    if (timeoutId !== undefined) {
      globalThis.clearTimeout(timeoutId)
    }
    if (externalSignal) {
      externalSignal.removeEventListener('abort', handleExternalAbort)
    }
  }
}
