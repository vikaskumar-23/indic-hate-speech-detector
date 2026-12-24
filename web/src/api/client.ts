import type { ExamplesResponse, ModelCard, PredictResponse, YouTubeResponse } from './types'

const BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')

export class ApiRequestError extends Error {
  readonly code: string
  readonly status: number

  constructor(code: string, message: string, status: number) {
    super(message)
    this.code = code
    this.status = status
  }
}

const SERVER_UNAVAILABLE =
  'The server is unavailable. It may be starting up after a quiet period; try again in a minute.'

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${BASE_URL}${path}`, {
      ...init,
      headers: { 'Content-Type': 'application/json' },
    })
  } catch {
    throw new ApiRequestError('SERVER_UNAVAILABLE', SERVER_UNAVAILABLE, 0)
  }
  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null)
    const error = (body as { error?: { code?: string; message?: string } } | null)?.error
    if (error?.code && error.message) {
      throw new ApiRequestError(error.code, error.message, response.status)
    }
    throw new ApiRequestError('SERVER_UNAVAILABLE', SERVER_UNAVAILABLE, response.status)
  }
  return (await response.json()) as T
}

export const api = {
  predict: (texts: string[]) =>
    request<PredictResponse>('/api/predict', { method: 'POST', body: JSON.stringify({ texts }) }),
  scanYouTube: (url: string, maxComments: number) =>
    request<YouTubeResponse>('/api/youtube', {
      method: 'POST',
      body: JSON.stringify({ url, max_comments: maxComments }),
    }),
  modelCard: () => request<ModelCard>('/api/model-card'),
  examples: () => request<ExamplesResponse>('/api/examples'),
}
