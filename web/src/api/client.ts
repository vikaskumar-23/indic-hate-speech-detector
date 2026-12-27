import type {
  ExamplesResponse,
  ModelCard,
  ModelsResponse,
  PredictResponse,
  YouTubeResponse,
} from './types'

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
// The host's own limit on text checks answers before our server does, with the code '429'.
const TOO_MANY = 'Too many requests from your network. Try again in a few minutes.'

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
    if (error?.code && error.code !== '429' && error.message) {
      throw new ApiRequestError(error.code, error.message, response.status)
    }
    if (response.status === 429) throw new ApiRequestError('TOO_MANY', TOO_MANY, 429)
    throw new ApiRequestError('SERVER_UNAVAILABLE', SERVER_UNAVAILABLE, response.status)
  }
  return (await response.json()) as T
}

/** The chosen model travels as a query parameter; without one the server uses its default. */
export function withModel(path: string, model?: string): string {
  return model ? `${path}?model=${encodeURIComponent(model)}` : path
}

export const api = {
  predict: (texts: string[], model?: string) =>
    request<PredictResponse>(withModel('/api/predict', model), {
      method: 'POST',
      body: JSON.stringify({ texts }),
    }),
  scanYouTube: (url: string, maxComments: number, model?: string) =>
    request<YouTubeResponse>(withModel('/api/youtube', model), {
      method: 'POST',
      body: JSON.stringify({ url, max_comments: maxComments }),
    }),
  modelCard: () => request<ModelCard>('/api/model-card'),
  examples: (model?: string) => request<ExamplesResponse>(withModel('/api/examples', model)),
  models: () => request<ModelsResponse>('/api/models'),
}
