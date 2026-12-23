import { CircleAlert, LoaderCircle } from 'lucide-react'
import type { ReactNode } from 'react'
import { ApiRequestError } from '../api/client'

const HINTS: Record<string, string> = {
  INVALID_URL: 'Paste a link like youtube.com/watch?v=… or youtu.be/…',
  COMMENTS_DISABLED: 'Try a different video; this one does not allow comments.',
  QUOTA_EXCEEDED: 'You can still check single comments in the Text tab.',
  YOUTUBE_NOT_CONFIGURED: 'You can still check single comments in the Text tab.',
  RATE_LIMITED: 'You can still check single comments in the Text tab.',
  SERVER_BUSY: 'Wait a few seconds and send the request again.',
}

export function ErrorNotice({ error }: { error: unknown }) {
  const message =
    error instanceof ApiRequestError ? error.message : 'Something went wrong. Try again.'
  const hint = error instanceof ApiRequestError ? HINTS[error.code] : undefined
  return (
    <div
      role="alert"
      className="flex gap-3 rounded-md border border-ink/15 bg-surface p-4 text-ink"
    >
      <CircleAlert className="mt-0.5 size-5 shrink-0 text-ink" aria-hidden="true" />
      <div>
        <p className="font-medium">{message}</p>
        {hint && <p className="mt-1 text-sm text-muted">{hint}</p>}
      </div>
    </div>
  )
}

export function Loading({ children }: { children: ReactNode }) {
  return (
    <p role="status" className="flex items-center gap-2 text-muted">
      <LoaderCircle className="size-5 animate-spin" aria-hidden="true" />
      {children}
    </p>
  )
}
