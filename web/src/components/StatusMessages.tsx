import { CircleAlert, LoaderCircle } from 'lucide-react'
import type { ReactNode } from 'react'
import { ApiRequestError } from '../api/client'

const HINTS: Record<string, string> = {
  INVALID_URL: 'Paste a link like youtube.com/watch?v=… or youtu.be/…',
  COMMENTS_DISABLED: 'Try a different video; this one does not allow comments.',
  QUOTA_EXCEEDED: 'You can still check single comments under “Check your own text”.',
  YOUTUBE_NOT_CONFIGURED: 'You can still check single comments under “Check your own text”.',
  RATE_LIMITED: 'You can still check single comments under “Check your own text”.',
  SERVER_BUSY: 'Wait a few seconds and send the request again.',
  MODEL_BUSY: 'Or switch back to the model that is in use.',
}

export function ErrorNotice({ error }: { error: unknown }) {
  const message =
    error instanceof ApiRequestError ? error.message : 'Something went wrong. Try again.'
  const hint = error instanceof ApiRequestError ? HINTS[error.code] : undefined
  return (
    <div
      role="alert"
      className="flex gap-3 rounded-xl border border-ink/15 bg-surface p-4 text-ink"
    >
      <CircleAlert
        className="mt-1 size-[18px] shrink-0 text-ink"
        strokeWidth={1.5}
        aria-hidden="true"
      />
      <div>
        <p className="font-medium">{message}</p>
        {hint && <p className="mt-1 text-sm text-muted">{hint}</p>}
      </div>
    </div>
  )
}

/** Seconds after which a text check is probably waiting: for a sleeping server or a busy one. */
export const WAKE_HINT_AFTER_S = 5

export function Loading({ children, elapsed = 0 }: { children: ReactNode; elapsed?: number }) {
  return (
    <div role="status" className="space-y-1 text-muted">
      <p className="flex items-center gap-2">
        <LoaderCircle className="size-[18px] animate-spin" strokeWidth={1.5} aria-hidden="true" />
        {children}
      </p>
      {elapsed >= WAKE_HINT_AFTER_S && (
        <p className="pl-[26px] text-sm">
          Either the server was asleep and is loading the model, or it is busy with other requests.
        </p>
      )}
    </div>
  )
}
