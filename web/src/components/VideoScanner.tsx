import { useState, type FormEvent } from 'react'
import { api } from '../api/client'
import type { YouTubeResponse } from '../api/types'
import { useElapsedSeconds } from '../lib/useElapsedSeconds'
import { ErrorNotice, Loading } from './StatusMessages'

/** Scans the top comments of a public video. Nothing is stored: the result lives in this tab. */
export function VideoScanner({
  onResult,
  onBusy,
  model,
}: {
  onResult: (scan: YouTubeResponse) => void
  onBusy: (busy: boolean) => void
  model?: string
}) {
  const [url, setUrl] = useState('')
  // A 500-comment scan took 66 s on the live server (24 s for 100), so start smaller.
  const [maxComments, setMaxComments] = useState(100)
  const [state, setState] = useState<'idle' | 'loading' | { error: unknown }>('idle')
  const elapsed = useElapsedSeconds(state === 'loading')

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    if (!url.trim()) return
    setState('loading')
    onBusy(true)
    try {
      onResult(await api.scanYouTube(url.trim(), maxComments, model))
      setState('idle')
    } catch (error) {
      setState({ error })
    } finally {
      onBusy(false)
    }
  }

  return (
    <form onSubmit={submit} className="space-y-3">
      <div className="grid gap-3 sm:grid-cols-[minmax(0,1fr)_auto_auto] sm:items-end">
        <label className="block">
          <span className="font-medium">YouTube video link</span>
          <input
            type="text"
            inputMode="url"
            autoComplete="off"
            value={url}
            onChange={(event) => setUrl(event.target.value)}
            placeholder="https://www.youtube.com/watch?v=…"
            className="mt-2 w-full rounded-lg border border-rule bg-surface px-4 py-3 text-lg placeholder:text-muted/70 focus:border-accent"
          />
        </label>
        <label className="block">
          <span className="font-medium">Comments</span>
          <select
            value={maxComments}
            onChange={(event) => setMaxComments(Number(event.target.value))}
            className="mt-2 w-full rounded-lg border border-rule bg-surface px-3 py-3.5 text-base focus:border-accent"
          >
            {[100, 250, 500].map((n) => (
              <option key={n} value={n}>
                Up to {n}
              </option>
            ))}
          </select>
        </label>
        <button
          type="submit"
          disabled={!url.trim() || state === 'loading'}
          className="rounded-lg bg-accent px-5 py-3 font-semibold text-on-accent hover:bg-accent-strong disabled:cursor-not-allowed disabled:opacity-50"
        >
          Scan video
        </button>
      </div>
      <div aria-live="polite">
        {state === 'loading' && (
          <Loading elapsed={elapsed}>
            Fetching up to {maxComments} comments and scoring them…{' '}
            <span aria-hidden="true">{elapsed} s</span>
          </Loading>
        )}
        {typeof state === 'object' && <ErrorNotice error={state.error} />}
      </div>
    </form>
  )
}
