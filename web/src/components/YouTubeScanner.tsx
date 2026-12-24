import { useEffect, useState, type FormEvent } from 'react'
import { api } from '../api/client'
import type { YouTubeResponse } from '../api/types'
import { CommentTable } from './CommentTable'
import { ErrorNotice, Loading } from './StatusMessages'
import { VideoSummary } from './VideoSummary'

type State =
  | { status: 'idle' }
  | { status: 'loading' }
  | { status: 'done'; scan: YouTubeResponse }
  | { status: 'error'; error: unknown }

/** Seconds since `running` became true, ticking once a second; 0 while idle. */
function useElapsedSeconds(running: boolean): number {
  const [seconds, setSeconds] = useState(0)
  useEffect(() => {
    if (!running) return
    const started = Date.now()
    const timer = window.setInterval(
      () => setSeconds(Math.floor((Date.now() - started) / 1000)),
      1000,
    )
    return () => {
      window.clearInterval(timer)
      setSeconds(0)
    }
  }, [running])
  return seconds
}

export function YouTubeScanner() {
  const [url, setUrl] = useState('')
  // A full 500-comment scan takes about a minute on a small CPU server, so start smaller.
  const [maxComments, setMaxComments] = useState(100)
  const [state, setState] = useState<State>({ status: 'idle' })

  const elapsed = useElapsedSeconds(state.status === 'loading')

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    if (!url.trim()) return
    setState({ status: 'loading' })
    try {
      setState({ status: 'done', scan: await api.scanYouTube(url.trim(), maxComments) })
    } catch (error) {
      setState({ status: 'error', error })
    }
  }

  return (
    <div className="space-y-8">
      <form onSubmit={submit} className="flex max-w-3xl flex-wrap items-end gap-3">
        <label className="flex min-w-64 flex-1 flex-col gap-1">
          <span className="font-medium">YouTube video link</span>
          <input
            type="text"
            inputMode="url"
            autoComplete="off"
            value={url}
            onChange={(event) => setUrl(event.target.value)}
            placeholder="https://www.youtube.com/watch?v=…"
            className="rounded-lg border border-rule bg-surface px-4 py-2 text-lg placeholder:text-muted/80 focus:border-accent"
          />
        </label>
        <label className="flex flex-col gap-1">
          <span className="font-medium">Comments to scan</span>
          <select
            value={maxComments}
            onChange={(event) => setMaxComments(Number(event.target.value))}
            className="rounded-lg border border-rule bg-surface px-3 py-3 text-base focus:border-accent"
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
          disabled={!url.trim() || state.status === 'loading'}
          className="rounded-lg bg-accent px-5 py-3 text-base font-semibold text-white hover:bg-accent-strong disabled:cursor-not-allowed disabled:opacity-50"
        >
          Scan comments
        </button>
      </form>
      <div aria-live="polite">
        {state.status === 'idle' && (
          <p className="max-w-prose text-muted">
            Paste a link to a public video. The top comments by relevance are fetched from YouTube
            and each one gets a label, a confidence and its script.
          </p>
        )}
        {state.status === 'loading' && (
          <Loading>
            Fetching up to {maxComments} comments and scoring them…{' '}
            {/* Hidden from screen readers so the live region is not re-announced every second. */}
            <span aria-hidden="true">{elapsed} s</span>
          </Loading>
        )}
        {state.status === 'error' && <ErrorNotice error={state.error} />}
      </div>
      {state.status === 'done' && (
        <div className="space-y-12">
          <VideoSummary scan={state.scan} />
          {state.scan.comments.length > 0 && <CommentTable comments={state.scan.comments} />}
        </div>
      )}
    </div>
  )
}
