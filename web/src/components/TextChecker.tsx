import { useState, type FormEvent } from 'react'
import { api } from '../api/client'
import type { PredictResponse } from '../api/types'
import { useElapsedSeconds } from '../lib/useElapsedSeconds'
import { linesToCheck, MAX_LINES } from '../lib/queue'
import { ErrorNotice, Loading } from './StatusMessages'

/** One answer per line: type a comment, or paste several, one per line. */
export function TextChecker({
  onResult,
  onBusy,
  onTextChange,
  model,
}: {
  onResult: (result: PredictResponse, checked: string) => void
  onBusy: (busy: boolean) => void
  onTextChange: (text: string) => void
  model?: string
}) {
  const [text, setText] = useState('')
  const [state, setState] = useState<'idle' | 'loading' | { error: unknown }>('idle')
  const elapsed = useElapsedSeconds(state === 'loading')
  const { lines, error } = linesToCheck(text)

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    if (!lines.length || error) return
    setState('loading')
    onBusy(true)
    try {
      onResult(await api.predict(lines, model), lines.join('\n'))
      setState('idle')
    } catch (failure) {
      setState({ error: failure })
    } finally {
      onBusy(false)
    }
  }

  return (
    <form onSubmit={submit} className="space-y-3">
      <label className="block">
        <span className="font-medium">Your comment</span>
        <span className="block text-sm text-muted">
          Paste several comments, one per line, to check up to {MAX_LINES} at once.
        </span>
        <textarea
          value={text}
          onChange={(event) => {
            setText(event.target.value)
            onTextChange(event.target.value)
          }}
          rows={4}
          placeholder={'tum log desh ke gaddar ho\nThis song got me through my exams'}
          className="mt-2 w-full resize-y rounded-lg border border-rule bg-surface px-4 py-3 text-lg placeholder:text-muted/70 focus:border-accent"
        />
      </label>
      <div className="flex flex-wrap items-center gap-3">
        <button
          type="submit"
          disabled={!lines.length || Boolean(error) || state === 'loading'}
          className="rounded-lg bg-accent px-5 py-3 font-semibold text-on-accent hover:bg-accent-strong disabled:cursor-not-allowed disabled:opacity-50"
        >
          {lines.length > 1 ? `Check ${lines.length} comments` : 'Check comment'}
        </button>
        {error && <p className="text-sm text-hate">{error}</p>}
      </div>
      <div aria-live="polite">
        {state === 'loading' && <Loading elapsed={elapsed}>Scoring…</Loading>}
        {typeof state === 'object' && <ErrorNotice error={state.error} />}
      </div>
    </form>
  )
}
