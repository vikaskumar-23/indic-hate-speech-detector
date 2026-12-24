import { useState, type FormEvent } from 'react'
import { api } from '../api/client'
import type { Metrics, Prediction } from '../api/types'
import { useElapsedSeconds } from '../lib/useElapsedSeconds'
import { ErrorNotice, Loading } from './StatusMessages'
import { TextResult } from './TextResult'

const EXAMPLES = [
  {
    language: 'English',
    lang: 'en',
    text: 'People like you should be thrown out of this country.',
  },
  { language: 'Hindi', lang: 'hi', text: 'आज का मैच बहुत शानदार था, पूरी टीम को बधाई।' },
  { language: 'Marathi', lang: 'mr', text: 'तू एकदम मूर्ख आहेस, गप्प बस.' },
  { language: 'Bengali', lang: 'bn', text: 'এই ভিডিওটা খুব সুন্দর হয়েছে, ধন্যবাদ।' },
]

type State =
  | { status: 'idle' }
  | { status: 'loading' }
  | { status: 'done'; prediction: Prediction; threshold: number }
  | { status: 'error'; error: unknown }

export function TextAnalyzer({ metrics }: { metrics: Metrics | null }) {
  const [text, setText] = useState('')
  const [state, setState] = useState<State>({ status: 'idle' })
  const elapsed = useElapsedSeconds(state.status === 'loading')

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    if (!text.trim()) return
    setState({ status: 'loading' })
    try {
      const response = await api.predict([text])
      setState({ status: 'done', prediction: response.results[0], threshold: response.threshold })
    } catch (error) {
      setState({ status: 'error', error })
    }
  }

  return (
    <div className="space-y-6">
      <form onSubmit={submit} className="space-y-3">
        <label htmlFor="comment" className="block font-medium">
          Comment
        </label>
        <textarea
          id="comment"
          value={text}
          onChange={(event) => setText(event.target.value)}
          rows={4}
          maxLength={5000}
          placeholder="Type or paste a comment in English, Hindi, Marathi or Bengali"
          className="w-full max-w-3xl resize-y rounded-lg border border-rule bg-surface px-4 py-3 text-lg leading-relaxed placeholder:text-muted/80 focus:border-accent focus:outline-none focus-visible:outline-3 focus-visible:outline-accent"
        />
        <div className="flex max-w-3xl flex-wrap items-center gap-x-3 gap-y-2">
          <span className="text-sm text-muted">Try an example:</span>
          {EXAMPLES.map((example) => (
            <button
              key={example.language}
              type="button"
              lang={example.lang}
              onClick={() => setText(example.text)}
              className="min-h-8 rounded-full px-3 py-2 text-sm text-accent transition-colors ring-1 ring-accent/40 ring-inset hover:bg-accent-wash"
            >
              {example.language}
            </button>
          ))}
        </div>
        <button
          type="submit"
          disabled={!text.trim() || state.status === 'loading'}
          className="rounded-lg bg-accent px-5 py-3 text-base font-semibold text-on-accent hover:bg-accent-strong disabled:cursor-not-allowed disabled:opacity-50"
        >
          Check comment
        </button>
      </form>
      <div aria-live="polite">
        {state.status === 'idle' && (
          <p className="text-muted">The label, hate score and script will appear here.</p>
        )}
        {state.status === 'loading' && <Loading elapsed={elapsed}>Scoring the comment…</Loading>}
        {state.status === 'error' && <ErrorNotice error={state.error} />}
        {state.status === 'done' && (
          <TextResult prediction={state.prediction} threshold={state.threshold} metrics={metrics} />
        )}
      </div>
    </div>
  )
}
