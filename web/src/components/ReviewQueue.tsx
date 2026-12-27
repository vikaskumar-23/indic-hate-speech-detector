import { useState } from 'react'
import type { Label, Prediction } from '../api/types'
import { formatPercent } from '../lib/format'
import { activeFilter, ANSWER, queueCounts, sortForReview } from '../lib/queue'
import { LabelPill } from './LabelPill'

const SCRIPT_WORDS: Record<Prediction['script'], string> = {
  Latin: 'English letters',
  Devanagari: 'Devanagari',
  Bengali: 'Bengali script',
  Other: 'No letters found',
}

// `flagged` comes from the answer: the score is rounded, so it can look equal to the cut-off.
function Score({
  prob,
  threshold,
  flagged,
}: {
  prob: number
  threshold: number
  flagged: boolean
}) {
  return (
    <div className="w-full">
      <div
        className="relative h-1.5 rounded-full bg-wash"
        role="img"
        aria-label={`Score ${formatPercent(prob, 0)}; flagged from ${formatPercent(threshold, 0)}`}
      >
        <div
          className={`h-full rounded-full ${flagged ? 'bg-hate' : 'bg-clean'}`}
          style={{ width: `${Math.max(prob * 100, 1)}%` }}
        />
        <div
          className="absolute -top-1 -bottom-1 w-0.5 bg-ink"
          style={{ left: `${threshold * 100}%` }}
          aria-hidden="true"
        />
      </div>
      <p className="mt-1 text-sm text-muted tabular-nums" aria-hidden="true">
        score {formatPercent(prob, 0)}
      </p>
    </div>
  )
}

/** A moderator's queue: answers in words, likeliest problems first, filter by answer. */
export function ReviewQueue({
  items,
  caption,
  busy = false,
}: {
  items: Prediction[]
  caption: string
  busy?: boolean
}) {
  const [chosen, setChosen] = useState<{ items: Prediction[]; filter: Label | 'all' }>({
    items,
    filter: 'all',
  })
  const filter = activeFilter(chosen, items)
  const setFilter = (value: Label | 'all') => setChosen({ items, filter: value })
  const counts = queueCounts(items)
  const answers = (['hate', 'not_hate', 'no_text'] as const).filter((l) => counts[l] > 0)
  const shown = sortForReview(items).filter((item) => filter === 'all' || item.label === filter)

  return (
    <section
      aria-label="Results"
      aria-busy={busy}
      className={`space-y-4 transition-opacity ${busy ? 'opacity-50' : ''}`}
    >
      <p className="text-sm text-muted">{caption}</p>
      <div className="flex flex-wrap gap-3" role="group" aria-label="Show only">
        {[...answers, 'all' as const].map((key) => (
          <button
            key={key}
            type="button"
            aria-pressed={filter === key}
            onClick={() => setFilter(filter === key && key !== 'all' ? 'all' : key)}
            className={`min-w-36 rounded-xl border bg-surface px-4 py-3 text-left transition-colors hover:border-ink/50 ${
              filter === key ? 'border-ink ring-1 ring-ink' : 'border-rule'
            }`}
          >
            {key === 'all' ? (
              <span className="text-sm text-muted">All comments</span>
            ) : (
              <LabelPill label={key} />
            )}
            <span className="mt-1 block text-2xl font-semibold tabular-nums">
              {key === 'all' ? items.length : counts[key]}
            </span>
          </button>
        ))}
      </div>
      <ul className="divide-y divide-rule border-y border-rule">
        {shown.map((item, index) => (
          <li
            key={`${index}-${item.text}`}
            className="grid gap-3 py-4 sm:grid-cols-[minmax(0,1fr)_11rem] sm:gap-6"
          >
            <div className="min-w-0">
              <p className="text-lg break-words whitespace-pre-line">{item.text}</p>
              <p className="mt-1 text-sm text-muted">{SCRIPT_WORDS[item.script]}</p>
            </div>
            <div className="space-y-2">
              <LabelPill label={item.label} />
              {item.hate_probability !== null && item.threshold !== null && (
                <Score
                  prob={item.hate_probability}
                  threshold={item.threshold}
                  flagged={item.label === 'hate'}
                />
              )}
              <span className="sr-only">
                {ANSWER[item.label]}
                {item.hate_probability !== null &&
                  `, score ${formatPercent(item.hate_probability, 0)}`}
              </span>
            </div>
          </li>
        ))}
      </ul>
    </section>
  )
}
