import { useMemo, useState, type ReactNode } from 'react'
import type { Label, Prediction, Script } from '../api/types'
import { paginate, selectComments, type CommentQuery, type SortOrder } from '../lib/comments'
import { formatCount, formatPercent } from '../lib/format'
import { LabelPill } from './LabelPill'
import { ScrollRegion } from './ScrollRegion'

const PAGE_SIZE = 25

function Select<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string
  value: T
  options: { value: T; label: string }[]
  onChange: (value: T) => void
}) {
  return (
    <label className="flex flex-col gap-1 text-sm">
      <span className="text-muted">{label}</span>
      <select
        value={value}
        onChange={(event) => onChange(event.target.value as T)}
        className="rounded-lg border border-rule bg-surface px-3 py-2 text-base text-ink focus:border-accent"
      >
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    </label>
  )
}

function PagerButton({
  onClick,
  disabled,
  children,
}: {
  onClick: () => void
  disabled: boolean
  children: ReactNode
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className="rounded-lg px-3 py-2 ring-1 ring-rule ring-inset hover:bg-wash disabled:opacity-40"
    >
      {children}
    </button>
  )
}

export function CommentTable({ comments }: { comments: Prediction[] }) {
  const [query, setQuery] = useState<CommentQuery>({
    label: 'all',
    script: 'all',
    sort: 'score-desc',
  })
  const [page, setPage] = useState(1)
  const selected = useMemo(() => selectComments(comments, query), [comments, query])
  const view = paginate(selected, page, PAGE_SIZE)
  const update = (change: Partial<CommentQuery>) => {
    setQuery((current) => ({ ...current, ...change }))
    setPage(1)
  }
  const first = (view.page - 1) * PAGE_SIZE + 1

  return (
    <section aria-labelledby="comments-heading" className="space-y-4">
      <h2 id="comments-heading" className="head-rule stretch-wide text-xl font-semibold">
        Every comment
      </h2>
      <div className="flex flex-wrap items-end gap-4">
        <Select<Label | 'all'>
          label="Label"
          value={query.label}
          onChange={(label) => update({ label })}
          options={[
            { value: 'all', label: 'All labels' },
            { value: 'hate', label: 'Hateful or offensive' },
            { value: 'not_hate', label: 'Not flagged' },
            { value: 'no_text', label: 'Nothing to check' },
          ]}
        />
        <Select<Script | 'all'>
          label="Script"
          value={query.script}
          onChange={(script) => update({ script })}
          options={[
            { value: 'all', label: 'All scripts' },
            { value: 'Latin', label: 'Latin' },
            { value: 'Devanagari', label: 'Devanagari' },
            { value: 'Bengali', label: 'Bengali' },
            { value: 'Other', label: 'Other' },
          ]}
        />
        <Select<SortOrder>
          label="Sort"
          value={query.sort}
          onChange={(sort) => update({ sort })}
          options={[
            { value: 'score-desc', label: 'Highest hate score first' },
            { value: 'score-asc', label: 'Lowest hate score first' },
            { value: 'original', label: 'YouTube order' },
          ]}
        />
        <p className="pb-2 text-sm text-muted" aria-live="polite">
          {selected.length === 0
            ? 'No comments match'
            : `Showing ${formatCount(first)}–${formatCount(first + view.items.length - 1)} of ${formatCount(selected.length)}`}
        </p>
      </div>

      {selected.length === 0 ? (
        <p className="rounded-lg border border-dashed border-rule p-6 text-muted">
          No comments match these filters. Choose “All labels” or “All scripts” to see more.
        </p>
      ) : (
        <ScrollRegion label="Scanned comments" className="rounded-xl border border-rule bg-surface">
          <table className="w-full min-w-[40rem] border-collapse text-left">
            <caption className="sr-only">Scanned comments with their labels</caption>
            <thead className="border-b border-rule text-sm text-muted">
              <tr>
                <th scope="col" className="px-4 py-3 font-medium">
                  Comment
                </th>
                <th scope="col" className="px-4 py-3 font-medium">
                  Label
                </th>
                <th scope="col" className="px-4 py-3 text-right font-medium">
                  Hate score
                </th>
                <th scope="col" className="px-4 py-3 font-medium">
                  Script
                </th>
              </tr>
            </thead>
            <tbody>
              {view.items.map((comment, index) => (
                <tr
                  key={`${view.page}-${index}`}
                  className="border-b border-rule/70 align-top transition-colors last:border-0 hover:bg-wash/60"
                >
                  <td className="max-w-xl px-4 py-3 break-words whitespace-pre-line">
                    {comment.text}
                  </td>
                  <td className="px-4 py-3">
                    <LabelPill label={comment.label} />
                  </td>
                  <td className="stretch-condensed px-4 py-3 text-right tabular-nums">
                    {comment.hate_probability === null
                      ? '–'
                      : formatPercent(comment.hate_probability, 0)}
                  </td>
                  <td className="stretch-condensed px-4 py-3 text-muted">{comment.script}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </ScrollRegion>
      )}

      {view.pageCount > 1 && (
        <nav aria-label="Pages" className="flex items-center gap-3">
          <PagerButton onClick={() => setPage(view.page - 1)} disabled={view.page === 1}>
            Previous
          </PagerButton>
          <span className="text-sm text-muted">
            Page {view.page} of {view.pageCount}
          </span>
          <PagerButton
            onClick={() => setPage(view.page + 1)}
            disabled={view.page === view.pageCount}
          >
            Next
          </PagerButton>
        </nav>
      )}
    </section>
  )
}
