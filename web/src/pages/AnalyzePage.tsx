import { useEffect, useState } from 'react'
import { api } from '../api/client'
import type { Prediction, YouTubeResponse } from '../api/types'
import { ReviewQueue } from '../components/ReviewQueue'
import { ErrorNotice, Loading } from '../components/StatusMessages'
import { Tabs } from '../components/Tabs'
import { TextChecker } from '../components/TextChecker'
import { VideoScanner } from '../components/VideoScanner'
import { formatCount, formatSeconds } from '../lib/format'
import { ANSWER, linesToCheck } from '../lib/queue'

interface Shown {
  items: Prediction[]
  caption: string
  note?: string
  checked?: string // the text box content a text result answers
  id?: number
}

function announce(items: Prediction[]): string {
  if (items.length === 1) return `New answer: ${ANSWER[items[0].label]}.`
  const flagged = items.filter((item) => item.label === 'hate').length
  return `New answers for ${items.length} comments: ${flagged} flagged for review.`
}

function scanCaption(scan: YouTubeResponse): string {
  const s = scan.summary
  const time = scan.cached
    ? 'from a scan in the last 10 minutes'
    : `scored in ${formatSeconds(s.fetch_ms + s.inference_ms)}`
  return `“${scan.title}”: ${formatCount(s.total)} comments, ${time}. Not stored anywhere.`
}

function Explain() {
  return (
    <aside className="self-start rounded-xl border border-rule bg-surface p-5">
      <h2 className="font-semibold">What the answers mean</h2>
      <dl className="mt-3 space-y-3 text-sm">
        <div>
          <dt className="font-semibold text-hate">Flagged for review</dt>
          <dd className="text-muted">
            Likely hateful or offensive: the score reaches the mark on its bar.
          </dd>
        </div>
        <div>
          <dt className="font-semibold text-clean">Looks fine</dt>
          <dd className="text-muted">The score is below the mark.</dd>
        </div>
      </dl>
      <p className="mt-3 text-sm text-muted">
        The model has not learned Hindi or Marathi typed in English letters: ignore those scores.
      </p>
    </aside>
  )
}

export function AnalyzePage() {
  const [examples, setExamples] = useState<Shown | 'loading' | { error: unknown }>('loading')
  const [result, setResult] = useState<Shown | null>(null)
  const [busy, setBusy] = useState(false)
  const [boxText, setBoxText] = useState('')
  const [message, setMessage] = useState('')
  const show = (next: Shown) => {
    setResult({ ...next, id: (result?.id ?? 0) + 1 })
    setMessage(announce(next.items))
  }

  useEffect(() => {
    api.examples().then(
      (data) =>
        setExamples({
          items: data.results,
          caption: 'Examples written for this demo.',
        }),
      (error: unknown) => setExamples({ error }),
    )
  }, [])

  const exampleShown = typeof examples === 'object' && 'items' in examples ? examples : null
  const shown = result ?? exampleShown
  // A text answer is "previous" once the box no longer holds the text it answers.
  const outdated =
    result?.checked !== undefined && linesToCheck(boxText).lines.join('\n') !== result.checked

  return (
    <div className="space-y-8">
      <header className="max-w-3xl space-y-2">
        <h1 className="stretch-wide text-3xl leading-tight font-semibold text-balance sm:text-4xl">
          Find the comments that need a moderator
        </h1>
        <p className="text-lg text-muted">
          In English, Hindi, Marathi and Bengali. A person decides; nothing is removed.
        </p>
      </header>

      <div className="rounded-xl border border-rule bg-surface p-5 sm:p-6">
        <Tabs
          label="What to check"
          tabs={[
            {
              id: 'video',
              label: 'Scan a video',
              panel: (
                <VideoScanner
                  onBusy={setBusy}
                  onResult={(scan) =>
                    show({
                      items: scan.comments,
                      caption: scanCaption(scan),
                      note: scan.stopped_early
                        ? `Scoring stopped after the first ${formatCount(scan.summary.total)} comments because the server was busy or out of time. Scan fewer comments for a complete result.`
                        : undefined,
                    })
                  }
                />
              ),
            },
            {
              id: 'text',
              label: 'Check your own text',
              panel: (
                <TextChecker
                  onBusy={setBusy}
                  onTextChange={setBoxText}
                  onResult={(response, checked) =>
                    show({
                      items: response.results,
                      checked,
                      caption: 'Not stored anywhere.',
                    })
                  }
                />
              ),
            },
          ]}
        />
      </div>

      <div className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_20rem]">
        <div className="min-w-0 space-y-3">
          {result && exampleShown && (
            <button
              type="button"
              onClick={() => setResult(null)}
              className="text-sm font-medium text-accent underline underline-offset-2"
            >
              Show the examples
            </button>
          )}
          {shown?.note && (
            <p role="note" className="rounded-lg border border-rule bg-surface p-4">
              {shown.note}
            </p>
          )}
          <p className="sr-only" aria-live="polite">
            {message}
          </p>
          {shown && (
            <div key={shown.id ?? 0} className={shown.id ? 'fresh-answer rounded-xl' : ''}>
              <ReviewQueue
                items={shown.items}
                busy={busy}
                caption={
                  // The caption line doubles as the status line, so nothing below it moves.
                  busy
                    ? 'Scoring… these are the previous answers.'
                    : outdated
                      ? 'This answer is for your earlier text. Press Check to update it.'
                      : shown.caption
                }
              />
            </div>
          )}
          {!shown && examples === 'loading' && <Loading>Scoring the example comments…</Loading>}
          {!shown && typeof examples === 'object' && 'error' in examples && (
            <ErrorNotice error={examples.error} />
          )}
        </div>
        <Explain />
      </div>
    </div>
  )
}
