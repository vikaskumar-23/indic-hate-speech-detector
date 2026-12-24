import { useEffect, useState } from 'react'
import { Link } from 'react-router'
import { api } from '../api/client'
import type { LanguageCode, Prediction, YouTubeResponse } from '../api/types'
import { useModelCard } from '../api/useModelCard'
import { ReviewQueue } from '../components/ReviewQueue'
import { ErrorNotice, Loading } from '../components/StatusMessages'
import { Tabs } from '../components/Tabs'
import { TextChecker } from '../components/TextChecker'
import { VideoScanner } from '../components/VideoScanner'
import { formatCount, formatPercent, formatSeconds } from '../lib/format'

interface Shown {
  items: Prediction[]
  threshold: number
  caption: string
  note?: string
}

const LANGUAGES: [LanguageCode, string][] = [
  ['en', 'English'],
  ['hi', 'Hindi'],
  ['mr', 'Marathi'],
  ['bn', 'Bengali'],
]

function scanCaption(scan: YouTubeResponse): string {
  const s = scan.summary
  const time = scan.cached
    ? 'from a scan in the last 10 minutes'
    : `scored in ${formatSeconds(s.fetch_ms + s.inference_ms)}`
  return `“${scan.title}”: ${formatCount(s.total)} comments, ${time}. Not stored anywhere.`
}

function Explain({ threshold }: { threshold: number | null }) {
  const card = useModelCard()
  const served =
    card.status === 'ready'
      ? card.data.threshold_sensitivity?.served_threshold_change?.test.new
      : undefined
  return (
    <aside className="space-y-4">
      <div className="rounded-xl border border-rule bg-surface p-5">
        <h2 className="font-semibold">What the answers mean</h2>
        <dl className="mt-3 space-y-3 text-sm">
          <div>
            <dt className="font-semibold text-hate">Flagged for review</dt>
            <dd className="text-muted">
              Likely hateful or offensive
              {threshold !== null && <> (score {formatPercent(threshold, 0)} or more)</>}. A person
              should look at it.
            </dd>
          </div>
          <div>
            <dt className="font-semibold text-clean">Looks fine</dt>
            <dd className="text-muted">Below that score.</dd>
          </div>
          <div>
            <dt className="font-semibold text-muted">Nothing to check</dt>
            <dd className="text-muted">Only emoji, numbers, punctuation or links.</dd>
          </div>
        </dl>
      </div>
      {served && (
        <div className="rounded-xl border border-rule bg-surface p-5">
          <h2 className="font-semibold">Normal comments wrongly flagged</h2>
          <ul className="mt-3 space-y-1.5 text-sm">
            {LANGUAGES.map(([code, name]) => (
              <li key={code} className="flex justify-between gap-4">
                <span>{name}</span>
                <span className="text-muted tabular-nums">
                  {formatPercent(served[code].normal_flagged_pct / 100, 0)}
                </span>
              </li>
            ))}
          </ul>
          <p className="mt-3 text-sm text-muted">
            Hindi or Marathi typed in English letters is not learned yet, so ignore those scores.{' '}
            <Link to="/model-card" className="font-medium text-accent underline underline-offset-2">
              How good is it?
            </Link>
          </p>
        </div>
      )}
    </aside>
  )
}

export function AnalyzePage() {
  const [examples, setExamples] = useState<Shown | 'loading' | { error: unknown }>('loading')
  const [result, setResult] = useState<Shown | null>(null)

  useEffect(() => {
    api.examples().then(
      (data) =>
        setExamples({
          items: data.results,
          threshold: data.threshold,
          caption: `Example: ${data.results.length} comments written for this demo, scored by the live model.`,
        }),
      (error: unknown) => setExamples({ error }),
    )
  }, [])

  const exampleShown = typeof examples === 'object' && 'items' in examples ? examples : null
  const shown = result ?? exampleShown

  return (
    <div className="space-y-8">
      <header className="max-w-3xl space-y-2">
        <h1 className="stretch-wide text-3xl leading-tight font-semibold text-balance sm:text-4xl">
          Find the comments that need a moderator
        </h1>
        <p className="text-lg text-muted">
          English, Hindi, Marathi and Bengali. Each comment gets an answer in words, likeliest
          problems first. It helps a person decide what to read; it does not remove anything.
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
                  onResult={(scan) =>
                    setResult({
                      items: scan.comments,
                      threshold: scan.threshold,
                      caption: scanCaption(scan),
                      note: scan.stopped_early
                        ? `Scoring stopped after the first ${formatCount(scan.summary.total)} comments to stay within the server's time limit. Scan fewer comments for a complete result.`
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
                  onResult={(response) =>
                    setResult({
                      items: response.results,
                      threshold: response.threshold,
                      caption:
                        response.results.length === 1
                          ? 'Your comment, scored just now. Not stored anywhere.'
                          : `Your ${response.results.length} comments, scored just now. Not stored anywhere.`,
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
              Show the example comments again
            </button>
          )}
          {shown?.note && (
            <p role="note" className="rounded-lg border border-rule bg-surface p-4">
              {shown.note}
            </p>
          )}
          {shown && (
            <ReviewQueue items={shown.items} threshold={shown.threshold} caption={shown.caption} />
          )}
          {!shown && examples === 'loading' && <Loading>Scoring the example comments…</Loading>}
          {!shown && typeof examples === 'object' && 'error' in examples && (
            <ErrorNotice error={examples.error} />
          )}
        </div>
        <Explain threshold={shown?.threshold ?? null} />
      </div>
    </div>
  )
}
