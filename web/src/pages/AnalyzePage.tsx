import { useEffect, useState } from 'react'
import { Link } from 'react-router'
import { api } from '../api/client'
import type {
  LanguageCode,
  ModelChoice,
  ModelsResponse,
  Prediction,
  YouTubeResponse,
} from '../api/types'
import { useModelCard } from '../api/useModelCard'
import { ReviewQueue } from '../components/ReviewQueue'
import { ErrorNotice, Loading } from '../components/StatusMessages'
import { Tabs } from '../components/Tabs'
import { TextChecker } from '../components/TextChecker'
import { VideoScanner } from '../components/VideoScanner'
import { formatCount, formatPercent, formatSeconds } from '../lib/format'
import { type FalseFlags, falseFlags, isLoading, labelOf } from '../lib/models'
import { ANSWER, linesToCheck } from '../lib/queue'

interface Shown {
  items: Prediction[]
  threshold: number
  version: string // the model that gave the answer, whatever is chosen now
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

function Explain({ threshold, chosen }: { threshold: number | null; chosen: FalseFlags | null }) {
  const card = useModelCard()
  const served =
    card.status === 'ready'
      ? card.data.threshold_sensitivity?.served_threshold_change?.test.new
      : undefined
  // the chosen model's own rates when the server compared it; else the served model's report
  const rows: [string, number][] | null = chosen
    ? chosen.rows
    : served
      ? LANGUAGES.map(([code, name]) => [name, served[code].normal_flagged_pct / 100])
      : null
  const romanisedLearned = chosen?.romanisedLearned ?? false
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
      {rows && (
        <div className="rounded-xl border border-rule bg-surface p-5">
          <h2 className="font-semibold">Normal comments wrongly flagged</h2>
          <ul className="mt-3 space-y-2 text-sm">
            {rows.map(([name, share]) => (
              <li key={name} className="flex justify-between gap-4">
                <span>{name}</span>
                <span className="text-muted tabular-nums">{formatPercent(share, 0)}</span>
              </li>
            ))}
          </ul>
          <p className="mt-3 text-sm text-muted">
            {romanisedLearned
              ? 'Held-out test comments, the same for every model.'
              : 'Hindi or Marathi typed in English letters is not learned yet, so ignore those scores.'}{' '}
            <Link to="/model-card" className="font-medium text-accent underline underline-offset-2">
              How good is it?
            </Link>
          </p>
        </div>
      )}
    </aside>
  )
}

/** True while an answer is awaited and the server says the chosen model is not loaded: the
 * server holds one model at a time, so another visitor's choice may have replaced it. */
function useModelLoading(waiting: boolean, id: string | undefined): boolean {
  const [loading, setLoading] = useState(false)
  useEffect(() => {
    if (!waiting || !id) return
    let current = true
    const timer = window.setInterval(() => {
      api.models().then(
        (data) => current && setLoading(isLoading(data, id)),
        () => {},
      )
    }, 3000)
    return () => {
      current = false
      window.clearInterval(timer)
      setLoading(false)
    }
  }, [waiting, id])
  return loading
}

/** Shown only when the server offers more than one model. */
function ModelPicker({
  models,
  value,
  loading,
  onChange,
}: {
  models: ModelChoice[]
  value: string
  loading: boolean
  onChange: (id: string) => void
}) {
  if (models.length < 2) return null
  return (
    <div className="flex flex-wrap items-center gap-3 text-sm">
      <label htmlFor="model-choice" className="font-medium">
        Model
      </label>
      <select
        id="model-choice"
        value={value}
        onChange={(event) => onChange(event.target.value)}
        className="rounded-lg border border-rule bg-surface px-3 py-2 focus:border-accent"
      >
        {models.map((m) => (
          <option key={m.id} value={m.id}>
            {m.label}
            {m.default ? ' (default)' : ''}
          </option>
        ))}
      </select>
      <span className="text-muted">
        <span role="status">
          {loading
            ? `Loading ${models.find((m) => m.id === value)?.label ?? 'the model'}… Answers start when it is ready, usually within a minute.`
            : 'One model is loaded at a time, so choosing another can take a minute.'}
        </span>{' '}
        <Link to="/model-card" className="font-medium text-accent underline underline-offset-2">
          Compare them
        </Link>
      </span>
    </div>
  )
}

export function AnalyzePage() {
  const [modelsData, setModelsData] = useState<ModelsResponse | null>(null)
  const models = modelsData?.models ?? []
  const [model, setModel] = useState<string | undefined>(undefined)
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
    api.models().then(
      (data) => setModelsData(data),
      () => setModelsData(null),
    )
  }, [])

  const chosen = models.find((m) => m.id === (model ?? models.find((d) => d.default)?.id))
  const modelLoading = useModelLoading(
    busy || examples === 'loading',
    models.length > 1 ? chosen?.id : undefined,
  )

  useEffect(() => {
    let current = true
    api.examples(model).then(
      (data) =>
        current &&
        setExamples({
          items: data.results,
          threshold: data.threshold,
          version: data.model_version,
          caption: `Example: ${data.results.length} comments written for this demo.`,
        }),
      (error: unknown) => current && setExamples({ error }),
    )
    return () => {
      current = false
    }
  }, [model])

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
          English, Hindi, Marathi and Bengali. Each comment gets an answer in words, likeliest
          problems first. It helps a person decide what to read; it does not remove anything.
        </p>
      </header>

      <ModelPicker
        models={models}
        value={chosen?.id ?? ''}
        loading={modelLoading}
        onChange={(id) => {
          setModel(id)
          setResult(null)
          setExamples('loading')
        }}
      />

      <div className="rounded-xl border border-rule bg-surface p-5 sm:p-6">
        <Tabs
          label="What to check"
          tabs={[
            {
              id: 'video',
              label: 'Scan a video',
              panel: (
                <VideoScanner
                  model={model}
                  onBusy={setBusy}
                  onResult={(scan) =>
                    show({
                      items: scan.comments,
                      threshold: scan.threshold,
                      version: scan.model_version,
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
                  model={model}
                  onBusy={setBusy}
                  onTextChange={setBoxText}
                  onResult={(response, checked) =>
                    show({
                      items: response.results,
                      threshold: response.threshold,
                      version: response.model_version,
                      checked,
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
          <p className="sr-only" aria-live="polite">
            {message}
          </p>
          {shown && (
            <div key={shown.id ?? 0} className={shown.id ? 'fresh-answer rounded-xl' : ''}>
              <ReviewQueue
                items={shown.items}
                threshold={shown.threshold}
                busy={busy}
                caption={
                  // The caption line doubles as the status line, so nothing below it moves.
                  busy
                    ? 'Scoring… the answers below are the previous ones.'
                    : outdated
                      ? 'Previous answer, for the text you checked before. Press Check to score what is in the box now.'
                      : `${shown.caption} Scored by ${labelOf(models, shown.version)}.`
                }
              />
            </div>
          )}
          {!shown && examples === 'loading' && <Loading>Scoring the example comments…</Loading>}
          {!shown && typeof examples === 'object' && 'error' in examples && (
            <ErrorNotice error={examples.error} />
          )}
        </div>
        <Explain
          threshold={shown?.threshold ?? null}
          chosen={
            models.length > 1 ? falseFlags(modelsData, shown?.version ?? chosen?.version) : null
          }
        />
      </div>
    </div>
  )
}
