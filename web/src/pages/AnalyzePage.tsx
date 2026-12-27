import { useEffect, useState } from 'react'
import { Link } from 'react-router'
import { api } from '../api/client'
import type { ModelChoice, ModelsResponse, Prediction, YouTubeResponse } from '../api/types'
import { ReviewQueue } from '../components/ReviewQueue'
import { ErrorNotice, Loading } from '../components/StatusMessages'
import { Tabs } from '../components/Tabs'
import { TextChecker } from '../components/TextChecker'
import { VideoScanner } from '../components/VideoScanner'
import { formatCount, formatSeconds } from '../lib/format'
import { isLoading, labelOf, readsEnglishLetters } from '../lib/models'
import { ANSWER, linesToCheck } from '../lib/queue'

interface Shown {
  items: Prediction[]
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

function scanCaption(scan: YouTubeResponse): string {
  const s = scan.summary
  const time = scan.cached
    ? 'from a scan in the last 10 minutes'
    : `scored in ${formatSeconds(s.fetch_ms + s.inference_ms)}`
  return `“${scan.title}”: ${formatCount(s.total)} comments, ${time}. Not stored anywhere.`
}

function Explain({ version }: { version: string | undefined }) {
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
      {version && !readsEnglishLetters(version) && (
        <p className="mt-3 text-sm text-muted">
          This model has not learned Hindi or Marathi typed in English letters: ignore those scores.
        </p>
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
  models: ModelChoice[] | undefined
  value: string
  loading: boolean
  onChange: (id: string) => void
}) {
  if (models && models.length < 2) return null
  return (
    <div className="flex flex-wrap items-center gap-3 text-sm">
      <label htmlFor="model-choice" className="font-medium">
        Model
      </label>
      <select
        id="model-choice"
        value={value}
        disabled={!models}
        onChange={(event) => onChange(event.target.value)}
        className="rounded-lg border border-rule bg-surface px-3 py-2 focus:border-accent"
      >
        {/* Holds the menu's place while the list loads, so the form below does not jump. */}
        {!models && <option value="">Loading models…</option>}
        {models?.map((m) => (
          <option key={m.id} value={m.id}>
            {m.label}
            {m.default ? ' (default)' : ''}
          </option>
        ))}
      </select>
      <span className="text-muted">
        <span role="status">
          {loading
            ? `Loading ${models?.find((m) => m.id === value)?.label ?? 'the model'}… usually within a minute.`
            : 'Switching can take a minute.'}
        </span>{' '}
        <Link to="/model-card" className="font-medium text-accent underline underline-offset-2">
          Compare them
        </Link>
      </span>
    </div>
  )
}

export function AnalyzePage() {
  // undefined while loading, null when the server could not answer
  const [modelsData, setModelsData] = useState<ModelsResponse | null | undefined>(undefined)
  const models = modelsData?.models ?? []
  const [model, setModel] = useState<string | undefined>(undefined)
  const [examples, setExamples] = useState<Shown | 'loading' | { error: unknown }>('loading')
  const [result, setResult] = useState<Shown | null>(null)
  // A count, because a text check can end while a video scan is still running.
  const [running, setRunning] = useState(0)
  const busy = running > 0
  const onBusy = (started: boolean) => setRunning((n) => n + (started ? 1 : -1))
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
          version: data.model_version,
          caption: 'Examples written for this demo.',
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
          In English, Hindi, Marathi and Bengali. A person decides; nothing is removed.
        </p>
      </header>

      <ModelPicker
        models={modelsData === undefined ? undefined : models}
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
                  onBusy={onBusy}
                  onResult={(scan) =>
                    show({
                      items: scan.comments,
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
                  onBusy={onBusy}
                  onTextChange={setBoxText}
                  onResult={(response, checked) =>
                    show({
                      items: response.results,
                      version: response.model_version,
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
                      : `${shown.caption} Model: ${labelOf(models, shown.version)}.`
                }
              />
            </div>
          )}
          {!shown && examples === 'loading' && (
            // As tall as the screen, so the footer is not pushed away when the answers arrive.
            <div className="min-h-screen">
              <Loading>Scoring the example comments…</Loading>
            </div>
          )}
          {!shown && typeof examples === 'object' && 'error' in examples && (
            <ErrorNotice error={examples.error} />
          )}
        </div>
        <Explain version={shown?.version ?? chosen?.version} />
      </div>
    </div>
  )
}
