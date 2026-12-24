import { Link } from 'react-router'
import type { Metrics, Prediction } from '../api/types'
import { formatScore } from '../lib/format'
import { LabelPill } from './LabelPill'
import { ScoreBar } from './ScoreBar'

function scriptNote(prediction: Prediction, metrics: Metrics | null): string {
  const f1 = (lang: 'en' | 'hi' | 'mr' | 'bn') => {
    const report = metrics?.models[metrics.primary_model]?.test.by_language[lang]
    return report ? formatScore(report.macro_f1) : null
  }
  switch (prediction.script) {
    case 'Devanagari':
      return f1('hi') && f1('mr')
        ? `Hindi and Marathi share this script. Test macro-F1 is ${f1('hi')} for Hindi and ${f1('mr')} for Marathi.`
        : 'Hindi and Marathi share this script.'
    case 'Bengali':
      return f1('bn') ? `Test macro-F1 for Bengali is ${f1('bn')}.` : 'Bengali script.'
    case 'Latin':
      return `Test macro-F1 for English is ${f1('en') ?? 'shown on the model card'}. The model has not learned Hindi or Marathi typed in English letters yet, so ignore its score for those.`
    case 'Other':
      return 'No Latin, Devanagari or Bengali letters were found, so this score is not reliable.'
  }
}

export function TextResult({
  prediction,
  threshold,
  metrics,
}: {
  prediction: Prediction
  threshold: number
  metrics: Metrics | null
}) {
  return (
    <section
      aria-label="Result"
      className="grid gap-5 rounded-xl border border-rule bg-surface p-5 sm:grid-cols-[auto_1fr] sm:items-start sm:gap-8"
    >
      <div className="flex flex-col items-start gap-2">
        <LabelPill label={prediction.label} size="lg" />
        <p className="text-sm text-muted">
          Written in <span className="font-medium text-ink">{prediction.script}</span> script
        </p>
      </div>
      <div className="space-y-4">
        {prediction.hate_probability === null ? (
          <p className="max-w-prose">
            There are no letters to judge, only emoji, numbers, punctuation or links, so the model
            did not score this text.
          </p>
        ) : (
          <ScoreBar probability={prediction.hate_probability} threshold={threshold} />
        )}
        <p className="max-w-prose text-sm text-muted">
          {prediction.hate_probability !== null && scriptNote(prediction, metrics)}{' '}
          <Link to="/model-card" className="font-medium text-accent underline underline-offset-2">
            See the model card
          </Link>
        </p>
      </div>
    </section>
  )
}
