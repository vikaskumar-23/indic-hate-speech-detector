import { Link } from 'react-router'
import type { LanguageCode, Metrics } from '../api/types'
import { formatCount, formatScore } from '../lib/format'

/** Test macro-F1 of the deployed model per language, shown next to the input so the
 * difference between languages is visible before anyone trusts a score. */
export function LanguageScores({ metrics }: { metrics: Metrics }) {
  const primary = metrics.models[metrics.primary_model]
  if (!primary) return null
  const rows = (Object.entries(metrics.languages) as [LanguageCode, string][])
    .map(([code, name]) => ({ code, name, f1: primary.test.by_language[code].macro_f1 }))
    .sort((a, b) => b.f1 - a.f1)

  return (
    <aside aria-labelledby="language-scores" className="head-rule max-w-sm">
      <h2 id="language-scores" className="font-medium">
        How well it does per language
      </h2>
      <p className="mt-1 text-sm text-muted">
        Test macro-F1 on {formatCount(metrics.test_set.rows)} held-out comments
      </p>
      <ul className="mt-4 space-y-3">
        {rows.map((row) => (
          <li key={row.code}>
            <div className="flex items-baseline justify-between text-sm">
              <span>{row.name}</span>
              <span className="font-medium tabular-nums">{formatScore(row.f1)}</span>
            </div>
            <div className="mt-1 h-1.5 rounded-full bg-wash" aria-hidden="true">
              <div
                className="h-full rounded-full bg-ink/70"
                style={{ width: `${row.f1 * 100}%` }}
              />
            </div>
          </li>
        ))}
      </ul>
      <Link
        to="/model-card"
        className="mt-4 inline-block text-sm font-medium text-accent underline underline-offset-2"
      >
        Baselines and limits on the model card
      </Link>
    </aside>
  )
}
