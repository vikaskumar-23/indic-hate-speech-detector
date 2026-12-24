import { Link } from 'react-router'
import type { Metrics } from '../api/types'
import { formatCount, formatScore } from '../lib/format'
import { languageRows } from '../lib/languages'

/** Test macro-F1 of the primary model per language, shown next to the input so the
 * difference between languages is visible before anyone trusts a score. The served
 * 8-bit copy scores within 0.003 of these (ml/reports/parity.json). */
export function LanguageScores({ metrics }: { metrics: Metrics }) {
  const rows = languageRows(metrics)
  if (rows.length === 0) return null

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
