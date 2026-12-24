import type { LanguageCode, Metrics } from '../api/types'

export interface LanguageRow {
  code: LanguageCode
  name: string
  f1: number
}

/** The deployed model's test macro-F1 per language, best first. */
export function languageRows(metrics: Metrics): LanguageRow[] {
  const primary = metrics.models[metrics.primary_model]
  if (!primary) return []
  return (Object.entries(metrics.languages) as [LanguageCode, string][])
    .map(([code, name]) => ({ code, name, f1: primary.test.by_language[code].macro_f1 }))
    .sort((a, b) => b.f1 - a.f1)
}
