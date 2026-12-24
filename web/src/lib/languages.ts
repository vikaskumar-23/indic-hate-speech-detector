import type { LanguageCode, Metrics } from '../api/types'

export interface LanguageRow {
  code: LanguageCode
  name: string
  f1: number
}

/** The primary model's test macro-F1 per language, best first. Languages without a
 * test slice are left out rather than shown as zero. */
export function languageRows(metrics: Metrics): LanguageRow[] {
  const primary = metrics.models[metrics.primary_model]
  if (!primary) return []
  return (Object.entries(metrics.languages) as [LanguageCode, string][])
    .flatMap(([code, name]) => {
      const f1 = primary.test.by_language[code]?.macro_f1
      return f1 === undefined ? [] : [{ code, name, f1 }]
    })
    .sort((a, b) => b.f1 - a.f1)
}
