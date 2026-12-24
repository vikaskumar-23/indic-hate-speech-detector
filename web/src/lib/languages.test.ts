import { describe, expect, it } from 'vitest'
import type { Metrics } from '../api/types'
import { languageRows } from './languages'

const metrics = {
  primary_model: 'muril-v2',
  languages: { en: 'English', hi: 'Hindi', mr: 'Marathi', bn: 'Bengali' },
  models: {
    'muril-v2': {
      test: {
        by_language: {
          en: { macro_f1: 0.8 },
          hi: { macro_f1: 0.7 },
          mr: { macro_f1: 0.9 },
          bn: { macro_f1: 0.85 },
        },
      },
    },
  },
} as unknown as Metrics

describe('languageRows', () => {
  it('lists every language best first with its test macro-F1', () => {
    expect(languageRows(metrics).map((r) => [r.name, r.f1])).toEqual([
      ['Marathi', 0.9],
      ['Bengali', 0.85],
      ['English', 0.8],
      ['Hindi', 0.7],
    ])
  })

  it('skips a language that has no test slice instead of failing', () => {
    const partial = structuredClone(metrics)
    delete (partial.models['muril-v2'].test.by_language as Record<string, unknown>).hi
    expect(languageRows(partial).map((r) => r.code)).toEqual(['mr', 'bn', 'en'])
  })

  it('returns nothing when the report lacks the primary model', () => {
    expect(languageRows({ ...metrics, models: {} })).toEqual([])
  })
})
