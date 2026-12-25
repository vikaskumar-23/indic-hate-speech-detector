import { describe, expect, it } from 'vitest'
import type { ModelsResponse } from '../api/types'
import { falseFlags } from './models'

const group = (pct: number) => ({
  rows: 10,
  macro_f1: 0.8,
  hate_recall: 0.7,
  normal_flagged_pct: pct,
})
const data: ModelsResponse = {
  models: [],
  scores: {
    'muril-v2-int8-1': { threshold: 0.58, v2_test_en: group(14.6), romanised: group(28.8) },
    'e-xlmr-v3synnohx-s2-int8-2': { threshold: 0.6, v2_test_en: group(9.8), romanised: group(4.9) },
  },
}

describe('falseFlags', () => {
  it("shows each model's own rates, romanised only once a model has learned it", () => {
    expect(falseFlags(data, 'muril-v2-int8-1')).toEqual({
      rows: [['English', 0.146]],
      romanisedLearned: false,
    })
    expect(falseFlags(data, 'e-xlmr-v3synnohx-s2-int8-2')?.rows).toEqual([
      ['English', 0.098],
      ['Hindi or Urdu in English letters', 0.049],
    ])
  })

  it('is null without a comparison for the model', () => {
    expect(falseFlags(data, 'other')).toBeNull()
    expect(falseFlags(null, 'muril-v2-int8-1')).toBeNull()
  })
})
