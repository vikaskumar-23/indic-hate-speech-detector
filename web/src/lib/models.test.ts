import { describe, expect, it } from 'vitest'
import type { ModelsResponse } from '../api/types'
import { defaultScores, falseFlags, isLoading, labelOf, missedBy } from './models'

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

const choice = (id: string, version: string, isDefault: boolean, loaded: boolean) => ({
  id,
  label: id,
  version,
  default: isDefault,
  loaded,
})
const xlmr = 'e-xlmr-v3synnohx-s2-int8-2'

describe('defaultScores', () => {
  it('compares a newer default with MuRIL v2', () => {
    const models = [choice('x', xlmr, true, true), choice('m', 'muril-v2-int8-1', false, false)]
    const got = defaultScores({ ...data, models })
    expect(got?.languages[0].score.normal_flagged_pct).toBe(9.8)
    expect(got?.romanised?.normal_flagged_pct).toBe(4.9)
    expect(got?.before?.english.normal_flagged_pct).toBe(14.6)
  })

  it('has nothing to compare when MuRIL v2 is the default, and is null without scores', () => {
    const models = [choice('m', 'muril-v2-int8-1', true, true)]
    expect(defaultScores({ ...data, models })).toMatchObject({ romanised: null, before: null })
    expect(defaultScores({ models, scores: {} })).toBeNull()
  })
})

it('says how far English missed the rule', () => {
  const score = (macro_f1: number) => ({ ...group(1), macro_f1 })
  expect(missedBy(score(0.8169), score(0.8064))).toBe('0.0005')
})

it('knows when the chosen model is not loaded', () => {
  const models = [choice('x', xlmr, true, false), choice('m', 'muril-v2-int8-1', false, true)]
  expect(isLoading({ ...data, models }, 'x')).toBe(true)
  expect(isLoading({ ...data, models }, 'm')).toBe(false)
})

it('names the model that gave an answer, not the one chosen in the menu', () => {
  const models = [choice('x', xlmr, true, true), choice('m', 'muril-v2-int8-1', false, false)]
  expect(labelOf(models, 'muril-v2-int8-1')).toBe('m')
  expect(labelOf(models, xlmr)).toBe('x')
  expect(labelOf(models, 'gone')).toBe('the live model')
  expect(labelOf([], xlmr)).toBe('the live model') // the list did not load
})
