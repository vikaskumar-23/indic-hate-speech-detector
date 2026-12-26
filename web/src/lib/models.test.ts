import { describe, expect, it } from 'vitest'
import type { ModelsResponse } from '../api/types'
import { defaultScores, isLoading, labelOf, readsEnglishLetters } from './models'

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
    expect(got?.before?.macroF1).toEqual([
      { name: 'English', then: 0.8, now: 0.8 },
      { name: 'Hindi or Urdu in English letters', then: 0.8, now: 0.8 },
    ])
  })

  it('has nothing to compare when MuRIL v2 is the default, and is null without scores', () => {
    const models = [choice('m', 'muril-v2-int8-1', true, true)]
    expect(defaultScores({ ...data, models })).toMatchObject({ romanised: null, before: null })
    expect(defaultScores({ models, scores: {} })).toBeNull()
  })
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

it('knows which models read Hindi typed in English letters', () => {
  expect(readsEnglishLetters(xlmr)).toBe(true)
  expect(readsEnglishLetters('muril-v2-int8-1')).toBe(false)
})
