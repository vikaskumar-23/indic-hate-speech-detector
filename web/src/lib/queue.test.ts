import { describe, expect, it } from 'vitest'
import type { Prediction } from '../api/types'
import { linesToCheck, queueCounts, sortForReview } from './queue'

const p = (text: string, prob: number | null): Prediction => ({
  text,
  label: prob === null ? 'no_text' : prob >= 0.5 ? 'hate' : 'not_hate',
  confidence: prob,
  hate_probability: prob,
  script: 'Latin',
})

describe('review queue', () => {
  it('puts the likeliest problems first and unscored comments last', () => {
    const out = sortForReview([p('a', 0.2), p('b', null), p('c', 0.9), p('d', 0.6)])
    expect(out.map((x) => x.text)).toEqual(['c', 'd', 'a', 'b'])
  })

  it('counts each answer', () => {
    expect(queueCounts([p('a', 0.2), p('b', null), p('c', 0.9), p('d', 0.6)])).toEqual({
      hate: 2,
      not_hate: 1,
      no_text: 1,
    })
  })
})

describe('linesToCheck', () => {
  it('gives one comment per non-empty line', () => {
    expect(linesToCheck('first\n\n  second  \nthird')).toEqual({
      lines: ['first', 'second', 'third'],
      error: null,
    })
  })

  it('refuses more lines than the API accepts', () => {
    const many = Array.from({ length: 101 }, (_, i) => `line ${i}`).join('\n')
    expect(linesToCheck(many).error).toMatch(/at most 100/)
  })

  it('refuses a line longer than the API accepts', () => {
    expect(linesToCheck('x'.repeat(5001)).error).toMatch(/5,000 characters/)
  })
})
