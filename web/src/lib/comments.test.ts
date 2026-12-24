import { describe, expect, it } from 'vitest'
import type { Prediction } from '../api/types'
import { paginate, selectComments } from './comments'

const comment = (text: string, p: number, script: Prediction['script']): Prediction => ({
  text,
  label: p >= 0.5 ? 'hate' : 'not_hate',
  confidence: p >= 0.5 ? p : 1 - p,
  hate_probability: p,
  script,
})

const comments = [
  comment('a', 0.2, 'Latin'),
  comment('b', 0.9, 'Devanagari'),
  comment('c', 0.6, 'Latin'),
  comment('d', 0.1, 'Bengali'),
]

describe('selectComments', () => {
  it('keeps the original order when asked', () => {
    const out = selectComments(comments, { label: 'all', script: 'all', sort: 'original' })
    expect(out.map((c) => c.text)).toEqual(['a', 'b', 'c', 'd'])
  })

  it('sorts by hate score in both directions', () => {
    const desc = selectComments(comments, { label: 'all', script: 'all', sort: 'score-desc' })
    expect(desc.map((c) => c.text)).toEqual(['b', 'c', 'a', 'd'])
    const asc = selectComments(comments, { label: 'all', script: 'all', sort: 'score-asc' })
    expect(asc.map((c) => c.text)).toEqual(['d', 'a', 'c', 'b'])
  })

  it('filters by label and script together', () => {
    const out = selectComments(comments, { label: 'hate', script: 'Latin', sort: 'original' })
    expect(out.map((c) => c.text)).toEqual(['c'])
  })

  it('puts comments with nothing to check last in either score order', () => {
    const empty: Prediction = {
      text: '😂',
      label: 'no_text',
      confidence: null,
      hate_probability: null,
      script: 'Other',
    }
    const mixed = [empty, ...comments]
    const desc = selectComments(mixed, { label: 'all', script: 'all', sort: 'score-desc' })
    expect(desc.map((c) => c.text)).toEqual(['b', 'c', 'a', 'd', '😂'])
    const asc = selectComments(mixed, { label: 'all', script: 'all', sort: 'score-asc' })
    expect(asc.map((c) => c.text)).toEqual(['d', 'a', 'c', 'b', '😂'])
  })

  it('does not mutate the input', () => {
    selectComments(comments, { label: 'all', script: 'all', sort: 'score-desc' })
    expect(comments.map((c) => c.text)).toEqual(['a', 'b', 'c', 'd'])
  })
})

describe('paginate', () => {
  const items = Array.from({ length: 53 }, (_, i) => i)

  it('returns the requested page and the page count', () => {
    const page = paginate(items, 3, 25)
    expect(page.items).toEqual([50, 51, 52])
    expect(page.page).toBe(3)
    expect(page.pageCount).toBe(3)
  })

  it('clamps out-of-range pages', () => {
    expect(paginate(items, 9, 25).page).toBe(3)
    expect(paginate(items, 0, 25).page).toBe(1)
  })

  it('reports one empty page for no items', () => {
    expect(paginate([], 1, 25)).toEqual({ items: [], page: 1, pageCount: 1 })
  })
})
