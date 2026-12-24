import type { Label, Prediction, Script } from '../api/types'

export type SortOrder = 'score-desc' | 'score-asc' | 'original'

export interface CommentQuery {
  label: Label | 'all'
  script: Script | 'all'
  sort: SortOrder
}

export function selectComments(comments: Prediction[], query: CommentQuery): Prediction[] {
  const kept = comments.filter(
    (c) =>
      (query.label === 'all' || c.label === query.label) &&
      (query.script === 'all' || c.script === query.script),
  )
  if (query.sort === 'original') return kept
  const direction = query.sort === 'score-desc' ? -1 : 1
  // Comments with nothing to check have no score and always go last.
  return kept.toSorted((a, b) => {
    if (a.hate_probability === null || b.hate_probability === null) {
      return Number(a.hate_probability === null) - Number(b.hate_probability === null)
    }
    return direction * (a.hate_probability - b.hate_probability)
  })
}

export function paginate<T>(items: T[], page: number, pageSize: number) {
  const pageCount = Math.max(1, Math.ceil(items.length / pageSize))
  const current = Math.min(Math.max(1, page), pageCount)
  const start = (current - 1) * pageSize
  return { items: items.slice(start, start + pageSize), page: current, pageCount }
}
