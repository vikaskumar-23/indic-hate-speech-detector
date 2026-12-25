import type { Label, Prediction } from '../api/types'

// Limits of POST /api/predict (api/app/schemas.py).
export const MAX_LINES = 100
export const MAX_CHARS = 5000

/** The answer in words, the same everywhere on the site. */
export const ANSWER: Record<Label, string> = {
  hate: 'Flagged for review',
  not_hate: 'Looks fine',
  no_text: 'Nothing to check',
}

/** Flagged comments first, then by score (the cut-off can differ between comments, so a flagged
 * one can score lower than one that looks fine); comments with nothing to check go last. */
export function sortForReview(items: Prediction[]): Prediction[] {
  return items.toSorted(
    (a, b) =>
      Number(b.label === 'hate') - Number(a.label === 'hate') ||
      (b.hate_probability ?? -1) - (a.hate_probability ?? -1),
  )
}

export function queueCounts(items: Prediction[]): Record<Label, number> {
  const counts: Record<Label, number> = { hate: 0, not_hate: 0, no_text: 0 }
  for (const item of items) counts[item.label]++
  return counts
}

/** Each non-empty line of the text box is one comment. */
export function linesToCheck(text: string): { lines: string[]; error: string | null } {
  const lines = text
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean)
  if (lines.length > MAX_LINES) {
    return { lines, error: `Check at most ${MAX_LINES} lines at a time.` }
  }
  if (lines.some((line) => line.length > MAX_CHARS)) {
    return { lines, error: 'Each line can be at most 5,000 characters.' }
  }
  return { lines, error: null }
}

/** A filter belongs to the result it was chosen on; a new result starts from all comments. */
export function activeFilter(
  chosen: { items: Prediction[]; filter: Label | 'all' },
  items: Prediction[],
): Label | 'all' {
  return chosen.items === items ? chosen.filter : 'all'
}
