import type { GroupScore, ModelsResponse } from '../api/types'

const GROUPS: [string, string][] = [
  ['v2_test_en', 'English'],
  ['v2_test_hi', 'Hindi'],
  ['v2_test_mr', 'Marathi'],
  ['v2_test_bn', 'Bengali'],
  ['romanised', 'Hindi or Urdu in English letters'],
]

export interface FalseFlags {
  rows: [string, number][] // language, share of normal test comments flagged (0-1)
  romanisedLearned: boolean
}

/** The chosen model's own false-flag rates on the shared held-out rows, or null when the server
 * has no comparison for it. Romanised text is listed only for models trained on it (v3 on). */
export function falseFlags(
  data: ModelsResponse | null,
  version: string | undefined,
): FalseFlags | null {
  const score = version ? data?.scores[version] : undefined
  if (!score || !version) return null
  const romanisedLearned = !version.startsWith('muril-v2')
  const rows = GROUPS.filter(
    ([key]) => key in score && (romanisedLearned || key !== 'romanised'),
  ).map(([key, name]): [string, number] => [
    name,
    (score[key] as GroupScore).normal_flagged_pct / 100,
  ])
  return { rows, romanisedLearned }
}
