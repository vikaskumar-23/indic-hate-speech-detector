import type { GroupScore, ModelChoice, ModelsResponse } from '../api/types'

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

/** Written before any v3 result: no language may lose more macro-F1 than this. */
export const RULE_LIMIT = 0.01

export const missedBy = (before: GroupScore, now: GroupScore) =>
  (before.macro_f1 - now.macro_f1 - RULE_LIMIT).toFixed(4)

/** The default model's scores, and those of MuRIL v2 when another model has replaced it. */
export function defaultScores(data: ModelsResponse) {
  const model = data.models.find((m) => m.default)
  const score = model && data.scores[model.version]
  if (!model || !score) return null
  const group = (from: typeof score, key: string) => from[key] as GroupScore
  const learned = (version: string) => !version.startsWith('muril-v2')
  const old = Object.keys(data.scores).find((version) => !learned(version))
  return {
    label: model.label,
    languages: GROUPS.filter(([key]) => key !== 'romanised').map(([key, name]) => ({
      name,
      score: group(score, key),
    })),
    romanised: learned(model.version) ? group(score, 'romanised') : null,
    before:
      old && learned(model.version)
        ? {
            label: 'MuRIL v2',
            english: group(data.scores[old], 'v2_test_en'),
            romanised: group(data.scores[old], 'romanised'),
          }
        : null,
  }
}

/** The name of the model that gave an answer. The answer can arrive after another model was
 * chosen, so it is looked up by the version in the answer itself. */
export const labelOf = (models: ModelChoice[], version: string) =>
  models.find((m) => m.version === version)?.label ?? 'the live model'

/** Whether the server is still loading (or waiting to load) the chosen model. */
export const isLoading = (data: ModelsResponse, id: string) =>
  data.models.some((m) => m.id === id && !m.loaded)
