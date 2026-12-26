import type { GroupScore, ModelChoice, ModelsResponse } from '../api/types'

const GROUPS: [string, string][] = [
  ['v2_test_en', 'English'],
  ['v2_test_hi', 'Hindi'],
  ['v2_test_mr', 'Marathi'],
  ['v2_test_bn', 'Bengali'],
  ['romanised', 'Hindi or Urdu in English letters'],
]

/** Whether the model was trained on Hindi typed in English letters (v3 on). */
export const readsEnglishLetters = (version: string) => !version.startsWith('muril-v2')

/** The default model's scores, and those of MuRIL v2 when another model has replaced it. */
export function defaultScores(data: ModelsResponse) {
  const model = data.models.find((m) => m.default)
  const score = model && data.scores[model.version]
  if (!model || !score) return null
  const group = (from: typeof score, key: string) => from[key] as GroupScore
  const old = Object.keys(data.scores).find((version) => !readsEnglishLetters(version))
  return {
    languages: GROUPS.filter(([key]) => key !== 'romanised').map(([key, name]) => ({
      name,
      score: group(score, key),
    })),
    romanised: readsEnglishLetters(model.version) ? group(score, 'romanised') : null,
    before:
      old && readsEnglishLetters(model.version)
        ? {
            label: 'MuRIL v2',
            english: group(data.scores[old], 'v2_test_en'),
            romanised: group(data.scores[old], 'romanised'),
            macroF1: GROUPS.filter(([key]) => key in score).map(([key, name]) => ({
              name,
              then: group(data.scores[old], key).macro_f1,
              now: group(score, key).macro_f1,
            })),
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
