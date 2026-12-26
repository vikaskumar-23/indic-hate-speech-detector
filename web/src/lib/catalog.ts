// Display names for runs and data sources. Numbers never live here: they come
// from the committed reports served by /api/model-card.

const MODEL_NAMES: Record<string, string> = {
  'muril-v2': 'MuRIL v2, fine-tuned',
  'xlmr-v2': 'XLM-R v2, fine-tuned (not the v3 on the site)',
  'tfidf-v2': 'TF-IDF + logistic regression',
  'cnerg-v2': 'CNERG abusive-speech MuRIL (published, not fine-tuned here)',
  'muril-v1': 'MuRIL on the original Hindi data',
  'xlmr-v1': 'XLM-R on the original Hindi data',
  'tfidf-v1': 'TF-IDF on the original Hindi data',
}

const FAMILY_NAMES: Record<string, string> = {
  muril: 'MuRIL',
  xlmr: 'XLM-R base',
  tfidf: 'TF-IDF + logistic regression',
}

export const modelName = (run: string) => MODEL_NAMES[run] ?? run
export const familyName = (family: string) => FAMILY_NAMES[family] ?? family

export interface DataSource {
  id: string
  name: string
  language: string
  licence: string
  url: string
  positive: string
}

export const ROMAN_URDU_TOXIC =
  'https://huggingface.co/datasets/hafiz-hassaan-saeed/Roman-Urdu-Toxic-Corpus'

export const DATA_SOURCES: DataSource[] = [
  {
    id: 'mody2023_curated',
    name: 'Curated hate speech dataset (Mody et al., 2023)',
    language: 'English',
    licence:
      'CC BY 4.0 from its compilers; the terms of the 18 datasets inside it were not checked',
    url: 'https://data.mendeley.com/datasets/9sxpkmm8xn/1',
    positive: 'hateful',
  },
  {
    id: 'constraint2021',
    name: 'CONSTRAINT-2021 hostile posts (Bhardwaj et al., 2020)',
    language: 'Hindi',
    licence:
      'None named by the authors, who allow research use only; QCRI labelled this copy CC BY-NC-SA 4.0',
    url: 'https://huggingface.co/datasets/QCRI/LlamaLens-Hindi',
    positive: 'hate or offensive; fake-news-only and defamation-only posts left out',
  },
  {
    id: 'macd',
    name: 'MACD Hindi (Gupta et al., NeurIPS 2022)',
    language: 'Hindi',
    licence: 'CC BY-NC-SA 4.0',
    url: 'https://github.com/ShareChatAI/MACD',
    positive: 'abusive',
  },
  {
    id: 'mahahate_2class',
    name: 'L3Cube-MahaHate, 2-class train split (Velankar et al., 2022)',
    language: 'Marathi',
    licence: 'CC BY-NC-SA 4.0',
    url: 'https://github.com/l3cube-pune/MarathiNLP',
    positive: 'hate, offensive or profane',
  },
  {
    id: 'romim2021',
    name: 'Bengali hate speech dataset (Romim et al., 2021)',
    language: 'Bengali',
    licence: 'CC BY-NC 4.0',
    url: 'https://www.kaggle.com/datasets/naurosromim/bengali-hate-speech-dataset',
    positive: 'hate speech (crowd majority vote)',
  },
]
