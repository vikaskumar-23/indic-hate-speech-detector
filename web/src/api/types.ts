// Mirrors api/app/schemas.py and the committed reports in ml/reports/.

/** 'hate' means hateful or offensive; 'no_text' means there was nothing to judge. */
export type Label = 'hate' | 'not_hate' | 'no_text'
export type Script = 'Latin' | 'Devanagari' | 'Bengali' | 'Other'
export type LanguageCode = 'en' | 'hi' | 'mr' | 'bn'

export interface Prediction {
  text: string
  label: Label
  confidence: number | null
  hate_probability: number | null
  /** The cut-off this comment was judged by; it can depend on the script. */
  threshold: number | null
  script: Script
}

export interface PredictResponse {
  results: Prediction[]
  model_version: string
  threshold: number
}

export interface ScanSummary {
  total: number
  no_text_count: number
  hate_count: number
  hate_pct: number
  by_script: Partial<Record<Script, number>>
  fetch_ms: number
  inference_ms: number
}

export interface YouTubeResponse {
  video_id: string
  title: string
  summary: ScanSummary
  comments: Prediction[]
  model_version: string
  threshold: number
  stopped_early: boolean
  cached: boolean
}

export interface BinaryReport {
  n: number
  n_hate: number
  macro_f1: number
  hate_precision: number
  hate_recall: number
  hate_f1: number
  accuracy: number
  confusion: [[number, number], [number, number]]
}

export interface TestBlock {
  overall: BinaryReport
  'overall_at_0.5': BinaryReport
  by_language: Record<LanguageCode, BinaryReport>
  by_source: Record<string, BinaryReport>
  by_script: Record<string, BinaryReport>
  excluding_near_duplicates: BinaryReport
}

export interface ModelResult {
  model: string
  kind: 'transformer' | 'tfidf' | 'published'
  data_version: 'v1' | 'v2'
  threshold: number
  val: BinaryReport
  test: TestBlock
  train_seconds?: number
}

export interface HindiFixSide {
  all: BinaryReport
  excluding_v1_near_duplicates: BinaryReport
  by_source: Record<string, BinaryReport>
}

export interface Metrics {
  primary_model: string
  label_definition: string
  threshold_rule: string
  languages: Record<LanguageCode, string>
  test_set: { data_version: string; rows: number; rows_by_language: Record<LanguageCode, number> }
  comparison: string[]
  models: Record<string, ModelResult>
  hindi_fix: {
    test_rows: number
    rows_near_duplicate_to_v1_training_text: number
    models: Record<
      string,
      { before: HindiFixSide; after: HindiFixSide; before_on_original_hindi_test: BinaryReport }
    >
  }
}

export interface LatencyStats {
  p50: number
  p95: number
}

export interface ParityVariant {
  size_mb: number
  latency_ms: { batch_1: LatencyStats; batch_64: LatencyStats }
  comments_per_second: number
  test_macro_f1: number
  test_macro_f1_by_language: Record<LanguageCode, number>
}

export interface Parity {
  model: string
  test_rows: number
  variants: Record<'pytorch_fp32' | 'onnx_fp32' | 'onnx_int8', ParityVariant>
  agreement: Record<
    string,
    { label_agreement_pct: number; max_abs_prob_diff: number; mean_abs_prob_diff: number }
  >
  hardware: { cpu: string; threads: number }
}

export interface SplitReport {
  rows_by_source: Record<string, number>
  split_totals: Record<'train' | 'val' | 'test', number>
  duplicates: Record<string, number>
  naive_split_counterfactual: {
    test_rows: number
    exact_in_train: number
    normalised_in_train: number
  }
}

export interface HindiAudit {
  v1_audit: {
    n: number
    label_errors: number
    error_rate: number
    error_rate_95ci: [number, number]
  }
  v2_audit: {
    n: number
    label_errors: number
    error_rate: number
    error_rate_95ci: [number, number]
  }
  v1_author_recheck?: {
    n: number
    disagrees_with_first_pass: number
    original_label_errors: number
    original_error_rate: number
    original_error_rate_95ci: [number, number]
  }
}

export interface LanguageSlice {
  hate_recall: number
  hate_precision: number
  normal_flagged_pct: number
  macro_f1: number
}

export interface ThresholdSensitivity {
  served_threshold_change?: {
    new_threshold: number
    test: { new: Record<'all' | LanguageCode, LanguageSlice> }
  }
}

export interface ExamplesResponse {
  results: Prediction[]
  model_version: string
  threshold: number
  note: string
}

export interface ModelCard {
  metrics: Metrics | null
  parity: Parity | null
  split_report: SplitReport | null
  hindi_audit: HindiAudit | null
  threshold_sensitivity: ThresholdSensitivity | null
}

export interface ModelChoice {
  id: string
  label: string
  version: string
  default: boolean
  loaded: boolean
}

export interface GroupScore {
  rows: number
  macro_f1: number
  hate_recall: number
  normal_flagged_pct: number
}

export interface ModelsResponse {
  models: ModelChoice[]
  /** By model version: each 8-bit model at its own threshold, on the same held-out rows. */
  scores: Record<string, { threshold: number } & Record<string, GroupScore | number>>
}
