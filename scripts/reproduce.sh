#!/usr/bin/env bash
# Reproduce the v1 and v2 reports (not v3: see docs/data-v3.md), safe to relaunch after any interruption: each stage skips work whose
# output already exists, and training resumes from its last checkpoint.
#
#   bash scripts/reproduce.sh                  # everything (GPU needed for training)
#   bash scripts/reproduce.sh --skip-training  # data, baselines, evaluation, export, docs
#
# CNERG_MODEL_PATH may point at a local copy of the published model (default: the Hub id).
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1 PYTHONUNBUFFERED=1
SKIP_TRAINING=${1:-}
LOG=ml/artifacts/logs
mkdir -p "$LOG"
py() { uv run python "$@"; }
stage() { echo "=== $1 $(date '+%F %T')"; }
done_run() { [ -f "ml/artifacts/predictions/$1/meta.json" ]; }

stage "verify raw data"
py -m indic_hate_ml.download

for v in v1 v2; do
  if [ ! -f "ml/data/processed/$v/test.parquet" ]; then stage "prepare $v"; py -m indic_hate_ml.prepare_data --version "$v"; fi
done

stage "hindi audit"
py -m indic_hate_ml.audit score > /dev/null

for v in v1 v2; do
  done_run "tfidf-$v" || { stage "tfidf $v"; py -m indic_hate_ml.baseline_tfidf --data "$v"; }
done

if [ "$SKIP_TRAINING" != "--skip-training" ]; then
  for spec in "muril v1" "muril v2" "xlmr v2"; do
    set -- $spec
    done_run "$1-$2" || { stage "train $1-$2"; py -m indic_hate_ml.train --model "$1" --data "$2" >> "$LOG/$1-$2.log" 2>&1; }
  done
  done_run cnerg-v2 || { stage "cnerg"; py -m indic_hate_ml.eval_cnerg --data v2 --model-path "${CNERG_MODEL_PATH:-Hate-speech-CNERG/indic-abusive-allInOne-MuRIL}"; }
fi

stage "evaluate"
py -m indic_hate_ml.evaluate

if done_run muril-v2; then
  if [ ! -f ml/reports/parity.json ] || [ ml/artifacts/predictions/muril-v2/meta.json -nt ml/reports/parity.json ]; then
    stage "export onnx"; py -m indic_hate_ml.export_onnx --run muril-v2 >> "$LOG/export.log" 2>&1
  fi
  [ -f ml/reports/quantization_experiment.json ] || { stage "quantization experiment"; py -m indic_hate_ml.quantization_experiment >> "$LOG/export.log" 2>&1; }
  [ -f ml/reports/threshold_sensitivity.json ] || { stage "threshold sensitivity"; py -m indic_hate_ml.threshold_sensitivity >> "$LOG/export.log" 2>&1; }
  stage "error analysis"; py -m indic_hate_ml.error_analysis > /dev/null
fi

stage "render results"
py scripts/render_results.py
stage "done"
