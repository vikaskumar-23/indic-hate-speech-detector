#!/bin/bash
# v3-syn-nohx chain. Step "prep": build the arm's data. Step "final": the rule (nohx_arm.py), the
# 8-bit export of each passing model, then the unchanged go-live check on those bundles.
#   sbatch dgx/nohx.sbatch prep      sbatch dgx/nohx.sbatch final
#SBATCH --job-name=ihsd-nohx
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=job_logs/%x-%j.out
#SBATCH --error=job_logs/%x-%j.err
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/.local/bin:$PATH" HF_HUB_OFFLINE=1
if [[ "$1" == prep ]]; then
  [[ -f ml/data/processed/v3-syn-nohx/train.parquet ]] || uv run --no-sync python -m indic_hate_ml.prepare_v3 --arm v3-syn-nohx
  exit
fi
uv run --no-sync python -m indic_hate_ml.nohx_arm verdict
if [[ "$(cat ml/reports/v3/nohx_finalists.json)" != "{}" ]]; then
  uv run --no-sync python -m indic_hate_ml.nohx_arm finalize
  uv run --no-sync python -m indic_hate_ml.golive_check --finalists nohx_finalists.json --out golive_nohx.json
fi
