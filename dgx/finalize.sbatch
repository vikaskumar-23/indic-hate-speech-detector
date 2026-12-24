#!/bin/bash
# Last job of the chain: pick the finalists (validation only), export and score them, write the
# summary. Skips itself if the summary exists.
#SBATCH --job-name=ihsd-final
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=job_logs/%x-%j.out
#SBATCH --error=job_logs/%x-%j.err
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/.local/bin:$PATH" HF_HUB_OFFLINE=1
[[ -f ml/reports/v3/summary.json ]] && { echo "summary exists"; exit 0; }
uv run --no-sync python -m indic_hate_ml.select_next finalists
timeout 5h uv run --no-sync python -m indic_hate_ml.finalize_v3
