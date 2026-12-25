#!/bin/bash
# Last job of the chain: pick the finalists (validation only), export and score them, write the
# summary. Rerunning it redoes only what is missing.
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
# finalize_v3 reuses each finalist already done (ml/reports/v3/finalist_<model>.json)
uv run --no-sync python -m indic_hate_ml.select_next finalists
timeout 5h uv run --no-sync python -m indic_hate_ml.finalize_v3

# The go-live rule (UPDATE-2 W4) on the finished bundles, against the live one in ml/artifacts/serving
[[ -f ml/reports/v3/summary.json ]] && uv run --no-sync python -m indic_hate_ml.golive_check
