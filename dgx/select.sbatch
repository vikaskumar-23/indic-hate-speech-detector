#!/bin/bash
# Run one select_next step as its own small job in a chain, e.g. after the v3-clean runs:
#   sbatch --dependency=afterany:<jobs> dgx/select.sbatch clean-verdict
#SBATCH --job-name=ihsd-select
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=job_logs/%x-%j.out
#SBATCH --error=job_logs/%x-%j.err
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/.local/bin:$PATH" HF_HUB_OFFLINE=1
uv run --no-sync python -m indic_hate_ml.select_next "$1"
