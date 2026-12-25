#!/bin/bash
# v3-syn2 chain, step 1: build the arm's data (pronoun_arm.py); the training jobs depend on this job.
#SBATCH --job-name=ihsd-syn2prep
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=job_logs/%x-%j.out
#SBATCH --error=job_logs/%x-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/.local/bin:$PATH" HF_HUB_OFFLINE=1
[[ -f ml/data/processed/v3-syn2/train.parquet ]] || uv run --no-sync python -m indic_hate_ml.prepare_v3 --arm v3-syn2
