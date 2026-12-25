#!/bin/bash
# Train every run listed in a run file, one per allocated GPU at a time.
#
#   sbatch --gres=gpu:1 dgx/train_grid.sbatch dgx/runs/smoke.txt
#   sbatch --gres=gpu:2 --ntasks=2 --cpus-per-task=16 --mem=128G dgx/train_grid.sbatch dgx/runs/v3.txt
#
# Each line of the run file is: <run-name> <train.py arguments...>
# A run is skipped when ml/artifacts/predictions/<run-name>/meta.json exists (finished) and
# resumes from its last checkpoint when it was interrupted. Before working, the job queues a
# follow-up of itself (afterany), so a run list longer than the 2-day limit carries on; the
# follow-up exits at once if nothing is left. NO_FOLLOW_UP=1 turns that off (chained phases, where
# a failed run is left out rather than retried, so the next phase is not held up).
# PRE_STEP=<arms|settings> runs select_next first; it writes the run list this job then reads.
# Each run is stopped after 4 hours (a normal run takes about 30 minutes), so a hung run cannot
# hold a GPU.
#SBATCH --job-name=ihsd-train
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1   # with --gres=gpu:N also pass --ntasks=N
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=job_logs/%x-%j.out
#SBATCH --error=job_logs/%x-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/.local/bin:$PATH"
RUNS_FILE="$1"
# A chained step may write its own run list first, by the rule in select_next.py (validation only).
if [[ -n "${PRE_STEP:-}" ]]; then
  # Two jobs of one phase may start together: the lock makes the second wait and then find the
  # list already written (select_next writes each file once).
  flock dgx/runs/.select.lock uv run --no-sync python -m indic_hate_ml.select_next "$PRE_STEP" \
    || echo "PRE_STEP $PRE_STEP failed"
fi
[[ -f "$RUNS_FILE" ]] || { echo "no run list $RUNS_FILE; nothing to do"; exit 0; }
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
# Models are downloaded once by dgx/setup.sh; runs never touch the network, because a stalled
# download once held two GPUs idle for an hour.
export HF_HUB_OFFLINE=1

pending() {
  while read -r name args; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    [[ -f "ml/artifacts/predictions/$name/meta.json" ]] || echo "$name $args"
  done < "$RUNS_FILE"
}

if [[ -z "$(pending)" ]]; then echo "nothing left in $RUNS_FILE"; exit 0; fi
if [[ "${NO_FOLLOW_UP:-0}" != 1 ]]; then
  sbatch --dependency=afterany:"$SLURM_JOB_ID" --gres="gpu:${SLURM_GPUS_ON_NODE:-1}" \
    --ntasks="$SLURM_NTASKS" --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --mem="${SLURM_MEM_PER_NODE}M" "$SLURM_SUBMIT_DIR/dgx/train_grid.sbatch" "$RUNS_FILE"
fi
echo "job $SLURM_JOB_ID on GPU(s) $CUDA_VISIBLE_DEVICES"

# srun reads stdin, so it gets /dev/null: otherwise it swallows the rest of the run list and
# the job stops after its first batch (found in phase A; the follow-up job carried on).
# One SLURM step per run, each with one of the job's GPUs: SLURM sets CUDA_VISIBLE_DEVICES for
# the step, so this script never sets it. With --gres=gpu:N, N runs train at once.
ngpu="${SLURM_GPUS_ON_NODE:-1}"
cpus="$SLURM_CPUS_PER_TASK"   # per task; one task per GPU
mkdir -p ml/artifacts/logs
running=0
while read -r name args; do
  # The shared-laptop GPU lock is not needed under SLURM: each run gets a throwaway lock folder,
  # named after this job so a lock left by a job that hit its time limit is never reused.
  srun --exact -n1 -c "$cpus" --gres=gpu:1 --mem=0 bash -c \
    "GPU_LOCK_DIR=\"\${TMPDIR:-/tmp}/ihsd-lock-$SLURM_JOB_ID-$name\" timeout 4h uv run --no-sync python -m indic_hate_ml.train \
     --run-name $name $args >> ml/artifacts/logs/$name.log 2>&1" < /dev/null \
    && echo "done $name" || echo "FAILED $name" &
  running=$((running + 1))
  if (( running >= ngpu )); then wait -n; running=$((running - 1)); fi
done < <(pending)
wait
