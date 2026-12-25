#!/usr/bin/env bash
# Copy finished runs (predictions + meta.json) and their logs back from the training server.
#   bash dgx/fetch_results.sh [run-name ...]      # default: every finished run (Git Bash)
# Model weights stay on the server; fetch one explicitly with scp when it is chosen for export.
set -euo pipefail
cd "$(dirname "$0")/.."
REMOTE=${DGX_HOST:-dgx}                          # your ssh alias for the server
DIR=${DGX_DIR:-resume/indic-hate-speech-detector}  # the project folder there, from your home
runs=("$@")
if [[ ${#runs[@]} -eq 0 ]]; then
  mapfile -t runs < <(ssh -o BatchMode=yes "$REMOTE" \
    "cd $DIR/ml/artifacts/predictions && ls -d */ 2>/dev/null | tr -d /" < /dev/null)
fi
for run in "${runs[@]}"; do
  mkdir -p "ml/artifacts/predictions/$run" ml/artifacts/logs
  scp -q -o BatchMode=yes "$REMOTE:$DIR/ml/artifacts/predictions/$run/*" "ml/artifacts/predictions/$run/"
  scp -q -o BatchMode=yes "$REMOTE:$DIR/ml/artifacts/logs/$run.log" ml/artifacts/logs/ 2>/dev/null || true
  echo "fetched $run"
done
