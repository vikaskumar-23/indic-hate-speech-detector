#!/usr/bin/env bash
# One-time setup on the training server (login node; light work only).
# Installs uv for this user if missing, then the training environment from the pinned lockfile.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync --frozen --package indic-hate-ml --extra train  # jobs run with --no-sync, so sync here after every code copy
uv run python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"
# Download the base models once (plain HTTP: the default transfer once stalled for an hour).
HF_HUB_DISABLE_XET=1 uv run --no-sync python -c "
from huggingface_hub import snapshot_download
for repo in ('google/muril-base-cased', 'FacebookAI/xlm-roberta-base'):
    print(snapshot_download(repo, allow_patterns=['*.json', '*.txt', '*.model', 'model.safetensors']))"
