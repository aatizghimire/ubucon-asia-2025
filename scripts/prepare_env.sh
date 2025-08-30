#!/usr/bin/env bash
set -euo pipefail
ENV_DIR="${1:-$HOME/envs/tu_dl_prebuilt}"
python3 -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
python -m pip install --upgrade pip wheel setuptools
# Default to cu126 wheels for broad compatibility
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch torchvision torchaudio
echo "Prebuilt env at $ENV_DIR"
