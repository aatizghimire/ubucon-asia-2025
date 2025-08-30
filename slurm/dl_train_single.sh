#!/bin/bash
#SBATCH --job-name=dl_train_single
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=dl_train_%j.out
#SBATCH --error=dl_train_%j.err

set -euo pipefail

# Modules (GNU toolchain; avoid site CUDA when using pip wheels with bundled CUDA)
module use /opt/ohpc/pub/modulefiles
module load gnu13

export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export PIP_CACHE_DIR="$TMPDIR/pip-cache"
mkdir -p "$PIP_CACHE_DIR"

python3 -m venv "$HOME/envs/tu_dl_${SLURM_JOB_ID}"
source "$HOME/envs/tu_dl_${SLURM_JOB_ID}/bin/activate"
python -m pip install --upgrade pip wheel setuptools

# Map node CUDA to appropriate PyTorch wheel index (use bundled CUDA)
CUDA_VER="$(nvidia-smi | awk -F'CUDA Version: ' '/CUDA Version/ {print $2}' | awk '{print $1}' || true)"
TORCH_IDX_URL="https://download.pytorch.org/whl/cu126"
if [[ "${CUDA_VER:-}" =~ ^12\.1 ]]; then
  TORCH_IDX_URL="https://download.pytorch.org/whl/cu121"
elif [[ "${CUDA_VER:-}" =~ ^12\.4 ]]; then
  TORCH_IDX_URL="https://download.pytorch.org/whl/cu124"
elif [[ "${CUDA_VER:-}" =~ ^12\.6 ]]; then
  TORCH_IDX_URL="https://download.pytorch.org/whl/cu126"
elif [[ "${CUDA_VER:-}" =~ ^12\.(7|8|9|10) ]]; then
  TORCH_IDX_URL="https://download.pytorch.org/whl/cu126"
fi
echo "[INFO] CUDA on node: ${CUDA_VER:-unknown} -> Torch index: $TORCH_IDX_URL"

python -m pip install --index-url "$TORCH_IDX_URL" torch torchvision torchaudio

# Optional project requirements
if [[ -f "$(dirname "$0")/../requirements.txt" ]]; then
  python -m pip install -r "$(dirname "$0")/../requirements.txt"
fi

echo "==== Environment Check ===="
nvidia-smi || true
python -c "import torch; print('CUDA available:', torch.cuda.is_available(), ' torch:', torch.__version__, ' cuda:', torch.version.cuda)"

echo "==== Launch Training (synthetic) ===="
srun --ntasks=1 --cpus-per-task=${SLURM_CPUS_PER_TASK} python "$(dirname "$0")/../src/train_synthetic.py"

echo "==== Completed at $(date) ===="
# Optional cleanup
# deactivate; rm -rf "$HOME/envs/tu_dl_${SLURM_JOB_ID}"
