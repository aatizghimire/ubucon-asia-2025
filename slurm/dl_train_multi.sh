#!/bin/bash
#SBATCH --job-name=dl_train_multi
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=dl_train_multi_%j.out
#SBATCH --error=dl_train_multi_%j.err
#SBATCH --ntasks=2
#SBATCH --nodes=1

set -euo pipefail

module use /opt/ohpc/pub/modulefiles
module load gnu13

export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export PIP_CACHE_DIR="$TMPDIR/pip-cache"
mkdir -p "$PIP_CACHE_DIR"

python3 -m venv "$HOME/envs/tu_dl_${SLURM_JOB_ID}"
source "$HOME/envs/tu_dl_${SLURM_JOB_ID}/bin/activate"
python -m pip install --upgrade pip wheel setuptools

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
python -m pip install --index-url "$TORCH_IDX_URL" torch torchvision torchaudio

# Optional requirements
if [[ -f "$(dirname "$0")/../requirements.txt" ]]; then
  python -m pip install -r "$(dirname "$0")/../requirements.txt"
fi

# DDP env from SLURM
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
export WORLD_SIZE=$SLURM_NTASKS
export LOCAL_RANK=${SLURM_LOCALID:-0}
export RANK=${SLURM_PROCID:-0}

echo "MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT WORLD_SIZE=$WORLD_SIZE RANK=$RANK"

# Use torchrun to launch across tasks
srun --ntasks=$SLURM_NTASKS --gres=gpu:1 --cpus-per-task=${SLURM_CPUS_PER_TASK}   torchrun --nnodes=$SLURM_JOB_NUM_NODES --nproc_per_node=1 --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT   "$(dirname "$0")/../src/train_synthetic.py"

echo "==== Completed at $(date) ===="
