# TU‑HPC Ubuntu Deep Learning Demo (SLURM)

This bundle provides **ready-to-run** SLURM jobs that:
- Create an isolated **Python virtual environment** per job,
- Install **PyTorch GPU wheels** with bundled CUDA (safe for nodes reporting CUDA 12.9),
- Optionally install extra requirements,
- Train a small model (synthetic data for a fast, internet‑free demo),
- Provide a **multi‑GPU DDP** variant using `torchrun` + SLURM environment variables.

> Recommended: Use the *synthetic* training script for live demos; it avoids downloads and finishes within minutes.

## Contents
- `slurm/dl_train_single.sh` — single‑GPU job (CUDA‑agnostic, prefers cu126 wheels).
- `slurm/dl_train_multi.sh`  — multi‑GPU DDP job (NCCL backend).
- `src/train_synthetic.py`   — fast demo using synthetic data (no internet required).
- `src/train_mnist.py`       — optional MNIST example (requires internet for first run).
- `requirements.txt`         — optional extras (installed if present).
- `scripts/prepare_env.sh`   — helper to pre‑create a reusable venv (optional).
- `.gitignore`

## Quick Start
```bash
# Single GPU (recommended live demo)
sbatch slurm/dl_train_single.sh

# Multi-GPU (e.g., 2 GPUs on one node)
sbatch slurm/dl_train_multi.sh
```

Monitor:
```bash
squeue -u $USER
tail -f dl_train_<JOBID>.out
```

## Notes
- These scripts **do not** load a site CUDA module when installing PyTorch via pip, to avoid conflicts with *bundled* CUDA wheels. They only require a sufficiently new NVIDIA driver.
- If you **must** use the site CUDA (e.g., custom builds), adapt the module section accordingly.
- Adjust partition names, `--gres`, and time/memory per your cluster policy.

— Prepared for UbuCon Asia 2025: “Empowering Ubuntu Linux for Super Computing, Education, and Disaster Risk Management in Nepal”.
