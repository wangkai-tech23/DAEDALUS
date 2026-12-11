#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-${SCRIPT_DIR}}"
CONDA_SH="${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
ENV_PATH="${ENV_PATH:-/root/autodl-tmp/conda_envs/SIDA}"
BASE_MODEL="${BASE_MODEL:-/root/autodl-tmp/LISA-7B-v1}"
DATASET_ROOT="${DATASET_ROOT:-/root/autodl-tmp/SID_Set}"
VISION_CKPT="${VISION_CKPT:-/root/autodl-tmp/sam_vit_h_4b8939.pth}"
MASTER_PORT="${MASTER_PORT:-24999}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

source "${CONDA_SH}"
conda activate "${ENV_PATH}"
cd "${PROJECT_ROOT}"

export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS_FIXED:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS_FIXED:-8}"

deepspeed --master_port="${MASTER_PORT}" train_task_lvlm.py \
  --version="${BASE_MODEL}" \
  --dataset_dir="${DATASET_ROOT}" \
  --vision_pretrained="${VISION_CKPT}" \
  --val_dataset="${DATASET_ROOT}/" \
  --batch_size=2 \
  --exp_name="TASK-LVLM-7B" \
  --epochs=10 \
  --steps_per_epoch=1000 \
  --lr=0.0001
