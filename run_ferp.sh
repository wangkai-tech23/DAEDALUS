#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-${SCRIPT_DIR}}"
CONDA_SH="${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
ENV_PATH="${ENV_PATH:-/root/autodl-tmp/conda_envs/SIDA}"
SIDSET_ROOT="${SIDSET_ROOT:-/root/autodl-tmp/SID_Set}"
VISION_TOWER_PATH="${VISION_TOWER_PATH:-/root/autodl-tmp/clip-vit-large-patch14}"
VISION_PRETRAINED_PATH="${VISION_PRETRAINED_PATH:-/root/autodl-tmp/sam_vit_h_4b8939.pth}"
MASTER_PORT="${MASTER_PORT:-24999}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [[ -z "${TASK_LVLM_PATH:-}" ]]; then
  if [[ -d "${PROJECT_ROOT}/ck/TASK-LVLM-7B" ]]; then
    TASK_LVLM_PATH="${PROJECT_ROOT}/ck/TASK-LVLM-7B"
  else
    TASK_LVLM_PATH="${PROJECT_ROOT}/ck/SIDA-7B"
  fi
fi

source "${CONDA_SH}"
conda activate "${ENV_PATH}"
cd "${PROJECT_ROOT}"

export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS_FIXED:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS_FIXED:-8}"

OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/runs/FERP-SIDSet}"
export OUTPUT_DIR

echo "[FERP] Backbone : ${TASK_LVLM_PATH}"
echo "[FERP] Dataset  : ${SIDSET_ROOT}"
echo "[FERP] Output   : ${OUTPUT_DIR}"

deepspeed --master_port="${MASTER_PORT}" run_ferp.py \
  --version="${TASK_LVLM_PATH}" \
  --dataset_dir="${SIDSET_ROOT}" \
  --vision-tower="${VISION_TOWER_PATH}" \
  --vision_pretrained="${VISION_PRETRAINED_PATH}" \
  --output_dir="${OUTPUT_DIR}" \
  --probe_split="train" \
  --probe_ratio=0.10 \
  --probe_seed=2026 \
  --precision="fp16" \
  --workers=4
