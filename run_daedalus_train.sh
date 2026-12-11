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

FERP_RESULT="${FERP_RESULT:-${DLDP_RESULT:-${PROJECT_ROOT}/runs/FERP-SIDSet/ferp_result.json}}"
# Legacy result files can still drive training/evaluation unchanged.
if [[ ! -f "${FERP_RESULT}" && -f "${PROJECT_ROOT}/runs/DLDP-SIDSet/dldp_result.json" ]]; then
  FERP_RESULT="${PROJECT_ROOT}/runs/DLDP-SIDSet/dldp_result.json"
fi
EXP_NAME="${EXP_NAME:-DAEDALUS-SIDSet}"
LAYER_ARGS=()

if [[ -f "${FERP_RESULT}" ]]; then
  LAYER_ARGS=(--ferp_result="${FERP_RESULT}")
elif [[ -n "${CRITICAL_LAYER:-}" ]]; then
  echo "[DAEDALUS] FERP result not found; using explicit critical layer ${CRITICAL_LAYER}."
  LAYER_ARGS=(--critical_layer="${CRITICAL_LAYER}")
else
  echo "ERROR: FERP result not found: ${FERP_RESULT}" >&2
  echo "Run run_ferp.sh first, or set CRITICAL_LAYER=<index> for a compatibility run." >&2
  exit 2
fi

echo "[DAEDALUS] Backbone : ${TASK_LVLM_PATH}"
echo "[DAEDALUS] Dataset  : ${SIDSET_ROOT}"
echo "[DAEDALUS] Layer cfg: ${LAYER_ARGS[*]}"
echo "[DAEDALUS] Output   : ${PROJECT_ROOT}/runs/${EXP_NAME}"

deepspeed --master_port="${MASTER_PORT}" train_daedalus.py \
  --mode="train" \
  --version="${TASK_LVLM_PATH}" \
  --dataset_dir="${SIDSET_ROOT}" \
  --val_dataset="${SIDSET_ROOT}" \
  --vision-tower="${VISION_TOWER_PATH}" \
  --vision_pretrained="${VISION_PRETRAINED_PATH}" \
  "${LAYER_ARGS[@]}" \
  --batch_size=1 \
  --workers=4 \
  --exp_name="${EXP_NAME}" \
  --epochs=20 \
  --save_interval=3 \
  --lr=0.0001 \
  --weight_decay=0.01 \
  --grad_clip=1.0 \
  --seed=2026 \
  --precision="fp16"
