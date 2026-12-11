#!/usr/bin/env bash
set -euo pipefail

# Runtime preflight for the DAEDALUS compatibility test on AutoDL.
CONDA_SH="${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
ENV_PATH="${ENV_PATH:-/root/autodl-tmp/conda_envs/SIDA}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-${SCRIPT_DIR}}"
TASK_LVLM_PATH="${TASK_LVLM_PATH:-${PROJECT_ROOT}/ck/SIDA-7B}"
SIDSET_ROOT="${SIDSET_ROOT:-/root/autodl-tmp/SID_Set}"
VISION_TOWER_PATH="${VISION_TOWER_PATH:-/root/autodl-tmp/clip-vit-large-patch14}"
VISION_PRETRAINED_PATH="${VISION_PRETRAINED_PATH:-/root/autodl-tmp/sam_vit_h_4b8939.pth}"
CHECKPOINT="${CHECKPOINT:-${PROJECT_ROOT}/runs/DAEDALUS-SIDSet/daedalus_ckpt_final.pth}"

source "${CONDA_SH}"
conda activate "${ENV_PATH}"
cd "${PROJECT_ROOT}"

echo "============================================================"
echo "DAEDALUS runtime preflight"
echo "============================================================"
echo "Project root      : ${PROJECT_ROOT}"
echo "Conda environment : ${ENV_PATH}"
echo "Base checkpoint   : ${TASK_LVLM_PATH}"
echo "SID-Set           : ${SIDSET_ROOT}"
echo "Vision tower      : ${VISION_TOWER_PATH}"
echo "Vision checkpoint : ${VISION_PRETRAINED_PATH}"
echo "DAEDALUS checkpoint : ${CHECKPOINT}"
echo

python -V
python - <<'PY'
import torch, transformers, deepspeed, peft, numpy
print("torch       :", torch.__version__)
print("cuda        :", torch.version.cuda)
print("cuda ready  :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu         :", torch.cuda.get_device_name(0))
print("transformers:", transformers.__version__)
print("deepspeed   :", deepspeed.__version__)
print("peft        :", peft.__version__)
print("numpy       :", numpy.__version__)
PY

echo
printf '%-60s %s\n' "Path" "Status"
required_paths=(
  "${TASK_LVLM_PATH}/config.json"
  "${TASK_LVLM_PATH}/tokenizer_config.json"
  "${TASK_LVLM_PATH}/pytorch_model.bin.index.json"
  "${SIDSET_ROOT}/train/real"
  "${SIDSET_ROOT}/train/full_synthetic"
  "${SIDSET_ROOT}/train/tampered"
  "${SIDSET_ROOT}/validation/real"
  "${SIDSET_ROOT}/validation/full_synthetic"
  "${SIDSET_ROOT}/validation/tampered"
  "${VISION_PRETRAINED_PATH}"
)
for path in "${required_paths[@]}"; do
  if [[ -e "${path}" ]]; then
    printf '%-60s %s\n' "${path}" "OK"
  else
    printf '%-60s %s\n' "${path}" "MISSING"
    exit 2
  fi
done

if [[ -d "${VISION_TOWER_PATH}" ]]; then
  echo "Vision tower directory: OK"
else
  echo "WARNING: vision tower directory not found: ${VISION_TOWER_PATH}"
fi

echo
echo "[1/3] Python syntax check"
python -m py_compile \
  model/task_lvlm.py \
  model/ferp.py \
  model/daedalus.py \
  train_task_lvlm.py \
  run_ferp.py \
  train_daedalus.py \
  merge_task_lvlm_lora.py

echo "[2/3] Import check"
python - <<'PY'
from model.task_lvlm import TaskLVLMForCausalLM
from model.ferp import FERPForCausalLM, analyze_layer_feature_bank
from model.daedalus import DAEDALUSForCausalLM
from utils.SID_Set import CustomDataset, collate_fn
from utils.batch_sampler import BatchSampler
print("Core imports: OK")
PY

echo "[3/3] Existing DAEDALUS checkpoint structure"
if [[ -f "${CHECKPOINT}" ]]; then
  CHECKPOINT="${CHECKPOINT}" python - <<'PY'
import os, torch
path = os.environ["CHECKPOINT"]
ckpt = torch.load(path, map_location="cpu")
required = [
    "fusion_norm_critical", "fusion_norm_last",
    "fusion_gamma", "fusion_beta",
    "fusion_base_gate", "fusion_residual_proj",
    "fusion_residual_gate", "fusion_cls_head",
]
missing = [key for key in required if key not in ckpt]
print("Checkpoint:", path)
print("Available keys:", sorted(ckpt.keys()))
if missing:
    raise RuntimeError(f"Missing DAEDALUS keys: {missing}")
print("DAEDALUS checkpoint keys: OK")
PY
else
  echo "Checkpoint not found; skip checkpoint-key check."
  echo "Set CHECKPOINT=/path/to/fusion_head_ckpt_epoch20.pth and rerun if needed."
fi

echo
echo "Preflight completed successfully."
