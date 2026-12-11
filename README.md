# DAEDALUS

**DAEDALUS: Authenticity-Grounded Internal Forensics in Large Vision-Language Models for Deepfake Detection**

This repository is a **minimal, name-aligned release of the earlier DAEDALUS implementation**.
Module names follow the revised paper: **FERP** (Forensic Evidence Reservoir
Probing), **AAB** (Authenticity Anchor Backtracking), and **FET** (Forensic
Evolution Tracing). The numerical implementation and pretrained/head checkpoint
formats were intentionally retained from the earlier DLDP/SAEM/REDI code.

> **Implementation scope.** This name-adapted release does **not** implement
> the new paper's explicit AAB category-anchor backtracking matrices, FET
> multi-layer evidence-transition matrices, or full AGFE aggregation equations.
> `forward_aab` and `forward_fet` call the unchanged legacy SAEM and REDI
> computations, respectively. Do not treat this archive as an exact
> reproduction of every formula in the revised IEEE TIP manuscript.

## Repository structure

```text
DAEDALUS-main/
├── model/
│   ├── daedalus.py             # AAB/FET-labelled legacy head; checkpoint-compatible
│   ├── ferp.py                 # FERP-labelled original layer probing
│   ├── task_lvlm.py            # Task-adapted LVLM
│   ├── llava/                  # Preserved, unmodified
│   └── segment_anything/       # Preserved, unmodified
├── utils/                      # Preserved, unmodified
├── ck/                         # Place pretrained/merged model files here (not bundled)
├── run_ferp.py                 # FERP probe entry point
├── run_ferp.sh                 # Default FERP run
├── train_daedalus.py          # DAEDALUS head training/evaluation
├── run_daedalus_train.sh
├── run_daedalus_validation.sh
├── train_task_lvlm.py         # Optional task-adaptation stage
├── run_task_lvlm_adaptation.sh
├── merge_task_lvlm_lora.py
├── check_daedalus_runtime.sh
└── requirements.txt
```

## Setup

Install `requirements.txt` in a compatible Linux/CUDA/PyTorch environment,
with the hardware-dependent CUDA and DeepSpeed build matched to your GPU.
The original runtime uses a single GPU, a frozen task-adapted 7B LVLM, and an
external CLIP vision tower and SAM checkpoint.

**Not bundled:** model weights, datasets, vision-tower weights, SAM weights,
training logs and checkpoints. Obtain these separately and set the following
variables according to your own directory layout:

```bash
export PROJECT_ROOT="$PWD"
export CONDA_SH=/path/to/miniconda3/etc/profile.d/conda.sh
export ENV_PATH=/path/to/conda/env
export TASK_LVLM_PATH=/path/to/merged/task-adapted-lvlm
export SIDSET_ROOT=/path/to/SID_Set
export VISION_TOWER_PATH=/path/to/clip-vit-large-patch14
export VISION_PRETRAINED_PATH=/path/to/sam_vit_h_checkpoint.pth
export CUDA_VISIBLE_DEVICES=0
export MASTER_PORT=24999
```

The shell scripts contain the original AutoDL fallback paths. Setting the
environment variables above overrides them without editing code.

## Run

From the root of this repository:

```bash
# Optional preflight: requires model weights, data, and packages to be installed.
bash check_daedalus_runtime.sh

# 1. Compute layer-wise forensic utility on a deterministic 10% training subset.
bash run_ferp.sh
# Default output: runs/FERP-SIDSet/ferp_result.json

# 2. Train the lightweight DAEDALUS head (20 epochs by default).
bash run_daedalus_train.sh

# 3. Evaluate using a trained head checkpoint.
bash run_daedalus_validation.sh
```

The probe retains the old metric computation, aggregation weights,
randomized subset procedure and candidate-layer defaults. As in the earlier
implementation, **the final layer remains eligible unless explicitly excluded**.
Pass `--exclude_final_layer` to `run_ferp.py` when selecting only internal
reservoir candidates, as specified in the revised paper.

The included probe and evaluation entry points operate on the original
**three-category SID-Set** layout (Real, Fully Synthetic, Tampered). There is
**no implemented CocoGlide-specific loader or binary evaluation script** in
this legacy code release. The paper's dataset-adaptive CocoGlide experiment
cannot be reproduced directly from this archive.

## Backward compatibility

- New files and public commands use `ferp` instead of `dldp`.
- `train_daedalus.py` accepts **both** `--ferp_result` and `--dldp_result`.
- The main training/evaluation scripts accept `DLDP_RESULT` as an old environment-variable alias and fall back to
  `runs/DLDP-SIDSet/dldp_result.json` when the new FERP path is absent.
- `run_ferp.py` accepts both `--ferp_w_*` and previous `--ldv_w_*` weight
  flags. Defaults are unchanged (0.40/0.30/0.15/0.05/0.10).
- The probe report retains legacy `ldv_score` alongside `reservoir_utility`
  and exports both `ldv_weights` and `ferp_weights`.
- The detector retains historical `fusion_*` parameter names and checkpoint
  dictionaries. Both old (`forward_saem`, `forward_redi`) and new
  (`forward_aab`, `forward_fet`) method names remain callable.
- Old `saem_gate`/`h_saem` and `redi_gate`/`h_redi` output fields remain
  available alongside the new names. Existing classifier and training
  parameters, tensor operations, and computation order are unchanged.

Historical checkpoints may depend on the original backbone and specific
critical-layer index. A head checkpoint should be loaded with the same
adapted backbone and selected layer used in its original training.

## Attribution and licensing

The bundled `model/llava`, `model/segment_anything`, and `utils` trees were
preserved byte-for-byte from the uploaded project. Their respective upstream
licenses and attribution requirements should be reviewed before public
redistribution. This archive does not invent or apply a software license.
