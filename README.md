# DAEDALUS

**Authenticity-Grounded Internal Forensics in Large Vision-Language Models for Deepfake Detection**

<p align="center">
  <img src="assets/figures/fig3_framework.png" width="100%" alt="DAEDALUS framework">
</p>

<p align="center">
  <em>Overview of the DAEDALUS framework.</em>
</p>

## Overview

Large vision-language models (LVLMs) provide rich visual-semantic representations for image authenticity assessment. However, fine-grained forensic cues may not remain equally accessible as representations evolve across network layers.

**DAEDALUS** investigates internal forensic evidence in LVLMs and organizes authenticity-related cues across representation depth to support image deepfake detection. It considers three image categories:

- **Real** — authentic images.
- **Fully Synthetic** — images generated entirely by generative models.
- **Tampered** — images containing locally manipulated content.

## Method

DAEDALUS consists of three closely related components:

- **FERP — Forensic Evidence Reservoir Probing.** Profiles candidate-layer representations and identifies an internal representation with strong forensic utility as an evidence reservoir.
- **AAB — Authenticity Anchor Backtracking.** Uses category-level authenticity anchors to guide the identification of fine-grained evidence relevant to authenticity assessment.
- **FET — Forensic Evolution Tracing.** Traces the evolution of forensic responses across representations and aggregates complementary authenticity-related evidence.

Together, these components provide an internal-forensics pipeline that connects high-level authenticity semantics with fine-grained visual evidence.

## Repository Structure

```text
DAEDALUS/
├── assets/
│   └── figures/
│       └── fig3_framework.png       # DAEDALUS framework
├── ck/                              # Model and checkpoint files
├── model/
│   ├── daedalus.py                  # DAEDALUS detection model
│   ├── ferp.py                      # Layer-wise forensic probing
│   ├── task_lvlm.py                 # Task-adapted LVLM components
│   ├── llava/                       # LLaVA components
│   └── segment_anything/             # Segment Anything components
├── utils/
│   ├── SID_Set.py                   # SID-Set data handling
│   ├── dataset.py
│   ├── batch_sampler.py
│   └── utils.py
├── run_ferp.py                      # FERP entry point
├── run_ferp.sh                      # FERP execution script
├── train_daedalus.py                # Detector training entry point
├── run_daedalus_train.sh            # Training script
├── run_daedalus_validation.sh      # Evaluation script
├── train_task_lvlm.py               # Optional task-adaptation training
├── run_task_lvlm_adaptation.sh     # Task-adaptation script
├── merge_task_lvlm_lora.py          # LoRA weight merging utility
├── check_daedalus_runtime.sh       # Runtime configuration check
├── requirements.txt                 # Python dependencies
└── README.md
```

## Installation

The project is designed for a compatible **Linux, CUDA, and PyTorch** environment.

### 1. Clone the repository

```bash
git clone https://github.com/wangkai-tech23/DAEDALUS.git
cd DAEDALUS
```

### 2. Install dependencies

Activate a Conda environment configured for your CUDA and PyTorch versions, then install the project dependencies:

```bash
conda activate <your-environment>
pip install -r requirements.txt
```

Ensure that hardware-dependent packages, including PyTorch, CUDA extensions, and DeepSpeed, are compatible with your system.

### 3. Prepare model weights and datasets

Prepare the required model weights and datasets separately. The runtime uses:

- A task-adapted 7B LVLM checkpoint.
- A CLIP ViT-L/14 vision-tower checkpoint.
- A Segment Anything (SAM) ViT-H checkpoint.
- The SID-Set dataset in the directory layout expected by `utils/SID_Set.py`.

Configure the paths according to your local environment:

```bash
export PROJECT_ROOT="$PWD"
export CONDA_SH="/path/to/miniconda3/etc/profile.d/conda.sh"
export ENV_PATH="/path/to/conda/env"
export TASK_LVLM_PATH="/path/to/merged/task-adapted-lvlm"
export SIDSET_ROOT="/path/to/SID_Set"
export VISION_TOWER_PATH="/path/to/clip-vit-large-patch14"
export VISION_PRETRAINED_PATH="/path/to/sam_vit_h_checkpoint.pth"
export CUDA_VISIBLE_DEVICES=0
export MASTER_PORT=24999
```

## Usage

Run the following commands from the repository root.

### 1. Check the runtime environment

```bash
bash check_daedalus_runtime.sh
```

### 2. Run forensic evidence reservoir probing

```bash
bash run_ferp.sh
```

The default result is saved to:

```text
runs/FERP-SIDSet/ferp_result.json
```

For available options:

```bash
python run_ferp.py --help
```

### 3. Train DAEDALUS

```bash
bash run_daedalus_train.sh
```

### 4. Evaluate the trained model

```bash
bash run_daedalus_validation.sh
```

Make sure the dataset, pretrained weights, FERP result, and detector checkpoint paths are configured before running each stage.

### Optional: Task adaptation

The repository also provides scripts for task adaptation and LoRA weight merging:

```bash
bash run_task_lvlm_adaptation.sh
```

Configure the input and output paths in the corresponding script before running the adaptation or merging stage.

## Citation

If you find this project useful in your research, please cite the associated work:

```bibtex
@article{li2026daedalus,
  title   = {DAEDALUS: Authenticity-Grounded Internal Forensics in Large Vision-Language Models for Deepfake Detection},
  author  = {Li, Shuqi and Wang, Kai and Wang, Bailing and Sun, Zhen and Jiang, Wei and Wu, Yulei and Zhang, Hongke},
  year    = {2026}
}
```
