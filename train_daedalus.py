"""Train or evaluate DAEDALUS on a frozen detection-adapted TASK-LVLM.

The script consumes the critical layer selected by FERP, extracts the critical
and final FDRs online, and optimizes the original AAB/FET-labelled
legacy head computations and three-class classifier.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from functools import partial
from typing import Dict, Iterable, Optional, Tuple

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import deepspeed
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import tqdm
import transformers
from torch.utils.tensorboard import SummaryWriter

from model.daedalus import DAEDALUSForCausalLM
from model.llava import conversation as conversation_lib
from utils.SID_Set import CustomDataset, collate_fn
from utils.batch_sampler import BatchSampler
from utils.utils import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    dict_to_cuda,
)


CLASS_NAMES = ("Real", "Fully Synthetic", "Tampered")
DAEDALUS_COMPONENTS = (
    "fusion_norm_critical",
    "fusion_norm_last",
    "fusion_gamma",
    "fusion_beta",
    "fusion_base_gate",
    "fusion_residual_proj",
    "fusion_residual_gate",
    "fusion_cls_head",
)


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or evaluate DAEDALUS on a frozen TASK-LVLM backbone."
    )
    parser.add_argument("--local_rank", default=0, type=int)
    parser.add_argument(
        "--mode", choices=("train", "evaluate"), required=True
    )

    parser.add_argument("--version", required=True, type=str)
    parser.add_argument("--dataset_dir", default="./dataset", type=str)
    parser.add_argument("--val_dataset", default="./dataset", type=str)
    parser.add_argument("--log_base_dir", default="./runs", type=str)
    parser.add_argument("--exp_name", default="DAEDALUS-SIDSet", type=str)

    parser.add_argument("--precision", default="fp16", choices=("fp32", "bf16", "fp16"))
    parser.add_argument("--image_size", default=1024, type=int)
    parser.add_argument("--model_max_length", default=512, type=int)
    parser.add_argument(
        "--vision-tower",
        default="/root/autodl-tmp/clip-vit-large-patch14",
        type=str,
    )
    parser.add_argument(
        "--vision_pretrained",
        default="PATH_TO_SAM_ViT-H",
        type=str,
    )
    parser.add_argument("--out_dim", default=256, type=int)
    parser.add_argument("--use_mm_start_end", action="store_true", default=True)
    parser.add_argument("--train_mask_decoder", action="store_true", default=True)
    parser.add_argument(
        "--conv_type",
        default="llava_v1",
        choices=("llava_v1", "llava_llama_2"),
    )

    # These values reproduce the TASK-LVLM checkpoint construction interface.
    parser.add_argument("--ce_loss_weight", default=1.0, type=float)
    parser.add_argument("--dice_loss_weight", default=1.0, type=float)
    parser.add_argument("--bce_loss_weight", default=1.0, type=float)
    parser.add_argument("--cls_loss_weight", default=1.0, type=float)
    parser.add_argument("--mask_loss_weight", default=1.0, type=float)

    parser.add_argument(
        "--ferp_result", "--dldp_result", dest="ferp_result",
        default="",
        type=str,
        help="Path to ferp_result.json produced by run_ferp.py (legacy DLDP files supported).",
    )
    parser.add_argument(
        "--critical_layer",
        default=None,
        type=int,
        help="Manual critical-layer override for compatibility or ablations.",
    )

    parser.add_argument("--batch_size", default=1, type=int)
    parser.add_argument("--val_batch_size", default=1, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument(
        "--max_train_batches",
        default=0,
        type=int,
        help="Optional smoke-test limit per epoch; 0 processes the full training split.",
    )
    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--weight_decay", default=0.01, type=float)
    parser.add_argument("--grad_clip", default=1.0, type=float)
    parser.add_argument("--save_interval", default=3, type=int)
    parser.add_argument("--seed", default=2026, type=int)

    parser.add_argument(
        "--checkpoint",
        default="",
        type=str,
        help="Checkpoint loaded for evaluation or resumed training.",
    )
    parser.add_argument(
        "--checkpoint_name",
        default="daedalus_ckpt_final.pth",
        type=str,
    )

    parser.add_argument(
        "--val_perturbation",
        default="none",
        choices=("none", "jpeg", "resize", "gaussian_noise", "gaussian_blur"),
    )
    parser.add_argument("--val_perturbation_value", default=0.0, type=float)
    parser.add_argument("--val_perturbation_seed", default=2026, type=int)

    return parser.parse_args(list(argv))


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_torch_dtype(precision: str) -> torch.dtype:
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return torch.float32


def resolve_critical_layer(args: argparse.Namespace) -> Tuple[int, Optional[Dict]]:
    """Resolve the critical layer from FERP output or an explicit override."""
    ferp_metadata = None
    ferp_layer = None

    if args.ferp_result:
        if not os.path.isfile(args.ferp_result):
            raise FileNotFoundError(
                f"FERP result not found: {args.ferp_result}"
            )
        with open(args.ferp_result, "r", encoding="utf-8") as file:
            ferp_metadata = json.load(file)
        if "critical_layer" not in ferp_metadata:
            raise KeyError(
                f"Missing 'critical_layer' in {args.ferp_result}"
            )
        ferp_layer = int(ferp_metadata["critical_layer"])

    if args.critical_layer is not None and ferp_layer is not None:
        if int(args.critical_layer) != ferp_layer:
            raise ValueError(
                "The manual critical layer does not match the FERP result: "
                f"manual={args.critical_layer}, FERP={ferp_layer}."
            )

    if ferp_layer is not None:
        return ferp_layer, ferp_metadata
    if args.critical_layer is not None:
        return int(args.critical_layer), None

    raise ValueError(
        "Provide --ferp_result or --critical_layer to configure DAEDALUS."
    )


def build_tokenizer(args: argparse.Namespace):
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.version,
        cache_dir=None,
        model_max_length=args.model_max_length,
        padding_side="right",
        use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token
    tokenizer.add_tokens("[CLS]")
    tokenizer.add_tokens("[SEG]")

    args.cls_token_idx = tokenizer(
        "[CLS]", add_special_tokens=False
    ).input_ids[0]
    args.seg_token_idx = tokenizer(
        "[SEG]", add_special_tokens=False
    ).input_ids[0]

    if args.use_mm_start_end:
        tokenizer.add_tokens(
            [DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN],
            special_tokens=True,
        )
    return tokenizer


def build_model(
    args: argparse.Namespace,
    tokenizer,
    critical_layer: int,
) -> DAEDALUSForCausalLM:
    model_args = {
        "train_mask_decoder": args.train_mask_decoder,
        "out_dim": args.out_dim,
        "cls_loss_weight": args.cls_loss_weight,
        "mask_loss_weight": args.mask_loss_weight,
        "ce_loss_weight": args.ce_loss_weight,
        "dice_loss_weight": args.dice_loss_weight,
        "bce_loss_weight": args.bce_loss_weight,
        "cls_token_idx": args.cls_token_idx,
        "seg_token_idx": args.seg_token_idx,
        "vision_pretrained": args.vision_pretrained,
        "vision_tower": args.vision_tower,
        "use_mm_start_end": args.use_mm_start_end,
        "critical_layer": critical_layer,
    }

    # DAEDALUS adds trainable modules that are not stored in the TASK-LVLM
    # checkpoint. For from-scratch DAEDALUS training, initialize those modules
    # on real CPU tensors instead of the low-memory/meta-device loading path.
    # This avoids undefined or non-finite values in newly added parameters on
    # older Transformers/Accelerate combinations.
    low_cpu_mem_usage = not (args.mode == "train" and not args.checkpoint)
    model = DAEDALUSForCausalLM.from_pretrained(
        args.version,
        torch_dtype=get_torch_dtype(args.precision),
        low_cpu_mem_usage=low_cpu_mem_usage,
        **model_args,
    )
    if args.local_rank == 0:
        print(
            f"[DAEDALUS] low_cpu_mem_usage={low_cpu_mem_usage} "
            f"(mode={args.mode}, resume={bool(args.checkpoint)})"
        )
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.resize_token_embeddings(len(tokenizer))

    # The merged TASK-LVLM may omit the external vision-tower weights.
    model.get_model().initialize_vision_modules(model.get_model().config)
    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(
        dtype=get_torch_dtype(args.precision),
        device=args.local_rank,
    )

    return model.cuda(args.local_rank)


def cast_input_precision(
    input_dict: Dict,
    precision: str,
) -> Dict:
    input_dict = dict_to_cuda(input_dict)
    if precision == "fp16":
        input_dict["images"] = input_dict["images"].half()
        input_dict["images_clip"] = input_dict["images_clip"].half()
    elif precision == "bf16":
        input_dict["images"] = input_dict["images"].bfloat16()
        input_dict["images_clip"] = input_dict["images_clip"].bfloat16()
    else:
        input_dict["images"] = input_dict["images"].float()
        input_dict["images_clip"] = input_dict["images_clip"].float()
    return input_dict


def get_daedalus_host(model: DAEDALUSForCausalLM):
    """Return the module that owns the AAB/FET-labelled head parameters."""
    host = model.get_model()
    missing = [name for name in DAEDALUS_COMPONENTS if not hasattr(host, name)]
    if missing:
        raise AttributeError(
            f"DAEDALUS modules are incomplete; missing: {missing}"
        )
    return host


def _tensor_summary(tensor: torch.Tensor) -> str:
    """Compact finite-value diagnostic used by the training sanity checks."""
    detached = tensor.detach().float()
    finite = torch.isfinite(detached)
    if finite.any():
        finite_values = detached[finite]
        absmax = float(finite_values.abs().max().item())
        mean = float(finite_values.mean().item())
    else:
        absmax = float("nan")
        mean = float("nan")
    return (
        f"shape={tuple(tensor.shape)} dtype={tensor.dtype} "
        f"finite={bool(finite.all().item())} absmax={absmax:.6g} mean={mean:.6g}"
    )


def ensure_finite_daedalus_parameters(host) -> None:
    """Repair only invalid normalization/gate parameters and reject bad weights.

    The historical fusion training code contained the same LayerNorm safeguard.
    Keeping it here makes the refactored training path numerically robust without
    changing any finite parameter values.
    """
    for name, layer_norm in (
        ("fusion_norm_critical", host.fusion_norm_critical),
        ("fusion_norm_last", host.fusion_norm_last),
    ):
        bad_weight = not torch.isfinite(layer_norm.weight).all().item()
        bad_bias = not torch.isfinite(layer_norm.bias).all().item()
        if bad_weight or bad_bias:
            print(f"[WARN] {name} contains non-finite values; resetting LayerNorm.")
            with torch.no_grad():
                nn.init.ones_(layer_norm.weight)
                nn.init.zeros_(layer_norm.bias)

    with torch.no_grad():
        if not torch.isfinite(host.fusion_base_gate).all().item():
            print("[WARN] fusion_base_gate is non-finite; resetting to 0.")
            host.fusion_base_gate.zero_()
        if not torch.isfinite(host.fusion_residual_gate).all().item():
            print("[WARN] fusion_residual_gate is non-finite; resetting to -2.")
            host.fusion_residual_gate.fill_(-2.0)

    # Linear layers should always be finite after construction. Do not silently
    # overwrite them because that would change the experiment initialization.
    bad_parameters = []
    for name, parameter in host.named_parameters():
        if name.startswith("fusion_") and not torch.isfinite(parameter).all().item():
            bad_parameters.append(name)
    if bad_parameters:
        raise RuntimeError(
            "Non-finite DAEDALUS parameters remain after the safe repair: "
            + ", ".join(bad_parameters)
        )


def print_daedalus_parameter_summary(host) -> None:
    """Print trainable-head statistics once before optimization starts."""
    print("\n[DAEDALUS] Trainable-head parameter sanity check:")
    for name, parameter in host.named_parameters():
        if name.startswith("fusion_"):
            print(f"  {name}: {_tensor_summary(parameter)}")


def configure_trainable_parameters(
    model: DAEDALUSForCausalLM,
) -> Tuple[list[torch.nn.Parameter], object]:
    """Freeze TASK-LVLM and expose only AAB/FET-labelled legacy head parameters."""
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    host = get_daedalus_host(model)
    modules = (
        host.fusion_norm_critical,
        host.fusion_norm_last,
        host.fusion_gamma,
        host.fusion_beta,
        host.fusion_residual_proj,
        host.fusion_cls_head,
    )

    trainable_parameters = []
    for module in modules:
        module.float()
        module.train()
        for parameter in module.parameters():
            parameter.requires_grad = True
            trainable_parameters.append(parameter)

    host.fusion_base_gate.requires_grad = True
    host.fusion_residual_gate.requires_grad = True
    trainable_parameters.extend(
        [host.fusion_base_gate, host.fusion_residual_gate]
    )

    return trainable_parameters, host


def set_daedalus_eval(model: DAEDALUSForCausalLM) -> object:
    model.eval()
    host = get_daedalus_host(model)
    modules = (
        host.fusion_norm_critical,
        host.fusion_norm_last,
        host.fusion_gamma,
        host.fusion_beta,
        host.fusion_residual_proj,
        host.fusion_cls_head,
    )
    for module in modules:
        module.float()
        module.eval()
    return host


def checkpoint_payload(
    host,
    args: argparse.Namespace,
    critical_layer: int,
    epoch: int,
    average_loss: float,
    accuracy: float,
) -> Dict:
    """Serialize only the lightweight DAEDALUS parameters and metadata."""
    return {
        "method": "DAEDALUS",
        "base_model": args.version,
        "critical_layer": critical_layer,
        "dldp_result": args.ferp_result,  # Historical metadata key.
        "ferp_result": args.ferp_result,
        "epoch": epoch,
        "average_loss": average_loss,
        "accuracy": accuracy,
        # Keep the established component keys for checkpoint compatibility.
        "fusion_norm_critical": host.fusion_norm_critical.state_dict(),
        "fusion_norm_last": host.fusion_norm_last.state_dict(),
        "fusion_gamma": host.fusion_gamma.state_dict(),
        "fusion_beta": host.fusion_beta.state_dict(),
        "fusion_base_gate": host.fusion_base_gate.detach().cpu(),
        "fusion_residual_proj": host.fusion_residual_proj.state_dict(),
        "fusion_residual_gate": host.fusion_residual_gate.detach().cpu(),
        "fusion_cls_head": host.fusion_cls_head.state_dict(),
    }


def load_daedalus_checkpoint(
    checkpoint_path: str,
    host,
    critical_layer: Optional[int] = None,
) -> Dict:
    """Load either a new DAEDALUS checkpoint or an existing fusion checkpoint."""
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"DAEDALUS checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    required = (
        "fusion_norm_critical",
        "fusion_norm_last",
        "fusion_gamma",
        "fusion_beta",
        "fusion_base_gate",
        "fusion_residual_proj",
        "fusion_residual_gate",
        "fusion_cls_head",
    )
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise KeyError(
            f"Invalid DAEDALUS checkpoint; missing keys: {missing}"
        )

    if critical_layer is not None and "critical_layer" in checkpoint:
        checkpoint_layer = int(checkpoint["critical_layer"])
        if checkpoint_layer != int(critical_layer):
            raise ValueError(
                "Checkpoint critical layer does not match the current "
                f"configuration: checkpoint={checkpoint_layer}, "
                f"current={critical_layer}."
            )

    host.fusion_norm_critical.load_state_dict(
        checkpoint["fusion_norm_critical"], strict=True
    )
    host.fusion_norm_last.load_state_dict(
        checkpoint["fusion_norm_last"], strict=True
    )
    host.fusion_gamma.load_state_dict(
        checkpoint["fusion_gamma"], strict=True
    )
    host.fusion_beta.load_state_dict(
        checkpoint["fusion_beta"], strict=True
    )
    host.fusion_residual_proj.load_state_dict(
        checkpoint["fusion_residual_proj"], strict=True
    )
    host.fusion_cls_head.load_state_dict(
        checkpoint["fusion_cls_head"], strict=True
    )

    with torch.no_grad():
        host.fusion_base_gate.copy_(
            checkpoint["fusion_base_gate"].to(
                device=host.fusion_base_gate.device,
                dtype=host.fusion_base_gate.dtype,
            )
        )
        host.fusion_residual_gate.copy_(
            checkpoint["fusion_residual_gate"].to(
                device=host.fusion_residual_gate.device,
                dtype=host.fusion_residual_gate.dtype,
            )
        )

    return checkpoint


def build_data_loader(
    args: argparse.Namespace,
    tokenizer,
    split: str,
):
    root = args.dataset_dir if split == "train" else args.val_dataset
    dataset = CustomDataset(
        base_image_dir=root,
        tokenizer=tokenizer,
        vision_tower=args.vision_tower,
        split=split,
        precision=args.precision,
        image_size=args.image_size,
        perturbation=(
            "none" if split == "train" else args.val_perturbation
        ),
        perturbation_value=(
            0.0 if split == "train" else args.val_perturbation_value
        ),
        perturbation_seed=args.val_perturbation_seed,
    )

    batch_size = (
        args.batch_size if split == "train" else args.val_batch_size
    )
    batch_sampler = BatchSampler(
        dataset=dataset,
        batch_size=batch_size,
        world_size=1,
        rank=0,
    )

    return torch.utils.data.DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=partial(
            collate_fn,
            tokenizer=tokenizer,
            conv_type=args.conv_type,
            use_mm_start_end=args.use_mm_start_end,
            local_rank=args.local_rank,
            cls_token_idx=args.cls_token_idx,
        ),
    )


def align_logits_and_labels(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if logits.shape[0] == labels.shape[0]:
        return logits, labels
    common_size = min(logits.shape[0], labels.shape[0])
    return logits[:common_size], labels[:common_size]


def train_daedalus(
    args: argparse.Namespace,
    model: DAEDALUSForCausalLM,
    train_loader,
    critical_layer: int,
    writer: Optional[SummaryWriter],
) -> None:
    parameters, host = configure_trainable_parameters(model)
    ensure_finite_daedalus_parameters(host)
    if args.local_rank == 0:
        print_daedalus_parameter_summary(host)

    if args.checkpoint:
        load_daedalus_checkpoint(
            args.checkpoint,
            host,
            critical_layer=critical_layer,
        )
        print(f"[DAEDALUS] Resumed from: {args.checkpoint}")

    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    best_accuracy = -1.0

    for epoch_index in range(args.epochs):
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for batch_index, input_dict in enumerate(tqdm.tqdm(
            train_loader,
            desc=f"DAEDALUS training {epoch_index + 1}/{args.epochs}",
        )):
            if args.max_train_batches > 0 and batch_index >= args.max_train_batches:
                break
            input_dict = cast_input_precision(input_dict, args.precision)

            # TASK-LVLM remains frozen; only the selected FDR pair is exposed.
            with torch.no_grad():
                fdr_pair = model.extract_fdr_pair(
                    images_clip=input_dict["images_clip"],
                    input_ids=input_dict["input_ids"],
                    attention_masks=input_dict["attention_masks"],
                )

            output = model.forward_daedalus(
                critical_fdr=fdr_pair["critical_fdr"],
                final_fdr=fdr_pair["final_fdr"],
            )
            labels = input_dict["cls_labels"].view(-1).long()
            logits, labels = align_logits_and_labels(
                output["logits"], labels
            )

            # Inspect the first forward pass. These diagnostics are cheap and
            # make any future numerical regression immediately localizable.
            if total_samples == 0 and args.local_rank == 0:
                print("\n[DAEDALUS] First-batch numerical check:")
                for name, tensor in (
                    ("critical_fdr", fdr_pair["critical_fdr"]),
                    ("final_fdr", fdr_pair["final_fdr"]),
                    ("normalized_critical_fdr", output["normalized_critical_fdr"]),
                    ("normalized_final_fdr", output["normalized_final_fdr"]),
                    ("gamma", output["gamma"]),
                    ("beta", output["beta"]),
                    ("adjudicated_critical_fdr", output["adjudicated_critical_fdr"]),
                    ("evolution_discrepancy", output["evolution_discrepancy"]),
                    ("h_fet", output["h_fet"]),
                    ("h_det", output["h_det"]),
                    ("logits", logits),
                ):
                    print(f"  {name}: {_tensor_summary(tensor)}")
                print(f"  labels={labels.detach().cpu().tolist()}")

            loss = criterion(logits.float(), labels)
            if not torch.isfinite(loss):
                print("\n[FATAL] Non-finite DAEDALUS loss detected before backward().")
                print(f"  labels={labels.detach().cpu().tolist()}")
                for name, tensor in (
                    ("critical_fdr", fdr_pair["critical_fdr"]),
                    ("final_fdr", fdr_pair["final_fdr"]),
                    ("h_det", output["h_det"]),
                    ("logits", logits),
                ):
                    print(f"  {name}: {_tensor_summary(tensor)}")
                raise RuntimeError(
                    "Encountered a non-finite DAEDALUS training loss. "
                    "See the tensor diagnostics above."
                )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                parameters, max_norm=args.grad_clip
            )
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            predictions = logits.argmax(dim=-1)
            total_correct += (predictions == labels).sum().item()
            total_samples += labels.size(0)

        average_loss = total_loss / max(total_samples, 1)
        accuracy = 100.0 * total_correct / max(total_samples, 1)
        completed_epoch = epoch_index + 1

        print(
            f"[DAEDALUS] epoch={completed_epoch}/{args.epochs} | "
            f"loss={average_loss:.6f} | accuracy={accuracy:.2f}% | "
            f"samples={total_samples}"
        )
        if writer is not None:
            writer.add_scalar("train/loss", average_loss, completed_epoch)
            writer.add_scalar("train/accuracy", accuracy, completed_epoch)
            writer.add_scalar(
                "train/aab_gate",
                float((0.2 + 0.1 * torch.tanh(host.fusion_base_gate)).item()),
                completed_epoch,
            )
            writer.add_scalar(
                "train/fet_gate",
                float((0.3 * torch.sigmoid(host.fusion_residual_gate)).item()),
                completed_epoch,
            )

        payload = checkpoint_payload(
            host=host,
            args=args,
            critical_layer=critical_layer,
            epoch=completed_epoch,
            average_loss=average_loss,
            accuracy=accuracy,
        )

        if args.save_interval > 0 and completed_epoch % args.save_interval == 0:
            interval_path = os.path.join(
                args.log_dir,
                f"daedalus_ckpt_epoch{completed_epoch}.pth",
            )
            torch.save(payload, interval_path)
            print(f"[DAEDALUS] Saved interval checkpoint: {interval_path}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_path = os.path.join(
                args.log_dir, "daedalus_ckpt_best.pth"
            )
            torch.save(payload, best_path)
            print(f"[DAEDALUS] Saved best checkpoint: {best_path}")

    final_path = os.path.join(args.log_dir, args.checkpoint_name)
    torch.save(payload, final_path)
    print(f"[DAEDALUS] Saved final checkpoint: {final_path}")


def compute_classification_metrics(
    confusion_matrix: torch.Tensor,
) -> Dict:
    matrix = confusion_matrix.float().cpu()
    true_positive = matrix.diag()
    precision = true_positive / (matrix.sum(dim=0) + 1e-8)
    recall = true_positive / (matrix.sum(dim=1) + 1e-8)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-8)

    return {
        "macro_precision": float(precision.mean().item()),
        "macro_recall": float(recall.mean().item()),
        "macro_f1": float(f1.mean().item()),
        "per_class": {
            CLASS_NAMES[index]: {
                "precision": float(precision[index].item()),
                "recall": float(recall[index].item()),
                "f1": float(f1[index].item()),
            }
            for index in range(len(CLASS_NAMES))
        },
    }


@torch.no_grad()
def evaluate_daedalus(
    args: argparse.Namespace,
    model: DAEDALUSForCausalLM,
    val_loader,
    critical_layer: int,
    writer: Optional[SummaryWriter],
) -> Dict:
    if not args.checkpoint:
        raise ValueError("--checkpoint is required in evaluate mode.")

    host = set_daedalus_eval(model)
    checkpoint = load_daedalus_checkpoint(
        args.checkpoint,
        host,
        critical_layer=critical_layer,
    )

    confusion_matrix = torch.zeros(
        (3, 3), dtype=torch.long, device=f"cuda:{args.local_rank}"
    )
    total_correct = 0
    total_samples = 0

    for input_dict in tqdm.tqdm(val_loader, desc="DAEDALUS evaluation"):
        input_dict = cast_input_precision(input_dict, args.precision)
        fdr_pair = model.extract_fdr_pair(
            images_clip=input_dict["images_clip"],
            input_ids=input_dict["input_ids"],
            attention_masks=input_dict["attention_masks"],
        )
        output = model.forward_daedalus(
            critical_fdr=fdr_pair["critical_fdr"],
            final_fdr=fdr_pair["final_fdr"],
        )

        labels = input_dict["cls_labels"].view(-1).long()
        logits, labels = align_logits_and_labels(
            output["logits"], labels
        )
        predictions = logits.argmax(dim=-1)

        total_correct += (predictions == labels).sum().item()
        total_samples += labels.size(0)
        for target, prediction in zip(labels, predictions):
            confusion_matrix[target.long(), prediction.long()] += 1

    accuracy = 100.0 * total_correct / max(total_samples, 1)
    metrics = compute_classification_metrics(confusion_matrix)
    result = {
        "method": "DAEDALUS",
        "base_model": args.version,
        "checkpoint": args.checkpoint,
        "critical_layer": critical_layer,
        "accuracy": accuracy,
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "per_class": metrics["per_class"],
        "confusion_matrix": confusion_matrix.cpu().tolist(),
        "num_samples": total_samples,
        "perturbation": args.val_perturbation,
        "perturbation_value": args.val_perturbation_value,
        "checkpoint_metadata": {
            key: checkpoint[key]
            for key in ("epoch", "average_loss", "accuracy")
            if key in checkpoint
        },
    }

    print("\nDAEDALUS Evaluation Results")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall: {metrics['macro_recall']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix.cpu().numpy())
    print("Per-class metrics:")
    for class_name, class_metrics in metrics["per_class"].items():
        print(
            f"  {class_name}: "
            f"Precision={class_metrics['precision']:.4f}, "
            f"Recall={class_metrics['recall']:.4f}, "
            f"F1={class_metrics['f1']:.4f}"
        )

    result_json = os.path.join(args.log_dir, "daedalus_evaluation.json")
    result_text = os.path.join(args.log_dir, "daedalus_evaluation.txt")
    with open(result_json, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)
    with open(result_text, "w", encoding="utf-8") as file:
        file.write("DAEDALUS Evaluation Results\n")
        file.write(f"Accuracy: {accuracy:.4f}%\n")
        file.write(f"Macro Precision: {metrics['macro_precision']:.6f}\n")
        file.write(f"Macro Recall: {metrics['macro_recall']:.6f}\n")
        file.write(f"Macro F1: {metrics['macro_f1']:.6f}\n")
        file.write(f"Confusion Matrix: {result['confusion_matrix']}\n")
        for class_name, class_metrics in metrics["per_class"].items():
            file.write(
                f"{class_name}: Precision={class_metrics['precision']:.6f}, "
                f"Recall={class_metrics['recall']:.6f}, "
                f"F1={class_metrics['f1']:.6f}\n"
            )

    if writer is not None:
        writer.add_scalar("evaluation/accuracy", accuracy, 0)
        writer.add_scalar(
            "evaluation/macro_f1", metrics["macro_f1"], 0
        )

    print(f"[DAEDALUS] Evaluation JSON: {result_json}")
    print(f"[DAEDALUS] Evaluation report: {result_text}")
    return result


def main(argv: Iterable[str]) -> None:
    args = parse_args(argv)
    deepspeed.init_distributed()
    torch.cuda.set_device(args.local_rank)

    if dist.is_initialized() and dist.get_world_size() != 1:
        raise RuntimeError(
            "The released DAEDALUS head-training script uses the single-GPU "
            "configuration reported in the paper."
        )

    set_random_seed(args.seed)
    critical_layer, ferp_metadata = resolve_critical_layer(args)

    args.log_dir = os.path.join(args.log_base_dir, args.exp_name)
    os.makedirs(args.log_dir, exist_ok=True)
    writer = SummaryWriter(args.log_dir) if args.local_rank == 0 else None

    conversation_lib.default_conversation = conversation_lib.conv_templates[
        args.conv_type
    ]
    tokenizer = build_tokenizer(args)
    model = build_model(args, tokenizer, critical_layer)

    print(f"[DAEDALUS] Base model: {args.version}")
    print(f"[DAEDALUS] Critical layer: {critical_layer}")
    if ferp_metadata is not None:
        print(f"[DAEDALUS] FERP configuration: {args.ferp_result}")

    if args.mode == "train":
        train_loader = build_data_loader(
            args, tokenizer, split="train"
        )
        train_daedalus(
            args=args,
            model=model,
            train_loader=train_loader,
            critical_layer=critical_layer,
            writer=writer,
        )
    else:
        val_loader = build_data_loader(
            args, tokenizer, split="validation"
        )
        evaluate_daedalus(
            args=args,
            model=model,
            val_loader=val_loader,
            critical_layer=critical_layer,
            writer=writer,
        )

    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main(sys.argv[1:])
