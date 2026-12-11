"""Run Forensic Evidence Reservoir Probing (FERP) on a frozen TASK-LVLM.

The script samples a fixed subset, extracts layer-wise FDRs, computes the FERP
metric set, and writes the selected critical layer as a reusable JSON config.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import warnings
from functools import partial
from typing import Any, Dict, List

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import deepspeed
import numpy as np
import torch
import torch.distributed as dist
import tqdm
import transformers
from torch.utils.data import DataLoader, Subset

from model.ferp import (
    FERPForCausalLM,
    analyze_layer_feature_bank,
    format_layer_analysis_report,
)
from model.llava import conversation as conversation_lib
from utils.SID_Set import CustomDataset, collate_fn
from utils.utils import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    dict_to_cuda,
)

warnings.filterwarnings("ignore")


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dynamic Layer Discriminative Probing for DAEDALUS"
    )
    parser.add_argument("--local_rank", "--local-rank", dest="local_rank", type=int, default=0)
    parser.add_argument("--version", type=str, default="./ck/TASK-LVLM-7B")
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./runs/FERP-SIDSet")

    parser.add_argument(
        "--precision",
        type=str,
        default="fp16",
        choices=["fp32", "bf16", "fp16"],
    )
    parser.add_argument("--image_size", type=int, default=1024)
    parser.add_argument("--model_max_length", type=int, default=512)
    parser.add_argument(
        "--vision-tower",
        type=str,
        default="/root/autodl-tmp/clip-vit-large-patch14",
    )
    parser.add_argument("--vision_pretrained", type=str, default="PATH_TO_SAM_ViT-H")
    parser.add_argument("--out_dim", type=int, default=256)
    parser.add_argument("--train_mask_decoder", action="store_true", default=True)
    parser.add_argument("--use_mm_start_end", action="store_true", default=True)
    parser.add_argument(
        "--conv_type",
        type=str,
        default="llava_v1",
        choices=["llava_v1", "llava_llama_2"],
    )

    parser.add_argument("--probe_split", type=str, default="train", choices=["train", "validation"])
    parser.add_argument("--probe_ratio", type=float, default=0.10)
    parser.add_argument("--probe_seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--debug_first_sample", action="store_true")

    parser.add_argument("--include_layer0", action="store_true")
    parser.add_argument("--exclude_final_layer", action="store_true")
    parser.add_argument("--entropy_bins", type=int, default=30)
    parser.add_argument("--entropy_max_dims", type=int, default=256)
    parser.add_argument("--silhouette_max_samples", type=int, default=300)

    parser.add_argument("--ferp_w_global", "--ldv_w_global", dest="ldv_w_global", type=float, default=0.40)
    parser.add_argument("--ferp_w_category", "--ldv_w_category", dest="ldv_w_category", type=float, default=0.30)
    parser.add_argument("--ferp_w_kl", "--ldv_w_kl", dest="ldv_w_kl", type=float, default=0.15)
    parser.add_argument("--ferp_w_entropy", "--ldv_w_entropy", dest="ldv_w_entropy", type=float, default=0.05)
    parser.add_argument("--ferp_w_silhouette", "--ldv_w_silhouette", dest="ldv_w_silhouette", type=float, default=0.10)

    # Kept for model-config compatibility with the task-adapted checkpoint.
    parser.add_argument("--ce_loss_weight", type=float, default=1.0)
    parser.add_argument("--dice_loss_weight", type=float, default=1.0)
    parser.add_argument("--bce_loss_weight", type=float, default=1.0)
    parser.add_argument("--cls_loss_weight", type=float, default=1.0)
    parser.add_argument("--mask_loss_weight", type=float, default=1.0)

    return parser.parse_args(argv)


def set_reproducible_seed(seed: int) -> None:
    """Seed all random generators used by subset and silhouette sampling."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_dtype(precision: str) -> torch.dtype:
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return torch.float32


def make_json_safe(value: Any) -> Any:
    """Convert nested results into strict JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return make_json_safe(value.item())
    if isinstance(value, torch.Tensor):
        return make_json_safe(value.detach().cpu().tolist())
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def create_probe_indices(dataset_size: int, ratio: float, seed: int) -> List[int]:
    if not 0.0 < ratio <= 1.0:
        raise ValueError(f"probe_ratio must be in (0, 1], got {ratio}.")
    sample_count = max(1, int(dataset_size * ratio))
    generator = random.Random(seed)
    return sorted(generator.sample(range(dataset_size), sample_count))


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
    args.cls_token_idx = tokenizer("[CLS]", add_special_tokens=False).input_ids[0]
    args.seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]

    if args.use_mm_start_end:
        tokenizer.add_tokens(
            [DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN],
            special_tokens=True,
        )
    return tokenizer


def build_model(args: argparse.Namespace, dtype: torch.dtype, device: torch.device):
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
    }

    model = FERPForCausalLM.from_pretrained(
        args.version,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        **model_args,
    )
    model.config.eos_token_id = args.tokenizer.eos_token_id
    model.config.bos_token_id = args.tokenizer.bos_token_id
    model.config.pad_token_id = args.tokenizer.pad_token_id

    model.get_model().initialize_vision_modules(model.get_model().config)
    vision_tower = model.get_model().get_vision_tower()
    vision_tower.to(dtype=dtype, device=device)

    # FERP is a frozen probing procedure; no parameter is optimized here.
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.to(device=device)
    model.eval()
    return model


def cast_batch(input_dict: Dict[str, Any], precision: str) -> Dict[str, Any]:
    input_dict = dict_to_cuda(input_dict)
    dtype = resolve_dtype(precision)
    for key in ("images", "images_clip"):
        if key in input_dict and torch.is_tensor(input_dict[key]):
            input_dict[key] = input_dict[key].to(dtype=dtype)
    return input_dict


def main(argv: List[str]) -> None:
    args = parse_args(argv)

    if not dist.is_available() or not dist.is_initialized():
        deepspeed.init_distributed()

    if dist.get_world_size() != 1:
        raise RuntimeError(
            "The released FERP script follows the single-GPU experimental setup. "
            "Launch it with --num_gpus=1."
        )

    torch.cuda.set_device(args.local_rank)
    device = torch.device(f"cuda:{args.local_rank}")
    set_reproducible_seed(args.probe_seed)

    metric_weight_sum = (
        args.ldv_w_global
        + args.ldv_w_category
        + args.ldv_w_kl
        + args.ldv_w_entropy
        + args.ldv_w_silhouette
    )
    if not np.isclose(metric_weight_sum, 1.0):
        raise ValueError(
            f"FERP metric weights must sum to 1.0, got {metric_weight_sum:.6f}."
        )

    os.makedirs(args.output_dir, exist_ok=True)
    args.tokenizer = build_tokenizer(args)
    conversation_lib.default_conversation = conversation_lib.conv_templates[
        args.conv_type
    ]

    dtype = resolve_dtype(args.precision)
    model = build_model(args, dtype=dtype, device=device)

    dataset = CustomDataset(
        base_image_dir=args.dataset_dir,
        tokenizer=args.tokenizer,
        vision_tower=args.vision_tower,
        split=args.probe_split,
        precision=args.precision,
        image_size=args.image_size,
    )
    sampled_indices = create_probe_indices(
        dataset_size=len(dataset),
        ratio=args.probe_ratio,
        seed=args.probe_seed,
    )
    probe_subset = Subset(dataset, sampled_indices)

    data_loader = DataLoader(
        probe_subset,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=partial(
            collate_fn,
            tokenizer=args.tokenizer,
            conv_type=args.conv_type,
            use_mm_start_end=args.use_mm_start_end,
            local_rank=args.local_rank,
            cls_token_idx=args.cls_token_idx,
        ),
    )

    print(
        f"[FERP] Probing {len(sampled_indices)}/{len(dataset)} samples "
        f"from split='{args.probe_split}' with seed={args.probe_seed}."
    )

    layer_feature_bank = None
    correct = 0
    total = 0

    for step, input_dict in enumerate(tqdm.tqdm(data_loader, desc="Extracting layer-wise FDRs")):
        input_dict = cast_batch(input_dict, args.precision)
        input_dict["debug_print"] = args.debug_first_sample and step == 0

        with torch.inference_mode():
            output = model(**input_dict)

        layer_features = output["layer_cls_features"]
        if layer_feature_bank is None:
            layer_feature_bank = [
                {0: [], 1: [], 2: []}
                for _ in range(int(output["num_hidden_layers"]))
            ]

        labels = input_dict["cls_labels"]
        if labels.numel() != 1:
            raise RuntimeError("FERP expects one class label per probe step.")
        class_id = int(labels.item())

        for layer_index, feature in enumerate(layer_features):
            if feature is None or not torch.is_tensor(feature) or feature.numel() == 0:
                continue
            feature = feature.detach().float().cpu()
            if torch.all(feature == 0):
                continue
            layer_feature_bank[layer_index][class_id].append(feature)

        logits = output["logits"]
        if logits.numel() > 0:
            prediction = int(torch.argmax(logits[-1], dim=-1).item())
            correct += int(prediction == class_id)
            total += 1

    if layer_feature_bank is None:
        raise RuntimeError("No layer-wise FDRs were extracted.")

    analysis = analyze_layer_feature_bank(
        layer_feature_bank=layer_feature_bank,
        entropy_bins=args.entropy_bins,
        entropy_max_dims=args.entropy_max_dims,
        silhouette_max_samples=args.silhouette_max_samples,
        skip_layer0=not args.include_layer0,
        exclude_final_layer=args.exclude_final_layer,
        weight_global=args.ldv_w_global,
        weight_category=args.ldv_w_category,
        weight_kl=args.ldv_w_kl,
        weight_entropy=args.ldv_w_entropy,
        weight_silhouette=args.ldv_w_silhouette,
    )

    report = format_layer_analysis_report(analysis)
    sanity_accuracy = 100.0 * correct / total if total > 0 else None

    result = {
        "method": "FERP",
        "base_model": os.path.basename(os.path.normpath(args.version)),
        "dataset": "SID-Set",
        "probe_split": args.probe_split,
        "probe_ratio": args.probe_ratio,
        "probe_seed": args.probe_seed,
        "num_probe_samples": len(sampled_indices),
        "num_profiled_layers": len(analysis["layer_stats"]),
        "critical_layer": analysis["critical_layer"],
        "final_layer": analysis["final_layer"],
        "exclude_final_layer": args.exclude_final_layer,
        "final_layer_sanity_accuracy": sanity_accuracy,
        "ferp_weights": {
            "global": args.ldv_w_global,
            "category": args.ldv_w_category,
            "kl": args.ldv_w_kl,
            "entropy": args.ldv_w_entropy,
            "silhouette": args.ldv_w_silhouette,
        },
        "ldv_weights": {
            "global": args.ldv_w_global,
            "category": args.ldv_w_category,
            "kl": args.ldv_w_kl,
            "entropy": args.ldv_w_entropy,
            "silhouette": args.ldv_w_silhouette,
        },
        "layer_metrics": analysis["layer_stats"],
    }

    relative_paths = [
        os.path.relpath(dataset.images[index], args.dataset_dir)
        for index in sampled_indices
    ]
    probe_manifest = {
        "probe_split": args.probe_split,
        "probe_ratio": args.probe_ratio,
        "probe_seed": args.probe_seed,
        "sample_indices": sampled_indices,
        "sample_paths": relative_paths,
    }

    report_path = os.path.join(args.output_dir, "ferp_report.txt")
    result_path = os.path.join(args.output_dir, "ferp_result.json")
    manifest_path = os.path.join(args.output_dir, "probe_manifest.json")

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report + "\n")
        if sanity_accuracy is not None:
            file.write(
                f"\nFinal-layer classification sanity accuracy: "
                f"{sanity_accuracy:.4f}%\n"
            )

    with open(result_path, "w", encoding="utf-8") as file:
        json.dump(make_json_safe(result), file, indent=2, ensure_ascii=False, allow_nan=False)

    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(probe_manifest, file, indent=2, ensure_ascii=False)

    print("\n" + report)
    if sanity_accuracy is not None:
        print(f"\n[FERP] Final-layer sanity accuracy: {sanity_accuracy:.4f}%")
    print(f"[FERP] Critical layer: {analysis['critical_layer']}")
    print(f"[FERP] Report saved to: {report_path}")
    print(f"[FERP] Result config saved to: {result_path}")
    print(f"[FERP] Probe manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
