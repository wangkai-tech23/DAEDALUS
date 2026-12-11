"""Forensic Evidence Reservoir Probing (FERP) for DAEDALUS.

This module profiles the task-specific discriminative representation at every
LVLM hidden layer and identifies the layer with the highest forensic utility.
The original layer-statistics calculations and model structure are retained
for legacy checkpoint and result compatibility; renaming does not implement
additional evidence-grounding mechanisms from the revised manuscript.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from .llava.model.language_model.llava_llama import (
    LlavaLlamaForCausalLM,
    LlavaLlamaModel,
)
from .segment_anything import build_sam_vit_h


# -----------------------------------------------------------------------------
# Layer-wise forensic-utility metrics
# -----------------------------------------------------------------------------


def safe_stack(features: Optional[List[torch.Tensor]]) -> Optional[torch.Tensor]:
    """Stack a non-empty feature list as a float tensor."""
    if features is None or len(features) == 0:
        return None
    return torch.stack(features, dim=0).float()


def euclidean_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute the Euclidean distance between two feature centers."""
    return torch.norm(a - b, p=2)


def center_and_intra(features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the class center and mean intra-class dispersion."""
    center = features.mean(dim=0)
    intra = torch.norm(features - center.unsqueeze(0), dim=1).mean()
    return center, intra


def zscore_list(values: List[float], eps: float = 1e-8) -> np.ndarray:
    """Z-score normalize a list while safely handling a constant sequence."""
    array = np.asarray(values, dtype=np.float64)
    mean = array.mean()
    std = array.std()
    if std < eps:
        return np.zeros_like(array)
    return (array - mean) / (std + eps)


def is_degenerate_layer(
    real_features: torch.Tensor,
    synthetic_features: torch.Tensor,
    tampered_features: torch.Tensor,
    eps: float = 1e-12,
) -> bool:
    """Check whether a layer contains empty or numerically degenerate FDRs."""
    feature_groups = (real_features, synthetic_features, tampered_features)
    if any(features is None or features.numel() == 0 for features in feature_groups):
        return True

    all_features = torch.cat(feature_groups, dim=0)
    if torch.all(torch.abs(all_features) < eps):
        return True

    real_center, real_intra = center_and_intra(real_features)
    synthetic_center, synthetic_intra = center_and_intra(synthetic_features)
    tampered_center, tampered_intra = center_and_intra(tampered_features)

    distances = (
        euclidean_distance(real_center, synthetic_center),
        euclidean_distance(real_center, tampered_center),
        euclidean_distance(synthetic_center, tampered_center),
    )

    return (
        real_intra.item() < eps
        and synthetic_intra.item() < eps
        and tampered_intra.item() < eps
        and all(distance.item() < eps for distance in distances)
    )


def compute_diag_gaussian_stats(
    features: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate a diagonal Gaussian for a class-specific FDR set."""
    mean = features.mean(dim=0)
    if features.shape[0] <= 1:
        variance = torch.ones_like(mean) * eps
    else:
        variance = features.var(dim=0, unbiased=True) + eps
    return mean, variance


def gaussian_kl_diag(
    mean_0: torch.Tensor,
    variance_0: torch.Tensor,
    mean_1: torch.Tensor,
    variance_1: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """KL divergence between two diagonal Gaussian distributions."""
    log_ratio = torch.log((variance_1 + eps) / (variance_0 + eps))
    normalized_offset = (
        variance_0 + (mean_0 - mean_1) ** 2
    ) / (variance_1 + eps)
    return 0.5 * torch.sum(log_ratio + normalized_offset - 1.0)


def symmetric_kl_diag(
    features_a: torch.Tensor,
    features_b: torch.Tensor,
    eps: float = 1e-6,
) -> Optional[torch.Tensor]:
    """Compute symmetric KL divergence under a diagonal-Gaussian approximation."""
    if (
        features_a is None
        or features_b is None
        or features_a.shape[0] < 2
        or features_b.shape[0] < 2
    ):
        return None

    mean_a, variance_a = compute_diag_gaussian_stats(features_a, eps=eps)
    mean_b, variance_b = compute_diag_gaussian_stats(features_b, eps=eps)
    kl_ab = gaussian_kl_diag(mean_a, variance_a, mean_b, variance_b, eps=eps)
    kl_ba = gaussian_kl_diag(mean_b, variance_b, mean_a, variance_a, eps=eps)
    return 0.5 * (kl_ab + kl_ba)


def feature_entropy(
    features: torch.Tensor,
    bins: int = 30,
    eps: float = 1e-12,
    max_dims: int = 256,
) -> Optional[float]:
    """Estimate mean marginal entropy over a bounded number of feature dimensions."""
    if features is None or features.shape[0] < 2:
        return None

    feature_array = features.detach().cpu().numpy()
    num_dims = min(feature_array.shape[1], max_dims)
    entropies: List[float] = []

    for dim in range(num_dims):
        values = feature_array[:, dim]
        value_min, value_max = values.min(), values.max()
        if abs(value_max - value_min) < eps:
            entropies.append(0.0)
            continue

        histogram, _ = np.histogram(
            values,
            bins=bins,
            range=(value_min, value_max),
            density=False,
        )
        probabilities = histogram.astype(np.float64) / max(histogram.sum(), 1.0)
        probabilities = probabilities[probabilities > 0]
        entropies.append(float(-np.sum(probabilities * np.log(probabilities + eps))))

    return float(np.mean(entropies))


def sampled_silhouette_score(
    real_features: List[torch.Tensor],
    synthetic_features: List[torch.Tensor],
    tampered_features: List[torch.Tensor],
    max_samples_per_class: int = 300,
    eps: float = 1e-8,
) -> Optional[float]:
    """Compute a memory-bounded three-class silhouette coefficient."""
    real = safe_stack(real_features)
    synthetic = safe_stack(synthetic_features)
    tampered = safe_stack(tampered_features)

    if real is None or synthetic is None or tampered is None:
        return None

    def sample(features: torch.Tensor, max_samples: int) -> torch.Tensor:
        if features.shape[0] <= max_samples:
            return features
        indices = torch.randperm(features.shape[0])[:max_samples]
        return features[indices]

    real = sample(real, max_samples_per_class)
    synthetic = sample(synthetic, max_samples_per_class)
    tampered = sample(tampered, max_samples_per_class)

    features = torch.cat([real, synthetic, tampered], dim=0)
    labels = torch.cat(
        [
            torch.zeros(real.shape[0], dtype=torch.long),
            torch.ones(synthetic.shape[0], dtype=torch.long),
            torch.full((tampered.shape[0],), 2, dtype=torch.long),
        ],
        dim=0,
    )

    distances = torch.cdist(features, features, p=2)
    silhouettes: List[float] = []

    for sample_index in range(features.shape[0]):
        sample_label = labels[sample_index]
        same_class = labels == sample_label
        same_class[sample_index] = False
        if same_class.sum() == 0:
            continue

        other_class_distances = []
        for class_id in (0, 1, 2):
            if class_id == sample_label.item():
                continue
            class_mask = labels == class_id
            if class_mask.sum() > 0:
                other_class_distances.append(distances[sample_index][class_mask].mean())

        if not other_class_distances:
            continue

        intra_distance = distances[sample_index][same_class].mean()
        nearest_other_distance = min(other_class_distances)
        denominator = max(intra_distance.item(), nearest_other_distance.item()) + eps
        silhouettes.append(
            float((nearest_other_distance - intra_distance) / denominator)
        )

    if not silhouettes:
        return None
    return float(np.mean(silhouettes))


def compute_layer_statistics(
    real_features: List[torch.Tensor],
    synthetic_features: List[torch.Tensor],
    tampered_features: List[torch.Tensor],
    eps: float = 1e-8,
    entropy_bins: int = 30,
    entropy_max_dims: int = 256,
    silhouette_max_samples: int = 300,
) -> Optional[Dict[str, object]]:
    """Compute all FERP metrics for one LVLM layer."""
    real = safe_stack(real_features)
    synthetic = safe_stack(synthetic_features)
    tampered = safe_stack(tampered_features)

    if real is None or synthetic is None or tampered is None:
        return None

    if is_degenerate_layer(real, synthetic, tampered):
        return {
            "num_real": int(real.shape[0]),
            "num_synthetic": int(synthetic.shape[0]),
            "num_tampered": int(tampered.shape[0]),
            "intra_real": 0.0,
            "intra_synthetic": 0.0,
            "intra_tampered": 0.0,
            "distance_real_synthetic": 0.0,
            "distance_real_tampered": 0.0,
            "distance_synthetic_tampered": 0.0,
            "global_score": 0.0,
            "real_score": 0.0,
            "synthetic_score": 0.0,
            "tampered_score": 0.0,
            "category_score": 0.0,
            "symmetric_kl_real_synthetic": None,
            "symmetric_kl_real_tampered": None,
            "symmetric_kl_synthetic_tampered": None,
            "symmetric_kl_global": 0.0,
            "symmetric_kl_log": 0.0,
            "entropy": None,
            "silhouette": None,
            "invalid_layer": True,
        }

    real_center, real_intra = center_and_intra(real)
    synthetic_center, synthetic_intra = center_and_intra(synthetic)
    tampered_center, tampered_intra = center_and_intra(tampered)

    distance_real_synthetic = euclidean_distance(real_center, synthetic_center)
    distance_real_tampered = euclidean_distance(real_center, tampered_center)
    distance_synthetic_tampered = euclidean_distance(
        synthetic_center, tampered_center
    )

    non_real_center, _ = center_and_intra(torch.cat([synthetic, tampered], dim=0))
    non_synthetic_center, _ = center_and_intra(torch.cat([real, tampered], dim=0))
    non_tampered_center, _ = center_and_intra(torch.cat([real, synthetic], dim=0))

    real_score = euclidean_distance(real_center, non_real_center) / (real_intra + eps)
    synthetic_score = euclidean_distance(
        synthetic_center, non_synthetic_center
    ) / (synthetic_intra + eps)
    tampered_score = euclidean_distance(
        tampered_center, non_tampered_center
    ) / (tampered_intra + eps)
    category_score = (real_score + synthetic_score + tampered_score) / 3.0

    global_score = (
        distance_real_synthetic
        + distance_real_tampered
        + distance_synthetic_tampered
    ) / (real_intra + synthetic_intra + tampered_intra + eps)

    kl_real_synthetic = symmetric_kl_diag(real, synthetic, eps=eps)
    kl_real_tampered = symmetric_kl_diag(real, tampered, eps=eps)
    kl_synthetic_tampered = symmetric_kl_diag(synthetic, tampered, eps=eps)

    kl_global = sum(
        float(value.item())
        for value in (kl_real_synthetic, kl_real_tampered, kl_synthetic_tampered)
        if value is not None
    )
    kl_log = float(np.log1p(max(kl_global, 0.0)))

    entropy = feature_entropy(
        torch.cat([real, synthetic, tampered], dim=0),
        bins=entropy_bins,
        max_dims=entropy_max_dims,
    )
    silhouette = sampled_silhouette_score(
        real_features,
        synthetic_features,
        tampered_features,
        max_samples_per_class=silhouette_max_samples,
    )

    return {
        "num_real": int(real.shape[0]),
        "num_synthetic": int(synthetic.shape[0]),
        "num_tampered": int(tampered.shape[0]),
        "intra_real": float(real_intra.item()),
        "intra_synthetic": float(synthetic_intra.item()),
        "intra_tampered": float(tampered_intra.item()),
        "distance_real_synthetic": float(distance_real_synthetic.item()),
        "distance_real_tampered": float(distance_real_tampered.item()),
        "distance_synthetic_tampered": float(distance_synthetic_tampered.item()),
        "global_score": float(global_score.item()),
        "real_score": float(real_score.item()),
        "synthetic_score": float(synthetic_score.item()),
        "tampered_score": float(tampered_score.item()),
        "category_score": float(category_score.item()),
        "symmetric_kl_real_synthetic": (
            None if kl_real_synthetic is None else float(kl_real_synthetic.item())
        ),
        "symmetric_kl_real_tampered": (
            None if kl_real_tampered is None else float(kl_real_tampered.item())
        ),
        "symmetric_kl_synthetic_tampered": (
            None
            if kl_synthetic_tampered is None
            else float(kl_synthetic_tampered.item())
        ),
        "symmetric_kl_global": float(kl_global),
        "symmetric_kl_log": kl_log,
        "entropy": None if entropy is None else float(entropy),
        "silhouette": None if silhouette is None else float(silhouette),
        "invalid_layer": False,
    }


def analyze_layer_feature_bank(
    layer_feature_bank: List[Dict[int, List[torch.Tensor]]],
    entropy_bins: int = 30,
    entropy_max_dims: int = 256,
    silhouette_max_samples: int = 300,
    skip_layer0: bool = True,
    exclude_final_layer: bool = False,
    weight_global: float = 0.40,
    weight_category: float = 0.30,
    weight_kl: float = 0.15,
    weight_entropy: float = 0.05,
    weight_silhouette: float = 0.10,
) -> Dict[str, object]:
    """Profile all layers and select the layer with the maximum reservoir utility score.

    The final hidden state remains part of the profile. The original
    layer eligibility and all statistical computations are preserved for
    backward compatibility. Use exclude_final_layer=True when desired.
    """
    num_layers = len(layer_feature_bank)
    layer_stats: List[Dict[str, object]] = []

    for layer_index in range(num_layers):
        stats = compute_layer_statistics(
            layer_feature_bank[layer_index][0],
            layer_feature_bank[layer_index][1],
            layer_feature_bank[layer_index][2],
            entropy_bins=entropy_bins,
            entropy_max_dims=entropy_max_dims,
            silhouette_max_samples=silhouette_max_samples,
        )
        if stats is None:
            stats = {
                "num_real": 0,
                "num_synthetic": 0,
                "num_tampered": 0,
                "intra_real": 0.0,
                "intra_synthetic": 0.0,
                "intra_tampered": 0.0,
                "distance_real_synthetic": 0.0,
                "distance_real_tampered": 0.0,
                "distance_synthetic_tampered": 0.0,
                "global_score": 0.0,
                "real_score": 0.0,
                "synthetic_score": 0.0,
                "tampered_score": 0.0,
                "category_score": 0.0,
                "symmetric_kl_real_synthetic": None,
                "symmetric_kl_real_tampered": None,
                "symmetric_kl_synthetic_tampered": None,
                "symmetric_kl_global": 0.0,
                "symmetric_kl_log": 0.0,
                "entropy": 0.0,
                "silhouette": 0.0,
                "invalid_layer": True,
            }
        layer_stats.append(stats)

    start_index = 1 if skip_layer0 else 0
    profile_indices = list(range(start_index, num_layers))
    if not profile_indices:
        raise ValueError("No valid hidden layers are available for FERP.")

    def metric_values(metric_name: str) -> List[float]:
        values = []
        for index in profile_indices:
            value = layer_stats[index].get(metric_name, 0.0)
            values.append(0.0 if value is None else float(value))
        return values

    normalized_global = zscore_list(metric_values("global_score"))
    normalized_category = zscore_list(metric_values("category_score"))
    normalized_kl = zscore_list(metric_values("symmetric_kl_log"))
    normalized_entropy = zscore_list(metric_values("entropy"))
    normalized_silhouette = zscore_list(metric_values("silhouette"))

    for offset, layer_index in enumerate(profile_indices):
        ldv_score = (
            weight_global * normalized_global[offset]
            + weight_category * normalized_category[offset]
            + weight_kl * normalized_kl[offset]
            + weight_entropy * normalized_entropy[offset]
            + weight_silhouette * normalized_silhouette[offset]
        )
        layer_stats[layer_index]["ldv_score"] = float(ldv_score)
        layer_stats[layer_index]["reservoir_utility"] = float(ldv_score)
        # Retain the legacy alias to simplify compatibility with earlier logs.
        layer_stats[layer_index]["saliency_score"] = float(ldv_score)

    for layer_index in range(start_index):
        layer_stats[layer_index]["ldv_score"] = float("-inf")
        layer_stats[layer_index]["reservoir_utility"] = float("-inf")
        layer_stats[layer_index]["saliency_score"] = float("-inf")

    candidate_indices = profile_indices
    if exclude_final_layer and len(profile_indices) > 1:
        candidate_indices = profile_indices[:-1]

    critical_layer = max(
        candidate_indices,
        key=lambda index: float(layer_stats[index]["ldv_score"]),
    )
    best_global_layer = max(
        profile_indices,
        key=lambda index: float(layer_stats[index]["global_score"]),
    )
    best_real_layer = max(
        profile_indices,
        key=lambda index: float(layer_stats[index]["real_score"]),
    )
    best_synthetic_layer = max(
        profile_indices,
        key=lambda index: float(layer_stats[index]["synthetic_score"]),
    )
    best_tampered_layer = max(
        profile_indices,
        key=lambda index: float(layer_stats[index]["tampered_score"]),
    )

    return {
        "layer_stats": layer_stats,
        "critical_layer": critical_layer,
        "final_layer": num_layers - 1,
        "best_global_layer": best_global_layer,
        "best_real_layer": best_real_layer,
        "best_synthetic_layer": best_synthetic_layer,
        "best_tampered_layer": best_tampered_layer,
        # Legacy aliases retained for downstream compatibility.
        "best_saliency_layer": critical_layer,
        "best_syn_layer": best_synthetic_layer,
        "best_tamp_layer": best_tampered_layer,
    }


def format_layer_analysis_report(analysis: Dict[str, object]) -> str:
    """Format a reviewer-readable FERP report."""
    layer_stats = analysis["layer_stats"]
    critical_layer = int(analysis["critical_layer"])
    final_layer = int(analysis["final_layer"])

    lines = [
        "FERP Layer-wise Forensic Utility Report",
        f"Selected critical layer: {critical_layer} | "
        f"Utility={layer_stats[critical_layer]['ldv_score']:.6f}",
        f"Final layer index: {final_layer}",
        f"Best global-separation layer: {analysis['best_global_layer']}",
        f"Best real-discriminative layer: {analysis['best_real_layer']}",
        f"Best fully-synthetic-discriminative layer: "
        f"{analysis['best_synthetic_layer']}",
        f"Best tampered-discriminative layer: {analysis['best_tampered_layer']}",
        "",
        "Per-layer metrics:",
    ]

    for layer_index, stats in enumerate(layer_stats):
        if stats.get("invalid_layer", False):
            lines.append(
                f"Layer {layer_index:02d} | INVALID | "
                f"N=({stats['num_real']},{stats['num_synthetic']},"
                f"{stats['num_tampered']})"
            )
            continue

        def value_or_na(key: str, precision: int = 4) -> str:
            value = stats.get(key)
            if value is None:
                return "NA"
            return f"{float(value):.{precision}f}"

        ldv = stats.get("ldv_score", float("-inf"))
        ldv_text = "NA" if np.isneginf(ldv) else f"{float(ldv):.4f}"

        lines.append(
            f"Layer {layer_index:02d} | "
            f"N=({stats['num_real']},{stats['num_synthetic']},"
            f"{stats['num_tampered']}) | "
            f"global={value_or_na('global_score')} | "
            f"category={value_or_na('category_score')} | "
            f"real={value_or_na('real_score')}, "
            f"synthetic={value_or_na('synthetic_score')}, "
            f"tampered={value_or_na('tampered_score')} | "
            f"KL={value_or_na('symmetric_kl_global')} | "
            f"KL-log={value_or_na('symmetric_kl_log')} | "
            f"entropy={value_or_na('entropy')} | "
            f"silhouette={value_or_na('silhouette')} | "
            f"Utility={ldv_text}"
        )

    return "\n".join(lines)


# -----------------------------------------------------------------------------
# TASK-LVLM-compatible wrapper for layer-wise FDR extraction
# -----------------------------------------------------------------------------


class FERPMetaModel:
    """Initialize the task modules required by the adapted LVLM checkpoint."""

    def __init__(self, config, **kwargs):
        super(FERPMetaModel, self).__init__(config)
        self.config = config

        if not hasattr(self.config, "train_mask_decoder"):
            self.config.train_mask_decoder = kwargs["train_mask_decoder"]
            self.config.out_dim = kwargs["out_dim"]
            self.vision_pretrained = kwargs.get("vision_pretrained")
        else:
            self.vision_pretrained = kwargs.get("vision_pretrained")
            self.initialize_task_modules(self.config)

    def initialize_task_modules(self, config) -> None:
        """Build the task-adaptation modules using checkpoint-compatible names."""
        self.visual_model = build_sam_vit_h(self.vision_pretrained)
        for parameter in self.visual_model.parameters():
            parameter.requires_grad = False

        if config.train_mask_decoder:
            self.visual_model.mask_decoder.train()
            for parameter in self.visual_model.mask_decoder.parameters():
                parameter.requires_grad = True

        hidden_size = config.hidden_size
        output_size = config.out_dim

        text_projection = [
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, output_size),
            nn.Dropout(0.0),
        ]
        self.text_hidden_fcs = nn.ModuleList([nn.Sequential(*text_projection)])

        classification_head = (
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.0),
            nn.Linear(hidden_size // 2, 3),
        )
        self.cls_head = nn.ModuleList([nn.Sequential(*classification_head)])

        self.class_condition_proj = nn.Linear(3, output_size)
        self.attention_layer = nn.MultiheadAttention(
            embed_dim=output_size,
            num_heads=8,
            batch_first=True,
        )


class FERPModel(FERPMetaModel, LlavaLlamaModel):
    """LLaVA backbone configured for layer-wise discriminative probing."""

    def __init__(self, config, **kwargs):
        super(FERPModel, self).__init__(config, **kwargs)
        self.config.use_cache = False
        self.config.vision_tower = self.config.mm_vision_tower
        self.config.mm_vision_select_feature = "patch"
        self.config.image_aspect_ratio = "square"
        self.config.image_grid_pinpoints = None
        self.config.tune_mm_mlp_adapter = False
        self.config.freeze_mm_mlp_adapter = True
        self.config.pretrain_mm_mlp_adapter = None
        self.config.mm_use_im_patch_token = False
        self.config.vision_hidden_size = 256
        self.config.fc_hidden_size = 1408
        self.config.llm_input_size = 1024


class FERPForCausalLM(LlavaLlamaForCausalLM):
    """Expose layer-wise discriminative-token hidden states for FERP.

    The task-specific CLS hidden state at each layer is the implementation-level
    representation corresponding to the FDR defined in the paper.
    """

    def __init__(self, config, **kwargs):
        if not hasattr(config, "train_mask_decoder"):
            config.mm_use_im_start_end = kwargs.pop("use_mm_start_end", True)
            config.mm_vision_tower = kwargs.get(
                "vision_tower", "openai/clip-vit-large-patch14"
            )
        else:
            config.mm_vision_tower = config.vision_tower

        self.cls_token_idx = kwargs.pop("cls_token_idx")
        self.seg_token_idx = kwargs.pop("seg_token_idx")

        # Consume training-only arguments for checkpoint/config compatibility.
        self.ce_loss_weight = kwargs.pop("ce_loss_weight", None)
        self.dice_loss_weight = kwargs.pop("dice_loss_weight", None)
        self.bce_loss_weight = kwargs.pop("bce_loss_weight", None)
        self.cls_loss_weight = kwargs.pop("cls_loss_weight", None)
        self.mask_loss_weight = kwargs.pop("mask_loss_weight", None)

        super().__init__(config)
        self.model = FERPModel(config, **kwargs)
        self.model.initialize_task_modules(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def forward(self, **kwargs):
        if "past_key_values" in kwargs:
            return super().forward(**kwargs)
        return self.probe_layer_fdrs(**kwargs)

    def probe_layer_fdrs(
        self,
        images_clip: torch.FloatTensor,
        input_ids: torch.LongTensor,
        attention_masks: torch.LongTensor,
        cls_labels: Optional[torch.LongTensor] = None,
        debug_print: bool = False,
        **kwargs,
    ) -> Dict[str, object]:
        """Extract the discriminative-token FDR from every hidden layer."""
        if input_ids.shape[0] != 1:
            raise ValueError(
                "FERP probing currently expects batch size 1 so that each FDR "
                "is associated with exactly one class label."
            )
        if images_clip.shape[0] != 1:
            raise ValueError("images_clip must contain exactly one image per probe step.")

        # Align the text-token mask with the 255 visual tokens inserted by LLaVA.
        cls_token_mask = input_ids[:, 1:] == self.cls_token_idx
        cls_token_mask = torch.cat(
            [
                cls_token_mask,
                torch.zeros(
                    (cls_token_mask.shape[0], 1),
                    dtype=torch.bool,
                    device=input_ids.device,
                ),
            ],
            dim=1,
        )
        cls_token_mask = torch.cat(
            [
                torch.zeros(
                    (cls_token_mask.shape[0], 255),
                    dtype=torch.bool,
                    device=input_ids.device,
                ),
                cls_token_mask,
            ],
            dim=1,
        )

        multimodal_inputs = self.prepare_inputs_labels_for_multimodal(
            input_ids,
            attention_masks,
            None,
            None,
            images_clip,
        )
        (
            prepared_input_ids,
            prepared_attention_mask,
            prepared_past_key_values,
            prepared_input_embeddings,
            _,
        ) = multimodal_inputs

        # Request the complete hidden-state hierarchy from the frozen TASK-LVLM.
        outputs = self.model(
            input_ids=prepared_input_ids,
            attention_mask=prepared_attention_mask,
            past_key_values=prepared_past_key_values,
            inputs_embeds=prepared_input_embeddings,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = outputs.hidden_states

        if hidden_states is None:
            raise RuntimeError("The LVLM did not return hidden states for FERP.")

        layer_cls_features: List[torch.Tensor] = []
        for layer_index, hidden_state in enumerate(hidden_states):
            # The selected CLS hidden state is the layer-wise FDR used by FERP.
            layer_feature = hidden_state[cls_token_mask]
            if layer_feature.numel() == 0:
                layer_feature = torch.zeros(
                    hidden_state.shape[-1],
                    device=hidden_state.device,
                    dtype=hidden_state.dtype,
                )
            else:
                layer_feature = layer_feature[-1]
            layer_cls_features.append(layer_feature)

            if debug_print:
                print(
                    f"[FERP] layer={layer_index:02d}, "
                    f"hidden_shape={tuple(hidden_state.shape)}, "
                    f"fdr_shape={tuple(layer_feature.shape)}"
                )

        # The final-layer classification result is retained as a sanity check.
        final_token_logits = self.model.cls_head[0](hidden_states[-1])
        logits = final_token_logits[cls_token_mask]

        return {
            "logits": logits,
            "layer_cls_features": layer_cls_features,
            "num_hidden_layers": len(layer_cls_features),
            "final_layer_index": len(layer_cls_features) - 1,
        }


# Class aliases retained for scripts importing the earlier probe wrapper.
DLDPMetaModel = FERPMetaModel
DLDPModel = FERPModel
DLDPForCausalLM = FERPForCausalLM
