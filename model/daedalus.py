"""DAEDALUS: name-aligned, checkpoint-compatible internal forensics.

FERP selects the original critical-layer representation; the retained AAB
and FET paths use the unchanged earlier SAEM and REDI calculations.
These are terminology aliases only, NOT implementations of the new paper's
backtracking/transition-matrix formulas. Parameter names ``fusion_*`` stay
unchanged for loading historical DAEDALUS checkpoints.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .task_lvlm import TaskLVLMForCausalLM


class DAEDALUSForCausalLM(TaskLVLMForCausalLM):
    """TASK-LVLM with AAB/FET-labelled legacy computations and classifier."""

    def __init__(self, config, **kwargs):
        critical_layer = kwargs.pop(
            "critical_layer",
            getattr(config, "critical_layer_idx", 11),
        )
        self.critical_layer_idx = int(critical_layer)
        config.critical_layer_idx = self.critical_layer_idx

        super().__init__(config, **kwargs)
        self.initialize_daedalus_modules()

    def initialize_daedalus_modules(self) -> None:
        """Initialize the lightweight trainable modules used by DAEDALUS."""
        if hasattr(self.model, "fusion_cls_head"):
            return

        hidden_size = self.config.hidden_size

        # Equation (6): normalize critical and final FDRs to comparable scales.
        self.model.fusion_norm_critical = nn.LayerNorm(hidden_size)
        self.model.fusion_norm_last = nn.LayerNorm(hidden_size)
        nn.init.ones_(self.model.fusion_norm_critical.weight)
        nn.init.zeros_(self.model.fusion_norm_critical.bias)
        nn.init.ones_(self.model.fusion_norm_last.weight)
        nn.init.zeros_(self.model.fusion_norm_last.bias)

        # Equation (7): final-layer semantics generate dimension-wise scale and shift.
        self.model.fusion_gamma = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.Sigmoid(),
        )
        self.model.fusion_beta = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )

        # Initialize the AAB-labelled modulation path near a stable, weakly perturbative modulation state.
        nn.init.zeros_(self.model.fusion_gamma[2].weight)
        nn.init.zeros_(self.model.fusion_gamma[2].bias)
        nn.init.zeros_(self.model.fusion_beta[2].weight)
        nn.init.zeros_(self.model.fusion_beta[2].bias)

        # Equation (10): learnable mapping of the representation-evolution discrepancy.
        self.model.fusion_residual_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
        )

        # Bounded scalar gates used by Equations (9) and (11).
        self.model.fusion_base_gate = nn.Parameter(
            torch.zeros(1, dtype=torch.float32)
        )
        self.model.fusion_residual_gate = nn.Parameter(
            torch.full((1,), -2.0, dtype=torch.float32)
        )

        # Unified three-class head operating on the final detection representation.
        classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, 3),
        )
        # ModuleList is retained to load the existing fusion-head checkpoints exactly.
        self.model.fusion_cls_head = nn.ModuleList([classifier])

    @staticmethod
    def _build_cls_token_mask(
        input_ids: torch.LongTensor,
        cls_token_idx: int,
    ) -> torch.BoolTensor:
        """Align the task-specific CLS token mask with the multimodal sequence."""
        cls_token_mask = input_ids[:, 1:] == cls_token_idx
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

        # Preserve the multimodal token alignment used by the original experiments.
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
        return cls_token_mask

    @torch.no_grad()
    def extract_fdr_pair(
        self,
        images_clip: torch.FloatTensor,
        input_ids: torch.LongTensor,
        attention_masks: torch.LongTensor,
    ) -> Dict[str, torch.Tensor]:
        """Extract the FERP-selected critical FDR and the final-layer FDR.

        The task-specific CLS hidden states correspond to the FDRs defined in
        the paper. The TASK-LVLM backbone is frozen during this extraction.
        """
        num_sequences = input_ids.shape[0]
        if images_clip.shape[0] != 1:
            raise ValueError(
                "DAEDALUS currently expects one image per batch, consistent "
                "with the released training configuration."
            )

        expanded_images = images_clip.expand(
            num_sequences, -1, -1, -1
        ).contiguous()
        cls_token_mask = self._build_cls_token_mask(
            input_ids=input_ids,
            cls_token_idx=self.cls_token_idx,
        )

        multimodal_inputs = self.prepare_inputs_labels_for_multimodal(
            input_ids,
            attention_masks,
            None,
            None,
            expanded_images,
        )
        (
            prepared_input_ids,
            prepared_attention_mask,
            past_key_values,
            inputs_embeds,
            _,
        ) = multimodal_inputs

        outputs = self.model(
            input_ids=prepared_input_ids,
            attention_mask=prepared_attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=None,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = outputs.hidden_states

        if not 0 <= self.critical_layer_idx < len(hidden_states):
            raise IndexError(
                f"Critical layer {self.critical_layer_idx} is outside the "
                f"available hidden-state range [0, {len(hidden_states) - 1}]."
            )

        critical_hidden_state = hidden_states[self.critical_layer_idx]
        final_hidden_state = hidden_states[-1]

        critical_fdr = critical_hidden_state[cls_token_mask]
        final_fdr = final_hidden_state[cls_token_mask]

        if critical_fdr.numel() == 0 or final_fdr.numel() == 0:
            raise RuntimeError(
                "No task-specific CLS representation was found after "
                "multimodal sequence alignment."
            )

        return {
            "critical_fdr": critical_fdr.detach().float(),
            "final_fdr": final_fdr.detach().float(),
        }

    def forward_aab(
        self,
        critical_fdr: torch.Tensor,
        final_fdr: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """AAB-labelled path: unchanged legacy SAEM modulation."""
        critical_fdr = torch.nan_to_num(
            critical_fdr.float(), nan=0.0, posinf=1e4, neginf=-1e4
        )
        final_fdr = torch.nan_to_num(
            final_fdr.float(), nan=0.0, posinf=1e4, neginf=-1e4
        )

        normalized_critical_fdr = self.model.fusion_norm_critical(
            F.normalize(critical_fdr, p=2, dim=-1)
        )
        normalized_final_fdr = self.model.fusion_norm_last(
            F.normalize(final_fdr, p=2, dim=-1)
        )

        # Final-layer task semantics act as a sample-adaptive adjudication reference.
        gamma = 0.5 + self.model.fusion_gamma(normalized_final_fdr)
        beta = 0.1 * self.model.fusion_beta(normalized_final_fdr)

        adjudicated_critical_fdr = (
            gamma * normalized_critical_fdr + beta
        )
        adjudicated_critical_fdr = 5.0 * torch.tanh(
            adjudicated_critical_fdr / 5.0
        )

        aab_gate = 0.2 + 0.1 * torch.tanh(
            self.model.fusion_base_gate
        )
        h_aab = (
            normalized_final_fdr
            + aab_gate * adjudicated_critical_fdr
        )

        return {
            "normalized_critical_fdr": normalized_critical_fdr,
            "normalized_final_fdr": normalized_final_fdr,
            "gamma": gamma,
            "beta": beta,
            "adjudicated_critical_fdr": adjudicated_critical_fdr,
            "aab_gate": aab_gate,
            "h_aab": h_aab,
            # Legacy output names retained for compatibility.
            "saem_gate": aab_gate,
            "h_saem": h_aab,
        }

    def forward_fet(
        self,
        normalized_final_fdr: torch.Tensor,
        adjudicated_critical_fdr: torch.Tensor,
        h_aab: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """FET-labelled path: unchanged legacy REDI discrepancy mapping."""
        # Model the post-adjudication offset between internal and final evidence.
        evolution_discrepancy = (
            normalized_final_fdr - adjudicated_critical_fdr
        )
        evolution_discrepancy = 5.0 * torch.tanh(
            evolution_discrepancy / 5.0
        )

        h_fet = self.model.fusion_residual_proj(
            evolution_discrepancy
        )
        fet_gate = 0.3 * torch.sigmoid(
            self.model.fusion_residual_gate
        )

        h_det = h_aab + fet_gate * h_fet
        h_det = torch.nan_to_num(
            h_det, nan=0.0, posinf=10.0, neginf=-10.0
        )

        return {
            "evolution_discrepancy": evolution_discrepancy,
            "h_fet": h_fet,
            "fet_gate": fet_gate,
            "h_redi": h_fet,
            "redi_gate": fet_gate,
            "h_det": h_det,
        }

    def forward_daedalus(
        self,
        critical_fdr: torch.Tensor,
        final_fdr: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Run the AAB/FET-labelled legacy paths and classification head."""
        aab_output = self.forward_aab(
            critical_fdr=critical_fdr,
            final_fdr=final_fdr,
        )
        fet_output = self.forward_fet(
            normalized_final_fdr=aab_output["normalized_final_fdr"],
            adjudicated_critical_fdr=aab_output[
                "adjudicated_critical_fdr"
            ],
            h_aab=aab_output["h_aab"],
        )

        logits = self.model.fusion_cls_head[0](
            fet_output["h_det"]
        )

        return {
            **aab_output,
            **fet_output,
            "logits": logits,
        }

    # Backward-compatible method aliases (do not alter any computations).
    def forward_saem(self, critical_fdr, final_fdr):
        return self.forward_aab(critical_fdr, final_fdr)

    def forward_redi(self, normalized_final_fdr, adjudicated_critical_fdr, h_saem):
        return self.forward_fet(normalized_final_fdr, adjudicated_critical_fdr,
                                h_aab=h_saem)

    # Backward-compatible wrappers for previously released experiment scripts.
    def forward_fusion_head(
        self,
        cls_feat_critical: torch.Tensor,
        cls_feat_last: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        output = self.forward_daedalus(
            critical_fdr=cls_feat_critical,
            final_fdr=cls_feat_last,
        )
        return {
            **output,
            "fusion_logits": output["logits"],
            "mod_critical": output["adjudicated_critical_fdr"],
            "diff_feat": output["evolution_discrepancy"],
            "residual_feat": output["h_fet"],
            "residual_gate": output["fet_gate"],
            "base_alpha": output["aab_gate"],
            "fused_feat": output["h_det"],
        }

    @torch.no_grad()
    def extract_fusion_features(
        self,
        images_clip: torch.FloatTensor,
        input_ids: torch.LongTensor,
        attention_masks: torch.LongTensor,
    ) -> Dict[str, torch.Tensor]:
        fdr_pair = self.extract_fdr_pair(
            images_clip=images_clip,
            input_ids=input_ids,
            attention_masks=attention_masks,
        )
        return {
            "cls_feat_critical": fdr_pair["critical_fdr"],
            "cls_feat_last": fdr_pair["final_fdr"],
        }
