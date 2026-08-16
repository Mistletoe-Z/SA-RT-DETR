"""Detection-only loss for isolated SA expert-adaptation stages."""

import torch
import torch.nn as nn

from ...core import register

__all__ = ["SAExpertAdaptCriterion"]


@register()
class SAExpertAdaptCriterion(nn.Module):
    """Apply ordinary RT-DETR detection loss to one fixed expert.

    No SA target, routing logit, or router loss is accepted by this class.
    """

    __inject__ = ["detection_criterion"]

    def __init__(
        self,
        detection_criterion,
        expert_name,
        hybrid_matching_enabled=False,
        hybrid_focus_class_id=24,
        hybrid_focus_repeat=4,
        hybrid_other_repeat=1,
        hybrid_loss_weight=1.0,
    ):
        super().__init__()
        if expert_name not in ("x", "m"):
            raise ValueError("expert_name must be 'x' or 'm'")
        self.detection_criterion = detection_criterion
        self.expert_name = expert_name
        self.hybrid_matching_enabled = bool(hybrid_matching_enabled)
        self.hybrid_focus_class_id = int(hybrid_focus_class_id)
        self.hybrid_focus_repeat = int(hybrid_focus_repeat)
        self.hybrid_other_repeat = int(hybrid_other_repeat)
        self.hybrid_loss_weight = float(hybrid_loss_weight)
        self.hybrid_diagnostics = {}
        if self.hybrid_matching_enabled:
            if self.expert_name != "x":
                raise ValueError("competition25 hybrid matching is X-only")
            if self.hybrid_focus_repeat < 1:
                raise ValueError("hybrid_focus_repeat must be at least one")
            if self.hybrid_other_repeat != 1:
                raise ValueError(
                    "H2 requires non-focus classes exactly once in aux targets"
                )
            if self.hybrid_loss_weight <= 0:
                raise ValueError("hybrid_loss_weight must be positive")

    def _hybrid_targets(self, targets, aux_num_queries):
        repeated = []
        focus_total = 0
        unique_focus_total = 0
        for image_index, target in enumerate(targets):
            labels = target["labels"]
            boxes = target["boxes"]
            if labels.ndim != 1 or boxes.shape != (len(labels), 4):
                raise ValueError(
                    f"invalid detection target shape at image {image_index}"
                )
            base = torch.arange(len(labels), device=labels.device)
            focus = base[labels == self.hybrid_focus_class_id]
            indices = torch.cat([
                base,
                *[focus for _ in range(self.hybrid_focus_repeat - 1)],
            ])
            if len(indices) > aux_num_queries:
                raise ValueError(
                    f"image {image_index} needs {len(indices)} hybrid targets "
                    f"but only {aux_num_queries} auxiliary queries exist"
                )
            repeated.append({
                "labels": labels.index_select(0, indices),
                "boxes": boxes.index_select(0, indices),
            })
            focus_total += len(focus) * self.hybrid_focus_repeat
            unique_focus_total += len(focus)
        self.hybrid_diagnostics = {
            "matched_total": float(sum(len(t["labels"]) for t in repeated)),
            "matched_focus": float(focus_total),
            "unique_focus": float(unique_focus_total),
        }
        return repeated

    def forward(self, outputs, targets, **kwargs):
        routed = outputs.get("expert_outputs", {}).get(self.expert_name)
        if routed is None:
            raise RuntimeError(
                f"Fixed expert {self.expert_name!r} produced no training output"
            )
        if routed["indices"].numel() != len(targets):
            raise RuntimeError("Expert adaptation must process the full batch")
        expert_outputs = routed["outputs"]
        hybrid_outputs = expert_outputs.get("hybrid_outputs")
        if self.hybrid_matching_enabled and hybrid_outputs is None:
            raise RuntimeError("hybrid matching enabled but decoder emitted no aux branch")
        if not self.hybrid_matching_enabled and hybrid_outputs is not None:
            raise RuntimeError("decoder emitted hybrid outputs but criterion disabled them")

        main_outputs = {
            key: value for key, value in expert_outputs.items()
            if key != "hybrid_outputs"
        }
        losses = self.detection_criterion(main_outputs, targets, **kwargs)
        prefixed = {
            f"{self.expert_name}_{key}": value
            for key, value in losses.items()
        }
        if hybrid_outputs is not None:
            aux_num_queries = int(hybrid_outputs["pred_logits"].shape[1])
            hybrid_targets = self._hybrid_targets(targets, aux_num_queries)
            hybrid_losses = self.detection_criterion(
                hybrid_outputs, hybrid_targets, **kwargs
            )
            prefixed.update({
                f"{self.expert_name}_h2_{key}": (
                    value * self.hybrid_loss_weight
                )
                for key, value in hybrid_losses.items()
            })
        else:
            self.hybrid_diagnostics = {}
        return prefixed

