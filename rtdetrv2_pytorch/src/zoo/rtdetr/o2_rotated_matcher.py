"""Hungarian matcher for mixed real-OBB and weak-HBB O2-X targets."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from ...core import register
from .o2_rotated_ops import (
    pairwise_chamfer_cost,
    pairwise_hbox_giou,
    pairwise_kld_cost,
)

__all__ = ["O2MixedHungarianMatcher"]


@register()
class O2MixedHungarianMatcher(nn.Module):
    """O2 costs 2:5:2 for true OBB; HBB costs for weak aircraft labels."""

    def __init__(
        self,
        cost_class=2.0,
        cost_chamfer=5.0,
        cost_kld=2.0,
        alpha=0.25,
        gamma=2.0,
    ):
        super().__init__()
        self.cost_class = float(cost_class)
        self.cost_chamfer = float(cost_chamfer)
        self.cost_kld = float(cost_kld)
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    @torch.no_grad()
    def forward(self, outputs, targets):
        all_indices = []
        for logits, pred_hboxes, pred_rboxes, target in zip(
            outputs["pred_logits"],
            outputs["pred_boxes"],
            outputs["pred_rboxes"],
            targets,
        ):
            labels = target["labels"]
            if labels.numel() == 0:
                empty = torch.zeros(0, dtype=torch.int64)
                all_indices.append((empty, empty))
                continue
            probabilities = logits.sigmoid()[:, labels]
            negative = (1 - self.alpha) * probabilities.pow(self.gamma) * (
                -(1 - probabilities + 1e-8).log()
            )
            positive = self.alpha * (1 - probabilities).pow(self.gamma) * (
                -(probabilities + 1e-8).log()
            )
            class_cost = positive - negative

            target_hboxes = target["boxes"]
            target_rboxes = target["rboxes"]
            obb_valid = target["obb_valid"].bool()
            geometry = pred_hboxes.new_empty(
                (pred_hboxes.shape[0], target_hboxes.shape[0])
            )
            if obb_valid.any():
                geometry[:, obb_valid] = (
                    self.cost_chamfer
                    * pairwise_chamfer_cost(pred_rboxes, target_rboxes[obb_valid])
                    + self.cost_kld
                    * pairwise_kld_cost(pred_rboxes, target_rboxes[obb_valid])
                )
            if (~obb_valid).any():
                weak_targets = target_hboxes[~obb_valid]
                geometry[:, ~obb_valid] = (
                    self.cost_chamfer
                    * torch.cdist(pred_hboxes, weak_targets, p=1)
                    - self.cost_kld
                    * pairwise_hbox_giou(pred_hboxes, weak_targets)
                )
            cost = self.cost_class * class_cost + geometry
            source, destination = linear_sum_assignment(cost.cpu())
            all_indices.append((
                torch.as_tensor(source, dtype=torch.int64),
                torch.as_tensor(destination, dtype=torch.int64),
            ))
        return {"indices": all_indices}
