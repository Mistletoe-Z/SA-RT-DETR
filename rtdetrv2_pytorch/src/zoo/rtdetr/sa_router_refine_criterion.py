"""Soft-label-only criterion for isolated SA router refinement."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core import register

__all__ = ["SARouterRefineCriterion"]


@register()
class SARouterRefineCriterion(nn.Module):
    """Weighted, per-image-normalised soft cross entropy."""

    def __init__(self, route_class_weights=(1.0, 1.0, 1.0)):
        super().__init__()
        if len(route_class_weights) < 2 or min(route_class_weights) <= 0:
            raise ValueError("route_class_weights must contain positive values")
        self.register_buffer(
            "route_class_weights",
            torch.tensor(route_class_weights, dtype=torch.float32),
        )

    def forward(self, outputs, targets, **kwargs):
        logits = outputs["sa_logits"]
        num_routes = logits.shape[1]
        if self.route_class_weights.numel() != num_routes:
            raise ValueError(
                "route_class_weights length does not match router logits: "
                f"{self.route_class_weights.numel()} != {num_routes}"
            )
        try:
            soft = torch.stack([
                torch.as_tensor(target["sa_soft_label"], device=logits.device,
                                dtype=logits.dtype).reshape(num_routes)
                for target in targets
            ])
        except KeyError as error:
            raise KeyError("Router refinement requires sa_soft_label") from error
        if (soft < 0).any() or not torch.allclose(
            soft.sum(dim=1),
            torch.ones(len(targets), device=logits.device, dtype=logits.dtype),
            atol=1e-6,
        ):
            raise ValueError("Invalid sa_soft_label probabilities")
        weighted_targets = soft * self.route_class_weights.to(logits.dtype)
        weighted_targets = weighted_targets / weighted_targets.sum(
            dim=1, keepdim=True
        ).clamp_min(torch.finfo(logits.dtype).eps)
        return {
            "loss_sa_router": -(
                weighted_targets * F.log_softmax(logits, dim=1)
            ).sum(dim=1).mean()
        }
