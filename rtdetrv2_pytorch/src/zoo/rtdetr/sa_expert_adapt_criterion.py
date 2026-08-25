"""Detection-only loss for the isolated SA expert-adaptation stage."""

import torch.nn as nn

from ...core import register

__all__ = ["SAExpertAdaptCriterion"]


@register()
class SAExpertAdaptCriterion(nn.Module):
    """Apply ordinary RT-DETR detection loss to one fixed expert.

    No SA target, routing logit, or router loss is accepted by this class.
    """

    __inject__ = ["detection_criterion"]

    def __init__(self, detection_criterion, expert_name):
        super().__init__()
        if expert_name not in ("x", "l", "m"):
            raise ValueError("expert_name must be 'x', 'l' or 'm'")
        self.detection_criterion = detection_criterion
        self.expert_name = expert_name

    def forward(self, outputs, targets, **kwargs):
        routed = outputs.get("expert_outputs", {}).get(self.expert_name)
        if routed is None:
            raise RuntimeError(
                f"Fixed expert {self.expert_name!r} produced no training output"
            )
        if routed["indices"].numel() != len(targets):
            raise RuntimeError("Expert adaptation must process the full batch")
        losses = self.detection_criterion(routed["outputs"], targets, **kwargs)
        return {
            f"{self.expert_name}_{key}": value
            for key, value in losses.items()
        }

