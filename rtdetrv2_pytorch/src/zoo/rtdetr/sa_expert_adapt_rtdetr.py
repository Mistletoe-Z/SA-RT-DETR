"""Frozen-router, single-expert adaptation model for SA-RT-DETRv2."""

import torch
import torch.nn as nn

from ...core import register
from .rtdetr_expert import RTDETRExpert

__all__ = ["SAExpertAdaptRTDETR"]


@register()
class SAExpertAdaptRTDETR(nn.Module):
    """Run one expert with a frozen router and optional backbone tuning."""

    __inject__ = [
        "backbone", "sa_router", "x_encoder", "x_decoder",
        "l_encoder", "l_decoder", "m_encoder", "m_decoder",
    ]
    route_names = ("x", "l", "m")

    def __init__(
        self, backbone, sa_router, x_encoder, x_decoder, l_encoder, l_decoder,
        m_encoder, m_decoder, fixed_expert, train_backbone=False,
    ):
        super().__init__()
        if fixed_expert not in self.route_names:
            raise ValueError(
                f"fixed_expert must be one of {self.route_names}, got "
                f"{fixed_expert!r}"
            )
        self.fixed_expert = fixed_expert
        self.fixed_route_id = self.route_names.index(fixed_expert)
        self.train_backbone = bool(train_backbone)
        self.backbone = backbone
        self.sa_router = sa_router
        self.experts = nn.ModuleDict({
            "x": RTDETRExpert(x_encoder, x_decoder),
            "l": RTDETRExpert(l_encoder, l_decoder),
            "m": RTDETRExpert(m_encoder, m_decoder),
        })
        self._set_trainable(self.backbone, self.train_backbone)
        self._set_trainable(self.sa_router, False)
        for name, expert in self.experts.items():
            self._set_trainable(expert, name == self.fixed_expert)

    @staticmethod
    def _set_trainable(module, trainable):
        for parameter in module.parameters():
            parameter.requires_grad = trainable

    def train(self, mode=True):
        """Keep router and inactive experts frozen during adaptation."""
        super().train(mode)
        if not self.train_backbone:
            self.backbone.eval()
        self.sa_router.eval()
        for name, expert in self.experts.items():
            if name != self.fixed_expert:
                expert.eval()
        return self

    def forward(self, images, targets=None):
        features = self.backbone(images)
        if len(features) != 3:
            raise ValueError(
                "Expected PResNet outputs [S3,S4,S5], got "
                f"{len(features)} levels"
            )
        outputs = self.experts[self.fixed_expert](
            features, targets if self.training else None
        )
        route_ids = torch.full(
            (images.shape[0],), self.fixed_route_id, dtype=torch.long,
            device=images.device,
        )
        if self.training:
            indices = torch.arange(images.shape[0], device=images.device)
            return {
                "route_ids": route_ids,
                "expert_outputs": {
                    self.fixed_expert: {"indices": indices, "outputs": outputs}
                },
            }
        outputs = dict(outputs)
        outputs["route_ids"] = route_ids
        return outputs

    def deploy(self):
        self.eval()
        for module in self.modules():
            if module is not self and hasattr(module, "convert_to_deploy"):
                module.convert_to_deploy()
        return self

