"""Router-only refinement model isolated from the normal SA training path."""

import torch
import torch.nn as nn

from ...core import register
from .rtdetr_expert import RTDETRExpert

__all__ = ["SARouterRefineRTDETR"]


@register()
class SARouterRefineRTDETR(nn.Module):
    """Keep a full SA checkpoint while optimising only the SA router.

    Experts stay registered so this stage's checkpoint can be loaded directly
    by the later full routed model, but they are never executed here.
    """

    __inject__ = [
        "backbone", "sa_router", "x_encoder", "x_decoder",
        "l_encoder", "l_decoder", "m_encoder", "m_decoder",
    ]

    def __init__(
        self, backbone, sa_router, x_encoder, x_decoder, l_encoder, l_decoder,
        m_encoder, m_decoder,
    ):
        super().__init__()
        self.backbone = backbone
        self.sa_router = sa_router
        self.experts = nn.ModuleDict({
            "x": RTDETRExpert(x_encoder, x_decoder),
            "l": RTDETRExpert(l_encoder, l_decoder),
            "m": RTDETRExpert(m_encoder, m_decoder),
        })
        self._set_trainable(self.backbone, False)
        self._set_trainable(self.experts, False)
        self._set_trainable(self.sa_router, True)

    @staticmethod
    def _set_trainable(module, trainable):
        for parameter in module.parameters():
            parameter.requires_grad = trainable

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        self.experts.eval()
        return self

    def forward(self, images, targets=None):
        with torch.no_grad():
            features = self.backbone(images)
        result = self.sa_router(features[-1])
        return {
            "sa_logits": result["logits"],
            "sa_probs": result["probs"],
            "route_ids": result["route_ids"],
        }
