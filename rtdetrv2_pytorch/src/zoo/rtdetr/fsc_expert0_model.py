"""Frozen SA-RT-DETR trunk with one trainable FSC expert0."""

import torch
import torch.nn as nn

from ...core import register
from .rtdetr_expert import RTDETRExpert

__all__ = ["FSCExpert0Model"]


@register()
class FSCExpert0Model(nn.Module):
    """Preserve X/L/M and the router while training only ``fsc_head``."""

    __inject__ = [
        "backbone", "sa_router", "fsc_head",
        "x_encoder", "x_decoder", "l_encoder", "l_decoder",
        "m_encoder", "m_decoder",
    ]

    def __init__(
        self, backbone, sa_router, fsc_head,
        x_encoder, x_decoder, l_encoder, l_decoder, m_encoder, m_decoder,
    ):
        super().__init__()
        self.backbone = backbone
        self.sa_router = sa_router
        self.fsc_head = fsc_head
        self.experts = nn.ModuleDict({
            "x": RTDETRExpert(x_encoder, x_decoder),
            "l": RTDETRExpert(l_encoder, l_decoder),
            "m": RTDETRExpert(m_encoder, m_decoder),
        })
        self._set_trainable(self.backbone, False)
        self._set_trainable(self.sa_router, False)
        self._set_trainable(self.experts, False)
        self._set_trainable(self.fsc_head, True)

    @staticmethod
    def _set_trainable(module, trainable):
        for parameter in module.parameters():
            parameter.requires_grad = trainable

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        self.sa_router.eval()
        self.experts.eval()
        self.fsc_head.train(mode)
        return self

    def forward(self, images, targets=None):
        with torch.no_grad():
            features = self.backbone(images)
        outputs = self.fsc_head(
            features, image_size=images.shape[-2:], targets=targets
        )
        outputs["route_ids"] = torch.zeros(
            images.shape[0], dtype=torch.long, device=images.device
        )
        return outputs

    def deploy(self):
        self.eval()
        return self

