"""Frozen-backbone M-expert training with a frozen L output teacher."""

import torch
import torch.nn as nn

from ...core import register
from .rtdetr_expert import RTDETRExpert

__all__ = ["SAExpertMOutputDistillRTDETR"]


@register()
class SAExpertMOutputDistillRTDETR(nn.Module):
    """Train M only; L supplies detached final detection outputs."""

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
        self._set_trainable(self.sa_router, False)
        self._set_trainable(self.experts["x"], False)
        self._set_trainable(self.experts["l"], False)
        self._set_trainable(self.experts["m"], True)

    @staticmethod
    def _set_trainable(module, trainable):
        for parameter in module.parameters():
            parameter.requires_grad = trainable

    def train(self, mode=True):
        """Freeze non-M parameters and their normalization statistics."""
        super().train(mode)
        self.backbone.eval()
        self.sa_router.eval()
        self.experts["x"].eval()
        self.experts["l"].eval()
        return self

    def forward(self, images, targets=None):
        with torch.no_grad():
            backbone_features = self.backbone(images)
        if len(backbone_features) != 3:
            raise ValueError("Expected PResNet outputs [S3,S4,S5], got "
                             f"{len(backbone_features)} levels")
        if self.training:
            # L is in eval mode: stable final detection outputs only.
            with torch.no_grad():
                teacher_outputs = self.experts["l"](backbone_features)
            student_outputs = self.experts["m"](backbone_features, targets)
            indices = torch.arange(images.shape[0], device=images.device)
            route_ids = torch.full((images.shape[0],), 2, dtype=torch.long,
                                   device=images.device)
            return {
                "route_ids": route_ids,
                "expert_outputs": {"m": {"indices": indices,
                                        "outputs": student_outputs}},
                "teacher_outputs": teacher_outputs,
            }
        outputs = dict(self.experts["m"](backbone_features))
        outputs["route_ids"] = torch.full((images.shape[0],), 2,
                                          dtype=torch.long, device=images.device)
        return outputs

    def deploy(self):
        self.eval()
        for module in self.modules():
            if module is not self and hasattr(module, "convert_to_deploy"):
                module.convert_to_deploy()
        return self
