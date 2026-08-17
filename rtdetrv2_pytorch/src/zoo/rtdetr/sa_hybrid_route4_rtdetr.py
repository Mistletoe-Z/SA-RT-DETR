"""Four-route inference model with a dense FSC expert0 and X/L/M RT-DETR."""

import torch
import torch.nn as nn
from torchvision.ops import nms

from ...core import register
from .rtdetr_expert import RTDETRExpert

__all__ = ["SAHybridRoute4RTDETR"]


def cxcywh_to_xyxy(boxes):
    center, size = boxes.split(2, dim=-1)
    return torch.cat((center - size / 2, center + size / 2), dim=-1)


@register()
class SAHybridRoute4RTDETR(nn.Module):
    """Inference-only FSC/X/L/M routing with global class id 24 for FSC."""

    __inject__ = [
        "backbone", "sa_router", "fsc_head",
        "x_encoder", "x_decoder", "l_encoder", "l_decoder",
        "m_encoder", "m_decoder",
    ]
    route_names = ("fsc", "x", "l", "m")

    def __init__(
        self, backbone, sa_router, fsc_head,
        x_encoder, x_decoder, l_encoder, l_decoder, m_encoder, m_decoder,
        fsc_class_id=24, fsc_nms_iou=0.6, num_queries=300,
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
        self.fsc_class_id = int(fsc_class_id)
        self.fsc_nms_iou = float(fsc_nms_iou)
        self.num_queries = int(num_queries)
        for parameter in self.parameters():
            parameter.requires_grad = False

    @staticmethod
    def _select(features, indices):
        return [feature.index_select(0, indices) for feature in features]

    def _compress_fsc(self, outputs):
        local_logits = outputs["pred_logits"][..., self.fsc_class_id]
        boxes = outputs["pred_boxes"]
        batch = boxes.shape[0]
        result_logits = local_logits.new_full(
            (batch, self.num_queries, outputs["pred_logits"].shape[-1]), -80.0
        )
        result_boxes = boxes.new_zeros((batch, self.num_queries, 4))
        for index in range(batch):
            scores = local_logits[index].sigmoid()
            keep = nms(
                cxcywh_to_xyxy(boxes[index]), scores, self.fsc_nms_iou
            )[:self.num_queries]
            count = len(keep)
            if count:
                result_boxes[index, :count] = boxes[index, keep]
                result_logits[index, :count, self.fsc_class_id] = local_logits[
                    index, keep
                ]
        return result_logits, result_boxes

    def forward(self, images, targets=None):
        if self.training:
            raise RuntimeError("SAHybridRoute4RTDETR is inference-only")
        features = self.backbone(images)
        sa_result = self.sa_router(features[-1])
        route_ids = sa_result["route_ids"]
        logits = images.new_full(
            (images.shape[0], self.num_queries, 25), -80.0
        )
        boxes = images.new_zeros((images.shape[0], self.num_queries, 4))
        for route_id, name in enumerate(self.route_names):
            indices = torch.nonzero(route_ids == route_id, as_tuple=True)[0]
            if not len(indices):
                continue
            selected = self._select(features, indices)
            if name == "fsc":
                dense = self.fsc_head(selected, image_size=images.shape[-2:])
                route_logits, route_boxes = self._compress_fsc(dense)
            else:
                # QueryDet exposes S2 as an extra first level; legacy experts
                # must still receive their original S3/S4/S5 tensors.
                legacy_features = selected[-3:]
                output = self.experts[name](legacy_features)
                route_logits = output["pred_logits"]
                route_boxes = output["pred_boxes"]
            logits.index_copy_(0, indices, route_logits)
            boxes.index_copy_(0, indices, route_boxes)
        return {
            "pred_logits": logits,
            "pred_boxes": boxes,
            "route_ids": route_ids,
            "sa_logits": sa_result["logits"],
            "sa_probs": sa_result["probs"],
        }

    def deploy(self):
        self.eval()
        return self
