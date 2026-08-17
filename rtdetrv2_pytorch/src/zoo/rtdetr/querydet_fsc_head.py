"""QueryDet-style FSC head on a frozen PResNet feature pyramid.

The detector retains QueryDet's two defining pieces: a RetinaNet-style dense
FPN head and a coarse query branch that selects regions for the highest-
resolution prediction level.  Dense PyTorch tensors are used instead of
spconv; this preserves detection semantics while intentionally not claiming
the original sparse-compute speedup.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou

from ...core import register

__all__ = ["QueryDetFSCHead", "QueryDetFSCCriterion"]


def conv_block(channels):
    return nn.Sequential(
        nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        nn.GroupNorm(32, channels),
        nn.ReLU(inplace=True),
    )


def cxcywh_to_xyxy(boxes):
    center, size = boxes.split(2, dim=-1)
    return torch.cat((center - size / 2, center + size / 2), dim=-1)


def xyxy_to_cxcywh(boxes):
    low, high = boxes.split(2, dim=-1)
    return torch.cat(((low + high) / 2, high - low), dim=-1)


@register()
class QueryDetFSCHead(nn.Module):
    """P2-P5 FPN Retina head with a P3-to-P2 query gate."""

    def __init__(
        self, in_channels=(256, 512, 1024, 2048), hidden_dim=256,
        num_convs=4, anchor_sizes=(16, 32, 64, 128),
        aspect_ratios=(0.5, 1.0, 2.0), query_threshold=0.15,
        num_classes=25, fsc_class_id=24,
    ):
        super().__init__()
        if len(in_channels) != 4 or len(anchor_sizes) != 4:
            raise ValueError("QueryDet FSC expects PResNet S2/S3/S4/S5")
        self.anchor_sizes = tuple(float(value) for value in anchor_sizes)
        self.aspect_ratios = tuple(float(value) for value in aspect_ratios)
        self.query_threshold = float(query_threshold)
        self.num_classes = int(num_classes)
        self.fsc_class_id = int(fsc_class_id)
        self.lateral = nn.ModuleList([
            nn.Conv2d(channels, hidden_dim, 1) for channels in in_channels
        ])
        self.output = nn.ModuleList([
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1)
            for _ in in_channels
        ])
        self.cls_tower = nn.Sequential(
            *[conv_block(hidden_dim) for _ in range(num_convs)]
        )
        self.box_tower = nn.Sequential(
            *[conv_block(hidden_dim) for _ in range(num_convs)]
        )
        anchors_per_location = len(self.aspect_ratios)
        self.cls_logits = nn.Conv2d(
            hidden_dim, anchors_per_location, 3, padding=1
        )
        self.box_deltas = nn.Conv2d(
            hidden_dim, anchors_per_location * 4, 3, padding=1
        )
        self.query_head = nn.Sequential(
            conv_block(hidden_dim),
            nn.Conv2d(hidden_dim, 1, 1),
        )
        prior = 0.01
        nn.init.constant_(self.cls_logits.bias, -math.log((1 - prior) / prior))
        nn.init.constant_(self.query_head[-1].bias, -math.log((1 - prior) / prior))

    def _fpn(self, features):
        if len(features) != 4:
            raise ValueError(f"Expected four backbone levels, got {len(features)}")
        lateral = [layer(value) for layer, value in zip(self.lateral, features)]
        for index in range(2, -1, -1):
            lateral[index] = lateral[index] + F.interpolate(
                lateral[index + 1], size=lateral[index].shape[-2:],
                mode="nearest",
            )
        return [layer(value) for layer, value in zip(self.output, lateral)]

    def _anchors(self, height, width, stride, size, device, dtype):
        y, x = torch.meshgrid(
            torch.arange(height, device=device, dtype=dtype),
            torch.arange(width, device=device, dtype=dtype), indexing="ij",
        )
        center = torch.stack(((x + 0.5) * stride, (y + 0.5) * stride), -1)
        anchors = []
        for ratio in self.aspect_ratios:
            anchor_w = size / math.sqrt(ratio)
            anchor_h = size * math.sqrt(ratio)
            wh = center.new_tensor([anchor_w, anchor_h]).expand_as(center)
            anchors.append(torch.cat((center, wh), dim=-1).reshape(-1, 4))
        return torch.stack(anchors, dim=1).reshape(-1, 4)

    @staticmethod
    def _decode(anchors, deltas):
        centers = anchors[:, :2] + deltas[..., :2] * anchors[:, 2:]
        sizes = anchors[:, 2:] * deltas[..., 2:].clamp(-6, 6).exp()
        return torch.cat((centers, sizes), dim=-1)

    def forward(self, features, image_size):
        pyramid = self._fpn(features)
        query_logits = self.query_head(pyramid[1])
        raw_logits, raw_deltas, anchors = [], [], []
        decoded = []
        image_h, image_w = image_size
        for index, (feature, base_size) in enumerate(
            zip(pyramid, self.anchor_sizes)
        ):
            cls = self.cls_logits(self.cls_tower(feature))
            box = self.box_deltas(self.box_tower(feature))
            batch, anchor_count, height, width = cls.shape
            cls = cls.permute(0, 2, 3, 1).reshape(batch, -1)
            box = box.view(batch, anchor_count, 4, height, width)
            box = box.permute(0, 3, 4, 1, 2).reshape(batch, -1, 4)
            stride = image_w / width
            level_anchors = self._anchors(
                height, width, stride, base_size, feature.device, feature.dtype
            )
            if index == 0 and not self.training:
                query = F.interpolate(
                    query_logits.sigmoid(), size=(height, width), mode="nearest"
                ).flatten(1)
                query = query.unsqueeze(-1).expand(-1, -1, anchor_count)
                query = query.reshape(batch, -1)
                cls = cls.masked_fill(query < self.query_threshold, -20.0)
            raw_logits.append(cls)
            raw_deltas.append(box)
            anchors.append(level_anchors)
            decoded.append(self._decode(level_anchors, box))
        local_logits = torch.cat(raw_logits, dim=1)
        boxes = torch.cat(decoded, dim=1)
        normalizer = boxes.new_tensor([image_w, image_h, image_w, image_h])
        boxes = (boxes / normalizer).clamp(0, 1)
        logits = local_logits.new_full(
            (local_logits.shape[0], local_logits.shape[1], self.num_classes),
            -20.0,
        )
        logits[..., self.fsc_class_id] = local_logits
        return {
            "pred_logits": logits,
            "pred_boxes": boxes,
            "querydet_cls_logits": local_logits,
            "querydet_box_deltas": torch.cat(raw_deltas, dim=1),
            "querydet_anchors": torch.cat(anchors, dim=0),
            "querydet_query_logits": query_logits,
            "image_size": tuple(image_size),
        }


@register()
class QueryDetFSCCriterion(nn.Module):
    """Retina focal/box losses plus QueryDet coarse query supervision."""

    def __init__(self, positive_iou=0.5, negative_iou=0.4,
                 focal_alpha=0.25, focal_gamma=2.0,
                 box_loss_weight=2.0, query_loss_weight=1.0,
                 fsc_class_id=24):
        super().__init__()
        self.positive_iou = float(positive_iou)
        self.negative_iou = float(negative_iou)
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.box_loss_weight = float(box_loss_weight)
        self.query_loss_weight = float(query_loss_weight)
        self.fsc_class_id = int(fsc_class_id)

    def _focal(self, logits, targets, valid=None):
        probability = logits.sigmoid()
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = probability * targets + (1 - probability) * (1 - targets)
        alpha_t = self.focal_alpha * targets + (1 - self.focal_alpha) * (1 - targets)
        loss = ce * (1 - p_t).pow(self.focal_gamma) * alpha_t
        return loss[valid].sum() if valid is not None else loss.sum()

    @staticmethod
    def _encode(anchors, boxes):
        center = (boxes[:, :2] - anchors[:, :2]) / anchors[:, 2:]
        size = (boxes[:, 2:] / anchors[:, 2:]).clamp_min(1e-6).log()
        return torch.cat((center, size), dim=-1)

    def forward(self, outputs, targets, **kwargs):
        logits = outputs["querydet_cls_logits"]
        deltas = outputs["querydet_box_deltas"]
        anchors = outputs["querydet_anchors"]
        anchor_xyxy = cxcywh_to_xyxy(anchors)
        image_h, image_w = outputs["image_size"]
        cls_loss = logits.new_zeros(())
        box_loss = logits.new_zeros(())
        positives = 0
        for batch_index, target in enumerate(targets):
            labels = target["labels"]
            if labels.numel() and (labels != self.fsc_class_id).any():
                raise ValueError("bin0 contains a non-FSC training label")
            gt = target["boxes"]
            if not gt.numel():
                cls_loss = cls_loss + self._focal(
                    logits[batch_index], torch.zeros_like(logits[batch_index])
                )
                continue
            gt = gt * gt.new_tensor([image_w, image_h, image_w, image_h])
            gt_xyxy = cxcywh_to_xyxy(gt)
            ious = box_iou(anchor_xyxy, gt_xyxy)
            best_iou, matched = ious.max(dim=1)
            positive = best_iou >= self.positive_iou
            positive[ious.argmax(dim=0)] = True
            valid = positive | (best_iou < self.negative_iou)
            cls_targets = positive.to(logits.dtype)
            cls_loss = cls_loss + self._focal(
                logits[batch_index], cls_targets, valid
            )
            if positive.any():
                encoded = self._encode(
                    anchors[positive], gt[matched[positive]]
                )
                box_loss = box_loss + F.smooth_l1_loss(
                    deltas[batch_index][positive], encoded,
                    beta=1 / 9, reduction="sum",
                )
                positives += int(positive.sum())

        query_logits = outputs["querydet_query_logits"]
        query_targets = torch.zeros_like(query_logits)
        qh, qw = query_logits.shape[-2:]
        for batch_index, target in enumerate(targets):
            for box in target["boxes"]:
                cx, cy, width, height = box
                x0 = max(0, int((cx - width / 2) * qw))
                x1 = min(qw - 1, int((cx + width / 2) * qw))
                y0 = max(0, int((cy - height / 2) * qh))
                y1 = min(qh - 1, int((cy + height / 2) * qh))
                query_targets[batch_index, 0, y0:y1 + 1, x0:x1 + 1] = 1
        query_loss = self._focal(query_logits, query_targets)
        normalizer = max(positives, 1)
        return {
            "loss_fsc_cls": cls_loss / normalizer,
            "loss_fsc_box": box_loss * self.box_loss_weight / normalizer,
            "loss_fsc_query": query_loss * self.query_loss_weight / normalizer,
        }
