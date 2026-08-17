"""YOLO11L-style P3/P4/P5 neck, DFL head, and task-aligned FSC loss."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou

from ...core import register

__all__ = ["YOLO11LFSCHead", "YOLO11LFSCCriterion"]


class Conv(nn.Module):
    def __init__(self, c1, c2, kernel=1, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(
            c1, c2, kernel, stride, kernel // 2, groups=groups, bias=False
        )
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, value):
        return self.act(self.bn(self.conv(value)))


class Bottleneck(nn.Module):
    def __init__(self, channels, shortcut=True):
        super().__init__()
        self.cv1 = Conv(channels, channels, 3)
        self.cv2 = Conv(channels, channels, 3)
        self.shortcut = shortcut

    def forward(self, value):
        output = self.cv2(self.cv1(value))
        return value + output if self.shortcut else output


class C3k2(nn.Module):
    """YOLO11 C3k2/C2f-style split, bottleneck, and concatenate block."""

    def __init__(self, c1, c2, repeats=2):
        super().__init__()
        hidden = c2 // 2
        self.cv1 = Conv(c1, hidden * 2, 1)
        self.blocks = nn.ModuleList([
            Bottleneck(hidden, shortcut=True) for _ in range(repeats)
        ])
        self.cv2 = Conv(hidden * (2 + repeats), c2, 1)

    def forward(self, value):
        pieces = list(self.cv1(value).chunk(2, dim=1))
        for block in self.blocks:
            pieces.append(block(pieces[-1]))
        return self.cv2(torch.cat(pieces, dim=1))


def xyxy_to_cxcywh(boxes):
    low, high = boxes.split(2, dim=-1)
    return torch.cat(((low + high) / 2, high - low), dim=-1)


def cxcywh_to_xyxy(boxes):
    center, size = boxes.split(2, dim=-1)
    return torch.cat((center - size / 2, center + size / 2), dim=-1)


@register()
class YOLO11LFSCHead(nn.Module):
    """YOLO11L head only; PResNet remains the shared frozen backbone."""

    def __init__(
        self, in_channels=(512, 1024, 2048), reg_max=16,
        num_classes=25, fsc_class_id=24,
    ):
        super().__init__()
        if len(in_channels) != 3:
            raise ValueError("YOLO11L FSC expects S3/S4/S5")
        self.reg_max = int(reg_max)
        self.num_classes = int(num_classes)
        self.fsc_class_id = int(fsc_class_id)
        self.s3 = Conv(in_channels[0], 256, 1)
        self.s4 = Conv(in_channels[1], 512, 1)
        self.s5 = Conv(in_channels[2], 512, 1)
        self.top4 = C3k2(512 + 512, 512, repeats=2)
        self.top3 = C3k2(512 + 256, 256, repeats=2)
        self.down3 = Conv(256, 256, 3, 2)
        self.pan4 = C3k2(256 + 512, 512, repeats=2)
        self.down4 = Conv(512, 512, 3, 2)
        self.pan5 = C3k2(512 + 512, 512, repeats=2)
        channels = (256, 512, 512)
        self.reg_heads = nn.ModuleList([
            nn.Sequential(
                Conv(c, 256, 3), Conv(256, 256, 3),
                nn.Conv2d(256, 4 * self.reg_max, 1),
            ) for c in channels
        ])
        self.cls_heads = nn.ModuleList([
            nn.Sequential(
                Conv(c, 256, 3), Conv(256, 256, 3), nn.Conv2d(256, 1, 1),
            ) for c in channels
        ])
        prior = 0.01
        for head in self.cls_heads:
            nn.init.constant_(head[-1].bias, -math.log((1 - prior) / prior))
        self.register_buffer(
            "dfl_project", torch.arange(self.reg_max, dtype=torch.float32),
            persistent=False,
        )

    @staticmethod
    def _points(height, width, stride, device, dtype):
        y, x = torch.meshgrid(
            torch.arange(height, device=device, dtype=dtype),
            torch.arange(width, device=device, dtype=dtype), indexing="ij",
        )
        return torch.stack((x + 0.5, y + 0.5), dim=-1).reshape(-1, 2) * stride

    def forward(self, features, image_size):
        if len(features) == 4:
            features = features[1:]
        if len(features) != 3:
            raise ValueError(f"Expected S3/S4/S5, got {len(features)} levels")
        p3, p4, p5 = self.s3(features[0]), self.s4(features[1]), self.s5(features[2])
        n4 = self.top4(torch.cat((F.interpolate(p5, size=p4.shape[-2:], mode="nearest"), p4), 1))
        n3 = self.top3(torch.cat((F.interpolate(n4, size=p3.shape[-2:], mode="nearest"), p3), 1))
        n4_out = self.pan4(torch.cat((self.down3(n3), n4), 1))
        n5_out = self.pan5(torch.cat((self.down4(n4_out), p5), 1))
        levels = (n3, n4_out, n5_out)
        image_h, image_w = image_size
        raw_reg, raw_cls, points, strides, decoded = [], [], [], [], []
        for feature, reg_head, cls_head in zip(
            levels, self.reg_heads, self.cls_heads
        ):
            batch, _, height, width = feature.shape
            stride = image_w / width
            regression = reg_head(feature).view(
                batch, 4, self.reg_max, height, width
            ).permute(0, 3, 4, 1, 2).reshape(batch, -1, 4, self.reg_max)
            classification = cls_head(feature).permute(0, 2, 3, 1).reshape(batch, -1)
            level_points = self._points(
                height, width, stride, feature.device, feature.dtype
            )
            distance = (
                regression.float().softmax(-1)
                * self.dfl_project.to(regression.device)
            ).sum(-1).to(regression.dtype) * stride
            xyxy = torch.cat((
                level_points - distance[..., :2],
                level_points + distance[..., 2:],
            ), dim=-1)
            raw_reg.append(regression)
            raw_cls.append(classification)
            points.append(level_points)
            strides.append(level_points.new_full((len(level_points),), stride))
            decoded.append(xyxy)
        local_logits = torch.cat(raw_cls, 1)
        boxes_xyxy = torch.cat(decoded, 1)
        normalizer = boxes_xyxy.new_tensor([image_w, image_h, image_w, image_h])
        boxes = (xyxy_to_cxcywh(boxes_xyxy) / normalizer).clamp(0, 1)
        logits = local_logits.new_full(
            (local_logits.shape[0], local_logits.shape[1], self.num_classes),
            -20.0,
        )
        logits[..., self.fsc_class_id] = local_logits
        return {
            "pred_logits": logits,
            "pred_boxes": boxes,
            "yolo_cls_logits": local_logits,
            "yolo_reg_dist": torch.cat(raw_reg, 1),
            "yolo_points": torch.cat(points, 0),
            "yolo_strides": torch.cat(strides, 0),
            "yolo_boxes_xyxy": boxes_xyxy,
            "image_size": tuple(image_size),
        }


def aligned_ciou(pred, target, eps=1e-7):
    inter_low = torch.maximum(pred[:, :2], target[:, :2])
    inter_high = torch.minimum(pred[:, 2:], target[:, 2:])
    inter = (inter_high - inter_low).clamp_min(0).prod(-1)
    pred_wh = (pred[:, 2:] - pred[:, :2]).clamp_min(eps)
    target_wh = (target[:, 2:] - target[:, :2]).clamp_min(eps)
    union = pred_wh.prod(-1) + target_wh.prod(-1) - inter + eps
    iou = inter / union
    pred_center = (pred[:, :2] + pred[:, 2:]) / 2
    target_center = (target[:, :2] + target[:, 2:]) / 2
    center_distance = (pred_center - target_center).square().sum(-1)
    enclosing_low = torch.minimum(pred[:, :2], target[:, :2])
    enclosing_high = torch.maximum(pred[:, 2:], target[:, 2:])
    diagonal = (enclosing_high - enclosing_low).square().sum(-1) + eps
    v = (4 / math.pi ** 2) * (
        torch.atan(target_wh[:, 0] / target_wh[:, 1])
        - torch.atan(pred_wh[:, 0] / pred_wh[:, 1])
    ).square()
    with torch.no_grad():
        alpha = v / (1 - iou + v + eps)
    return iou - center_distance / diagonal - alpha * v


@register()
class YOLO11LFSCCriterion(nn.Module):
    """Task-aligned assignment with BCE, CIoU, and DFL losses."""

    def __init__(self, topk=10, alpha=0.5, beta=6.0, reg_max=16,
                 box_weight=7.5, cls_weight=0.5, dfl_weight=1.5,
                 fsc_class_id=24):
        super().__init__()
        self.topk, self.alpha, self.beta = int(topk), float(alpha), float(beta)
        self.reg_max = int(reg_max)
        self.box_weight = float(box_weight)
        self.cls_weight = float(cls_weight)
        self.dfl_weight = float(dfl_weight)
        self.fsc_class_id = int(fsc_class_id)

    def _assign(self, scores, boxes, points, gt):
        if not len(gt):
            return torch.zeros_like(scores, dtype=torch.bool), scores.new_zeros(scores.shape), torch.zeros_like(scores, dtype=torch.long)
        ious = box_iou(boxes.detach(), gt)
        inside = (
            (points[:, None, 0] > gt[None, :, 0])
            & (points[:, None, 0] < gt[None, :, 2])
            & (points[:, None, 1] > gt[None, :, 1])
            & (points[:, None, 1] < gt[None, :, 3])
        )
        metric = scores.detach().sigmoid()[:, None].pow(self.alpha) * ious.pow(self.beta)
        metric = metric * inside
        selected = torch.zeros_like(metric, dtype=torch.bool)
        for gt_index in range(gt.shape[0]):
            candidates = torch.nonzero(inside[:, gt_index], as_tuple=True)[0]
            if not len(candidates):
                candidates = ious[:, gt_index].argmax().reshape(1)
            values = metric[candidates, gt_index]
            chosen = candidates[values.topk(min(self.topk, len(values))).indices]
            selected[chosen, gt_index] = True
        conflicts = selected.sum(1) > 1
        if conflicts.any():
            selected[conflicts] = False
            best = ious[conflicts].argmax(1)
            selected[conflicts, best] = True
        foreground = selected.any(1)
        matched = selected.float().argmax(1)
        quality = scores.new_zeros(scores.shape)
        for gt_index in range(gt.shape[0]):
            mask = selected[:, gt_index]
            if mask.any():
                values = metric[mask, gt_index]
                quality[mask] = (
                    values / values.max().clamp_min(1e-9)
                    * ious[mask, gt_index].max()
                ).to(quality.dtype)
        return foreground, quality, matched

    def _dfl(self, logits, targets):
        targets = targets.clamp(0, self.reg_max - 1 - 1e-3)
        left = targets.floor().long()
        right = left + 1
        weight_right = targets - left
        loss_left = F.cross_entropy(
            logits.reshape(-1, self.reg_max), left.reshape(-1), reduction="none"
        ).reshape_as(targets)
        loss_right = F.cross_entropy(
            logits.reshape(-1, self.reg_max), right.reshape(-1), reduction="none"
        ).reshape_as(targets)
        return (loss_left * (1 - weight_right) + loss_right * weight_right).mean(-1)

    def forward(self, outputs, targets, **kwargs):
        logits = outputs["yolo_cls_logits"]
        regression = outputs["yolo_reg_dist"]
        points, strides = outputs["yolo_points"], outputs["yolo_strides"]
        boxes = outputs["yolo_boxes_xyxy"]
        image_h, image_w = outputs["image_size"]
        cls_loss = logits.new_zeros(())
        box_loss = logits.new_zeros(())
        dfl_loss = logits.new_zeros(())
        quality_sum = logits.new_zeros(())
        for batch_index, target in enumerate(targets):
            if target["labels"].numel() and (target["labels"] != self.fsc_class_id).any():
                raise ValueError("bin0 contains a non-FSC training label")
            gt = target["boxes"] * target["boxes"].new_tensor([
                image_w, image_h, image_w, image_h
            ])
            gt = cxcywh_to_xyxy(gt)
            foreground, quality, matched = self._assign(
                logits[batch_index], boxes[batch_index], points, gt
            )
            cls_loss = cls_loss + F.binary_cross_entropy_with_logits(
                logits[batch_index], quality, reduction="sum"
            )
            if foreground.any():
                matched_gt = gt[matched[foreground]]
                weights = quality[foreground]
                ciou = aligned_ciou(boxes[batch_index][foreground], matched_gt)
                box_loss = box_loss + ((1 - ciou) * weights).sum()
                point = points[foreground]
                stride = strides[foreground, None]
                target_distance = torch.cat((
                    point - matched_gt[:, :2], matched_gt[:, 2:] - point
                ), -1) / stride
                dfl_loss = dfl_loss + (
                    self._dfl(regression[batch_index][foreground], target_distance)
                    * weights
                ).sum()
                quality_sum = quality_sum + weights.sum()
        normalizer = quality_sum.clamp_min(1.0)
        return {
            "loss_fsc_cls": cls_loss * self.cls_weight / normalizer,
            "loss_fsc_box": box_loss * self.box_weight / normalizer,
            "loss_fsc_dfl": dfl_loss * self.dfl_weight / normalizer,
        }
