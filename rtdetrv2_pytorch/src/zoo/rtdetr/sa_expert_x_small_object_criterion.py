"""GT-supervised X refinement for confidence, macro balance, and small objects."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core import register
from .box_ops import box_cxcywh_to_xyxy, box_iou, generalized_box_iou

__all__ = ["SAExpertXSmallObjectCriterion"]


@register()
class SAExpertXSmallObjectCriterion(nn.Module):
    """Keep ordinary RT-DETR loss and add targeted X-only auxiliary losses."""

    __inject__ = ["detection_criterion"]

    def __init__(
        self,
        detection_criterion,
        macro_classification_weight=0.30,
        small_classification_weight=0.25,
        small_box_weight=0.15,
        small_giou_weight=0.15,
        small_normalized_side_threshold=0.05,
    ):
        super().__init__()
        if not 0 < small_normalized_side_threshold <= 1:
            raise ValueError("small_normalized_side_threshold must be in (0, 1]")
        self.detection_criterion = detection_criterion
        self.macro_classification_weight = float(macro_classification_weight)
        self.small_classification_weight = float(small_classification_weight)
        self.small_box_weight = float(small_box_weight)
        self.small_giou_weight = float(small_giou_weight)
        self.small_normalized_side_threshold = float(small_normalized_side_threshold)

    @staticmethod
    def _core(outputs):
        return {key: value for key, value in outputs.items()
                if key in ("pred_logits", "pred_boxes")}

    def _matched(self, outputs, targets):
        core = self._core(outputs)
        return core, self.detection_criterion.matcher(core, targets)["indices"]

    def _macro_vfl(self, core, targets, indices):
        logits, boxes = core["pred_logits"], core["pred_boxes"]
        labels = torch.cat([
            target["labels"][target_indices]
            for target, (_, target_indices) in zip(targets, indices)
        ])
        if labels.numel() == 0:
            return logits.sum() * 0.0
        batch_indices = torch.cat([
            torch.full_like(source_indices, batch_index)
            for batch_index, (source_indices, _) in enumerate(indices)
        ])
        source_indices = torch.cat([source for source, _ in indices])
        target_boxes = torch.cat([
            target["boxes"][target_indices]
            for target, (_, target_indices) in zip(targets, indices)
        ])
        ious, _ = box_iou(
            box_cxcywh_to_xyxy(boxes[batch_indices, source_indices]),
            box_cxcywh_to_xyxy(target_boxes),
        )
        target = torch.zeros_like(logits)
        target_score = torch.zeros_like(logits)
        target[batch_indices, source_indices, labels] = 1.0
        target_score[batch_indices, source_indices, labels] = (
            torch.diag(ious).detach().to(logits.dtype)
        )
        pred_score = logits.sigmoid().detach()
        weight = (
            self.detection_criterion.alpha
            * pred_score.pow(self.detection_criterion.gamma)
            * (1.0 - target)
            + target_score
        )
        element_loss = F.binary_cross_entropy_with_logits(
            logits, target_score, weight=weight, reduction="none"
        )
        counts = torch.bincount(labels, minlength=logits.shape[-1]).to(logits.dtype)
        return (element_loss.sum(dim=(0, 1)) / counts.clamp_min(1.0))[
            counts > 0
        ].mean()

    def _small_positive_losses(self, core, targets, indices, include_giou):
        logits, boxes = core["pred_logits"], core["pred_boxes"]
        batch_indices, source_indices, labels, target_boxes = [], [], [], []
        for batch_index, (source, target_indices) in enumerate(indices):
            if source.numel() == 0:
                continue
            source = source.to(logits.device)
            target_indices = target_indices.to(logits.device)
            batch_indices.append(torch.full_like(source, batch_index))
            source_indices.append(source)
            labels.append(targets[batch_index]["labels"][target_indices])
            target_boxes.append(targets[batch_index]["boxes"][target_indices])
        # This loss may be disabled by configuration. Do not derive its zero
        # placeholder from every AMP logit: unused queries can be non-finite,
        # and ``0 * NaN`` is still NaN.
        zero = torch.zeros((), device=logits.device, dtype=torch.float32)
        if not source_indices:
            return zero, zero, zero
        batch_indices = torch.cat(batch_indices)
        source_indices = torch.cat(source_indices)
        labels = torch.cat(labels)
        target_boxes = torch.cat(target_boxes)
        source_boxes = boxes[batch_indices, source_indices]
        sides = torch.sqrt(
            (target_boxes[:, 2] * target_boxes[:, 3]).clamp_min(0)
        )
        small = sides < self.small_normalized_side_threshold
        if not small.any():
            return zero, zero, zero
        source_boxes = source_boxes[small].float()
        target_boxes = target_boxes[small].float()
        selected_logits = logits[
            batch_indices[small], source_indices[small], labels[small]
        ].float()
        # Some augmented annotations contain boxes at the one-pixel boundary.
        # The base criterion remains safe because it aggregates all targets, but
        # a separate tiny-box IoU term can encounter a zero union. Keep this
        # auxiliary supervision numerically isolated: omit only invalid pairs
        # and calculate its quality target with an epsilon-clamped union.
        finite = (
            torch.isfinite(source_boxes).all(dim=1)
            & torch.isfinite(target_boxes).all(dim=1)
            & torch.isfinite(selected_logits)
            & (target_boxes[:, 2] > 1e-6)
            & (target_boxes[:, 3] > 1e-6)
        )
        if not finite.any():
            return zero, zero, zero
        source_boxes = source_boxes[finite]
        target_boxes = target_boxes[finite]
        selected_logits = selected_logits[finite]

        with torch.no_grad():
            source_xyxy = box_cxcywh_to_xyxy(source_boxes)
            target_xyxy = box_cxcywh_to_xyxy(target_boxes)
            lt = torch.maximum(source_xyxy[:, :2], target_xyxy[:, :2])
            rb = torch.minimum(source_xyxy[:, 2:], target_xyxy[:, 2:])
            inter = (rb - lt).clamp_min(0).prod(dim=1)
            source_area = (source_xyxy[:, 2:] - source_xyxy[:, :2]).clamp_min(0).prod(dim=1)
            target_area = (target_xyxy[:, 2:] - target_xyxy[:, :2]).clamp_min(0).prod(dim=1)
            quality = (inter / (source_area + target_area - inter).clamp_min(1e-6)).clamp(0, 1)
        class_loss = F.binary_cross_entropy_with_logits(
            selected_logits, quality, reduction="mean"
        )
        box_loss = F.l1_loss(source_boxes, target_boxes, reduction="mean")
        if not include_giou:
            return class_loss, box_loss, zero
        giou = generalized_box_iou(
            box_cxcywh_to_xyxy(source_boxes),
            box_cxcywh_to_xyxy(target_boxes),
        )
        return class_loss, box_loss, torch.nan_to_num(
            1.0 - torch.diag(giou).mean(), nan=0.0, posinf=0.0, neginf=0.0
        )

    def forward(self, outputs, targets, **kwargs):
        routed = outputs.get("expert_outputs", {}).get("x")
        if routed is None or routed["indices"].numel() != len(targets):
            raise RuntimeError("X small-object refinement requires full-batch X output")
        student = routed["outputs"]
        losses = {
            f"x_{key}": value
            for key, value in self.detection_criterion(student, targets, **kwargs).items()
        }
        core, indices = self._matched(student, targets)
        losses["x_loss_macro_vfl"] = (
            self.macro_classification_weight * self._macro_vfl(core, targets, indices)
        )
        class_loss, box_loss, giou_loss = self._small_positive_losses(
            core, targets, indices, include_giou=self.small_giou_weight > 0
        )
        losses["x_loss_small_class"] = self.small_classification_weight * class_loss
        losses["x_loss_small_box"] = self.small_box_weight * box_loss
        losses["x_loss_small_giou"] = self.small_giou_weight * giou_loss
        return losses
