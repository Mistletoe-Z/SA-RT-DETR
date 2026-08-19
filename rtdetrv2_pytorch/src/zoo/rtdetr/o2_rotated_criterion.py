"""O2 loss with per-object true-OBB/weak-HBB supervision masks."""

import torch
import torch.nn.functional as F

from ...core import register
from .o2_rotated_ops import (
    aligned_hbox_iou,
    aligned_kld_loss,
    pairwise_hbox_giou,
)
from .rtdetrv2_criterion import RTDETRCriterionv2

__all__ = ["O2MixedRotatedCriterion"]


@register()
class O2MixedRotatedCriterion(RTDETRCriterionv2):
    __share__ = []
    __inject__ = ["matcher"]

    def __init__(
        self,
        matcher,
        num_classes=31,
        weight_dict=None,
        losses=("vfl", "boxes"),
        alpha=0.75,
        gamma=2.0,
        **kwargs,
    ):
        if weight_dict is None:
            weight_dict = {"loss_vfl": 1.0, "loss_bbox": 5.0, "loss_giou": 2.0}
        super().__init__(
            matcher=matcher,
            weight_dict=weight_dict,
            losses=list(losses),
            alpha=alpha,
            gamma=gamma,
            num_classes=int(num_classes),
            **kwargs,
        )

    def loss_labels_vfl(self, outputs, targets, indices, num_boxes, values=None):
        index = self._get_src_permutation_idx(indices)
        pred_hboxes = outputs["pred_boxes"][index]
        target_hboxes = torch.cat([
            target["boxes"][destination]
            for target, (_, destination) in zip(targets, indices)
        ])
        ious = aligned_hbox_iou(pred_hboxes, target_hboxes).detach()
        logits = outputs["pred_logits"]
        matched_labels = torch.cat([
            target["labels"][destination]
            for target, (_, destination) in zip(targets, indices)
        ])
        class_ids = torch.full(
            logits.shape[:2], self.num_classes, dtype=torch.long, device=logits.device
        )
        class_ids[index] = matched_labels
        one_hot = F.one_hot(class_ids, self.num_classes + 1)[..., :-1]
        score_targets = torch.zeros_like(class_ids, dtype=logits.dtype)
        score_targets[index] = ious.to(logits.dtype)
        score_targets = score_targets.unsqueeze(-1) * one_hot
        prediction = logits.sigmoid().detach()
        weight = (
            self.alpha * prediction.pow(self.gamma) * (1 - one_hot)
            + score_targets
        )
        loss = F.binary_cross_entropy_with_logits(
            logits, score_targets, weight=weight, reduction="none"
        )
        loss = loss.mean(1).sum() * logits.shape[1] / num_boxes
        return {"loss_vfl": loss}

    def loss_boxes(self, outputs, targets, indices, num_boxes, boxes_weight=None):
        index = self._get_src_permutation_idx(indices)
        pred_rboxes = outputs["pred_rboxes"][index]
        pred_hboxes = outputs["pred_boxes"][index]
        target_rboxes = torch.cat([
            target["rboxes"][destination]
            for target, (_, destination) in zip(targets, indices)
        ])
        target_hboxes = torch.cat([
            target["boxes"][destination]
            for target, (_, destination) in zip(targets, indices)
        ])
        obb_valid = torch.cat([
            target["obb_valid"][destination]
            for target, (_, destination) in zip(targets, indices)
        ]).bool()
        zero = pred_rboxes.sum() * 0.0
        l1 = zero
        geometry = zero
        if obb_valid.any():
            l1 = l1 + F.l1_loss(
                pred_rboxes[obb_valid], target_rboxes[obb_valid], reduction="sum"
            )
            geometry = geometry + aligned_kld_loss(
                pred_rboxes[obb_valid], target_rboxes[obb_valid]
            ).sum()
        if (~obb_valid).any():
            l1 = l1 + F.l1_loss(
                pred_hboxes[~obb_valid], target_hboxes[~obb_valid], reduction="sum"
            )
            weak_giou = pairwise_hbox_giou(
                pred_hboxes[~obb_valid], target_hboxes[~obb_valid]
            ).diagonal()
            geometry = geometry + (1 - weak_giou).sum()
        return {
            "loss_bbox": l1 / num_boxes,
            "loss_giou": geometry / num_boxes,
        }
