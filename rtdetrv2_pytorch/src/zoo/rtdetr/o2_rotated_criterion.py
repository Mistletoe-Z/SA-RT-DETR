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
        foreground_num_classes=None,
        auxiliary_loss_weight=0.5,
        fsc_class_id=24,
        fsc_rank_weight=0.2,
        fsc_rank_margin=0.2,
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
        self.foreground_num_classes = int(
            foreground_num_classes
            if foreground_num_classes is not None else num_classes
        )
        self.auxiliary_loss_weight = float(auxiliary_loss_weight)
        self.fsc_class_id = int(fsc_class_id)
        self.fsc_rank_weight = float(fsc_rank_weight)
        self.fsc_rank_margin = float(fsc_rank_margin)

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
            logits.float(),
            score_targets.float(),
            weight=weight.float(),
            reduction="none",
        )
        boundary = self.foreground_num_classes
        background_matches = matched_labels >= boundary
        if background_matches.any():
            matched_batch, matched_query = index
            index_mask = background_matches.to(matched_batch.device)
            loss[
                matched_batch[index_mask],
                matched_query[index_mask],
                :boundary,
            ] = 0.0
        foreground_count = max(int((matched_labels < boundary).sum().item()), 1)
        foreground_loss = loss[..., :boundary].sum() / foreground_count
        auxiliary_count = max(int(background_matches.sum().item()), 1)
        auxiliary_loss = (
            loss[..., boundary:].sum() / auxiliary_count
            * self.auxiliary_loss_weight
        )
        return {"loss_vfl": foreground_loss + auxiliary_loss}

    def loss_boxes(self, outputs, targets, indices, num_boxes, boxes_weight=None):
        foreground_indices = []
        for target, (source, destination) in zip(targets, indices):
            keep = (
                target["labels"][destination] < self.foreground_num_classes
            ).to(source.device)
            foreground_indices.append((source[keep], destination[keep]))
        indices = foreground_indices
        index = self._get_src_permutation_idx(indices)
        foreground_count = sum(source.numel() for source, _ in indices)
        if foreground_count == 0:
            zero = outputs["pred_rboxes"].sum() * 0.0
            return {"loss_bbox": zero, "loss_giou": zero}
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
            "loss_bbox": l1 / foreground_count,
            "loss_giou": geometry / foreground_count,
        }

    def forward(self, outputs, targets, num_boxes_override=None, **kwargs):
        losses = super().forward(outputs, targets, num_boxes_override, **kwargs)
        if self.fsc_rank_weight <= 0:
            return losses
        matched = self.matcher(
            {key: value for key, value in outputs.items() if "aux" not in key},
            targets,
        )["indices"]
        fsc_evidence, background_evidence = [], []
        boundary = self.foreground_num_classes
        for batch_index, (source, destination) in enumerate(matched):
            labels = targets[batch_index]["labels"][destination]
            evidence = torch.logsumexp(
                outputs["pred_logits"][
                    batch_index, source, boundary:
                ].float().clamp(-20.0, 20.0),
                dim=-1,
            )
            fsc_evidence.append(evidence[labels == self.fsc_class_id])
            background_evidence.append(evidence[labels >= boundary])
        fsc_evidence = torch.cat(fsc_evidence)
        background_evidence = torch.cat(background_evidence)
        fsc_evidence = fsc_evidence[torch.isfinite(fsc_evidence)]
        background_evidence = background_evidence[
            torch.isfinite(background_evidence)
        ]
        if fsc_evidence.numel() and background_evidence.numel():
            rank = F.softplus(
                self.fsc_rank_margin
                + fsc_evidence.max()
                - background_evidence.mean()
            )
        else:
            # Auxiliary rows can legitimately saturate under AMP before a
            # batch contains both FSC and background matches.  Build the
            # graph-connected zero from a finite competition row only.
            rank = outputs["pred_logits"][..., 0].float().sum() * 0.0
        losses["loss_fsc_rank"] = rank * self.fsc_rank_weight
        return losses
