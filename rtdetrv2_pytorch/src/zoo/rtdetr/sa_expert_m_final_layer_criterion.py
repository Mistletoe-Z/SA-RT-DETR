"""Final-layer-aligned detection loss for the fixed M expert."""

import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core import register
from .box_ops import box_cxcywh_to_xyxy, box_iou, generalized_box_iou

__all__ = ["SAExpertMFinalLayerCriterion"]


@register()
class SAExpertMFinalLayerCriterion(nn.Module):
    """Keep a strong first layer while teaching layer six on bin3 images."""

    __inject__ = ["detection_criterion"]

    def __init__(
        self,
        detection_criterion,
        intermediate_aux_weight=0.25,
        first_aux_weight=1.0,
        early_dn_weight=0.25,
        consistency_class_weight=0.20,
        consistency_box_weight=0.10,
        consistency_giou_weight=0.10,
        teacher_score_threshold=0.50,
        teacher_iou_threshold=0.50,
    ):
        super().__init__()
        self.detection_criterion = detection_criterion
        self.intermediate_aux_weight = float(intermediate_aux_weight)
        self.first_aux_weight = float(first_aux_weight)
        self.early_dn_weight = float(early_dn_weight)
        self.consistency_class_weight = float(consistency_class_weight)
        self.consistency_box_weight = float(consistency_box_weight)
        self.consistency_giou_weight = float(consistency_giou_weight)
        self.teacher_score_threshold = float(teacher_score_threshold)
        self.teacher_iou_threshold = float(teacher_iou_threshold)

    def _scale_detection_losses(self, losses):
        scaled = {}
        for name, value in losses.items():
            aux = re.search(r"_aux_(\d+)$", name)
            dn = re.search(r"_dn_(\d+)$", name)
            if aux:
                weight = (
                    self.first_aux_weight
                    if int(aux.group(1)) == 0
                    else self.intermediate_aux_weight
                )
            elif dn and int(dn.group(1)) < 5:
                weight = self.early_dn_weight
            else:
                weight = 1.0
            scaled[name] = value * weight
        return scaled

    @staticmethod
    def _contains_bin3(target):
        valid = target.get("sa_valid_mask")
        if valid is not None:
            return bool(valid[2].item())
        soft = target.get("sa_soft_label")
        return soft is not None and int(soft.argmax().item()) == 2

    def _consistency_losses(self, predictions, targets):
        final = {
            key: predictions[key] for key in ("pred_logits", "pred_boxes")
        }
        auxiliary = predictions.get("aux_outputs", [])
        # Summing every FP16 logit can overflow before multiplication by zero.
        # A single connected scalar gives the same zero gradient safely.
        zero = final["pred_logits"].reshape(-1)[0] * 0.0
        if not auxiliary:
            return zero, zero, zero
        first = auxiliary[0]
        student_logits, teacher_probs = [], []
        student_boxes, teacher_boxes = [], []
        for batch_index, target in enumerate(targets):
            if not self._contains_bin3(target):
                continue
            teacher = {
                key: first[key][batch_index:batch_index + 1]
                for key in ("pred_logits", "pred_boxes")
            }
            with torch.no_grad():
                source, target_indices = self.detection_criterion.matcher(
                    teacher, [target]
                )["indices"][0]
            for source_index, target_index in zip(
                source.tolist(), target_indices.tolist()
            ):
                label = int(target["labels"][target_index])
                teacher_logit = teacher["pred_logits"][0, source_index]
                teacher_prob = teacher_logit.sigmoid()
                teacher_box = teacher["pred_boxes"][0, source_index]
                target_box = target["boxes"][target_index]
                iou, _ = box_iou(
                    box_cxcywh_to_xyxy(teacher_box.unsqueeze(0)),
                    box_cxcywh_to_xyxy(target_box.unsqueeze(0)),
                )
                if not (
                    int(teacher_prob.argmax()) == label
                    and float(teacher_prob[label]) >= self.teacher_score_threshold
                    and float(iou[0, 0]) >= self.teacher_iou_threshold
                ):
                    continue
                student_logits.append(
                    final["pred_logits"][batch_index, source_index]
                )
                teacher_probs.append(teacher_prob.detach())
                student_boxes.append(
                    final["pred_boxes"][batch_index, source_index]
                )
                teacher_boxes.append(teacher_box.detach())
        if not student_logits:
            return zero, zero, zero
        student_logits = torch.stack(student_logits)
        teacher_probs = torch.stack(teacher_probs)
        student_boxes = torch.stack(student_boxes)
        teacher_boxes = torch.stack(teacher_boxes)
        class_loss = F.binary_cross_entropy_with_logits(
            student_logits, teacher_probs, reduction="mean"
        )
        box_loss = F.l1_loss(student_boxes, teacher_boxes, reduction="mean")
        giou = generalized_box_iou(
            box_cxcywh_to_xyxy(student_boxes),
            box_cxcywh_to_xyxy(teacher_boxes),
        )
        return class_loss, box_loss, 1.0 - torch.diag(giou).mean()

    def forward(self, outputs, targets, **kwargs):
        routed = outputs.get("expert_outputs", {}).get("m")
        if routed is None or routed["indices"].numel() != len(targets):
            raise RuntimeError(
                "M final-layer alignment requires full-batch M outputs"
            )
        predictions = routed["outputs"]
        losses = self._scale_detection_losses(
            self.detection_criterion(predictions, targets, **kwargs)
        )
        class_loss, box_loss, giou_loss = self._consistency_losses(
            predictions, targets
        )
        losses["loss_layer_consistency_class"] = (
            self.consistency_class_weight * class_loss
        )
        losses["loss_layer_consistency_box"] = (
            self.consistency_box_weight * box_loss
        )
        losses["loss_layer_consistency_giou"] = (
            self.consistency_giou_weight * giou_loss
        )
        return {f"m_{name}": value for name, value in losses.items()}
