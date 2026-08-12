"""Detection, macro-classification, and L-to-M feature distillation losses."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core import register
from .box_ops import box_cxcywh_to_xyxy, box_iou

__all__ = ["SAExpertMRefineCriterion"]


@register()
class SAExpertMRefineCriterion(nn.Module):
    """Refine M against GT while a frozen L encoder acts as teacher."""

    __inject__ = ["detection_criterion"]

    def __init__(
        self,
        detection_criterion,
        macro_classification_weight=0.30,
        encoder_distillation_weight=0.20,
    ):
        super().__init__()
        self.detection_criterion = detection_criterion
        self.macro_classification_weight = float(macro_classification_weight)
        self.encoder_distillation_weight = float(encoder_distillation_weight)

    def _macro_vfl(self, outputs, targets):
        """Average final-layer VFL per present GT class, then across classes."""
        core_outputs = {
            key: value for key, value in outputs.items()
            if key in ("pred_logits", "pred_boxes")
        }
        matched = self.detection_criterion.matcher(core_outputs, targets)
        indices = matched["indices"]
        logits = core_outputs["pred_logits"]
        boxes = core_outputs["pred_boxes"]
        num_classes = logits.shape[-1]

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
        source_indices = torch.cat([
            source_indices for source_indices, _ in indices
        ])
        target_boxes = torch.cat([
            target["boxes"][target_indices]
            for target, (_, target_indices) in zip(targets, indices)
        ])
        source_boxes = boxes[batch_indices, source_indices]
        ious, _ = box_iou(
            box_cxcywh_to_xyxy(source_boxes),
            box_cxcywh_to_xyxy(target_boxes),
        )
        matched_ious = torch.diag(ious).detach().to(logits.dtype)

        target = torch.zeros_like(logits)
        target_score = torch.zeros_like(logits)
        target[batch_indices, source_indices, labels] = 1.0
        target_score[batch_indices, source_indices, labels] = matched_ious

        prediction_score = logits.sigmoid().detach()
        alpha = self.detection_criterion.alpha
        gamma = self.detection_criterion.gamma
        weight = (
            alpha * prediction_score.pow(gamma) * (1.0 - target)
            + target_score
        )
        element_loss = F.binary_cross_entropy_with_logits(
            logits, target_score, weight=weight, reduction="none"
        )

        counts = torch.bincount(labels, minlength=num_classes).to(logits.dtype)
        present = counts > 0
        per_class = element_loss.sum(dim=(0, 1)) / counts.clamp_min(1.0)
        return per_class[present].mean()

    @staticmethod
    def _encoder_distillation(student_features, teacher_features):
        if len(student_features) != len(teacher_features):
            raise ValueError("Student and teacher encoder levels do not match")
        level_losses = []
        for student, teacher in zip(student_features, teacher_features):
            if student.shape != teacher.shape:
                raise ValueError(
                    "Student/teacher feature shape mismatch: "
                    f"{tuple(student.shape)} vs {tuple(teacher.shape)}"
                )
            teacher = teacher.detach()
            student_norm = F.normalize(student, dim=1)
            teacher_norm = F.normalize(teacher, dim=1)
            cosine = 1.0 - (student_norm * teacher_norm).sum(dim=1).mean()
            smooth_l1 = F.smooth_l1_loss(
                student_norm, teacher_norm, reduction="mean"
            ) * student.shape[1]
            level_losses.append(0.5 * (cosine + smooth_l1))
        return torch.stack(level_losses).mean()

    def forward(self, outputs, targets, **kwargs):
        routed = outputs.get("expert_outputs", {}).get("m")
        if routed is None:
            raise RuntimeError("M refinement produced no M expert output")
        if routed["indices"].numel() != len(targets):
            raise RuntimeError("M refinement must process the full batch")

        predictions = routed["outputs"]
        losses = {
            f"m_{key}": value
            for key, value in self.detection_criterion(
                predictions, targets, **kwargs
            ).items()
        }
        losses["m_loss_macro_vfl"] = (
            self.macro_classification_weight
            * self._macro_vfl(predictions, targets)
        )

        features = outputs.get("distillation_features")
        if features is None:
            raise RuntimeError("M refinement is missing distillation features")
        losses["m_loss_encoder_distill"] = (
            self.encoder_distillation_weight
            * self._encoder_distillation(
                features["student"], features["teacher"]
            )
        )
        return losses
