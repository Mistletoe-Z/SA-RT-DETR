"""GT-aligned L-to-M final-output distillation losses."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core import register
from .box_ops import box_cxcywh_to_xyxy, box_iou, generalized_box_iou

__all__ = ["SAExpertMOutputDistillCriterion"]


@register()
class SAExpertMOutputDistillCriterion(nn.Module):
    """Transfer only correct L detections to M, aligned through GT."""

    __inject__ = ["detection_criterion"]

    def __init__(self, detection_criterion, macro_classification_weight=0.30,
                 output_class_distillation_weight=0.20,
                 output_box_distillation_weight=0.10,
                 output_giou_distillation_weight=0.10,
                 teacher_score_threshold=0.50, teacher_iou_threshold=0.50,
                 distillation_temperature=1.0):
        super().__init__()
        if distillation_temperature <= 0:
            raise ValueError("distillation_temperature must be positive")
        self.detection_criterion = detection_criterion
        self.macro_classification_weight = float(macro_classification_weight)
        self.output_class_distillation_weight = float(output_class_distillation_weight)
        self.output_box_distillation_weight = float(output_box_distillation_weight)
        self.output_giou_distillation_weight = float(output_giou_distillation_weight)
        self.teacher_score_threshold = float(teacher_score_threshold)
        self.teacher_iou_threshold = float(teacher_iou_threshold)
        self.distillation_temperature = float(distillation_temperature)

    @staticmethod
    def _core(outputs):
        return {key: value for key, value in outputs.items()
                if key in ("pred_logits", "pred_boxes")}

    def _macro_vfl(self, outputs, targets):
        core = self._core(outputs)
        indices = self.detection_criterion.matcher(core, targets)["indices"]
        logits, boxes = core["pred_logits"], core["pred_boxes"]
        labels = torch.cat([target["labels"][target_indices]
                            for target, (_, target_indices) in zip(targets, indices)])
        if labels.numel() == 0:
            return logits.sum() * 0.0
        batch_indices = torch.cat([torch.full_like(source_indices, batch_index)
                                   for batch_index, (source_indices, _) in enumerate(indices)])
        source_indices = torch.cat([source for source, _ in indices])
        target_boxes = torch.cat([target["boxes"][target_indices]
                                  for target, (_, target_indices) in zip(targets, indices)])
        ious, _ = box_iou(box_cxcywh_to_xyxy(boxes[batch_indices, source_indices]),
                          box_cxcywh_to_xyxy(target_boxes))
        target = torch.zeros_like(logits)
        target_score = torch.zeros_like(logits)
        target[batch_indices, source_indices, labels] = 1.0
        target_score[batch_indices, source_indices, labels] = torch.diag(ious).detach().to(logits.dtype)
        pred_score = logits.sigmoid().detach()
        weight = (self.detection_criterion.alpha * pred_score.pow(self.detection_criterion.gamma)
                  * (1.0 - target) + target_score)
        element_loss = F.binary_cross_entropy_with_logits(logits, target_score,
                                                          weight=weight, reduction="none")
        counts = torch.bincount(labels, minlength=logits.shape[-1]).to(logits.dtype)
        return (element_loss.sum(dim=(0, 1)) / counts.clamp_min(1.0))[counts > 0].mean()

    def _output_losses(self, student, teacher, targets):
        student_core, teacher_core = self._core(student), self._core(teacher)
        with torch.no_grad():
            teacher_indices = self.detection_criterion.matcher(teacher_core, targets)["indices"]
            student_indices = self.detection_criterion.matcher(student_core, targets)["indices"]
        student_logits, teacher_probs, student_boxes, teacher_boxes = [], [], [], []
        for batch_index, ((teacher_src, teacher_tgt), (student_src, student_tgt)) in enumerate(
                zip(teacher_indices, student_indices)):
            student_for_target = {int(target): int(source)
                                  for source, target in zip(student_src.tolist(), student_tgt.tolist())}
            for teacher_index, target_index in zip(teacher_src.tolist(), teacher_tgt.tolist()):
                student_index = student_for_target.get(int(target_index))
                if student_index is None:
                    continue
                label = int(targets[batch_index]["labels"][target_index])
                teacher_logit = teacher_core["pred_logits"][batch_index, teacher_index]
                teacher_prob = teacher_logit.sigmoid()
                teacher_box = teacher_core["pred_boxes"][batch_index, teacher_index]
                target_box = targets[batch_index]["boxes"][target_index]
                iou, _ = box_iou(box_cxcywh_to_xyxy(teacher_box.unsqueeze(0)),
                                  box_cxcywh_to_xyxy(target_box.unsqueeze(0)))
                if not (int(teacher_prob.argmax()) == label
                        and float(teacher_prob[label]) >= self.teacher_score_threshold
                        and float(iou[0, 0]) >= self.teacher_iou_threshold):
                    continue
                student_logits.append(student_core["pred_logits"][batch_index, student_index])
                teacher_probs.append(teacher_prob.detach())
                student_boxes.append(student_core["pred_boxes"][batch_index, student_index])
                teacher_boxes.append(teacher_box.detach())
        zero = student_core["pred_logits"].sum() * 0.0
        if not student_logits:
            return zero, zero, zero
        student_logits, teacher_probs = torch.stack(student_logits), torch.stack(teacher_probs)
        student_boxes, teacher_boxes = torch.stack(student_boxes), torch.stack(teacher_boxes)
        temperature = self.distillation_temperature
        class_loss = F.binary_cross_entropy_with_logits(student_logits / temperature,
                    teacher_probs, reduction="mean") * temperature ** 2
        box_loss = F.l1_loss(student_boxes, teacher_boxes, reduction="mean")
        giou = generalized_box_iou(box_cxcywh_to_xyxy(student_boxes),
                                   box_cxcywh_to_xyxy(teacher_boxes))
        return class_loss, box_loss, 1.0 - torch.diag(giou).mean()

    def forward(self, outputs, targets, **kwargs):
        routed = outputs.get("expert_outputs", {}).get("m")
        teacher = outputs.get("teacher_outputs")
        if routed is None or routed["indices"].numel() != len(targets) or teacher is None:
            raise RuntimeError("M output distillation requires full-batch M and L outputs")
        student = routed["outputs"]
        losses = {f"m_{key}": value for key, value in
                  self.detection_criterion(student, targets, **kwargs).items()}
        losses["m_loss_macro_vfl"] = self.macro_classification_weight * self._macro_vfl(student, targets)
        class_loss, box_loss, giou_loss = self._output_losses(student, teacher, targets)
        losses["m_loss_output_class_distill"] = self.output_class_distillation_weight * class_loss
        losses["m_loss_output_box_distill"] = self.output_box_distillation_weight * box_loss
        losses["m_loss_output_giou_distill"] = self.output_giou_distillation_weight * giou_loss
        return losses
