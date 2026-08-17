"""NMS postprocessor for single-class FSC dense heads."""

import torch
import torch.nn as nn
from torchvision.ops import nms

from ...core import register

__all__ = ["FSCDensePostProcessor"]


def cxcywh_to_xyxy(boxes):
    center, size = boxes.split(2, dim=-1)
    return torch.cat((center - size / 2, center + size / 2), dim=-1)


@register()
class FSCDensePostProcessor(nn.Module):
    def __init__(self, score_threshold=0.001, nms_iou_threshold=0.6,
                 max_detections=300, fsc_class_id=24):
        super().__init__()
        self.score_threshold = float(score_threshold)
        self.nms_iou_threshold = float(nms_iou_threshold)
        self.max_detections = int(max_detections)
        self.fsc_class_id = int(fsc_class_id)

    def forward(self, outputs, orig_target_sizes):
        scores = outputs["pred_logits"][..., self.fsc_class_id].sigmoid()
        boxes = cxcywh_to_xyxy(outputs["pred_boxes"])
        results = []
        for image_scores, image_boxes, size in zip(
            scores, boxes, orig_target_sizes
        ):
            keep = image_scores >= self.score_threshold
            selected_scores = image_scores[keep]
            selected_boxes = image_boxes[keep]
            if selected_scores.numel():
                selected_boxes = selected_boxes * size.repeat(2)
                indices = nms(
                    selected_boxes, selected_scores, self.nms_iou_threshold
                )[:self.max_detections]
                selected_boxes = selected_boxes[indices]
                selected_scores = selected_scores[indices]
            else:
                selected_boxes = image_boxes.new_zeros((0, 4))
            results.append({
                "labels": torch.full(
                    (len(selected_scores),), self.fsc_class_id,
                    dtype=torch.long, device=image_boxes.device,
                ),
                "boxes": selected_boxes,
                "scores": selected_scores,
            })
        return results
