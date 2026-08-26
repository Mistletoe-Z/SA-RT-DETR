"""Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import torch 
import torch.nn as nn 
import torch.nn.functional as F 

import torchvision

from ...core import register


__all__ = ['RTDETRPostProcessor']


def mod(a, b):
    out = a - a // b * b
    return out


@register()
class RTDETRPostProcessor(nn.Module):
    __share__ = [
        'num_classes', 
        'use_focal_loss', 
        'num_top_queries', 
        'remap_mscoco_category'
    ]
    
    def __init__(
        self, 
        num_classes=80, 
        use_focal_loss=True, 
        num_top_queries=300, 
        remap_mscoco_category=False,
        foreground_num_classes=None,
        output_num_classes=None,
        fsc_class_id=None,
        auxiliary_start_class=None,
        fsc_aux_veto_alpha=0.0,
    ) -> None:
        super().__init__()
        self.use_focal_loss = use_focal_loss
        self.num_top_queries = num_top_queries
        self.num_classes = int(
            output_num_classes if output_num_classes is not None else num_classes
        )
        self.foreground_num_classes = (
            int(foreground_num_classes)
            if foreground_num_classes is not None else self.num_classes
        )
        self.fsc_class_id = None if fsc_class_id is None else int(fsc_class_id)
        self.auxiliary_start_class = (
            None if auxiliary_start_class is None else int(auxiliary_start_class)
        )
        self.fsc_aux_veto_alpha = float(fsc_aux_veto_alpha)
        if not 0 < self.foreground_num_classes <= self.num_classes:
            raise ValueError("foreground_num_classes must be in 1..num_classes")
        self.remap_mscoco_category = remap_mscoco_category 
        self.deploy_mode = False 

    def extra_repr(self) -> str:
        return f'use_focal_loss={self.use_focal_loss}, num_classes={self.num_classes}, num_top_queries={self.num_top_queries}'
    
    # def forward(self, outputs, orig_target_sizes):
    def forward(self, outputs, orig_target_sizes: torch.Tensor):
        logits, boxes = outputs['pred_logits'], outputs['pred_boxes']
        # orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)        

        bbox_pred = torchvision.ops.box_convert(boxes, in_fmt='cxcywh', out_fmt='xyxy')
        bbox_pred *= orig_target_sizes.repeat(1, 2).unsqueeze(1)

        if self.use_focal_loss:
            # Auxiliary background categories are trained as ordinary classes
            # but are removed before deployment top-K exactly as specified by
            # the competition protocol.
            scores = F.sigmoid(logits[..., :self.foreground_num_classes])
            if (
                self.fsc_aux_veto_alpha > 0
                and self.fsc_class_id is not None
                and self.auxiliary_start_class is not None
                and logits.shape[-1] > self.auxiliary_start_class
            ):
                scores = scores.clone()
                background_probability = logits[
                    ..., self.auxiliary_start_class:
                ].sigmoid().max(-1).values
                scores[..., self.fsc_class_id] *= (
                    1.0 - background_probability
                ).pow(self.fsc_aux_veto_alpha)
            scores, index = torch.topk(scores.flatten(1), self.num_top_queries, dim=-1)
            # TODO for older tensorrt
            # labels = index % self.num_classes
            labels = mod(index, self.foreground_num_classes)
            index = index // self.foreground_num_classes
            boxes = bbox_pred.gather(dim=1, index=index.unsqueeze(-1).repeat(1, 1, bbox_pred.shape[-1]))
            
        else:
            scores = F.softmax(logits, dim=-1)[:, :, :-1]
            scores, labels = scores.max(dim=-1)
            boxes = bbox_pred
            if scores.shape[1] > self.num_top_queries:
                scores, index = torch.topk(scores, self.num_top_queries, dim=-1)
                labels = torch.gather(labels, dim=1, index=index)
                boxes = torch.gather(boxes, dim=1, index=index.unsqueeze(-1).tile(1, 1, boxes.shape[-1]))
        
        # TODO for onnx export
        if self.deploy_mode:
            return labels, boxes, scores

        # TODO
        if self.remap_mscoco_category:
            from ...data.dataset import mscoco_label2category
            labels = torch.tensor([mscoco_label2category[int(x.item())] for x in labels.flatten()])\
                .to(boxes.device).reshape(labels.shape)

        results = []
        for lab, box, sco in zip(labels, boxes, scores):
            result = dict(labels=lab, boxes=box, scores=sco)
            results.append(result)
        
        return results
        

    def deploy(self, ):
        self.eval()
        self.deploy_mode = True
        return self 
