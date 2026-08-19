"""O2-RTDETR 5-D proposal/decoder/head adapted to the native RT-DETR runtime."""

import torch
import torch.nn as nn

from ...core import register
from .box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh
from .o2_rotated_ops import rbox_to_hbox_cxcywh
from .rtdetrv2_decoder import MLP, RTDETRTransformerv2
from .utils import inverse_sigmoid

__all__ = ["O2RotatedRTDETRTransformerv2"]


def get_o2_rotated_denoising_group(
    targets,
    num_classes,
    num_queries,
    class_embed,
    num_denoising=100,
    label_noise_ratio=0.5,
    box_noise_scale=1.0,
):
    """O2 ``noise_mode=only_xyxy`` CDN with a preserved fifth angle value."""
    if num_denoising <= 0:
        return None, None, None, None
    num_gts = [len(target["labels"]) for target in targets]
    device = targets[0]["labels"].device
    max_gt_num = max(num_gts)
    if max_gt_num == 0:
        return None, None, None, None
    num_group = max(num_denoising // max_gt_num, 1)
    batch_size = len(targets)
    classes = torch.full(
        (batch_size, max_gt_num), num_classes, dtype=torch.long, device=device
    )
    boxes = torch.zeros((batch_size, max_gt_num, 5), device=device)
    valid = torch.zeros((batch_size, max_gt_num), dtype=torch.bool, device=device)
    for index, target in enumerate(targets):
        count = len(target["labels"])
        if not count:
            continue
        classes[index, :count] = target["labels"]
        boxes[index, :count] = target["rboxes"]
        valid[index, :count] = True

    classes = classes.tile((1, 2 * num_group))
    boxes = boxes.tile((1, 2 * num_group, 1))
    valid = valid.tile((1, 2 * num_group))
    negative = torch.zeros(
        (batch_size, max_gt_num * 2, 1), device=device
    )
    negative[:, max_gt_num:] = 1
    negative = negative.tile((1, num_group, 1))
    positive = (1 - negative).squeeze(-1).bool() & valid
    positive_indices = torch.nonzero(positive)[:, 1]
    positive_indices = torch.split(
        positive_indices, [count * num_group for count in num_gts]
    )
    total_dn = max_gt_num * 2 * num_group

    if label_noise_ratio > 0:
        noise_mask = (
            torch.rand_like(classes, dtype=torch.float32)
            < label_noise_ratio * 0.5
        )
        random_classes = torch.randint_like(classes, 0, num_classes)
        classes = torch.where(noise_mask & valid, random_classes, classes)

    if box_noise_scale > 0:
        hboxes = box_cxcywh_to_xyxy(boxes[..., :4])
        difference = boxes[..., 2:4].repeat(1, 1, 2) * 0.5 * box_noise_scale
        sign = torch.randint_like(hboxes, 0, 2) * 2.0 - 1.0
        random_part = torch.rand_like(hboxes)
        random_part = (random_part + 1.0) * negative + random_part * (1 - negative)
        hboxes = (hboxes + sign * random_part * difference).clamp(0.0, 1.0)
        boxes[..., :4] = box_xyxy_to_cxcywh(hboxes)
    boxes_unactivated = inverse_sigmoid(boxes.clamp(1e-6, 1 - 1e-6))
    class_queries = class_embed(classes)

    total_queries = total_dn + num_queries
    attention_mask = torch.zeros(
        (total_queries, total_queries), dtype=torch.bool, device=device
    )
    attention_mask[total_dn:, :total_dn] = True
    group_width = max_gt_num * 2
    for group in range(num_group):
        start, end = group * group_width, (group + 1) * group_width
        attention_mask[start:end, :start] = True
        attention_mask[start:end, end:total_dn] = True

    metadata = {
        "dn_positive_idx": positive_indices,
        "dn_num_group": num_group,
        "dn_num_split": [total_dn, num_queries],
    }
    return class_queries, boxes_unactivated, attention_mask, metadata


@register()
class O2RotatedRTDETRTransformerv2(RTDETRTransformerv2):
    """Complete O2 proposal/top-K/5-D decoder/head in the project runtime.

    The surrounding HybridEncoder(256) represents official O2's
    ChannelMapper + HybridEncoder.  This class owns the remaining official O2
    path: 5-D proposals, top-K initialization, rotated deformable attention,
    six refinement heads, and rotated CDN.
    """

    __share__ = ["eval_spatial_size"]

    def __init__(self, o2_num_classes=31, **kwargs):
        kwargs["num_classes"] = int(o2_num_classes)
        kwargs.setdefault("hidden_dim", 256)
        kwargs.setdefault("num_queries", 300)
        kwargs.setdefault("num_layers", 6)
        kwargs.setdefault("num_denoising", 100)
        kwargs.setdefault("label_noise_ratio", 0.5)
        kwargs.setdefault("box_noise_scale", 1.0)
        kwargs.setdefault("semantic_classifier_enabled", False)
        super().__init__(**kwargs)
        self.o2_num_classes = int(o2_num_classes)
        hidden_dim = self.hidden_dim
        self.query_pos_head = MLP(5, hidden_dim * 2, hidden_dim, 2)
        self.enc_bbox_head = MLP(hidden_dim, hidden_dim, 5, 3)
        self.dec_bbox_head = nn.ModuleList([
            MLP(hidden_dim, hidden_dim, 5, 3) for _ in range(self.num_layers)
        ])
        self._reset_parameters()

    def _generate_anchors(
        self,
        spatial_shapes=None,
        grid_size=0.05,
        dtype=torch.float32,
        device="cpu",
    ):
        if spatial_shapes is None:
            spatial_shapes = [
                [
                    int(self.eval_spatial_size[0] / stride),
                    int(self.eval_spatial_size[1] / stride),
                ]
                for stride in self.feat_strides
            ]
        anchors = []
        for level, (height, width) in enumerate(spatial_shapes):
            grid_y, grid_x = torch.meshgrid(
                torch.arange(height, device=device),
                torch.arange(width, device=device),
                indexing="ij",
            )
            center = (
                torch.stack((grid_x, grid_y), -1).unsqueeze(0) + 0.5
            ) / torch.tensor((width, height), dtype=dtype, device=device)
            wh = torch.ones_like(center) * grid_size * (2.0 ** level)
            # O2 uses 0.5 as its neutral normalized angle proposal.
            angle = torch.full_like(center[..., :1], 0.5)
            anchors.append(
                torch.cat((center, wh, angle), -1).reshape(1, height * width, 5)
            )
        anchors = torch.cat(anchors, 1).to(dtype=dtype, device=device)
        valid = ((anchors > self.eps) & (anchors < 1 - self.eps)).all(
            -1, keepdim=True
        )
        unactivated = torch.log(anchors / (1 - anchors))
        return torch.where(valid, unactivated, torch.inf), valid

    def _get_denoising_group(self, targets):
        return get_o2_rotated_denoising_group(
            targets,
            self.num_classes,
            self.num_queries,
            self.denoising_class_embed,
            num_denoising=self.num_denoising,
            label_noise_ratio=self.label_noise_ratio,
            box_noise_scale=self.box_noise_scale,
        )

    @staticmethod
    def _convert_output(output):
        rboxes = output["pred_boxes"]
        converted = dict(output)
        converted["pred_rboxes"] = rboxes
        converted["pred_boxes"] = rbox_to_hbox_cxcywh(rboxes)
        return converted

    def forward(self, feats, targets=None):
        output = super().forward(feats, targets)
        output = self._convert_output(output)
        for key in ("aux_outputs", "enc_aux_outputs", "dn_aux_outputs"):
            if key in output:
                output[key] = [self._convert_output(item) for item in output[key]]
        output["o2_rotated"] = True
        return output
