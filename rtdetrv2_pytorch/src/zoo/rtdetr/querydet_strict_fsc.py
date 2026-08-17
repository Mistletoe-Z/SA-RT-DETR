"""Strict integration of the official QueryDet detector after PResNet.

The official QueryDet source is vendored unchanged.  This module replaces only
the ResNet bottom-up inside Detectron2 FPN, converts competition targets to
Detectron2 Instances, and converts official detections back to the repository's
global class-24 output contract.
"""

from pathlib import Path
import sys
from types import MethodType

import torch
import torch.nn as nn
import spconv.pytorch as spconv

from ...core import register


_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_QUERYDET_ROOT = _PROJECT_ROOT / "third_party" / "querydet"
if str(_QUERYDET_ROOT) not in sys.path:
    sys.path.insert(0, str(_QUERYDET_ROOT))

from detectron2.config import get_cfg  # noqa: E402
from detectron2.layers import ShapeSpec  # noqa: E402
from detectron2.modeling.anchor_generator import _create_grid_offsets  # noqa: E402
from detectron2.modeling.backbone import Backbone  # noqa: E402
from detectron2.structures import Boxes, Instances  # noqa: E402
from detectron2.utils.events import EventStorage  # noqa: E402
from configs.custom_config import add_custom_config  # noqa: E402
from models.querydet.detector import (  # noqa: E402
    RetinaNetQueryDet,
    permute_to_N_HWA_K,
)

__all__ = [
    "QueryDetStrictFSCHead",
    "QueryDetStrictFSCCriterion",
    "QueryDetOfficialPostProcessor",
]


class _ExternalPResNetBottomUp(Backbone):
    """Expose PResNet S2-S5 using Detectron2's original ResNet feature names."""

    def __init__(self):
        super().__init__()
        self._shapes = {
            "res2": ShapeSpec(channels=256, stride=4),
            "res3": ShapeSpec(channels=512, stride=8),
            "res4": ShapeSpec(channels=1024, stride=16),
            "res5": ShapeSpec(channels=2048, stride=32),
        }

    def forward(self, features):
        if len(features) != 4:
            raise ValueError(f"QueryDet expects PResNet S2-S5, got {len(features)} levels")
        return dict(zip(("res2", "res3", "res4", "res5"), features))

    def output_shape(self):
        return self._shapes

    @property
    def size_divisibility(self):
        return 32


def _cxcywh_to_xyxy(boxes):
    center, size = boxes.split(2, dim=-1)
    return torch.cat((center - size / 2, center + size / 2), dim=-1)


def _xyxy_to_cxcywh(boxes):
    low, high = boxes.split(2, dim=-1)
    return torch.cat(((low + high) / 2, high - low), dim=-1)


def _detectron2_compat_grid_anchors(anchor_generator, grid_sizes):
    """Run QueryDet's original anchor math with the current Detectron2 API.

    QueryDet's 2021 implementation passes ``base_anchors.device`` to
    ``_create_grid_offsets``. Detectron2 0.6 expects the reference tensor and
    reads ``reference.device`` itself. Everything after that call is kept
    identical to the vendored QueryDet implementation.
    """
    anchors = []
    centers = []
    for size, stride, base_anchors in zip(
        grid_sizes, anchor_generator.strides, anchor_generator.cell_anchors
    ):
        shift_x, shift_y = _create_grid_offsets(
            size, stride, anchor_generator.offset, base_anchors
        )
        shifts = torch.stack((shift_x, shift_y, shift_x, shift_y), dim=1)
        center = torch.stack((shift_x, shift_y), dim=1)
        anchors.append(
            (shifts.view(-1, 1, 4) + base_anchors.view(1, -1, 4)).reshape(-1, 4)
        )
        centers.append(center.view(-1, 2))
    return anchors, centers


def _install_detectron2_anchor_compat(querydet):
    for generator in (querydet.anchor_generator, querydet.query_anchor_generator):
        generator._grid_anchors = MethodType(
            _detectron2_compat_grid_anchors, generator
        )


def _spconv2_compat_make_spconv(query_infer, weights, biases):
    """Build the original CSQ convolutions with spconv-version-aware layout."""
    nets = []
    for index, (weight, bias) in enumerate(zip(weights, biases)):
        out_channels, in_channels, kernel_size = weight.shape[:3]
        layer = spconv.SubMConv2d(
            in_channels,
            out_channels,
            kernel_size,
            1,
            padding=kernel_size // 2,
            indice_key="asd",
            algo=spconv.ConvAlgo.Native,
        ).to(device=weight.device)
        # QueryDet targeted spconv 1.x ([k, k, in, out]). spconv 2.x uses
        # [out, k, k, in]. Select by the allocated parameter shape so the
        # dense Conv2d kernel is represented exactly in either version.
        layouts = (
            weight.permute(2, 3, 1, 0).contiguous(),
            weight.permute(0, 2, 3, 1).contiguous(),
            weight.contiguous(),
        )
        compatible = next(
            (candidate for candidate in layouts if candidate.shape == layer.weight.shape),
            None,
        )
        if compatible is None:
            raise RuntimeError(
                f"Unsupported spconv kernel layout: source={tuple(weight.shape)}, "
                f"target={tuple(layer.weight.shape)}"
            )
        layer.weight.data.copy_(compatible)
        layer.bias.data.copy_(bias)
        nets.append(layer)
        if index != len(weights) - 1:
            nets.append(nn.ReLU(inplace=True))
    return spconv.SparseSequential(*nets)


def _install_spconv_compat(querydet):
    querydet.qInfer._make_spconv = MethodType(
        _spconv2_compat_make_spconv, querydet.qInfer
    )


def _load_optional_checkpoint(model, checkpoint_path, source_class):
    if not checkpoint_path:
        return {"available": False, "loaded": (), "class_mapped": ()}
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"QueryDet checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    source = checkpoint.get("model", checkpoint)
    target = model.state_dict()
    loaded = {
        name: value for name, value in source.items()
        if name in target and value.shape == target[name].shape
    }
    mapped = {}
    for suffix in ("weight", "bias"):
        name = f"det_head.cls_score.{suffix}"
        source_value, target_value = source.get(name), target.get(name)
        if source_value is None or target_value is None or target_value.shape[0] < 1:
            continue
        anchors = target_value.shape[0]
        source_classes = source_value.shape[0] // anchors
        if source_classes <= source_class:
            raise ValueError(f"Cannot map source class {source_class} in {name}")
        indices = torch.arange(anchors) * source_classes + int(source_class)
        mapped[name] = source_value.index_select(0, indices).clone()
    model.load_state_dict({**loaded, **mapped}, strict=False)
    return {
        "available": True,
        "path": str(path),
        "loaded": tuple(sorted(loaded)),
        "class_mapped": tuple(sorted(mapped)),
    }


@register()
class QueryDetStrictFSCHead(nn.Module):
    """Official FPN, heads, matcher, losses and dense/CSQ inference."""

    def __init__(
        self,
        official_checkpoint=None,
        source_class=7,
        query_infer=False,
        score_threshold=0.001,
        nms_threshold=0.5,
        max_detections=300,
        num_classes=25,
        fsc_class_id=24,
    ):
        super().__init__()
        config_path = _QUERYDET_ROOT / "configs" / "coco" / "querydet_train.yaml"
        cfg = get_cfg()
        add_custom_config(cfg)
        cfg.merge_from_file(str(config_path))
        cfg.MODEL.WEIGHTS = ""
        cfg.MODEL.RETINANET.NUM_CLASSES = 1
        cfg.MODEL.RETINANET.SCORE_THRESH_TEST = float(score_threshold)
        cfg.MODEL.RETINANET.NMS_THRESH_TEST = float(nms_threshold)
        cfg.MODEL.QUERY.QUERY_INFER = bool(query_infer)
        cfg.TEST.DETECTIONS_PER_IMAGE = int(max_detections)
        cfg.freeze()

        self.querydet = RetinaNetQueryDet(cfg)
        _install_detectron2_anchor_compat(self.querydet)
        _install_spconv_compat(self.querydet)
        # FPN and its top block remain the official Detectron2 modules. Only
        # the bottom-up ResNet is replaced by the PResNet feature interface.
        self.querydet.backbone.bottom_up = _ExternalPResNetBottomUp()
        self.pretrained_audit = _load_optional_checkpoint(
            self.querydet, official_checkpoint, int(source_class)
        )
        self.query_infer = bool(query_infer)
        self.num_classes = int(num_classes)
        self.fsc_class_id = int(fsc_class_id)
        self.max_detections = int(max_detections)

    def _features_and_anchors(self, features):
        feature_dict = self.querydet.backbone(features)
        all_features = [feature_dict[name] for name in self.querydet.in_features]
        all_anchors, all_centers = self.querydet.anchor_generator(all_features)
        return all_features, all_anchors, all_centers

    @staticmethod
    def _instances(targets, image_size):
        image_h, image_w = image_size
        normalizer = None
        result = []
        for target in targets:
            labels = target["labels"]
            if labels.numel() and (labels != 24).any():
                raise ValueError("bin0 contains a non-FSC training label")
            boxes = target["boxes"]
            if normalizer is None:
                normalizer = boxes.new_tensor([image_w, image_h, image_w, image_h])
            xyxy = _cxcywh_to_xyxy(boxes) * normalizer
            instance = Instances((image_h, image_w))
            instance.gt_boxes = Boxes(xyxy)
            instance.gt_classes = torch.zeros(len(labels), dtype=torch.long, device=labels.device)
            result.append(instance)
        return result

    def _train_forward(self, features, image_size, targets):
        if self.querydet.clear_cuda_cache and torch.cuda.is_available():
            torch.cuda.empty_cache()
        all_features, all_anchors, _ = self._features_and_anchors(features)
        query_feature = [all_features[index] for index in self.querydet.query_layer_train]
        _, query_centers = self.querydet.query_anchor_generator(query_feature)
        det_cls, det_delta = self.querydet.det_head(all_features)
        query_logits = self.querydet.query_head(query_feature)
        instances = self._instances(targets, image_size)
        with EventStorage():
            gt_classes, gt_reg_targets = self.querydet.get_det_gt(all_anchors, instances)
            losses = self.querydet.det_loss(
                gt_classes, gt_reg_targets, det_cls, det_delta, all_anchors
            )
            gt_query = self.querydet.get_query_gt(query_centers, instances)
            losses.update(self.querydet.query_loss(
                gt_query, query_logits,
                self.querydet.query_loss_gammas,
                self.querydet.query_loss_weights,
            ))
        return {"querydet_losses": losses}

    def _eval_forward(self, features, image_size):
        all_features, all_anchors, _ = self._features_and_anchors(features)
        whole_features = [all_features[index] for index in self.querydet.layers_whole_test]
        value_features = [all_features[index] for index in self.querydet.layers_value_test]
        key_features = [all_features[index] for index in self.querydet.query_layer_test]
        whole_anchors = [all_anchors[index] for index in self.querydet.layers_whole_test]
        value_anchors = [all_anchors[index] for index in self.querydet.layers_value_test]
        det_cls_whole, det_delta_whole = self.querydet.det_head(whole_features)
        if not self.query_infer:
            det_cls_query, det_delta_query = self.querydet.det_head(value_features)
            det_cls_query = [permute_to_N_HWA_K(value, 1) for value in det_cls_query]
            det_delta_query = [permute_to_N_HWA_K(value, 4) for value in det_delta_query]
            query_anchors = value_anchors
        else:
            if features[0].shape[0] != 1:
                raise ValueError("Official QueryDet CSQ inference requires batch_size=1")
            if not self.querydet.qInfer.initialized:
                cls_w, cls_b, box_w, box_b = self.querydet.det_head.get_params()
                query_w, query_b = self.querydet.query_head.get_params()
                params = [cls_w, cls_b, box_w, box_b, query_w, query_b]
            else:
                params = None
            det_cls_query, det_delta_query, query_anchors = self.querydet.qInfer.run_qinfer(
                params, key_features, value_features, value_anchors
            )
        image_sizes = [tuple(image_size)] * features[0].shape[0]
        results = self.querydet.inference(
            det_cls_whole, det_delta_whole, whole_anchors,
            det_cls_query, det_delta_query, query_anchors, image_sizes,
        )
        return self._to_global_outputs(results, image_size, features[0])

    def _to_global_outputs(self, results, image_size, reference):
        batch = len(results)
        logits = reference.new_full(
            (batch, self.max_detections, self.num_classes), -80.0
        )
        boxes = reference.new_zeros((batch, self.max_detections, 4))
        image_h, image_w = image_size
        scale = reference.new_tensor([image_w, image_h, image_w, image_h])
        for index, result in enumerate(results):
            count = min(len(result), self.max_detections)
            if not count:
                continue
            scores = result.scores[:count].clamp(1e-7, 1 - 1e-7)
            xyxy = result.pred_boxes.tensor[:count]
            boxes[index, :count] = (_xyxy_to_cxcywh(xyxy) / scale).clamp(0, 1)
            logits[index, :count, self.fsc_class_id] = scores.logit()
        return {"pred_logits": logits, "pred_boxes": boxes}

    def forward(self, features, image_size, targets=None):
        if len(features) != 4:
            raise ValueError(f"Expected PResNet S2-S5, got {len(features)} levels")
        if self.training:
            if targets is None:
                raise ValueError("QueryDet training requires targets")
            return self._train_forward(features, image_size, targets)
        return self._eval_forward(features, image_size)


@register()
class QueryDetStrictFSCCriterion(nn.Module):
    """Expose the loss dictionary computed by the official QueryDet model."""

    def forward(self, outputs, targets, **kwargs):
        return outputs["querydet_losses"]


@register()
class QueryDetOfficialPostProcessor(nn.Module):
    """Scale official QueryDet results without applying a second NMS."""

    def __init__(self, score_threshold=0.001, fsc_class_id=24):
        super().__init__()
        self.score_threshold = float(score_threshold)
        self.fsc_class_id = int(fsc_class_id)

    def forward(self, outputs, orig_target_sizes):
        scores = outputs["pred_logits"][..., self.fsc_class_id].sigmoid()
        boxes = _cxcywh_to_xyxy(outputs["pred_boxes"])
        results = []
        for image_scores, image_boxes, size in zip(scores, boxes, orig_target_sizes):
            keep = image_scores >= self.score_threshold
            selected_scores = image_scores[keep]
            selected_boxes = image_boxes[keep] * size.repeat(2)
            results.append({
                "labels": torch.full(
                    (len(selected_scores),), self.fsc_class_id,
                    dtype=torch.long, device=image_boxes.device,
                ),
                "boxes": selected_boxes,
                "scores": selected_scores,
            })
        return results
