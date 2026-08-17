"""Strict YOLO11L head integration with a PResNet feature source.

All layers after the official YOLO11L backbone boundary are constructed by
Ultralytics itself.  This file only supplies three 1x1 feature adapters,
manually executes the unchanged official graph (layers 11..23), translates
FSC targets to a local one-class batch, and translates predictions back to
global competition class 24.
"""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys

import torch
import torch.nn as nn

from ...core import register


_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_VENDOR_ROOT = _PROJECT_ROOT / "third_party" / "ultralytics"
if str(_VENDOR_ROOT) not in sys.path:
    sys.path.insert(0, str(_VENDOR_ROOT))

from ultralytics.nn.tasks import DetectionModel  # noqa: E402
from ultralytics.utils.loss import v8DetectionLoss  # noqa: E402
from ultralytics.utils.nms import non_max_suppression  # noqa: E402

__all__ = [
    "YOLO11LStrictFSCHead",
    "YOLO11LStrictFSCCriterion",
    "YOLO11LOfficialPostProcessor",
]


def _unwrap_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError("Official YOLO checkpoint must be a mapping")
    model = checkpoint.get("ema") or checkpoint.get("model")
    if model is None:
        raise KeyError("Official YOLO checkpoint has neither 'ema' nor 'model'")
    return model.float().eval()


def _copy_pretrained(source, target, source_class=7):
    """Load every shape-compatible tensor and map COCO truck to FSC class 0."""
    source_state = source.state_dict()
    target_state = target.state_dict()
    loaded = {}
    mapped = {}
    for name, value in target_state.items():
        source_value = source_state.get(name)
        if source_value is not None and source_value.shape == value.shape:
            loaded[name] = source_value
    detect = target.model[-1]
    for level in range(detect.nl):
        for suffix in ("weight", "bias"):
            name = f"model.23.cv3.{level}.2.{suffix}"
            source_value = source_state.get(name)
            target_value = target_state.get(name)
            if source_value is None or target_value is None:
                continue
            if source_value.shape[0] <= source_class or target_value.shape[0] != 1:
                raise ValueError(f"Cannot map COCO class {source_class} for {name}")
            mapped[name] = source_value[source_class:source_class + 1].clone()
    target.load_state_dict({**loaded, **mapped}, strict=False)
    return loaded, mapped


@register()
class YOLO11LStrictFSCHead(nn.Module):
    """Official YOLO11L neck/Detect with only its backbone replaced."""

    def __init__(
        self,
        official_checkpoint,
        in_channels=(512, 1024, 2048),
        adapter_channels=(512, 512, 512),
        source_class=7,
        num_classes=25,
        fsc_class_id=24,
    ):
        super().__init__()
        if len(in_channels) != 3 or tuple(adapter_channels) != (512, 512, 512):
            raise ValueError("YOLO11L strict port expects three 512-channel head inputs")
        checkpoint_path = Path(official_checkpoint).expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Official YOLO11L checkpoint not found: {checkpoint_path}")
        source = _unwrap_checkpoint(checkpoint_path)
        # Build from the checkpoint's own resolved YAML.  The generic
        # yolo11.yaml defaults to scale=n when its filename lacks the `l`
        # suffix, which would silently produce the wrong channels/depth.
        source_yaml = deepcopy(source.yaml)
        if source_yaml.get("scale") != "l":
            raise ValueError(
                f"Expected an official YOLO11L checkpoint, got scale={source_yaml.get('scale')!r}"
            )
        target = DetectionModel(source_yaml, ch=3, nc=1, verbose=False)
        loaded, mapped = _copy_pretrained(source, target, int(source_class))

        self.adapters = nn.ModuleList([
            nn.Conv2d(source_channels, target_channels, 1, bias=False)
            for source_channels, target_channels in zip(in_channels, adapter_channels)
        ])
        self.official = nn.ModuleList([deepcopy(target.model[i]) for i in range(11, 24)])
        self.detect = self.official[-1]
        self.detect.stride = torch.tensor([8.0, 16.0, 32.0])
        self.detect.nc = 1
        self.num_classes = int(num_classes)
        self.fsc_class_id = int(fsc_class_id)
        self.source_class = int(source_class)
        self.official_checkpoint = str(checkpoint_path)
        self.pretrained_audit = {
            "shape_loaded": tuple(sorted(loaded)),
            "class_mapped": tuple(sorted(mapped)),
        }

    def _official_forward(self, features):
        p3, p4, p5 = [adapter(value) for adapter, value in zip(self.adapters, features)]
        layer11 = self.official[0](p5)
        layer12 = self.official[1]([layer11, p4])
        layer13 = self.official[2](layer12)
        layer14 = self.official[3](layer13)
        layer15 = self.official[4]([layer14, p3])
        layer16 = self.official[5](layer15)
        layer17 = self.official[6](layer16)
        layer18 = self.official[7]([layer17, layer13])
        layer19 = self.official[8](layer18)
        layer20 = self.official[9](layer19)
        layer21 = self.official[10]([layer20, p5])
        layer22 = self.official[11](layer21)
        return self.official[12]([layer16, layer19, layer22])

    def forward(self, features, image_size):
        if len(features) == 4:
            features = features[-3:]
        if len(features) != 3:
            raise ValueError(f"Expected PResNet S3/S4/S5, got {len(features)} levels")
        raw = self._official_forward(features)
        if self.training:
            output = dict(raw)
            output["yolo_raw"] = raw
            return output
        decoded, train_raw = raw
        boxes = decoded[:, :4].permute(0, 2, 1)
        scores = decoded[:, 4:5].permute(0, 2, 1).squeeze(-1)
        image_h, image_w = image_size
        boxes = boxes / boxes.new_tensor([image_w, image_h, image_w, image_h])
        logits = scores.clamp(1e-7, 1 - 1e-7).logit().new_full(
            (scores.shape[0], scores.shape[1], self.num_classes), -80.0
        )
        logits[..., self.fsc_class_id] = scores.clamp(1e-7, 1 - 1e-7).logit()
        return {
            "pred_logits": logits,
            "pred_boxes": boxes.clamp(0, 1),
            "yolo_raw": train_raw,
            "yolo_decoded": decoded,
            "yolo_input_size": tuple(image_size),
        }


class _LossProxy(nn.Module):
    def __init__(self, box_gain, cls_gain, dfl_gain, reg_max=16,
                 strides=(8.0, 16.0, 32.0)):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        head = nn.Module()
        head.stride = torch.tensor([float(value) for value in strides])
        head.nc = 1
        head.reg_max = int(reg_max)
        self.model = nn.ModuleList([head])
        self.args = SimpleNamespace(
            box=float(box_gain), cls=float(cls_gain), dfl=float(dfl_gain)
        )


@register()
class YOLO11LStrictFSCCriterion(nn.Module):
    """Thin target adapter around the unmodified official v8DetectionLoss."""

    def __init__(self, box_weight=7.5, cls_weight=0.5, dfl_weight=1.5,
                 tal_topk=10, fsc_class_id=24,
                 strides=(8.0, 16.0, 32.0)):
        super().__init__()
        self.proxy = _LossProxy(
            box_weight, cls_weight, dfl_weight, strides=strides
        )
        self.tal_topk = int(tal_topk)
        self.fsc_class_id = int(fsc_class_id)
        self._criterion = None

    def _ensure_criterion(self, device):
        self.proxy.to(device)
        if self._criterion is None or self._criterion.device != device:
            self._criterion = v8DetectionLoss(self.proxy, tal_topk=self.tal_topk)

    def forward(self, outputs, targets, **kwargs):
        raw = outputs["yolo_raw"]
        device = raw["boxes"].device
        self._ensure_criterion(device)
        batch_indices, classes, boxes = [], [], []
        for batch_index, target in enumerate(targets):
            labels = target["labels"]
            if labels.numel() and (labels != self.fsc_class_id).any():
                raise ValueError("bin0 contains a non-FSC training label")
            count = len(labels)
            if count:
                batch_indices.append(torch.full((count,), batch_index, device=device))
                classes.append(torch.zeros(count, device=device))
                boxes.append(target["boxes"].to(device))
        if boxes:
            official_batch = {
                "batch_idx": torch.cat(batch_indices),
                "cls": torch.cat(classes),
                "bboxes": torch.cat(boxes),
            }
        else:
            official_batch = {
                "batch_idx": torch.empty(0, device=device),
                "cls": torch.empty(0, device=device),
                "bboxes": torch.empty((0, 4), device=device),
            }
        loss, _ = self._criterion(raw, official_batch)
        return {
            "loss_fsc_box": loss[0],
            "loss_fsc_cls": loss[1],
            "loss_fsc_dfl": loss[2],
        }


@register()
class YOLO11LOfficialPostProcessor(nn.Module):
    """Apply the vendored Ultralytics NMS and map local FSC to class 24."""

    def __init__(self, score_threshold=0.001, nms_iou_threshold=0.70,
                 max_detections=300, fsc_class_id=24):
        super().__init__()
        self.score_threshold = float(score_threshold)
        self.nms_iou_threshold = float(nms_iou_threshold)
        self.max_detections = int(max_detections)
        self.fsc_class_id = int(fsc_class_id)

    def forward(self, outputs, orig_target_sizes):
        detections = non_max_suppression(
            outputs["yolo_decoded"],
            conf_thres=self.score_threshold,
            iou_thres=self.nms_iou_threshold,
            max_det=self.max_detections,
            nc=1,
        )
        input_h, input_w = outputs["yolo_input_size"]
        results = []
        for detection, size in zip(detections, orig_target_sizes):
            boxes = detection[:, :4].clone()
            scale = torch.stack((size[1], size[0], size[1], size[0])).to(boxes)
            scale /= boxes.new_tensor([input_w, input_h, input_w, input_h])
            boxes *= scale
            results.append({
                "labels": torch.full(
                    (len(detection),), self.fsc_class_id,
                    dtype=torch.long, device=detection.device,
                ),
                "boxes": boxes,
                "scores": detection[:, 4],
            })
        return results
