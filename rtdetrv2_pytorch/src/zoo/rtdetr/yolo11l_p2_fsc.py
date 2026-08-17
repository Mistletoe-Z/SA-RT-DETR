"""YOLO11L expert0 extended with an Ultralytics-style P2 detection path."""

from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn

from ...core import register
from .yolo11l_strict_fsc import _unwrap_checkpoint

from ultralytics.nn.tasks import DetectionModel

__all__ = ["YOLO11LP2FSCHead"]


def _p2_yaml(source_yaml):
    """Extend the official YOLO11 head using Ultralytics' standard P2 pattern."""
    model_yaml = deepcopy(source_yaml)
    model_yaml["head"] = [
        [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
        [[-1, 6], 1, "Concat", [1]],
        [-1, 2, "C3k2", [512, False]],
        [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
        [[-1, 4], 1, "Concat", [1]],
        [-1, 2, "C3k2", [256, False]],
        [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
        [[-1, 2], 1, "Concat", [1]],
        # Keep P2 at 256 channels so Ultralytics Detect retains the original
        # YOLO11L 256-channel classification towers on P3/P4/P5.
        [-1, 2, "C3k2", [256, False]],
        [-1, 1, "Conv", [256, 3, 2]],
        [[-1, 16], 1, "Concat", [1]],
        [-1, 2, "C3k2", [256, False]],
        [-1, 1, "Conv", [256, 3, 2]],
        [[-1, 13], 1, "Concat", [1]],
        [-1, 2, "C3k2", [512, False]],
        [-1, 1, "Conv", [512, 3, 2]],
        [[-1, 10], 1, "Concat", [1]],
        [-1, 2, "C3k2", [1024, True]],
        [[19, 22, 25, 28], 1, "Detect", [1]],
    ]
    return model_yaml


def _load_exact(target_state, loaded, target_name, source_state, source_name):
    target_value = target_state.get(target_name)
    source_value = source_state.get(source_name)
    if (
        target_value is not None
        and source_value is not None
        and target_value.shape == source_value.shape
    ):
        loaded[target_name] = source_value.clone()
        return True
    return False


def _initialize_p2_model(source, target, source_class):
    """Transfer every semantically corresponding official YOLO11L head tensor."""
    source_state = source.state_dict()
    target_state = target.state_dict()
    loaded = {}
    # Original top-down path remains identical. The lower path is shifted by
    # the inserted P2 top-down and P2->P3 reconstruction blocks.
    layer_map = {
        **{index: index for index in range(11, 17)},
        23: 17,
        25: 19,
        26: 20,
        28: 22,
    }
    for target_layer, source_layer in layer_map.items():
        prefix = f"model.{target_layer}."
        for target_name in target_state:
            if target_name.startswith(prefix):
                suffix = target_name[len(prefix):]
                _load_exact(
                    target_state, loaded, target_name,
                    source_state, f"model.{source_layer}.{suffix}",
                )

    # P3/P4/P5 Detect branches map to P2 model branches 1/2/3. The new P2
    # branch receives every shape-compatible P3 tensor as scale initialization.
    for target_level, source_level in ((0, 0), (1, 0), (2, 1), (3, 2)):
        for family in ("cv2", "cv3"):
            prefix = f"model.29.{family}.{target_level}."
            for target_name in target_state:
                if not target_name.startswith(prefix):
                    continue
                suffix = target_name[len(prefix):]
                source_name = f"model.23.{family}.{source_level}.{suffix}"
                _load_exact(
                    target_state, loaded, target_name, source_state, source_name
                )
        # The one-class final classifier is initialized from COCO truck when
        # its input width is unchanged.
        for suffix in ("weight", "bias"):
            target_name = f"model.29.cv3.{target_level}.2.{suffix}"
            source_name = f"model.23.cv3.{source_level}.2.{suffix}"
            target_value = target_state.get(target_name)
            source_value = source_state.get(source_name)
            if target_value is not None and source_value is not None:
                selected = source_value[source_class:source_class + 1]
                if selected.shape == target_value.shape:
                    loaded[target_name] = selected.clone()
    for suffix in ("conv.weight",):
        _load_exact(
            target_state, loaded, f"model.29.dfl.{suffix}",
            source_state, f"model.23.dfl.{suffix}",
        )
    target.load_state_dict(loaded, strict=False)
    return tuple(sorted(loaded))


def _checkpoint_model_state(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "ema" in checkpoint:
        return checkpoint["ema"]["module"]
    return checkpoint["model"]


@register()
class YOLO11LP2FSCHead(nn.Module):
    """PResNet S2-S5 feeding a YOLO11L P2-P5 neck and Detect head."""

    def __init__(
        self,
        official_checkpoint,
        strict_adapted_checkpoint,
        in_channels=(256, 512, 1024, 2048),
        adapter_channels=(256, 512, 512, 512),
        source_class=7,
        num_classes=25,
        fsc_class_id=24,
    ):
        super().__init__()
        if tuple(adapter_channels) != (256, 512, 512, 512):
            raise ValueError("YOLO11L-P2 expects adapter channels 256/512/512/512")
        official_path = Path(official_checkpoint).expanduser().resolve()
        adapted_path = Path(strict_adapted_checkpoint).expanduser().resolve()
        if not official_path.is_file():
            raise FileNotFoundError(f"Official YOLO11L checkpoint not found: {official_path}")
        if not adapted_path.is_file():
            raise FileNotFoundError(f"Strict YOLO11L best checkpoint not found: {adapted_path}")
        source = _unwrap_checkpoint(official_path)
        if source.yaml.get("scale") != "l":
            raise ValueError(f"Expected YOLO11L, got scale={source.yaml.get('scale')!r}")
        target = DetectionModel(_p2_yaml(source.yaml), ch=3, nc=1, verbose=False)
        official_loaded = _initialize_p2_model(source, target, int(source_class))

        self.adapters = nn.ModuleList([
            nn.Conv2d(source_channels, target_channels, 1, bias=False)
            for source_channels, target_channels in zip(in_channels, adapter_channels)
        ])
        self.official = nn.ModuleList([
            deepcopy(target.model[index]) for index in range(11, 30)
        ])
        self.detect = self.official[-1]
        self.detect.stride = torch.tensor([4.0, 8.0, 16.0, 32.0])
        self.detect.nc = 1
        self.num_classes = int(num_classes)
        self.fsc_class_id = int(fsc_class_id)
        self.source_class = int(source_class)
        self.official_checkpoint = str(official_path)
        self.strict_adapted_checkpoint = str(adapted_path)
        adapted_loaded = self._load_strict_adapted(_checkpoint_model_state(adapted_path))
        self.pretrained_audit = {
            "official_loaded": official_loaded,
            "strict_adapted_loaded": adapted_loaded,
        }

    def _load_strict_adapted(self, source_state):
        target_state = self.state_dict()
        loaded = {}
        # Learned strict adapters S3/S4/S5 become adapters 1/2/3.
        for target_level, source_level in ((1, 0), (2, 1), (3, 2)):
            _load_exact(
                target_state, loaded, f"adapters.{target_level}.weight",
                source_state, f"fsc_head.adapters.{source_level}.weight",
            )
        # Same semantic head mapping as official layers, now using the strict
        # model's learned EMA tensors.
        module_map = {
            **{index: index for index in range(0, 6)},
            12: 6,
            14: 8,
            15: 9,
            17: 11,
        }
        for target_module, source_module in module_map.items():
            prefix = f"official.{target_module}."
            for target_name in target_state:
                if target_name.startswith(prefix):
                    suffix = target_name[len(prefix):]
                    _load_exact(
                        target_state, loaded, target_name, source_state,
                        f"fsc_head.official.{source_module}.{suffix}",
                    )
        # Strict Detect P3/P4/P5 -> P2 model levels 1/2/3. Initialize every
        # compatible new P2-branch tensor from the learned P3 branch as well.
        for target_level, source_level in ((0, 0), (1, 0), (2, 1), (3, 2)):
            for family in ("cv2", "cv3"):
                prefix = f"official.18.{family}.{target_level}."
                for target_name in target_state:
                    if target_name.startswith(prefix):
                        suffix = target_name[len(prefix):]
                        _load_exact(
                            target_state, loaded, target_name, source_state,
                            f"fsc_head.official.12.{family}.{source_level}.{suffix}",
                        )
        _load_exact(
            target_state, loaded, "official.18.dfl.conv.weight",
            source_state, "fsc_head.official.12.dfl.conv.weight",
        )
        self.load_state_dict(loaded, strict=False)
        return tuple(sorted(loaded))

    def _official_forward(self, features):
        p2, p3, p4, p5 = [
            adapter(value) for adapter, value in zip(self.adapters, features)
        ]
        layer11 = self.official[0](p5)
        layer12 = self.official[1]([layer11, p4])
        layer13 = self.official[2](layer12)
        layer14 = self.official[3](layer13)
        layer15 = self.official[4]([layer14, p3])
        layer16 = self.official[5](layer15)
        layer17 = self.official[6](layer16)
        layer18 = self.official[7]([layer17, p2])
        layer19 = self.official[8](layer18)
        layer20 = self.official[9](layer19)
        layer21 = self.official[10]([layer20, layer16])
        layer22 = self.official[11](layer21)
        layer23 = self.official[12](layer22)
        layer24 = self.official[13]([layer23, layer13])
        layer25 = self.official[14](layer24)
        layer26 = self.official[15](layer25)
        layer27 = self.official[16]([layer26, p5])
        layer28 = self.official[17](layer27)
        return self.official[18]([layer19, layer22, layer25, layer28])

    def forward(self, features, image_size):
        if len(features) != 4:
            raise ValueError(f"Expected PResNet S2-S5, got {len(features)} levels")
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
        logits = scores.new_full(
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
