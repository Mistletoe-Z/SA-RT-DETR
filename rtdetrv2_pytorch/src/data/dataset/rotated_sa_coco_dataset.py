"""SA COCO dataset carrying mixed real-OBB and weak-HBB annotations."""

import math

import torch

from ...core import register
from .sa_coco_dataset import SARoutedCocoDetection

__all__ = ["RotatedSARoutedCocoDetection"]


@register()
class RotatedSARoutedCocoDetection(SARoutedCocoDetection):
    """Read ``rbox=[cx,cy,w,h,rad]`` and per-instance ``obb_valid``.

    Geometric runtime flips are intentionally forbidden for this dataset.
    The aug4 source already contains its flipped/rotated images and labels;
    keeping runtime transforms photometric+resize makes the OBB provenance
    exact and reproducible.
    """

    def load_item(self, idx):
        image, target = super().load_item(idx)
        image_id = self.ids[idx]
        # The criterion consumes soft SA supervision, while oracle expert
        # dispatch still requires the hard route id.  The base soft loader
        # intentionally loads only the former, so carry both for this mixed
        # OBB dataset without changing the legacy dataset contract.
        if "sa_label" not in target:
            image_info = self.coco.loadImgs([image_id])[0]
            self._load_hard_target(image_id, image_info, target)
        annotations = self.coco.loadAnns(
            self.coco.getAnnIds(imgIds=[image_id])
        )
        annotations = [
            annotation for annotation in annotations
            if not annotation.get("iscrowd", 0)
        ]
        width, height = image.size
        rboxes, validity = [], []
        for annotation in annotations:
            x, y, box_width, box_height = annotation["bbox"]
            x1 = min(max(float(x), 0.0), float(width))
            y1 = min(max(float(y), 0.0), float(height))
            x2 = min(max(float(x + box_width), 0.0), float(width))
            y2 = min(max(float(y + box_height), 0.0), float(height))
            if x2 <= x1 or y2 <= y1:
                continue
            rbox = annotation.get("rbox")
            if rbox is None or len(rbox) != 5:
                rbox = [
                    (x1 + x2) * 0.5,
                    (y1 + y2) * 0.5,
                    x2 - x1,
                    y2 - y1,
                    0.0,
                ]
                valid = False
            else:
                valid = bool(annotation.get("obb_valid", True))
            rboxes.append(rbox)
            validity.append(valid)
        target["rboxes"] = torch.as_tensor(rboxes, dtype=torch.float32).reshape(-1, 5)
        target["obb_valid"] = torch.as_tensor(validity, dtype=torch.bool)
        if len(target["labels"]) != len(target["rboxes"]):
            raise ValueError(
                f"image {image_id}: HBB/OBB count mismatch "
                f"{len(target['labels'])}!={len(target['rboxes'])}"
            )
        return image, target

    def __getitem__(self, idx):
        image, target = self.load_item(idx)
        if self._transforms is not None:
            image, target, _ = self._transforms(image, target, self)
        original_width, original_height = target["orig_size"].tolist()
        factor = target["rboxes"].new_tensor([
            original_width,
            original_height,
            original_width,
            original_height,
            math.pi,
        ])
        target["rboxes"] = (target["rboxes"] / factor).clamp(1e-6, 1 - 1e-6)
        return image, target
