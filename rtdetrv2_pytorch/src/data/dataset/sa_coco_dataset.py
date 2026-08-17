"""COCO dataset wrapper for hard or instance-ratio SA supervision."""

import torch

from ...core import register
from .coco_dataset import CocoDetection

__all__ = ["SARoutedCocoDetection"]


@register()
class SARoutedCocoDetection(CocoDetection):
    __inject__ = ["transforms"]
    __share__ = ["remap_mscoco_category"]

    def __init__(
        self,
        img_folder,
        ann_file,
        transforms,
        return_masks=False,
        remap_mscoco_category=False,
        sa_target_mode="hard",
        sa_label_key="sa_label",
        sa_soft_label_key="sa_soft_label",
        num_routes=3,
    ):
        super().__init__(
            img_folder,
            ann_file,
            transforms,
            return_masks=return_masks,
            remap_mscoco_category=remap_mscoco_category,
        )
        if sa_target_mode not in ("hard", "soft"):
            raise ValueError(
                f"sa_target_mode must be hard or soft, got {sa_target_mode!r}"
            )
        self.sa_target_mode = sa_target_mode
        self.sa_label_key = sa_label_key
        self.sa_soft_label_key = sa_soft_label_key
        self.num_routes = int(num_routes)
        if self.num_routes < 2:
            raise ValueError("num_routes must be at least two")

    def _load_hard_target(self, image_id, image_info, target):
        if self.sa_label_key not in image_info:
            raise KeyError(
                f"COCO image id {image_id} is missing {self.sa_label_key!r}"
            )
        sa_label = int(image_info[self.sa_label_key])
        if not 0 <= sa_label < self.num_routes:
            raise ValueError(
                f"COCO image id {image_id} has invalid sa_label={sa_label}"
            )
        target["sa_label"] = torch.tensor(sa_label, dtype=torch.int64)

    def _load_soft_target(self, image_id, image_info, target):
        required = (
            self.sa_soft_label_key,
            "sa_bin_counts",
            "sa_valid_mask",
            "sa_source_bins",
        )
        missing = [key for key in required if key not in image_info]
        if missing:
            raise KeyError(f"COCO image id {image_id} is missing {missing}")
        soft_label = torch.as_tensor(
            image_info[self.sa_soft_label_key], dtype=torch.float32
        )
        bin_counts = torch.as_tensor(
            image_info["sa_bin_counts"], dtype=torch.int64
        )
        raw_valid_mask = image_info["sa_valid_mask"]
        valid_mask = torch.as_tensor(raw_valid_mask, dtype=torch.bool)
        source_bins = image_info.get("sa_source_bins")
        expected = (self.num_routes,)
        if soft_label.shape != expected or bin_counts.shape != expected:
            raise ValueError(f"COCO image id {image_id} has malformed SA vectors")
        if not isinstance(raw_valid_mask, list) or valid_mask.shape != expected:
            raise ValueError(f"COCO image id {image_id} has malformed valid mask")
        if any(value not in (0, 1) for value in raw_valid_mask):
            raise ValueError(f"COCO image id {image_id} has non-binary valid mask")
        if (soft_label < 0).any() or not torch.isclose(
            soft_label.sum(), torch.tensor(1.0), atol=1e-6
        ):
            raise ValueError(f"COCO image id {image_id} has invalid soft label")
        if (bin_counts < 0).any() or int(bin_counts.sum()) <= 0:
            raise ValueError(f"COCO image id {image_id} has invalid bin counts")
        if not valid_mask.any():
            raise ValueError(f"COCO image id {image_id} has an empty valid mask")
        if (
            not isinstance(source_bins, list)
            or source_bins != sorted(source_bins)
            or len(source_bins) != len(set(source_bins))
            or any(
                not isinstance(value, int) or not 0 <= value < self.num_routes
                for value in source_bins
            )
        ):
            raise ValueError(f"COCO image id {image_id} has invalid sa_source_bins")
        expected_source_bins = [
            index for index, value in enumerate(raw_valid_mask) if value
        ]
        if source_bins != expected_source_bins:
            raise ValueError(
                f"COCO image id {image_id} has inconsistent SA source bins"
            )
        target["sa_soft_label"] = soft_label
        target["sa_bin_counts"] = bin_counts
        target["sa_valid_mask"] = valid_mask

    def load_item(self, idx):
        image, target = super().load_item(idx)
        image_id = self.ids[idx]
        image_info = self.coco.loadImgs([image_id])[0]
        if self.sa_target_mode == "hard":
            self._load_hard_target(image_id, image_info, target)
        else:
            self._load_soft_target(image_id, image_info, target)
        return image, target
