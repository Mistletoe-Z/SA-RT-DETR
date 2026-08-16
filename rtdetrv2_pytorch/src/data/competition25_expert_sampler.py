"""Deterministic class-aware sampling for fixed competition experts."""

import json
import math
import random
from collections import Counter, defaultdict

from torch.utils.data import Sampler

from ..core import register

__all__ = ["Competition25ExpertSampler"]


@register()
class Competition25ExpertSampler(Sampler):
    """Class-aware sampler with an optional source-balanced focus-class quota.

    The sampler reads ordinary COCO annotations and therefore does not require
    SA routing fields.  When a focus class is configured, augmented variants
    sharing the ``__aug_`` filename suffix are first grouped by source image;
    this prevents three variants of one scene from receiving three times the
    scene probability.
    """

    def __init__(
        self,
        ann_file,
        num_samples=None,
        seed=0,
        class_balance_power=0.5,
        max_weight_ratio=4.0,
        focus_class_id=None,
        focus_fraction=0.0,
        group_augmented_focus=True,
    ):
        with open(ann_file, "r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
        self.images = list(data["images"])
        self.num_samples = int(
            len(self.images) if num_samples is None else num_samples
        )
        self.seed = int(seed)
        self.epoch = 0
        self.focus_class_id = (
            None if focus_class_id is None else int(focus_class_id)
        )
        self.focus_fraction = float(focus_fraction)
        self.group_augmented_focus = bool(group_augmented_focus)
        if self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if not 0.0 <= self.focus_fraction <= 1.0:
            raise ValueError("focus_fraction must be in [0, 1]")
        if self.focus_class_id is None and self.focus_fraction != 0.0:
            raise ValueError("focus_fraction requires focus_class_id")

        labels_by_image = defaultdict(set)
        class_frequency = Counter()
        for annotation in data.get("annotations", []):
            class_id = int(annotation["category_id"])
            image_id = int(annotation["image_id"])
            labels_by_image[image_id].add(class_id)
            class_frequency[class_id] += 1

        raw_weights = []
        self.focus_indices = []
        self.other_indices = []
        for index, image in enumerate(self.images):
            labels = labels_by_image[int(image["id"])]
            values = [
                1.0 / math.pow(max(class_frequency[label], 1),
                               float(class_balance_power))
                for label in labels
            ]
            raw_weights.append(sum(values) / len(values) if values else 1.0)
            if self.focus_class_id is not None and self.focus_class_id in labels:
                self.focus_indices.append(index)
            else:
                self.other_indices.append(index)

        minimum = min(raw_weights)
        cap = minimum * float(max_weight_ratio)
        self.weights = [min(value, cap) for value in raw_weights]
        if self.focus_fraction and not self.focus_indices:
            raise ValueError(
                f"focus class {self.focus_class_id} has no training images"
            )
        if self.focus_fraction < 1.0 and not self.other_indices:
            raise ValueError("focus quota leaves no non-focus image pool")

        groups = defaultdict(list)
        for index in self.focus_indices:
            filename = str(self.images[index]["file_name"])
            source = filename.split("__aug_", 1)[0]
            groups[source].append(index)
        self.focus_groups = tuple(tuple(indices) for indices in groups.values())

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    @staticmethod
    def _weighted_choice(generator, indices, all_weights):
        weights = [all_weights[index] for index in indices]
        return generator.choices(indices, weights=weights, k=1)[0]

    def _focus_choice(self, generator):
        if self.group_augmented_focus:
            group = generator.choice(self.focus_groups)
            return generator.choice(group)
        return self._weighted_choice(
            generator, self.focus_indices, self.weights
        )

    def __iter__(self):
        generator = random.Random(self.seed + self.epoch)
        focus_count = round(self.num_samples * self.focus_fraction)
        schedule = [True] * focus_count + [False] * (
            self.num_samples - focus_count
        )
        generator.shuffle(schedule)
        all_indices = tuple(range(len(self.images)))
        for use_focus in schedule:
            if use_focus:
                yield self._focus_choice(generator)
            else:
                pool = self.other_indices if self.focus_fraction else all_indices
                yield self._weighted_choice(generator, pool, self.weights)
