"""Single-card route-balanced samplers for SA expert training."""

import json
import math
import random
from collections import Counter, defaultdict

from torch.utils.data import Sampler

from ..core import register

__all__ = [
    "SARouteBalancedSampler",
    "SAClassAwareRouteBalancedSampler",
]


class _BaseSARouteSampler(Sampler):
    def __init__(self, ann_file, num_samples=None, seed=0):
        with open(ann_file, "r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
        self.images = data["images"]
        self.annotations = data.get("annotations", [])
        self.num_samples = int(
            num_samples if num_samples is not None else len(self.images)
        )
        self.seed = int(seed)
        self.epoch = 0
        self.route_indices = defaultdict(list)
        for index, image in enumerate(self.images):
            route = image.get("sa_label")
            if route is None:
                soft_label = image.get("sa_soft_label")
                if (
                    not isinstance(soft_label, list)
                    or len(soft_label) != 3
                    or any(float(value) < 0 for value in soft_label)
                ):
                    raise ValueError(
                        f"Image {image.get('id')} has neither a valid "
                        "sa_label nor sa_soft_label"
                    )
                total = sum(float(value) for value in soft_label)
                if not math.isclose(total, 1.0, abs_tol=1e-6):
                    raise ValueError(
                        f"Image {image.get('id')} has an invalid "
                        f"sa_soft_label sum={total}"
                    )
                route = max(range(3), key=lambda item: float(soft_label[item]))
            route = int(route)
            if route not in (0, 1, 2):
                raise ValueError(
                    f"Image {image.get('id')} has invalid sa_label={route}"
                )
            self.route_indices[route].append(index)
        if any(not self.route_indices[route] for route in range(3)):
            raise ValueError("Every SA route must contain at least one image")

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = int(epoch)


@register()
class SARouteBalancedSampler(_BaseSARouteSampler):
    """Cycle X/L/M evenly while reshuffling and oversampling as needed."""

    def __iter__(self):
        generator = random.Random(self.seed + self.epoch)
        pools = {}
        offsets = {}
        for route in range(3):
            pools[route] = list(self.route_indices[route])
            generator.shuffle(pools[route])
            offsets[route] = 0

        for position in range(self.num_samples):
            route = (position + self.epoch) % 3
            if offsets[route] >= len(pools[route]):
                generator.shuffle(pools[route])
                offsets[route] = 0
            yield pools[route][offsets[route]]
            offsets[route] += 1


@register()
class SAClassAwareRouteBalancedSampler(_BaseSARouteSampler):
    """Balance routes and favor images containing infrequent fine classes."""

    def __init__(
        self,
        ann_file,
        num_samples=None,
        seed=0,
        class_balance_power=0.5,
        max_weight_ratio=5.0,
        route_ratios=None,
        route_groups=None,
    ):
        super().__init__(ann_file, num_samples=num_samples, seed=seed)
        self.class_balance_power = float(class_balance_power)
        self.max_weight_ratio = float(max_weight_ratio)
        if route_groups is None:
            route_groups = ((0,), (1,), (2,))
        self.route_groups = tuple(tuple(int(route) for route in group)
                                  for group in route_groups)
        flattened = [route for group in self.route_groups for route in group]
        if sorted(flattened) != [0, 1, 2] or any(not group for group in self.route_groups):
            raise ValueError(
                "route_groups must contain each of routes 0, 1 and 2 exactly once"
            )
        if route_ratios is None:
            route_ratios = (1.0,) * len(self.route_groups)
        if (len(route_ratios) != len(self.route_groups)
                or any(float(value) < 0 for value in route_ratios)):
            raise ValueError(
                "route_ratios must contain one non-negative value per route group"
            )
        ratio_sum = sum(float(value) for value in route_ratios)
        if ratio_sum <= 0:
            raise ValueError("route_ratios must have a positive sum")
        self.route_ratios = tuple(float(value) / ratio_sum for value in route_ratios)
        self.group_indices = tuple(
            tuple(index for route in group for index in self.route_indices[route])
            for group in self.route_groups
        )
        labels_by_image = defaultdict(set)
        class_frequency = Counter()
        for annotation in self.annotations:
            class_id = int(annotation["category_id"])
            labels_by_image[annotation["image_id"]].add(class_id)
            class_frequency[class_id] += 1

        raw_weights = []
        for image in self.images:
            labels = labels_by_image[image["id"]]
            if not labels:
                raw_weights.append(1.0)
                continue
            values = [
                1.0 / math.pow(max(class_frequency[label], 1), self.class_balance_power)
                for label in labels
            ]
            raw_weights.append(sum(values) / len(values))
        minimum = min(raw_weights)
        cap = minimum * self.max_weight_ratio
        self.weights = [min(value, cap) for value in raw_weights]

    def __iter__(self):
        generator = random.Random(self.seed + self.epoch)
        expected = [self.num_samples * value for value in self.route_ratios]
        counts = [int(value) for value in expected]
        remainder = self.num_samples - sum(counts)
        fractional_order = sorted(range(len(counts)),
                                  key=lambda group: expected[group] - counts[group],
                                  reverse=True)
        for group in fractional_order[:remainder]:
            counts[group] += 1
        schedule = [group for group, count in enumerate(counts) for _ in range(count)]
        generator.shuffle(schedule)
        for group in schedule:
            indices = self.group_indices[group]
            weights = [self.weights[index] for index in indices]
            yield generator.choices(indices, weights=weights, k=1)[0]
