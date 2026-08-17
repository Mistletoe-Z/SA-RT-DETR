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
    def __init__(self, ann_file, num_samples=None, seed=0, num_routes=3):
        with open(ann_file, "r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
        self.images = data["images"]
        self.annotations = data.get("annotations", [])
        self.num_samples = int(
            num_samples if num_samples is not None else len(self.images)
        )
        self.seed = int(seed)
        self.num_routes = int(num_routes)
        if self.num_routes < 2:
            raise ValueError("num_routes must be at least two")
        self.epoch = 0
        self.route_indices = defaultdict(list)
        for index, image in enumerate(self.images):
            route = image.get("sa_label")
            if route is None:
                soft_label = image.get("sa_soft_label")
                if (
                    not isinstance(soft_label, list)
                    or len(soft_label) != self.num_routes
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
                route = max(
                    range(self.num_routes),
                    key=lambda item: float(soft_label[item]),
                )
            route = int(route)
            if not 0 <= route < self.num_routes:
                raise ValueError(
                    f"Image {image.get('id')} has invalid sa_label={route}"
                )
            self.route_indices[route].append(index)
        if any(
            not self.route_indices[route] for route in range(self.num_routes)
        ):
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
        for route in range(self.num_routes):
            pools[route] = list(self.route_indices[route])
            generator.shuffle(pools[route])
            offsets[route] = 0

        for position in range(self.num_samples):
            route = (position + self.epoch) % self.num_routes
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
        num_routes=3,
    ):
        super().__init__(
            ann_file, num_samples=num_samples, seed=seed,
            num_routes=num_routes,
        )
        self.class_balance_power = float(class_balance_power)
        self.max_weight_ratio = float(max_weight_ratio)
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
        for position in range(self.num_samples):
            route = (position + self.epoch) % self.num_routes
            indices = self.route_indices[route]
            weights = [self.weights[index] for index in indices]
            yield generator.choices(indices, weights=weights, k=1)[0]
