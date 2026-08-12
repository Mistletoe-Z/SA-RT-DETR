"""Validate deduplicated COCO annotations with SA instance-ratio labels."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(path):
    return file_sha256(path)


def expected_label(annotations):
    counts = [0, 0, 0]
    outside = Counter()
    for annotation in annotations:
        _, _, width, height = annotation["bbox"]
        length = math.sqrt(max(float(width) * float(height), 0.0))
        if 16.0 <= length < 100.0:
            counts[0] += 1
        elif 100.0 <= length < 200.0:
            counts[1] += 1
        elif 200.0 <= length <= 400.0:
            counts[2] += 1
        elif length < 16.0:
            outside["below_16"] += 1
        else:
            outside["above_400"] += 1
    total = sum(counts)
    if total == 0:
        raise ValueError("Image has no instances in 16-400")
    return counts, [value / total for value in counts], outside


def validate(path, image_root):
    with path.open("r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    images = data.get("images", [])
    annotations = data.get("annotations", [])
    if not images:
        raise ValueError(f"{path}: images[] is empty")
    if len(data.get("categories", [])) != 31:
        raise ValueError(f"{path}: expected 31 categories")

    image_ids = [item["id"] for item in images]
    annotation_ids = [item["id"] for item in annotations]
    if image_ids != list(range(1, len(images) + 1)):
        raise ValueError(f"{path}: image IDs are not continuous from 1")
    if annotation_ids != list(range(1, len(annotations) + 1)):
        raise ValueError(f"{path}: annotation IDs are not continuous from 1")

    by_image = defaultdict(list)
    for annotation in annotations:
        if annotation["image_id"] not in set(image_ids):
            raise ValueError(f"{path}: dangling annotation {annotation['id']}")
        by_image[annotation["image_id"]].append(annotation)

    hashes = set()
    support = Counter()
    outside_total = Counter()
    soft_mass = [0.0, 0.0, 0.0]
    for image in images:
        required = (
            "sa_soft_label",
            "sa_bin_counts",
            "sa_valid_mask",
            "sa_source_bins",
            "content_sha256",
        )
        missing = [key for key in required if key not in image]
        if missing:
            raise ValueError(f"{path}: image {image['id']} missing {missing}")
        if "sa_label" in image:
            raise ValueError(
                f"{path}: image {image['id']} unexpectedly contains sa_label"
            )

        image_path = image_root / image["file_name"]
        image_path.resolve(strict=True)
        actual_hash = file_sha256(image_path)
        if actual_hash != image["content_sha256"]:
            raise ValueError(f"{path}: hash mismatch for {image['file_name']}")
        if actual_hash in hashes:
            raise ValueError(f"{path}: duplicate image content {image['file_name']}")
        hashes.add(actual_hash)

        counts, probabilities, outside = expected_label(
            by_image[image["id"]]
        )
        outside_total.update(outside)
        valid = [int(value > 0) for value in counts]
        bins = [index for index, value in enumerate(counts) if value > 0]
        if image["sa_bin_counts"] != counts:
            raise ValueError(f"{path}: count mismatch for image {image['id']}")
        if image["sa_valid_mask"] != valid:
            raise ValueError(f"{path}: valid-mask mismatch for image {image['id']}")
        if image["sa_source_bins"] != bins:
            raise ValueError(f"{path}: source-bin mismatch for image {image['id']}")
        if any(
            abs(float(actual) - expected) > 1e-9
            for actual, expected in zip(image["sa_soft_label"], probabilities)
        ):
            raise ValueError(f"{path}: soft-label mismatch for image {image['id']}")
        if abs(sum(image["sa_soft_label"]) - 1.0) > 1e-9:
            raise ValueError(f"{path}: probabilities do not sum to one")
        support[tuple(bins)] += 1
        for index, value in enumerate(probabilities):
            soft_mass[index] += value

    return {
        "images": len(images),
        "annotations": len(annotations),
        "support": dict(sorted(support.items())),
        "outside": dict(outside_total),
        "soft_mass": [value / len(images) for value in soft_mass],
        "hashes": hashes,
        "sha256": json_sha256(path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/mnt/sda/tzb/data/3_sep/bin_1_2_3_soft_router"),
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=Path("/mnt/sda/tzb/data/3_sep/bin_1_2_3"),
    )
    args = parser.parse_args()

    results = {}
    for split in ("train", "val"):
        results[split] = validate(
            args.root / "sa_annotations" / f"instances_{split}.json",
            args.image_root / split / "images",
        )
    leakage = results["train"]["hashes"] & results["val"]["hashes"]
    if leakage:
        raise ValueError(f"Train/val leakage: {len(leakage)} content hashes")

    for split, result in results.items():
        print(
            f"{split}: OK images={result['images']} "
            f"annotations={result['annotations']} "
            f"support={result['support']} outside={result['outside']} "
            f"soft_mass={[round(v, 6) for v in result['soft_mass']]} "
            f"sha256={result['sha256']}"
        )


if __name__ == "__main__":
    main()
