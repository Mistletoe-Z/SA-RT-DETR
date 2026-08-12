"""Validate per-image sa_label fields without modifying a COCO JSON file."""

import argparse
import json
from collections import Counter
from pathlib import Path


def validate(path):
    with path.open("r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    images = data.get("images", [])
    annotations = data.get("annotations", [])
    if not images:
        raise ValueError(f"{path}: images[] is empty")

    image_ids = [image.get("id") for image in images]
    duplicates = [key for key, count in Counter(image_ids).items() if count > 1]
    if duplicates:
        raise ValueError(f"{path}: duplicate image ids: {duplicates[:10]}")

    missing = [image.get("id") for image in images if "sa_label" not in image]
    invalid = [
        (image.get("id"), image.get("sa_label"))
        for image in images
        if "sa_label" in image and image["sa_label"] not in (0, 1, 2)
    ]
    if missing:
        raise ValueError(f"{path}: {len(missing)} images missing sa_label: {missing[:10]}")
    if invalid:
        raise ValueError(f"{path}: invalid sa_label values: {invalid[:10]}")

    known_ids = set(image_ids)
    dangling = [
        annotation.get("id") for annotation in annotations
        if annotation.get("image_id") not in known_ids
    ]
    if dangling:
        raise ValueError(f"{path}: dangling annotation ids: {dangling[:10]}")

    counts = Counter(int(image["sa_label"]) for image in images)
    print(
        f"{path}: OK | images={len(images)} annotations={len(annotations)} "
        f"routes={{0: {counts[0]}, 1: {counts[1]}, 2: {counts[2]}}}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.annotations:
        validate(path)


if __name__ == "__main__":
    main()
