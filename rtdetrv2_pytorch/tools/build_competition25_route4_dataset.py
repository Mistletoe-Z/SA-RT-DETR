"""Split FSC into bin0 and build four-route competition25 annotations.

This tool is deliberately in-place only for a disposable working copy.  It
refuses to run when the bin0 or merged route4 outputs already exist.  Source
data should be backed up before invocation.
"""

import argparse
import copy
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path


FSC_CLASS_ID = 24
SPLITS = ("train", "val")


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hardlink_or_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def assert_vector(image, key, length):
    value = image.get(key)
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(
            f"image {image.get('id')} has malformed {key}: {value!r}"
        )
    return value


def shifted_sa_image(image, is_fsc, fsc_count):
    result = copy.deepcopy(image)
    if is_fsc:
        result.update({
            "sa_soft_label": [1.0, 0.0, 0.0, 0.0],
            "sa_bin_counts": [int(fsc_count), 0, 0, 0],
            "sa_valid_mask": [1, 0, 0, 0],
            "sa_source_bins": [0],
        })
        result.pop("sa_label", None)
        return result

    soft = assert_vector(image, "sa_soft_label", 3)
    counts = assert_vector(image, "sa_bin_counts", 3)
    valid = assert_vector(image, "sa_valid_mask", 3)
    source_bins = image.get("sa_source_bins")
    if (
        not isinstance(source_bins, list)
        or source_bins != sorted(set(source_bins))
        or any(not isinstance(value, int) or value not in (0, 1, 2)
               for value in source_bins)
    ):
        raise ValueError(
            f"image {image.get('id')} has invalid sa_source_bins"
        )
    result.update({
        "sa_soft_label": [0.0] + [float(value) for value in soft],
        "sa_bin_counts": [0] + [int(value) for value in counts],
        "sa_valid_mask": [0] + [int(value) for value in valid],
        "sa_source_bins": [int(value) + 1 for value in source_bins],
    })
    result.pop("sa_label", None)
    return result


def split_bin1(root, split):
    bin1 = root / "bin1_16-100"
    source_ann = bin1 / "annotations" / f"instances_{split}.json"
    data = load_json(source_ann)
    annotations_by_image = defaultdict(list)
    for annotation in data.get("annotations", []):
        annotations_by_image[int(annotation["image_id"])].append(annotation)
    fsc_ids = {
        image_id
        for image_id, annotations in annotations_by_image.items()
        if any(int(item["category_id"]) == FSC_CLASS_ID for item in annotations)
    }
    if not fsc_ids:
        raise ValueError(f"No FSC images found in {source_ann}")
    offending = {
        image_id: sorted({int(item["category_id"]) for item in annotations})
        for image_id, annotations in annotations_by_image.items()
        if image_id in fsc_ids
        and any(int(item["category_id"]) != FSC_CLASS_ID for item in annotations)
    }
    if offending:
        raise ValueError(
            "FSC images contain non-FSC annotations; refusing extraction: "
            f"{list(offending.items())[:10]}"
        )

    images_by_id = {int(image["id"]): image for image in data["images"]}
    unknown = fsc_ids - images_by_id.keys()
    if unknown:
        raise ValueError(f"Annotations reference missing images: {sorted(unknown)[:10]}")

    bin0_data = copy.deepcopy(data)
    bin0_data["images"] = [
        copy.deepcopy(image) for image in data["images"]
        if int(image["id"]) in fsc_ids
    ]
    bin0_data["annotations"] = [
        copy.deepcopy(item) for item in data["annotations"]
        if int(item["image_id"]) in fsc_ids
    ]
    remaining = copy.deepcopy(data)
    remaining["images"] = [
        image for image in remaining["images"] if int(image["id"]) not in fsc_ids
    ]
    remaining["annotations"] = [
        item for item in remaining["annotations"]
        if int(item["image_id"]) not in fsc_ids
    ]

    source_images = bin1 / split / "images"
    target_images = root / "bin0_fsc" / split / "images"
    for image in bin0_data["images"]:
        source = source_images / image["file_name"]
        source.resolve(strict=True)
        hardlink_or_copy(source, target_images / image["file_name"])

    atomic_json(
        root / "bin0_fsc" / "annotations" / f"instances_{split}.json",
        bin0_data,
    )
    atomic_json(source_ann, remaining)
    return fsc_ids, {
        "images": len(bin0_data["images"]),
        "annotations": len(bin0_data["annotations"]),
        "remaining_bin1_images": len(remaining["images"]),
        "remaining_bin1_annotations": len(remaining["annotations"]),
    }


def build_merged(root, split):
    old_root = root / "bin_1_2_3"
    new_root = root / "bin_0_1_2_3"
    plain = load_json(old_root / "annotations" / f"instances_{split}.json")
    routed = load_json(old_root / "sa_annotations" / f"instances_{split}.json")
    if [image["id"] for image in plain["images"]] != [
        image["id"] for image in routed["images"]
    ]:
        raise ValueError("Plain and SA image ordering/ids differ")

    annotations_by_image = defaultdict(list)
    for annotation in plain["annotations"]:
        annotations_by_image[int(annotation["image_id"])].append(annotation)
    fsc_ids = {
        image_id for image_id, annotations in annotations_by_image.items()
        if any(int(item["category_id"]) == FSC_CLASS_ID for item in annotations)
    }
    for image_id in fsc_ids:
        categories = {
            int(item["category_id"]) for item in annotations_by_image[image_id]
        }
        if categories != {FSC_CLASS_ID}:
            raise ValueError(
                f"merged FSC image {image_id} co-occurs with {sorted(categories)}"
            )

    fsc_counts = Counter(
        int(item["image_id"]) for item in plain["annotations"]
        if int(item["category_id"]) == FSC_CLASS_ID
    )
    old_images = old_root / split / "images"
    new_images = new_root / split / "images"
    plain_out = copy.deepcopy(plain)
    routed_out = copy.deepcopy(routed)
    for plain_image, routed_image in zip(
        plain_out["images"], routed_out["images"]
    ):
        image_id = int(plain_image["id"])
        if plain_image["file_name"] != routed_image["file_name"]:
            raise ValueError(f"file_name mismatch for image {image_id}")
        old_name = Path(plain_image["file_name"])
        is_fsc = image_id in fsc_ids
        new_name = Path("bin0") / old_name.name if is_fsc else old_name
        source = old_images / old_name
        source.resolve(strict=True)
        hardlink_or_copy(source, new_images / new_name)
        plain_image["file_name"] = new_name.as_posix()
        shifted = shifted_sa_image(
            routed_image, is_fsc=is_fsc, fsc_count=fsc_counts[image_id]
        )
        shifted["file_name"] = new_name.as_posix()
        routed_image.clear()
        routed_image.update(shifted)

    atomic_json(new_root / "annotations" / f"instances_{split}.json", plain_out)
    atomic_json(
        new_root / "sa_annotations" / f"instances_{split}.json", routed_out
    )
    return {
        "images": len(plain_out["images"]),
        "annotations": len(plain_out["annotations"]),
        "fsc_images": len(fsc_ids),
        "fsc_annotations": sum(fsc_counts.values()),
    }


def validate(root, original_counts):
    route_counts = Counter()
    split_report = {}
    for split in SPLITS:
        routed_path = (
            root / "bin_0_1_2_3" / "sa_annotations"
            / f"instances_{split}.json"
        )
        routed = load_json(routed_path)
        image_ids = {int(image["id"]) for image in routed["images"]}
        if len(image_ids) != len(routed["images"]):
            raise ValueError(f"Duplicate image ids in {routed_path}")
        for image in routed["images"]:
            soft = assert_vector(image, "sa_soft_label", 4)
            counts = assert_vector(image, "sa_bin_counts", 4)
            valid = assert_vector(image, "sa_valid_mask", 4)
            bins = image.get("sa_source_bins")
            if abs(sum(float(value) for value in soft) - 1.0) > 1e-6:
                raise ValueError(f"image {image['id']} soft label does not sum to 1")
            if any(value not in (0, 1) for value in valid):
                raise ValueError(f"image {image['id']} has non-binary mask")
            if bins != [index for index, value in enumerate(valid) if value]:
                raise ValueError(f"image {image['id']} mask/source-bin mismatch")
            if sum(int(value) for value in counts) <= 0:
                raise ValueError(f"image {image['id']} has empty counts")
            route_counts[max(range(4), key=lambda idx: float(soft[idx]))] += 1
            (root / "bin_0_1_2_3" / split / "images" / image["file_name"]).resolve(
                strict=True
            )
        if (
            len(routed["images"]), len(routed["annotations"])
        ) != original_counts[split]:
            raise ValueError(f"Merged count conservation failed for {split}")
        split_report[split] = {
            "images": len(routed["images"]),
            "annotations": len(routed["annotations"]),
            "sha256": sha256(routed_path),
        }
    return split_report, dict(sorted(route_counts.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if root.name.endswith("backup_pre_route4_20260817"):
        raise ValueError("Refusing to modify the immutable backup")
    for path in (root / "bin0_fsc", root / "bin_0_1_2_3"):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing {path}")

    original_counts = {}
    for split in SPLITS:
        old = load_json(
            root / "bin_1_2_3" / "annotations" / f"instances_{split}.json"
        )
        original_counts[split] = (len(old["images"]), len(old["annotations"]))

    report = {"root": str(root), "fsc_class_id": FSC_CLASS_ID, "splits": {}}
    for split in SPLITS:
        _, bin0_summary = split_bin1(root, split)
        merged_summary = build_merged(root, split)
        report["splits"][split] = {
            "bin0": bin0_summary,
            "merged": merged_summary,
        }
    validation, route_counts = validate(root, original_counts)
    report["validation"] = validation
    report["dominant_route_image_counts"] = route_counts
    atomic_json(root / "route4_bin0_build_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
