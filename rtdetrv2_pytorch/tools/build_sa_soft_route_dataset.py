"""Build a deduplicated COCO dataset with instance-ratio SA soft labels."""

import argparse
import copy
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path


BUCKETS = (
    ("bin1_16-100", "bin1", 0),
    ("bin2_100-200", "bin2", 1),
    ("bin3_200-400", "bin3", 2),
)


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def annotation_signature(annotations):
    normalized = []
    for annotation in annotations:
        item = {
            key: value
            for key, value in annotation.items()
            if key not in ("id", "image_id")
        }
        normalized.append(json.dumps(item, sort_keys=True, ensure_ascii=False))
    return tuple(sorted(normalized))


def count_scale_bins(annotations):
    counts = [0, 0, 0]
    outside = Counter()
    for annotation in annotations:
        _, _, width, height = annotation["bbox"]
        equivalent_length = math.sqrt(max(float(width) * float(height), 0.0))
        if 16.0 <= equivalent_length < 100.0:
            counts[0] += 1
        elif 100.0 <= equivalent_length < 200.0:
            counts[1] += 1
        elif 200.0 <= equivalent_length <= 400.0:
            counts[2] += 1
        elif equivalent_length < 16.0:
            outside["below_16"] += 1
        else:
            outside["above_400"] += 1
    if sum(counts) == 0:
        raise ValueError("Image has no instances in the configured 16-400 range")
    return counts, outside


def collect_split(source_root, merged_root, split, reference_categories=None):
    records = {}
    reference_template = None
    canonical_categories = reference_categories

    for bucket_name, prefix, route_id in BUCKETS:
        annotation_path = (
            source_root / bucket_name / "sa_annotations" / f"instances_{split}.json"
        )
        source = load_json(annotation_path)
        categories = source.get("categories", [])
        category_text = json.dumps(categories, sort_keys=True, ensure_ascii=False)
        if reference_template is None:
            reference_template = source
        if canonical_categories is None:
            canonical_categories = category_text
        elif category_text != canonical_categories:
            raise ValueError(f"Category definitions differ in {annotation_path}")

        annotations_by_image = defaultdict(list)
        for annotation in source.get("annotations", []):
            annotations_by_image[annotation["image_id"]].append(annotation)

        source_image_dir = source_root / bucket_name / split / "images"
        for image in source["images"]:
            if int(image.get("sa_label", -1)) != route_id:
                raise ValueError(
                    f"{annotation_path}: image {image.get('id')} has unexpected "
                    f"sa_label={image.get('sa_label')}"
                )
            source_name = image["file_name"]
            source_path = source_image_dir / source_name
            source_path.resolve(strict=True)
            digest = file_sha256(source_path)
            annotations = annotations_by_image.get(image["id"], [])
            signature = annotation_signature(annotations)
            merged_name = str(Path(prefix) / source_name)
            (merged_root / split / "images" / merged_name).resolve(strict=True)

            if digest not in records:
                records[digest] = {
                    "image": copy.deepcopy(image),
                    "file_name": merged_name,
                    "annotations": copy.deepcopy(annotations),
                    "annotation_signature": signature,
                    "source_bins": {route_id},
                }
            else:
                record = records[digest]
                if record["annotation_signature"] != signature:
                    raise ValueError(
                        f"Identical image content has different annotations: "
                        f"{record['file_name']} vs {merged_name}"
                    )
                if (
                    int(record["image"]["width"]) != int(image["width"])
                    or int(record["image"]["height"]) != int(image["height"])
                ):
                    raise ValueError(
                        f"Identical image content has inconsistent dimensions: {merged_name}"
                    )
                record["source_bins"].add(route_id)

    if reference_template is None:
        raise ValueError(f"No source data found for split={split}")

    output = {
        "info": copy.deepcopy(reference_template.get("info", {})),
        "licenses": copy.deepcopy(reference_template.get("licenses", [])),
        "images": [],
        "annotations": [],
        "categories": copy.deepcopy(reference_template.get("categories", [])),
    }
    outside_totals = Counter()
    support_patterns = Counter()
    next_image_id = 1
    next_annotation_id = 1
    content_hashes = set()

    for digest, record in records.items():
        annotations = record["annotations"]
        counts, outside = count_scale_bins(annotations)
        outside_totals.update(outside)
        total = sum(counts)
        soft_label = [count / total for count in counts]
        valid_mask = [int(count > 0) for count in counts]
        source_bins = sorted(record["source_bins"])
        derived_bins = [index for index, count in enumerate(counts) if count > 0]
        if source_bins != derived_bins:
            raise ValueError(
                f"{record['file_name']}: source bins {source_bins} differ from "
                f"bbox-derived bins {derived_bins}"
            )

        image = copy.deepcopy(record["image"])
        image.pop("sa_label", None)
        image.update({
            "id": next_image_id,
            "file_name": record["file_name"],
            "sa_soft_label": soft_label,
            "sa_bin_counts": counts,
            "sa_valid_mask": valid_mask,
            "sa_source_bins": source_bins,
            "content_sha256": digest,
        })
        output["images"].append(image)
        content_hashes.add(digest)
        support_patterns[tuple(derived_bins)] += 1

        for annotation in annotations:
            item = copy.deepcopy(annotation)
            item["id"] = next_annotation_id
            item["image_id"] = next_image_id
            output["annotations"].append(item)
            next_annotation_id += 1
        next_image_id += 1

    summary = {
        "images": len(output["images"]),
        "annotations": len(output["annotations"]),
        "support_patterns": dict(sorted(support_patterns.items())),
        "outside": dict(outside_totals),
        "content_hashes": content_hashes,
    }
    return output, canonical_categories, summary


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root", type=Path, default=Path("/mnt/sda/tzb/data/3_sep")
    )
    parser.add_argument(
        "--merged-root",
        type=Path,
        default=Path("/mnt/sda/tzb/data/3_sep/bin_1_2_3"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/mnt/sda/tzb/data/3_sep/bin_1_2_3_soft_router"),
    )
    args = parser.parse_args()

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(
            f"Refusing to populate non-empty output directory {args.output}"
        )
    args.output.mkdir(parents=True, exist_ok=True)

    category_reference = None
    summaries = {}
    split_hashes = {}
    for split in ("train", "val"):
        data, category_reference, summary = collect_split(
            args.source_root, args.merged_root, split, category_reference
        )
        output_path = (
            args.output / "sa_annotations" / f"instances_{split}.json"
        )
        write_json(output_path, data)
        summaries[split] = summary
        split_hashes[split] = summary.pop("content_hashes")

    leakage = split_hashes["train"] & split_hashes["val"]
    if leakage:
        raise ValueError(
            f"Train/val content leakage detected for {len(leakage)} images"
        )

    for split, summary in summaries.items():
        print(
            f"{split}: images={summary['images']} "
            f"annotations={summary['annotations']} "
            f"support={summary['support_patterns']} "
            f"outside={summary['outside']}"
        )
    print(f"Soft-route annotations written to {args.output}")


if __name__ == "__main__":
    main()
