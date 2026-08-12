"""Merge the three SA bucket datasets using one directory symlink per bucket."""

import argparse
import copy
import json
import os
from collections import Counter
from pathlib import Path


BUCKETS = (
    ("bin1_16-100", "bin1", 0),
    ("bin2_100-200", "bin2", 1),
    ("bin3_200-400", "bin3", 2),
)


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def validate_merged(data, image_dir, expected_routes):
    images = data["images"]
    annotations = data["annotations"]
    image_ids = [image["id"] for image in images]
    annotation_ids = [annotation["id"] for annotation in annotations]
    file_names = [image["file_name"] for image in images]

    if len(image_ids) != len(set(image_ids)):
        raise ValueError("Merged image IDs are not unique")
    if len(annotation_ids) != len(set(annotation_ids)):
        raise ValueError("Merged annotation IDs are not unique")
    if len(file_names) != len(set(file_names)):
        raise ValueError("Merged file names are not unique")
    if any(image["sa_label"] not in (0, 1, 2) for image in images):
        raise ValueError("Merged images contain an invalid sa_label")

    known_image_ids = set(image_ids)
    if any(annotation["image_id"] not in known_image_ids for annotation in annotations):
        raise ValueError("Merged annotations contain dangling image_id values")

    prefixes = {Path(name).parts[0] for name in file_names}
    missing_links = [prefix for prefix in prefixes if not (image_dir / prefix).is_symlink()]
    broken_links = [name for name in file_names if not (image_dir / name).is_file()]
    if missing_links:
        raise ValueError(f"Expected symlinks are missing: {missing_links[:10]}")
    if broken_links:
        raise ValueError(f"Broken image symlinks: {broken_links[:10]}")

    route_counts = Counter(image["sa_label"] for image in images)
    if dict(route_counts) != expected_routes:
        raise ValueError(
            f"Route counts differ: actual={dict(route_counts)}, expected={expected_routes}"
        )
    return route_counts


def merge_split(source_root, build_root, split, reference_categories=None):
    image_output = build_root / split / "images"
    image_output.mkdir(parents=True)
    merged = None
    next_image_id = 1
    next_annotation_id = 1
    expected_routes = {}

    for bucket_name, prefix, route_id in BUCKETS:
        annotation_path = (
            source_root / bucket_name / "sa_annotations" / f"instances_{split}.json"
        )
        source = load_json(annotation_path)
        categories = source.get("categories", [])
        canonical_categories = json.dumps(categories, sort_keys=True, ensure_ascii=False)
        if reference_categories is not None and canonical_categories != reference_categories:
            raise ValueError(f"Category definitions differ in {annotation_path}")
        if merged is None:
            merged = {
                "info": copy.deepcopy(source.get("info", {})),
                "licenses": copy.deepcopy(source.get("licenses", [])),
                "images": [],
                "annotations": [],
                "categories": copy.deepcopy(categories),
            }
            reference_categories = canonical_categories

        annotations_by_image = {}
        for annotation in source.get("annotations", []):
            annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)

        source_image_dir = (source_root / bucket_name / split / "images").resolve(
            strict=True
        )
        bucket_link = image_output / prefix
        if bucket_link.exists() or bucket_link.is_symlink():
            raise FileExistsError(f"Duplicate bucket image path: {bucket_link}")
        os.symlink(source_image_dir, bucket_link, target_is_directory=True)
        expected_routes[route_id] = len(source["images"])
        for source_image in source["images"]:
            if source_image.get("sa_label") != route_id:
                raise ValueError(
                    f"Unexpected route in {annotation_path}: image={source_image.get('id')} "
                    f"label={source_image.get('sa_label')} expected={route_id}"
                )
            source_name = source_image["file_name"]
            (source_image_dir / source_name).resolve(strict=True)
            target_name = str(Path(prefix) / source_name)

            old_image_id = source_image["id"]
            merged_image = copy.deepcopy(source_image)
            merged_image["id"] = next_image_id
            merged_image["file_name"] = target_name
            merged["images"].append(merged_image)

            for source_annotation in annotations_by_image.get(old_image_id, []):
                merged_annotation = copy.deepcopy(source_annotation)
                merged_annotation["id"] = next_annotation_id
                merged_annotation["image_id"] = next_image_id
                merged["annotations"].append(merged_annotation)
                next_annotation_id += 1
            next_image_id += 1

    route_counts = validate_merged(merged, image_output, expected_routes)
    return merged, reference_categories, route_counts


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
        "--output", type=Path,
        default=Path("/mnt/sda/tzb/data/3_sep/bin_1_2_3"),
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    existing = list(args.output.iterdir())
    if existing:
        raise FileExistsError(
            f"Refusing to populate non-empty output {args.output}: {existing[:5]}"
        )

    reference_categories = None
    summaries = {}
    for split in ("train", "val"):
        merged, reference_categories, routes = merge_split(
            args.source_root, args.output, split, reference_categories
        )
        output_json = args.output / "sa_annotations" / f"instances_{split}.json"
        write_json(output_json, merged)
        summaries[split] = (len(merged["images"]), len(merged["annotations"]), routes)

    for split, (num_images, num_annotations, routes) in summaries.items():
        print(
            f"{split}: images={num_images}, annotations={num_annotations}, "
            f"routes={dict(routes)}"
        )
    print(f"Merged dataset written to {args.output}")


if __name__ == "__main__":
    main()
