"""Convert the portable bin1 YOLO-OBB dataset to SA COCO with mixed masks."""

import argparse
import json
import math
from pathlib import Path

from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def polygon_to_rbox(points, width, height):
    pixel = [(x * width, y * height) for x, y in points]
    center_x = sum(point[0] for point in pixel) / 4.0
    center_y = sum(point[1] for point in pixel) / 4.0
    edge_x = pixel[1][0] - pixel[0][0]
    edge_y = pixel[1][1] - pixel[0][1]
    box_width = math.hypot(edge_x, edge_y)
    next_width = math.hypot(
        pixel[2][0] - pixel[1][0], pixel[2][1] - pixel[1][1]
    )
    angle = math.atan2(edge_y, edge_x)
    box_height = next_width
    if box_height > box_width:
        box_width, box_height = box_height, box_width
        angle += math.pi / 2.0
    angle %= math.pi
    xs, ys = zip(*pixel)
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    return (
        [center_x, center_y, box_width, box_height, angle],
        [x1, y1, x2 - x1, y2 - y1],
        (x2 - x1) * (y2 - y1),
    )


def convert_split(root, output_dir, split, names):
    image_dir = root / "images" / split
    label_dir = root / "labels" / split
    valid_dir = root / "obb_valid" / split
    images, annotations = [], []
    annotation_id = 1
    image_paths = sorted(
        path for path in image_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    )
    for image_id, image_path in enumerate(image_paths, 1):
        with Image.open(image_path) as image:
            width, height = image.size
        images.append({
            "id": image_id,
            "file_name": image_path.name,
            "width": width,
            "height": height,
            "sa_label": 0,
            "sa_soft_label": [1.0, 0.0, 0.0],
            "sa_bin_counts": [1, 0, 0],
            "sa_valid_mask": [1, 0, 0],
            "sa_source_bins": [0],
        })
        label_path = label_dir / f"{image_path.stem}.txt"
        valid_path = valid_dir / f"{image_path.stem}.txt"
        label_lines = (
            [line.strip() for line in label_path.read_text().splitlines() if line.strip()]
            if label_path.exists() else []
        )
        valid_lines = (
            [line.strip() for line in valid_path.read_text().splitlines() if line.strip()]
            if valid_path.exists() else []
        )
        if len(label_lines) != len(valid_lines):
            raise ValueError(
                f"{image_path.name}: {len(label_lines)} labels but "
                f"{len(valid_lines)} obb_valid rows"
            )
        for label_line, valid_line in zip(label_lines, valid_lines):
            values = label_line.split()
            if len(values) != 9:
                raise ValueError(f"{label_path}: expected class + 8 coordinates")
            category_id = int(values[0])
            if category_id not in names:
                raise ValueError(f"{label_path}: unknown category {category_id}")
            coordinates = [float(value) for value in values[1:]]
            points = list(zip(coordinates[0::2], coordinates[1::2]))
            rbox, bbox, area = polygon_to_rbox(points, width, height)
            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": category_id,
                "bbox": bbox,
                "rbox": rbox,
                "obb_valid": int(valid_line),
                "area": area,
                "iscrowd": 0,
            })
            annotation_id += 1
    payload = {
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": category_id, "name": names[category_id]}
            for category_id in range(len(names))
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"instances_{split}.json"
    destination.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"{split}: images={len(images)} annotations={len(annotations)} -> {destination}")


def main():
    args = parse_args()
    root = args.dataset_root.resolve()
    output_dir = (args.output_dir or root / "sa_coco_obb").resolve()
    names = {
        0: "HM", 1: "LQS", 2: "QHS", 3: "MS",
        4: "A1_SU-35", 5: "A2_C-130", 6: "A3_C-17", 7: "A4_C-5",
        8: "A5_F-16", 9: "A6_TU-160", 10: "A7_E-3", 11: "A8_B-52",
        12: "A9_P-3C", 13: "A10_B-1B", 14: "A11_E-8", 15: "A12_TU-22",
        16: "A13_F-15", 17: "A14_KC-135", 18: "A15_F-22", 19: "A16_FA-18",
        20: "A17_TU-95", 21: "A18_KC-10", 22: "A19_SU-34", 23: "A20_SU-24",
        24: "FSC", 25: "Track", 26: "long_object", 27: "square_str",
        28: "shadow", 29: "hole", 30: "xie_po", 31: "CV",
    }
    for split in ("train", "val"):
        convert_split(root, output_dir, split, names)


if __name__ == "__main__":
    main()
