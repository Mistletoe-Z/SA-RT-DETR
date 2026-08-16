#!/usr/bin/env python3
"""Fixed-threshold evaluator for the 25-class competition taxonomy.

Official aggregation is: average fine-class Recall/FDR inside ship (4),
aircraft (20), and FSC (1), then average those three major groups.
"""

import argparse
import json
import os
import sys


CLASS_NAMES = [
    "HM", "LQS", "QHS", "MS", "A1_SU-35", "A2_C-130", "A3_C-17",
    "A4_C-5", "A5_F-16", "A6_TU-160", "A7_E-3", "A8_B-52", "A9_P-3C",
    "A10_B-1B", "A11_E-8", "A12_TU-22", "A13_F-15", "A14_KC-135",
    "A15_F-22", "A16_FA-18", "A17_TU-95", "A18_KC-10", "A19_SU-34",
    "A20_SU-24", "FSC",
]
GROUPS = {"ship": list(range(4)), "aircraft": list(range(4, 24)), "fsc": [24]}


def xyxy(cx, cy, width, height):
    return [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2]


def box_iou(left, right):
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_left = (left[2] - left[0]) * (left[3] - left[1])
    area_right = (right[2] - right[0]) * (right[3] - right[1])
    return inter / (area_left + area_right - inter)


def read_predictions(path):
    predictions = []
    if not os.path.exists(path):
        return predictions
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 6:
                raise ValueError(f"{path}:{line_number}: expected class cx cy w h score")
            class_id = int(fields[0])
            if not 0 <= class_id < len(CLASS_NAMES):
                raise ValueError(f"{path}:{line_number}: invalid class id {class_id}")
            cx, cy, width, height, score = map(float, fields[1:])
            predictions.append({"class_id": class_id, "box": xyxy(cx, cy, width, height), "score": score})
    return predictions


def load_records(gt_json, prediction_root):
    with open(gt_json, encoding="utf-8-sig") as handle:
        coco = json.load(handle)
    expected = {index: name for index, name in enumerate(CLASS_NAMES)}
    actual = {int(item["id"]): item["name"] for item in coco["categories"]}
    if actual != expected:
        raise ValueError(f"GT taxonomy mismatch. Expected {expected}, got {actual}")

    annotations = {}
    for annotation in coco.get("annotations", []):
        if not annotation.get("iscrowd", 0):
            annotations.setdefault(int(annotation["image_id"]), []).append(annotation)

    records = []
    for image in coco["images"]:
        image_width, image_height = float(image["width"]), float(image["height"])
        targets = []
        for annotation in annotations.get(int(image["id"]), []):
            x, y, width, height = map(float, annotation["bbox"][:4])
            targets.append({
                "class_id": int(annotation["category_id"]),
                "box": xyxy((x + width / 2) / image_width, (y + height / 2) / image_height, width / image_width, height / image_height),
            })
        prediction_path = os.path.join(prediction_root, os.path.splitext(image["file_name"])[0] + ".txt")
        records.append((targets, read_predictions(prediction_path)))
    return records


def fixed_threshold_counts(records, score_threshold, iou_threshold, fsc_iou_threshold):
    counts = [{"tp": 0, "fp": 0, "fn": 0} for _ in CLASS_NAMES]
    for targets, predictions in records:
        matched = [False] * len(targets)
        predictions = sorted((item for item in predictions if item["score"] >= score_threshold), key=lambda item: item["score"], reverse=True)
        for prediction in predictions:
            class_id = prediction["class_id"]
            required_iou = fsc_iou_threshold if class_id == 24 else iou_threshold
            best_iou, best_index = 0.0, None
            for index, target in enumerate(targets):
                if matched[index] or target["class_id"] != class_id:
                    continue
                candidate_iou = box_iou(prediction["box"], target["box"])
                if candidate_iou > best_iou:
                    best_iou, best_index = candidate_iou, index
            if best_index is not None and best_iou >= required_iou:
                counts[class_id]["tp"] += 1
                matched[best_index] = True
            else:
                counts[class_id]["fp"] += 1
        for index, target in enumerate(targets):
            if not matched[index]:
                counts[target["class_id"]]["fn"] += 1
    return counts


def metrics(count):
    tp, fp, fn = count["tp"], count["fp"], count["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fdr = fp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "fdr": fdr, "f1": f1}


def macro(counts, class_ids):
    values = [metrics(counts[class_id]) for class_id in class_ids]
    return {name: sum(value[name] for value in values) / len(values) for name in ("precision", "recall", "fdr", "f1")}


def print_report(counts, score, regular_iou, fsc_iou):
    groups = {name: macro(counts, ids) for name, ids in GROUPS.items()}
    official = {name: sum(value[name] for value in groups.values()) / 3 for name in ("precision", "recall", "fdr", "f1")}
    all_25 = macro(counts, list(range(25)))

    print("=" * 96)
    print(f"Competition25: score>={score:.3f}; regular IoU={regular_iou:.2f}; FSC IoU={fsc_iou:.2f}")
    print("Official: per-class macro inside ship/aircraft/FSC, then equal mean of these three groups.")
    print(f"{'Group':<14}{'Precision':>12}{'Recall':>12}{'FDR':>12}{'F1':>12}{'Classes':>10}")
    for name, class_ids in GROUPS.items():
        value = groups[name]
        print(f"{name:<14}{value['precision']:>12.4f}{value['recall']:>12.4f}{value['fdr']:>12.4f}{value['f1']:>12.4f}{len(class_ids):>10}")
    print(f"{'OFFICIAL':<14}{official['precision']:>12.4f}{official['recall']:>12.4f}{official['fdr']:>12.4f}{official['f1']:>12.4f}{'3 groups':>10}")
    print(f"{'All-25 diag':<14}{all_25['precision']:>12.4f}{all_25['recall']:>12.4f}{all_25['fdr']:>12.4f}{all_25['f1']:>12.4f}{25:>10}")
    print("-" * 96)
    print(f"{'ID':>3} {'Class':<16} {'TP':>5} {'FP':>5} {'FN':>5} {'Recall':>10} {'FDR':>10} {'F1':>10}")
    for class_id, name in enumerate(CLASS_NAMES):
        raw, value = counts[class_id], metrics(counts[class_id])
        print(f"{class_id:>3} {name:<16} {raw['tp']:>5} {raw['fp']:>5} {raw['fn']:>5} {value['recall']:>10.4f} {value['fdr']:>10.4f} {value['f1']:>10.4f}")
    return {"groups": groups, "official": official, "all_25_diagnostic": all_25}


class Tee:
    def __init__(self, path):
        self.stdout, self.file = sys.stdout, open(path, "w", encoding="utf-8")

    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()


def main():
    parser = argparse.ArgumentParser(description="25-class competition fixed-threshold evaluator")
    parser.add_argument("--gt-json", required=True)
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--confs", nargs="+", type=float, default=[0.60])
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument("--fsc-iou-threshold", type=float, default=None, help="Defaults to regular IoU; set 0.35 only if the official FSC rule requires it.")
    parser.add_argument("--save", default=None)
    args = parser.parse_args()
    fsc_iou = args.iou_threshold if args.fsc_iou_threshold is None else args.fsc_iou_threshold
    if any(not 0.0 <= value <= 1.0 for value in [*args.confs, args.iou_threshold, fsc_iou]):
        raise ValueError("Thresholds must be in [0, 1]")

    tee = Tee(args.save) if args.save else None
    if tee:
        sys.stdout = tee
    try:
        records = load_records(args.gt_json, args.pred_dir)
        print(f"Loaded {len(records)} validation images from {args.gt_json}")
        for score in sorted(args.confs, reverse=True):
            summary = print_report(fixed_threshold_counts(records, score, args.iou_threshold, fsc_iou), score, args.iou_threshold, fsc_iou)
            print(json.dumps({"score_threshold": score, **summary}, ensure_ascii=False))
    finally:
        if tee:
            sys.stdout = tee.stdout
            tee.close()
            print(f"[INFO] Report saved to: {args.save}")


if __name__ == "__main__":
    main()
