#!/usr/bin/env python3
"""Per-class forced-expert diagnosis for the SA-RT-DETRv2 validation set.

For each requested route this script bypasses predicted SA routing and runs the
named expert on its own source bin only.  It is a diagnostic tool: no model,
dataset, or checkpoint is changed.
"""

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torchvision.ops import box_iou

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.core import YAMLConfig
from src.solver._solver import BaseSolver


ROUTES = ("x", "l", "m")
ROUTE_PREFIX = {"x": "bin1/", "l": "bin2/", "m": "bin3/"}
CLASS_NAMES = {
    0: "A16_FA-18", 1: "A14_KC-135", 2: "A2_C-130", 3: "A13_F-15",
    4: "A1_SU-35", 5: "A17_TU-95", 6: "A5_F-16", 7: "A19_SU-34",
    8: "A3_C-17", 9: "A9_P-3C", 10: "A20_SU-24", 11: "A8_B-52",
    12: "A10_B-1B", 13: "A12_TU-22", 14: "A7_E-3",
    15: "Aircraft carrier", 16: "Cargo", 17: "Destroyer",
    18: "Fishing Vessel", 19: "Frigate", 20: "Landing", 21: "Motorboat",
    22: "Sailboat", 23: "Submarine", 24: "Yacht", 25: "CV", 26: "LMV",
    27: "SMV", 28: "AFV", 29: "MCV", 30: "FSC",
}


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("-r", "--checkpoint", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--routes", nargs="+", default=["x", "m"], choices=ROUTES)
    parser.add_argument("--scores", nargs="+", type=float, default=[0.5, 0.6])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def ratio(n, d):
    return float(n / d) if d else 0.0


def percentile(values, q):
    if not values:
        return 0.0
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def threshold_for_class(class_id):
    return 0.35 if 25 <= int(class_id) <= 30 else 0.50


def target_boxes(target, input_size):
    input_h, input_w = input_size
    orig_w, orig_h = target["orig_size"].tolist()
    scale = target["boxes"].new_tensor(
        [orig_w / input_w, orig_h / input_h, orig_w / input_w, orig_h / input_h]
    )
    return target["boxes"] * scale, target["labels"]


def evaluate_one(result, target, input_size, score_threshold, stats):
    """Accumulate official same-class and independent any-class match metrics."""
    gt_boxes, gt_labels = target_boxes(target, input_size)
    keep = result["scores"] >= score_threshold
    pred_boxes = result["boxes"][keep]
    pred_labels = result["labels"][keep]
    pred_scores = result["scores"][keep]
    order = pred_scores.argsort(descending=True).tolist()

    # Official class-aware greedy matching: recall/FDR/mIoU.
    used = set()
    for pi in order:
        pred_class = int(pred_labels[pi])
        candidates = [gi for gi in range(len(gt_labels))
                      if gi not in used and int(gt_labels[gi]) == pred_class]
        if not candidates:
            stats[pred_class]["fp"] += 1
            continue
        candidate_tensor = torch.tensor(candidates, device=gt_boxes.device)
        ious = box_iou(pred_boxes[pi].reshape(1, 4),
                       gt_boxes.index_select(0, candidate_tensor))[0]
        best_iou, offset = ious.max(0)
        if float(best_iou) >= threshold_for_class(pred_class):
            gi = candidates[int(offset)]
            used.add(gi)
            stats[pred_class]["tp"] += 1
            stats[pred_class]["iou_sum"] += float(best_iou)
        else:
            stats[pred_class]["fp"] += 1
    for gi, label in enumerate(gt_labels.tolist()):
        if gi not in used:
            stats[int(label)]["fn"] += 1

    # Separate any-class matching isolates classification error from localization.
    used_any = set()
    for pi in order:
        candidates = [gi for gi in range(len(gt_labels)) if gi not in used_any]
        if not candidates:
            continue
        candidate_tensor = torch.tensor(candidates, device=gt_boxes.device)
        ious = box_iou(pred_boxes[pi].reshape(1, 4),
                       gt_boxes.index_select(0, candidate_tensor))[0]
        valid = [j for j, gi in enumerate(candidates)
                 if float(ious[j]) >= threshold_for_class(int(gt_labels[gi]))]
        if not valid:
            continue
        best_offset = max(valid, key=lambda j: float(ious[j]))
        gi = candidates[best_offset]
        used_any.add(gi)
        truth = int(gt_labels[gi])
        stats[truth]["localized_any_class"] += 1
        if int(pred_labels[pi]) == truth:
            stats[truth]["class_correct"] += 1


def load_bin_scale_stats(annotation_path):
    data = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
    image_route = {
        int(image["id"]): next(
            (route for route, prefix in ROUTE_PREFIX.items()
             if image["file_name"].startswith(prefix)), None
        )
        for image in data["images"]
    }
    scales = {route: defaultdict(list) for route in ROUTES}
    for ann in data["annotations"]:
        route = image_route.get(int(ann["image_id"]))
        if route is None:
            continue
        width, height = ann["bbox"][2:4]
        scales[route][int(ann["category_id"])].append(math.sqrt(width * height))
    return image_route, scales


def render_rows(route, score, stats, scales):
    rows = []
    for class_id in range(31):
        item = stats[class_id]
        values = scales[class_id]
        tp, fp, fn = item["tp"], item["fp"], item["fn"]
        rows.append({
            "route": route, "score_threshold": score, "class_id": class_id,
            "class_name": CLASS_NAMES[class_id], "gt_instances": len(values),
            "tp": tp, "fp": fp, "fn": fn,
            "recall": ratio(tp, tp + fn), "fdr": ratio(fp, tp + fp),
            "precision": ratio(tp, tp + fp), "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "classification_accuracy_on_localized": ratio(
                item["class_correct"], item["localized_any_class"]
            ),
            "localized_any_class": item["localized_any_class"],
            "class_correct": item["class_correct"],
            "miou_true_positive": ratio(item["iou_sum"], tp),
            "equiv_side_mean_px": ratio(sum(values), len(values)),
            "equiv_side_median_px": percentile(values, .5),
            "equiv_side_p10_px": percentile(values, .1),
            "equiv_side_p90_px": percentile(values, .9),
            "equiv_side_min_px": min(values) if values else 0.0,
            "equiv_side_max_px": max(values) if values else 0.0,
        })
    return rows


def main():
    args = arguments()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_routes, scale_stats = load_bin_scale_stats(args.annotations)
    cfg = YAMLConfig(args.config, val_dataloader={
        "total_batch_size": args.batch_size, "num_workers": args.workers,
    })
    device = torch.device(args.device)
    model = cfg.model.to(device).eval()
    postprocessor = cfg.postprocessor.to(device).eval()
    state = torch.load(args.checkpoint, map_location="cpu")
    source = state["ema"]["module"] if "ema" in state else state["model"]
    matched, infos = BaseSolver._matched_state(model.state_dict(), source)
    model.load_state_dict(matched, strict=False)
    print("checkpoint_match", infos, flush=True)

    all_rows = []
    image_counts = {route: 0 for route in args.routes}
    per_score_stats = {
        (route, score): defaultdict(lambda: defaultdict(float))
        for route in args.routes for score in args.scores
    }
    with torch.no_grad():
        for batch_index, (images, targets) in enumerate(cfg.val_dataloader):
            images = images.to(device)
            targets = [{key: value.to(device) for key, value in target.items()}
                       for target in targets]
            features = model.backbone(images)
            for route in args.routes:
                indices = [i for i, target in enumerate(targets)
                           if image_routes.get(int(target["image_id"].item())) == route]
                if not indices:
                    continue
                index_tensor = torch.tensor(indices, device=device)
                subset_features = [feature.index_select(0, index_tensor) for feature in features]
                subset_targets = [targets[i] for i in indices]
                outputs = model.experts[route](subset_features, None)
                original_sizes = torch.stack([target["orig_size"] for target in subset_targets])
                results = postprocessor(outputs, original_sizes)
                image_counts[route] += len(subset_targets)
                for score in args.scores:
                    stats = per_score_stats[(route, score)]
                    for result, target in zip(results, subset_targets):
                        evaluate_one(result, target, tuple(images.shape[-2:]), score, stats)
            if batch_index % 20 == 0:
                print("progress", batch_index, image_counts, flush=True)

    for route in args.routes:
        for score in sorted(args.scores):
            all_rows.extend(render_rows(route, score, per_score_stats[(route, score)], scale_stats[route]))
    fieldnames = list(all_rows[0])
    csv_path = output_dir / "expert_x_m_per_class_forced_route.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(all_rows)
    payload = {
        "checkpoint": str(Path(args.checkpoint).resolve()), "config": str(Path(args.config).resolve()),
        "annotations": str(Path(args.annotations).resolve()), "image_counts": image_counts,
        "definitions": {
            "recall_fdr": "same-class greedy match; IoU>=0.50 except vehicle classes 25-30 use IoU>=0.35",
            "classification_accuracy_on_localized": "class-correct / any-class localized GT; any-class matching uses the same IoU rule",
            "miou_true_positive": "mean IoU of same-class true positives",
            "equiv_side": "sqrt(COCO bbox width * height) in original-image pixels",
        }, "rows": all_rows,
    }
    (output_dir / "expert_x_m_per_class_forced_route.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = ["# X/M 强制路由逐类诊断", "", f"- checkpoint: `{args.checkpoint}`",
             f"- X 图像数: {image_counts.get('x', 0)}；M 图像数: {image_counts.get('m', 0)}",
             "- Recall/FDR：同类贪心匹配，车辆 IoU≥0.35、其余 IoU≥0.50。",
             "- 分类准确率：忽略预测类别先定位匹配后，类别正确的比例。mIoU 仅计算同类 TP。", ""]
    for route in args.routes:
        for score in sorted(args.scores):
            lines += [f"## {route.upper()} 专家 / score ≥ {score:.1f}", "",
                      "| 类别 | GT | 等效边长中位数 | Recall | FDR | 分类准确率 | mIoU |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for row in [r for r in all_rows if r["route"] == route and r["score_threshold"] == score]:
                lines.append(
                    f"| {row['class_id']:02d} {row['class_name']} | {row['gt_instances']} | "
                    f"{row['equiv_side_median_px']:.1f}px | {row['recall']:.2%} | {row['fdr']:.2%} | "
                    f"{row['classification_accuracy_on_localized']:.2%} | {row['miou_true_positive']:.3f} |"
                )
            lines.append("")
    (output_dir / "expert_x_m_per_class_forced_route.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("saved", csv_path, flush=True)


if __name__ == "__main__":
    main()
