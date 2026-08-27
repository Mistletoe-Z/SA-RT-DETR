#!/usr/bin/env python3
"""End-to-end validation for the XML_saiti deployment package."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core import YAMLConfig
from src.solver.competition25_expert_solver import active_group_metrics
from src.solver.det_engine import (
    compute_competition_detection_metrics,
    match_fixed_threshold_detections,
)


ROUTES = ("x", "l", "m")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--score", type=float, default=0.60)
    parser.add_argument("--iou", type=float, default=0.50)
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_state(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["ema"]["module"] if "ema" in checkpoint else checkpoint["model"]
    return checkpoint, state


def expected_postprocess(outputs, original_sizes, num_classes, topk):
    raw_boxes = torchvision.ops.box_convert(
        outputs["pred_boxes"], in_fmt="cxcywh", out_fmt="xyxy"
    )
    scaled = raw_boxes * original_sizes.repeat(1, 2).unsqueeze(1)
    flat_scores = outputs["pred_logits"].sigmoid().flatten(1)
    scores, flat_indices = torch.topk(flat_scores, topk, dim=-1)
    labels = flat_indices % num_classes
    query_indices = flat_indices // num_classes
    boxes = scaled.gather(
        1, query_indices.unsqueeze(-1).expand(-1, -1, 4)
    )
    return labels, boxes, scores


def update_coordinate_audit(
    audit, outputs, results, original_sizes, num_classes, score_threshold
):
    pred_boxes = outputs["pred_boxes"]
    audit["raw_box_min"] = min(audit["raw_box_min"], float(pred_boxes.min()))
    audit["raw_box_max"] = max(audit["raw_box_max"], float(pred_boxes.max()))
    audit["raw_nonfinite"] += int((~torch.isfinite(pred_boxes)).sum())
    labels, expected_boxes, scores = expected_postprocess(
        outputs, original_sizes, num_classes, results[0]["boxes"].shape[0]
    )
    actual_boxes = torch.stack([result["boxes"] for result in results])
    actual_labels = torch.stack([result["labels"] for result in results])
    actual_scores = torch.stack([result["scores"] for result in results])
    audit["mapping_max_abs_error"] = max(
        audit["mapping_max_abs_error"],
        float((actual_boxes - expected_boxes).abs().max()),
    )
    audit["score_max_abs_error"] = max(
        audit["score_max_abs_error"],
        float((actual_scores - scores).abs().max()),
    )
    audit["label_mismatch"] += int((actual_labels != labels).sum())
    audit["post_nonfinite"] += int((~torch.isfinite(actual_boxes)).sum())
    audit["inverted_boxes"] += int(
        ((actual_boxes[..., 2] < actual_boxes[..., 0])
         | (actual_boxes[..., 3] < actual_boxes[..., 1])).sum()
    )
    widths = original_sizes[:, 0].view(-1, 1)
    heights = original_sizes[:, 1].view(-1, 1)
    outside = (
        (actual_boxes[..., 0] < 0)
        | (actual_boxes[..., 1] < 0)
        | (actual_boxes[..., 2] > widths)
        | (actual_boxes[..., 3] > heights)
    )
    audit["boxes_outside_image"] += int(outside.sum())
    audit["boxes_total"] += int(outside.numel())
    high_confidence = actual_scores >= score_threshold
    audit["high_confidence_boxes"] += int(high_confidence.sum())
    audit["high_confidence_boxes_outside_image"] += int(
        (outside & high_confidence).sum()
    )
    overflow = torch.stack((
        (-actual_boxes[..., 0]).clamp_min(0),
        (-actual_boxes[..., 1]).clamp_min(0),
        (actual_boxes[..., 2] - widths).clamp_min(0),
        (actual_boxes[..., 3] - heights).clamp_min(0),
    ), dim=-1)
    if high_confidence.any():
        audit["high_confidence_max_overflow_pixels"] = max(
            audit["high_confidence_max_overflow_pixels"],
            float(overflow[high_confidence].max()),
        )
    audit["non_square_images"] += int((widths[:, 0] != heights[:, 0]).sum())


def evaluate_route(cfg, model, postprocessor, route, device, score, iou):
    model.fixed_expert = route
    model.fixed_route_id = ROUTES.index(route)
    class_names = cfg.detection_class_names
    records = []
    clipped_records = []
    audit = {
        "raw_box_min": float("inf"),
        "raw_box_max": float("-inf"),
        "raw_nonfinite": 0,
        "mapping_max_abs_error": 0.0,
        "score_max_abs_error": 0.0,
        "label_mismatch": 0,
        "post_nonfinite": 0,
        "inverted_boxes": 0,
        "boxes_outside_image": 0,
        "boxes_total": 0,
        "high_confidence_boxes": 0,
        "high_confidence_boxes_outside_image": 0,
        "high_confidence_max_overflow_pixels": 0.0,
        "non_square_images": 0,
    }
    elapsed = 0.0
    image_count = 0
    with torch.inference_mode():
        for batch_index, (images, targets) in enumerate(cfg.val_dataloader):
            images = images.to(device)
            targets = [
                {key: value.to(device) if hasattr(value, "to") else value
                 for key, value in target.items()}
                for target in targets
            ]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            outputs = model(images)
            original_sizes = torch.stack([target["orig_size"] for target in targets])
            results = postprocessor(outputs, original_sizes)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed += time.perf_counter() - started
            image_count += len(images)
            expected_route = torch.full_like(outputs["route_ids"], ROUTES.index(route))
            if not torch.equal(outputs["route_ids"], expected_route):
                raise RuntimeError(f"Route mismatch for {route}")
            update_coordinate_audit(
                audit, outputs, results, original_sizes, len(class_names), score
            )
            records.extend(
                match_fixed_threshold_detections(
                    result, target, tuple(images.shape[-2:]),
                    score_threshold=score, iou_threshold=iou,
                    route_id=ROUTES.index(route), num_classes=len(class_names),
                )
                for result, target in zip(results, targets)
            )
            clipped_results = []
            for result, size in zip(results, original_sizes):
                clipped = dict(result)
                clipped["boxes"] = result["boxes"].clone()
                clipped["boxes"][:, 0::2].clamp_(0, size[0])
                clipped["boxes"][:, 1::2].clamp_(0, size[1])
                clipped_results.append(clipped)
            clipped_records.extend(
                match_fixed_threshold_detections(
                    result, target, tuple(images.shape[-2:]),
                    score_threshold=score, iou_threshold=iou,
                    route_id=ROUTES.index(route), num_classes=len(class_names),
                )
                for result, target in zip(clipped_results, targets)
            )
            if batch_index % 10 == 0:
                print(route, "batch", batch_index, flush=True)
    raw = compute_competition_detection_metrics(
        records, len(class_names), cfg.competition_groups
    )
    clipped_raw = compute_competition_detection_metrics(
        clipped_records, len(class_names), cfg.competition_groups
    )
    audit["boxes_outside_fraction"] = (
        audit["boxes_outside_image"] / max(audit["boxes_total"], 1)
    )
    audit["high_confidence_outside_fraction"] = (
        audit["high_confidence_boxes_outside_image"]
        / max(audit["high_confidence_boxes"], 1)
    )
    audit["forward_postprocess_ms_per_image"] = 1000.0 * elapsed / image_count
    active = active_group_metrics(raw, cfg.selection_competition_groups)
    clipped_active = active_group_metrics(
        clipped_raw, cfg.selection_competition_groups
    )
    return {
        "active": active,
        "clipped_active": clipped_active,
        "clipped_delta": {
            name: clipped_active[f"det_active_overall_{name}"]
            - active[f"det_active_overall_{name}"]
            for name in ("precision", "recall", "fdr", "f1")
        },
        "per_class": {
            class_names[index]: {
                name: raw[f"det_class_{name}"][index]
                for name in ("tp", "fp", "fn", "precision", "recall", "fdr", "f1")
            }
            for index in range(len(class_names))
        },
        "coordinate_audit": audit,
    }


def main():
    args = parse_args()
    output_path = Path(args.output)
    if output_path.exists():
        raise FileExistsError(output_path)
    cfg = YAMLConfig(args.config, val_dataloader={"num_workers": 0})
    checkpoint, state = load_state(args.checkpoint)
    model = cfg.model
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(str(incompatible))
    device = torch.device(args.device)
    model = model.to(device).eval()
    postprocessor = cfg.postprocessor.to(device).eval()
    report = {
        "config": str(Path(args.config).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "checkpoint_top_level_keys": list(checkpoint),
        "strict_load": True,
        "score_threshold": args.score,
        "iou_threshold": args.iou,
        "routes": {},
    }
    for route in ROUTES:
        report["routes"][route] = evaluate_route(
            cfg, model, postprocessor, route, device, args.score, args.iou
        )
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        route: {
            "active": result["active"],
            "coordinate_audit": result["coordinate_audit"],
        }
        for route, result in report["routes"].items()
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
