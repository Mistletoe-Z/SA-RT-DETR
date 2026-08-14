"""Evaluate every expert on each pure soft-route validation subset.

This is a diagnosis tool only: it bypasses SA prediction and never writes a
checkpoint. It reports whether an expert/backbone interface is recovered.
"""

import argparse
import json
from pathlib import Path

import torch

from src.core import YAMLConfig
from src.solver._solver import BaseSolver
from src.solver.det_engine import (
    compute_branch_detection_metrics,
    compute_competition_detection_metrics,
    match_fixed_threshold_detections,
)

ROUTES = ("x", "l", "m")


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c", "--config",
        default="configs/rtdetrv2/sa_v2_expand/stage1_soft_router.yml",
    )
    parser.add_argument("-r", "--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--score-threshold", type=float, default=0.60)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def load_model(config, checkpoint, device, batch_size, workers):
    cfg = YAMLConfig(
        config,
        val_dataloader={"total_batch_size": batch_size, "num_workers": workers},
    )
    model = cfg.model.to(device).eval()
    postprocessor = cfg.postprocessor.to(device).eval()
    state = torch.load(checkpoint, map_location="cpu")
    source = state["ema"]["module"] if "ema" in state else state["model"]
    matched, infos = BaseSolver._matched_state(model.state_dict(), source)
    model.load_state_dict(matched, strict=False)
    print("checkpoint_match", infos, flush=True)
    return cfg, model, postprocessor


def main():
    args = arguments()
    device = torch.device(args.device)
    cfg, model, postprocessor = load_model(
        args.config, args.checkpoint, device, args.batch_size, args.workers
    )
    records = {
        (true_route, expert_route): []
        for true_route in range(3)
        for expert_route in range(3)
    }
    counts = {route: 0 for route in range(3)}
    class_names = cfg.detection_class_names
    if not class_names:
        raise ValueError("detection_class_names must be defined by the config")
    num_classes = len(class_names)

    with torch.no_grad():
        for batch_index, (images, targets) in enumerate(cfg.val_dataloader):
            images = images.to(device)
            targets = [
                {key: value.to(device) for key, value in target.items()}
                for target in targets
            ]
            soft = torch.stack([target["sa_soft_label"] for target in targets])
            support = (soft > 1e-8).sum(dim=1)
            dominant = soft.argmax(dim=1)
            for true_route in range(3):
                indices = torch.nonzero(
                    (support == 1) & (dominant == true_route), as_tuple=True
                )[0]
                if not indices.numel():
                    continue
                subset_images = images.index_select(0, indices)
                subset_targets = [targets[index] for index in indices.tolist()]
                counts[true_route] += len(subset_targets)
                features = model.backbone(subset_images)
                original_sizes = torch.stack(
                    [target["orig_size"] for target in subset_targets]
                )
                for expert_route, expert_name in enumerate(ROUTES):
                    outputs = model.experts[expert_name](features, None)
                    results = postprocessor(outputs, original_sizes)
                    records[(true_route, expert_route)].extend(
                        match_fixed_threshold_detections(
                            result, target, tuple(subset_images.shape[-2:]),
                            score_threshold=args.score_threshold,
                            iou_threshold=args.iou_threshold,
                            route_id=expert_route,
                            num_classes=num_classes,
                        )
                        for result, target in zip(results, subset_targets)
                    )
            if batch_index % 10 == 0:
                print("progress", batch_index, counts, flush=True)

    report = {
        "score_threshold": args.score_threshold,
        "iou_threshold": args.iou_threshold,
        "pure_image_counts": counts,
        "matrix": {},
    }
    for true_route, true_name in enumerate(ROUTES):
        for expert_route, expert_name in enumerate(ROUTES):
            cell = records[(true_route, expert_route)]
            branch = compute_branch_detection_metrics(cell)
            competition = compute_competition_detection_metrics(
                cell, num_classes, cfg.competition_groups
            )
            prefix = f"det_{expert_name}_"
            metrics = {
                "images": counts[true_route],
                "micro_precision": branch[prefix + "precision"],
                "micro_recall": branch[prefix + "recall"],
                "micro_fdr": branch[prefix + "fdr"],
                "micro_f1": branch[prefix + "f1"],
                "miou": branch[prefix + "miou"],
                "competition_recall": competition["det_competition_recall"],
                "competition_fdr": competition["det_competition_fdr"],
            }
            key = f"true_{true_name}_expert_{expert_name}"
            report["matrix"][key] = metrics
            print(key, json.dumps(metrics, sort_keys=True), flush=True)

    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

