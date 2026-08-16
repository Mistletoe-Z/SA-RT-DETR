"""
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
https://github.com/facebookresearch/detr/blob/main/engine.py

Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import sys
import math
from typing import Iterable

import torch
import torch.amp 
from torchvision.ops import box_iou
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp.grad_scaler import GradScaler

from ..optim import ModelEMA, Warmup
from ..data import CocoEvaluator
from ..misc import MetricLogger, SmoothedValue, dist_utils



ROUTE_NAMES = ("x", "l", "m")


def _normalize_competition_groups(groups, num_classes):
    if groups is None:
        return {"all": tuple(range(num_classes))}
    normalized = {
        str(name): tuple(int(class_id) for class_id in class_ids)
        for name, class_ids in groups.items()
    }
    if not normalized or any(not class_ids for class_ids in normalized.values()):
        raise ValueError("competition_groups must contain non-empty groups")
    flattened = [
        class_id
        for class_ids in normalized.values()
        for class_id in class_ids
    ]
    if sorted(flattened) != list(range(num_classes)):
        raise ValueError(
            "competition_groups must partition every class id exactly once; "
            f"got {flattened} for num_classes={num_classes}"
        )
    return normalized


def _safe_ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def match_fixed_threshold_detections(
    result,
    target,
    input_size,
    score_threshold=0.5,
    iou_threshold=0.5,
    route_id=None,
    num_classes=None,
):
    """Match postprocessed predictions to GT in original-image xyxy coordinates."""
    input_h, input_w = input_size
    orig_w, orig_h = target["orig_size"].tolist()
    scale = target["boxes"].new_tensor([
        orig_w / input_w,
        orig_h / input_h,
        orig_w / input_w,
        orig_h / input_h,
    ])
    gt_boxes = torch.as_tensor(target["boxes"]) * scale
    gt_labels = torch.as_tensor(target["labels"])

    keep = result["scores"] >= score_threshold
    pred_boxes = result["boxes"][keep]
    pred_labels = result["labels"][keep]
    pred_scores = result["scores"][keep]
    order = pred_scores.argsort(descending=True)

    matched_gt = set()
    if num_classes is None or int(num_classes) <= 0:
        raise ValueError("num_classes must be a positive integer")
    num_classes = int(num_classes)
    class_counts = [
        {"tp": 0, "fp": 0, "fn": 0}
        for _ in range(num_classes)
    ]
    true_positives = 0
    false_positives = 0
    matched_iou_sum = 0.0
    for pred_index in order.tolist():
        pred_label = int(pred_labels[pred_index])
        if not 0 <= pred_label < num_classes:
            raise ValueError(f"Invalid predicted class id {pred_label}")
        candidates = [
            gt_index
            for gt_index in range(len(gt_labels))
            if gt_index not in matched_gt
            and int(gt_labels[gt_index]) == pred_label
        ]
        if not candidates:
            false_positives += 1
            class_counts[pred_label]["fp"] += 1
            continue
        candidate_tensor = torch.as_tensor(
            candidates, device=gt_boxes.device, dtype=torch.long
        )
        ious = box_iou(
            pred_boxes[pred_index].reshape(1, 4),
            gt_boxes.index_select(0, candidate_tensor),
        )[0]
        best_iou, best_offset = ious.max(dim=0)
        if float(best_iou) >= iou_threshold:
            matched_gt.add(candidates[int(best_offset)])
            true_positives += 1
            class_counts[pred_label]["tp"] += 1
            matched_iou_sum += float(best_iou)
        else:
            false_positives += 1
            class_counts[pred_label]["fp"] += 1

    for gt_index, gt_label_tensor in enumerate(gt_labels):
        gt_label = int(gt_label_tensor)
        if not 0 <= gt_label < num_classes:
            raise ValueError(f"Invalid ground-truth class id {gt_label}")
        if gt_index not in matched_gt:
            class_counts[gt_label]["fn"] += 1

    false_negatives = sum(item["fn"] for item in class_counts)
    if route_id is None:
        if "sa_label" not in target:
            raise ValueError("route_id is required for soft-target evaluation")
        route_id = int(target["sa_label"].item())
    return (
        int(target["image_id"].item()),
        int(route_id),
        true_positives,
        false_positives,
        false_negatives,
        matched_iou_sum,
        tuple(
            (item["tp"], item["fp"], item["fn"])
            for item in class_counts
        ),
    )


def compute_branch_detection_metrics(records, num_routes=3):
    """Compute per-true-route and macro metrics without exposing raw counters."""
    unique = {}
    for record in records:
        image_id = int(record[0])
        current = tuple(record[1:6])
        if image_id in unique and unique[image_id] != current:
            raise ValueError(f"Conflicting detection metrics for image_id={image_id}")
        unique[image_id] = current

    totals = [
        {"tp": 0, "fp": 0, "fn": 0, "iou_sum": 0.0}
        for _ in range(num_routes)
    ]
    for route_id, tp, fp, fn, iou_sum in unique.values():
        if not 0 <= int(route_id) < num_routes:
            raise ValueError(f"Invalid true SA route {route_id}")
        total = totals[int(route_id)]
        total["tp"] += int(tp)
        total["fp"] += int(fp)
        total["fn"] += int(fn)
        total["iou_sum"] += float(iou_sum)

    metrics = {}
    branch_metrics = []
    for route_id, total in enumerate(totals):
        tp, fp, fn = total["tp"], total["fp"], total["fn"]
        precision = _safe_ratio(tp, tp + fp)
        recall = _safe_ratio(tp, tp + fn)
        fdr = _safe_ratio(fp, tp + fp)
        f1 = _safe_ratio(2 * precision * recall, precision + recall)
        miou = _safe_ratio(total["iou_sum"], tp)
        values = {
            "precision": precision,
            "recall": recall,
            "fdr": fdr,
            "f1": f1,
            "miou": miou,
        }
        branch_metrics.append(values)
        for name, value in values.items():
            metrics[f"det_{ROUTE_NAMES[route_id]}_{name}"] = value

    for name in ("precision", "recall", "fdr", "f1", "miou"):
        metrics[f"det_macro_{name}"] = sum(
            branch[name] for branch in branch_metrics
        ) / num_routes
    metrics["det_worst_branch_recall"] = min(
        branch["recall"] for branch in branch_metrics
    )
    metrics["det_worst_branch_fdr"] = max(
        branch["fdr"] for branch in branch_metrics
    )
    metrics["det_worst_branch_f1"] = min(
        branch["f1"] for branch in branch_metrics
    )

    tp = sum(total["tp"] for total in totals)
    fp = sum(total["fp"] for total in totals)
    fn = sum(total["fn"] for total in totals)
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    metrics.update({
        "det_micro_precision": precision,
        "det_micro_recall": recall,
        "det_micro_fdr": _safe_ratio(fp, tp + fp),
        "det_micro_f1": _safe_ratio(2 * precision * recall, precision + recall),
        "det_micro_miou": _safe_ratio(
            sum(total["iou_sum"] for total in totals), tp
        ),
    })
    return metrics


def compute_competition_detection_metrics(
    records,
    num_classes,
    competition_groups=None,
):
    """Compute official fine-class, major-group, and overall macro metrics."""
    unique = {}
    for record in records:
        if len(record) < 7:
            raise ValueError("Detection record is missing per-class counters")
        image_id = int(record[0])
        current = tuple(tuple(item) for item in record[6])
        if len(current) != num_classes:
            raise ValueError(
                f"Expected {num_classes} class counters, got {len(current)}"
            )
        if image_id in unique and unique[image_id] != current:
            raise ValueError(
                f"Conflicting per-class detection metrics for image_id={image_id}"
            )
        unique[image_id] = current

    totals = [
        {"tp": 0, "fp": 0, "fn": 0}
        for _ in range(num_classes)
    ]
    for class_counts in unique.values():
        for class_id, (tp, fp, fn) in enumerate(class_counts):
            totals[class_id]["tp"] += int(tp)
            totals[class_id]["fp"] += int(fp)
            totals[class_id]["fn"] += int(fn)

    per_class = {
        "precision": [],
        "recall": [],
        "fdr": [],
        "f1": [],
    }
    for total in totals:
        tp, fp, fn = total["tp"], total["fp"], total["fn"]
        precision = _safe_ratio(tp, tp + fp)
        recall = _safe_ratio(tp, tp + fn)
        fdr = _safe_ratio(fp, tp + fp)
        per_class["precision"].append(precision)
        per_class["recall"].append(recall)
        per_class["fdr"].append(fdr)
        per_class["f1"].append(
            _safe_ratio(2 * precision * recall, precision + recall)
        )

    metrics = {
        f"det_class_{name}": values
        for name, values in per_class.items()
    }
    # Raw class counters are useful for support-aware specialist metrics and
    # for explicitly penalizing predictions of classes absent from a bucket.
    for name in ("tp", "fp", "fn"):
        metrics[f"det_class_{name}"] = [
            int(total[name]) for total in totals
        ]
    groups = _normalize_competition_groups(
        competition_groups, num_classes
    )
    group_metrics = []
    for group_name, class_ids in groups.items():
        if any(class_id >= num_classes for class_id in class_ids):
            raise ValueError(
                f"Competition group {group_name} exceeds {num_classes} classes"
            )
        precision = sum(
            per_class["precision"][class_id] for class_id in class_ids
        ) / len(class_ids)
        recall = sum(
            per_class["recall"][class_id] for class_id in class_ids
        ) / len(class_ids)
        values = {
            "precision": precision,
            "recall": recall,
            "fdr": sum(
                per_class["fdr"][class_id] for class_id in class_ids
            ) / len(class_ids),
            "f1": _safe_ratio(
                2 * precision * recall, precision + recall
            ),
        }
        group_metrics.append(values)
        for name, value in values.items():
            metrics[f"det_{group_name}_{name}"] = value

    competition_precision = sum(
        group["precision"] for group in group_metrics
    ) / len(group_metrics)
    competition_recall = sum(
        group["recall"] for group in group_metrics
    ) / len(group_metrics)
    metrics.update({
        "det_competition_precision": competition_precision,
        "det_competition_recall": competition_recall,
        "det_competition_fdr": sum(
            group["fdr"] for group in group_metrics
        ) / len(group_metrics),
        "det_competition_f1": _safe_ratio(
            2 * competition_precision * competition_recall,
            competition_precision + competition_recall,
        ),
    })
    return metrics


def compute_sa_metrics(records, num_routes=3):
    """Compute exact per-image routing metrics, ignoring DDP padding duplicates."""
    unique = {}
    for image_id, target, prediction in records:
        current = (int(target), int(prediction))
        if image_id in unique and unique[image_id] != current:
            raise ValueError(f"Conflicting SA predictions for image_id={image_id}")
        unique[image_id] = current

    confusion = torch.zeros((num_routes, num_routes), dtype=torch.int64)
    for target, prediction in unique.values():
        if not 0 <= target < num_routes or not 0 <= prediction < num_routes:
            raise ValueError(
                f"Invalid SA route target={target}, prediction={prediction}"
            )
        confusion[target, prediction] += 1

    total = int(confusion.sum())
    if total == 0:
        return {}
    support = confusion.sum(dim=1)
    predicted = confusion.sum(dim=0)
    recall = confusion.diag().float() / support.clamp_min(1).float()
    return {
        "sa_accuracy": float(confusion.diag().sum() / total),
        "sa_macro_recall": float(recall.mean()),
        "sa_recall": recall.tolist(),
        "sa_true_route_ratio": (support.float() / total).tolist(),
        "sa_pred_route_ratio": (predicted.float() / total).tolist(),
        "sa_confusion_matrix": confusion.tolist(),
        "sa_num_images": total,
    }


def compute_soft_sa_metrics(records, num_routes=3, eps=1e-12):
    """Compute distributional SA metrics for instance-ratio soft targets."""
    unique = {}
    for image_id, target_values, probability_values in records:
        target = torch.tensor(target_values, dtype=torch.float64)
        probabilities = torch.tensor(
            probability_values, dtype=torch.float64
        )
        current = (tuple(target.tolist()), tuple(probabilities.tolist()))
        if image_id in unique and unique[image_id] != current:
            raise ValueError(f"Conflicting soft SA record for image_id={image_id}")
        unique[int(image_id)] = current

    if not unique:
        return {}
    confusion = torch.zeros(
        (num_routes, num_routes), dtype=torch.float64
    )
    target_mass = torch.zeros(num_routes, dtype=torch.float64)
    predicted_count = torch.zeros(num_routes, dtype=torch.float64)
    cross_entropy = 0.0
    kl_divergence = 0.0
    l1_error = 0.0
    valid_count = 0
    dominant_count = 0

    for target_values, probability_values in unique.values():
        target = torch.tensor(target_values, dtype=torch.float64)
        probabilities = torch.tensor(
            probability_values, dtype=torch.float64
        )
        if target.shape != (num_routes,) or probabilities.shape != (num_routes,):
            raise ValueError("Soft SA record has an invalid shape")
        if (target < 0).any() or (probabilities < 0).any():
            raise ValueError("Soft SA record contains negative probabilities")
        if not torch.isclose(
            target.sum(), torch.tensor(1.0, dtype=target.dtype)
        ):
            raise ValueError("Soft SA target does not sum to one")
        if not torch.isclose(
            probabilities.sum(), torch.tensor(1.0, dtype=probabilities.dtype)
        ):
            raise ValueError("SA prediction probabilities do not sum to one")

        prediction = int(probabilities.argmax())
        target_mass += target
        predicted_count[prediction] += 1
        confusion[:, prediction] += target
        cross_entropy += float(
            -(target * probabilities.clamp_min(eps).log()).sum()
        )
        positive = target > 0
        kl_divergence += float(
            (
                target[positive]
                * (
                    target[positive].log()
                    - probabilities[positive].clamp_min(eps).log()
                )
            ).sum()
        )
        l1_error += float((target - probabilities).abs().mean())
        valid_count += int(target[prediction] > 0)
        maximum = target.max()
        dominant_count += int(target[prediction] >= maximum - 1e-12)

    total = len(unique)
    recall = confusion.diag() / target_mass.clamp_min(eps)
    return {
        "sa_soft_ce": cross_entropy / total,
        "sa_soft_kl": kl_divergence / total,
        "sa_soft_l1": l1_error / total,
        "sa_valid_route_rate": valid_count / total,
        "sa_dominant_route_agreement": dominant_count / total,
        "sa_soft_recall": recall.tolist(),
        "sa_target_mass_ratio": (target_mass / total).tolist(),
        "sa_pred_route_ratio": (predicted_count / total).tolist(),
        "sa_soft_confusion_matrix": confusion.tolist(),
        "sa_num_images": total,
    }


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, **kwargs):
    model.train()
    criterion.train()
    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    
    print_freq = kwargs.get('print_freq', 10)
    writer :SummaryWriter = kwargs.get('writer', None)

    ema :ModelEMA = kwargs.get('ema', None)
    scaler :GradScaler = kwargs.get('scaler', None)
    lr_warmup_scheduler :Warmup = kwargs.get('lr_warmup_scheduler', None)
    accumulation_steps = int(kwargs.get('accumulation_steps', 1))
    if accumulation_steps < 1:
        raise ValueError("accumulation_steps must be positive")
    if len(data_loader) % accumulation_steps:
        raise ValueError(
            f"data loader length {len(data_loader)} must be divisible by "
            f"accumulation_steps={accumulation_steps}"
        )
    optimizer.zero_grad()

    for i, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        global_step = epoch * len(data_loader) + i
        metas = dict(epoch=epoch, step=i, global_step=global_step)

        if scaler is not None:
            with torch.autocast(device_type=str(device), cache_enabled=True):
                outputs = model(samples, targets=targets)
            
            with torch.autocast(device_type=str(device), enabled=False):
                loss_dict = criterion(outputs, targets, **metas)

            loss = sum(loss_dict.values())
            scaler.scale(loss / accumulation_steps).backward()
            should_step = (i + 1) % accumulation_steps == 0
            if should_step:
                if max_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

        else:
            outputs = model(samples, targets=targets)
            loss_dict = criterion(outputs, targets, **metas)
            
            loss : torch.Tensor = sum(loss_dict.values())
            (loss / accumulation_steps).backward()
            should_step = (i + 1) % accumulation_steps == 0
            if should_step:
                if max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

                optimizer.step()
                optimizer.zero_grad()
        
        # ema 
        if ema is not None and should_step:
            ema.update(model)

        if lr_warmup_scheduler is not None and should_step:
            lr_warmup_scheduler.step()

        loss_dict_reduced = dist_utils.reduce_dict(loss_dict)
        loss_value = sum(loss_dict_reduced.values())

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        metric_logger.update(loss=loss_value, **loss_dict_reduced)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])
        for group_index, param_group in enumerate(optimizer.param_groups):
            group_name = param_group.get("name", f"group_{group_index}")
            metric_logger.update(**{
                f"lr_{group_name}": param_group["lr"]
            })

        hybrid_diagnostics = getattr(criterion, "hybrid_diagnostics", {})
        if hybrid_diagnostics:
            metric_logger.update(**{
                f"h2_{name}": value
                for name, value in hybrid_diagnostics.items()
            })

        module = dist_utils.de_parallel(model)
        experts = getattr(module, "experts", None)
        x_expert = (
            experts["x"]
            if experts is not None and "x" in experts else None
        )
        x_decoder = getattr(x_expert, "decoder", None)
        if (
            x_decoder is not None
            and getattr(x_decoder, "semantic_classifier_enabled", False)
        ):
            gates = x_decoder.semantic_gate_values().detach().float()
            metric_logger.update(
                semantic_gate_mean=float(gates.mean()),
                semantic_gate_min=float(gates.min()),
                semantic_gate_max=float(gates.max()),
            )
            diagnostics = list(x_decoder.semantic_diagnostics.values())
            if diagnostics:
                metric_logger.update(
                    semantic_residual_base_norm_ratio=sum(
                        item["residual_base_norm_ratio"]
                        for item in diagnostics
                    ) / len(diagnostics)
                )

        if writer and dist_utils.is_main_process():
            writer.add_scalar('Loss/total', loss_value.item(), global_step)
            for j, pg in enumerate(optimizer.param_groups):
                writer.add_scalar(f'Lr/pg_{j}', pg['lr'], global_step)
            for k, v in loss_dict_reduced.items():
                writer.add_scalar(f'Loss/{k}', v.item(), global_step)
            if x_decoder is not None and getattr(
                x_decoder, "semantic_classifier_enabled", False
            ):
                writer.add_scalar(
                    'Semantic/gate_mean', float(gates.mean()), global_step
                )
                if diagnostics:
                    writer.add_scalar(
                        'Semantic/residual_base_norm_ratio',
                        sum(
                            item["residual_base_norm_ratio"]
                            for item in diagnostics
                        ) / len(diagnostics),
                        global_step,
                    )
                
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    postprocessor,
    data_loader,
    coco_evaluator: CocoEvaluator,
    device,
    selection_score_threshold=None,
    selection_iou_threshold=0.5,
    num_detection_classes=None,
    detection_class_names=None,
    competition_groups=None,
):
    model.eval()
    criterion.eval()
    coco_evaluator.cleanup()
    iou_types = coco_evaluator.iou_types

    metric_logger = MetricLogger(delimiter="  ")
    header = 'Test:'
    soft_sa_records = []
    hard_sa_records = []
    detection_records = []
    resolved_num_classes = (
        int(num_detection_classes)
        if num_detection_classes is not None else None
    )
    if detection_class_names is not None:
        detection_class_names = list(detection_class_names)
        if resolved_num_classes is None:
            resolved_num_classes = len(detection_class_names)
        elif len(detection_class_names) != resolved_num_classes:
            raise ValueError(
                "detection_class_names length does not match "
                "num_detection_classes"
            )
    if (
        selection_score_threshold is not None
        and dist_utils.get_world_size() != 1
    ):
        raise RuntimeError(
            "Fixed-threshold branch metrics are configured for single-card validation"
        )
    
    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)
        output_num_classes = int(outputs["pred_logits"].shape[-1])
        if resolved_num_classes is None:
            resolved_num_classes = output_num_classes
        elif output_num_classes != resolved_num_classes:
            raise ValueError(
                f"Model outputs {output_num_classes} classes, expected "
                f"{resolved_num_classes}"
            )
        if "sa_probs" in outputs and all(
            "sa_soft_label" in target for target in targets
        ):
            soft_sa_records.extend(
                (
                    int(target["image_id"].item()),
                    target["sa_soft_label"].detach().cpu().tolist(),
                    probability.detach().cpu().tolist(),
                )
                for target, probability in zip(targets, outputs["sa_probs"])
            )
        elif "sa_logits" in outputs and all(
            "sa_label" in target for target in targets
        ):
            predictions = outputs["sa_logits"].argmax(dim=1)
            hard_sa_records.extend(
                (
                    int(target["image_id"].item()),
                    int(target["sa_label"].item()),
                    int(prediction.item()),
                )
                for target, prediction in zip(targets, predictions)
            )

        # TODO (lyuwenyu), fix dataset converted using `convert_to_coco_api`?
        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        
        results = postprocessor(outputs, orig_target_sizes)

        if selection_score_threshold is not None:
            input_size = tuple(samples.shape[-2:])
            detection_records.extend(
                match_fixed_threshold_detections(
                    result,
                    target,
                    input_size,
                    score_threshold=selection_score_threshold,
                    iou_threshold=selection_iou_threshold,
                    route_id=int(route_id),
                    num_classes=resolved_num_classes,
                )
                for target, result, route_id in zip(
                    targets, results, outputs["route_ids"]
                )
            )

        # if 'segm' in postprocessor.keys():
        #     target_sizes = torch.stack([t["size"] for t in targets], dim=0)
        #     results = postprocessor['segm'](results, outputs, orig_target_sizes, target_sizes)

        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    stats = {}
    # stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if coco_evaluator is not None:
        if 'bbox' in iou_types:
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()
        if 'segm' in iou_types:
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()
            
    if soft_sa_records:
        gathered_records = dist_utils.all_gather(soft_sa_records)
        sa_stats = compute_soft_sa_metrics([
            record
            for rank_records in gathered_records
            for record in rank_records
        ])
        stats.update(sa_stats)
        if dist_utils.is_main_process():
            print(
                "Soft SA metrics: "
                f"CE={sa_stats['sa_soft_ce']:.6f}, "
                f"KL={sa_stats['sa_soft_kl']:.6f}, "
                f"L1={sa_stats['sa_soft_l1']:.6f}, "
                f"valid_rate={sa_stats['sa_valid_route_rate']:.6f}, "
                f"dominant_agreement="
                f"{sa_stats['sa_dominant_route_agreement']:.6f}, "
                f"soft_recall={sa_stats['sa_soft_recall']}, "
                f"target_mass={sa_stats['sa_target_mass_ratio']}, "
                f"pred_ratio={sa_stats['sa_pred_route_ratio']}"
            )
    elif hard_sa_records:
        gathered_records = dist_utils.all_gather(hard_sa_records)
        sa_stats = compute_sa_metrics([
            record
            for rank_records in gathered_records
            for record in rank_records
        ])
        stats.update(sa_stats)
    if detection_records:
        detection_stats = compute_branch_detection_metrics(detection_records)
        competition_stats = compute_competition_detection_metrics(
            detection_records,
            num_classes=resolved_num_classes,
            competition_groups=competition_groups,
        )
        stats.update(detection_stats)
        stats.update(competition_stats)
        stats["selection_score_threshold"] = float(selection_score_threshold)
        stats["selection_iou_threshold"] = float(selection_iou_threshold)
        if dist_utils.is_main_process():
            branch_text = " | ".join(
                (
                    f"{route.upper()}:"
                    f"P={detection_stats[f'det_{route}_precision']:.6f},"
                    f"R={detection_stats[f'det_{route}_recall']:.6f},"
                    f"FDR={detection_stats[f'det_{route}_fdr']:.6f},"
                    f"F1={detection_stats[f'det_{route}_f1']:.6f},"
                    f"mIoU={detection_stats[f'det_{route}_miou']:.6f}"
                )
                for route in ROUTE_NAMES
            )
            print(
                "Fixed-threshold route diagnostics: "
                f"score={selection_score_threshold:.3f}, "
                f"iou={selection_iou_threshold:.3f} | "
                f"{branch_text} | "
                f"RouteMacro:P={detection_stats['det_macro_precision']:.6f},"
                f"R={detection_stats['det_macro_recall']:.6f},"
                f"FDR={detection_stats['det_macro_fdr']:.6f},"
                f"F1={detection_stats['det_macro_f1']:.6f},"
                f"mIoU={detection_stats['det_macro_miou']:.6f} | "
                f"SA valid rate="
                f"{stats.get('sa_valid_route_rate', float('nan')):.6f}"
            )
            group_text = " | ".join(
                (
                    f"{group.title()}:"
                    f"P={competition_stats[f'det_{group}_precision']:.6f},"
                    f"R={competition_stats[f'det_{group}_recall']:.6f},"
                    f"FDR={competition_stats[f'det_{group}_fdr']:.6f},"
                    f"F1={competition_stats[f'det_{group}_f1']:.6f}"
                )
                for group in _normalize_competition_groups(
                    competition_groups, resolved_num_classes
                )
            )
            print(
                "Competition metrics (fine-class macro -> group macro -> "
                "3-group macro): "
                f"{group_text} | Overall:"
                f"P={competition_stats['det_competition_precision']:.6f},"
                f"R={competition_stats['det_competition_recall']:.6f},"
                f"FDR={competition_stats['det_competition_fdr']:.6f},"
                f"F1={competition_stats['det_competition_f1']:.6f}"
            )
            for group, class_ids in _normalize_competition_groups(
                competition_groups, resolved_num_classes
            ).items():
                class_text = ", ".join(
                    (
                        f"{class_id}"
                        f"({detection_class_names[class_id]})"
                        if detection_class_names is not None else f"{class_id}"
                    ) + (
                        ":"
                        f"R={competition_stats['det_class_recall'][class_id]:.6f}/"
                        f"FDR={competition_stats['det_class_fdr'][class_id]:.6f}"
                    )
                    for class_id in class_ids
                )
                print(f"Competition {group} fine classes: {class_text}")
    return stats, coco_evaluator



