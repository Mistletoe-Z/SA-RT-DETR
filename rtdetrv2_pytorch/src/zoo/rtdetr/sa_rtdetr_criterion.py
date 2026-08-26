"""Loss aggregation for situation-aware routed RT-DETRv2."""

import torch
import torch.distributed
import torch.nn as nn
import torch.nn.functional as F

from ...core import register
from ...misc.dist_utils import get_world_size, is_dist_available_and_initialized

__all__ = ["SARoutedRTDETRCriterion"]


@register()
class SARoutedRTDETRCriterion(nn.Module):
    __inject__ = ["detection_criterion", "x_detection_criterion"]
    route_names = ("x", "l", "m")

    def __init__(
        self,
        detection_criterion,
        x_detection_criterion=None,
        sa_loss_weight=1.0,
        detection_loss_weight=1.0,
        expert_loss_weights=(1.0, 1.0, 1.0),
        sa_target_mode="hard",
        expert_loss_reduction="sample",
        sample_weighted=None,
        semantic_alignment_loss_weight=0.0,
        x_distillation_weight=0.0,
        x_distillation_box_weight=1.0,
        x_distillation_score_threshold=0.3,
        x_distillation_max_queries=100,
    ):
        super().__init__()
        if len(expert_loss_weights) != 3:
            raise ValueError("expert_loss_weights must contain X/L/M weights")
        if sample_weighted is not None:
            expert_loss_reduction = "sample" if sample_weighted else "sum"
        if sa_target_mode not in ("hard", "soft"):
            raise ValueError("sa_target_mode must be hard or soft")
        if expert_loss_reduction not in ("sample", "equal", "sum"):
            raise ValueError(
                "expert_loss_reduction must be sample, equal, or sum"
            )
        self.detection_criterion = detection_criterion
        self.x_detection_criterion = (
            x_detection_criterion
            if x_detection_criterion is not None else detection_criterion
        )
        self.sa_loss_weight = float(sa_loss_weight)
        self.detection_loss_weight = float(detection_loss_weight)
        self.expert_loss_weights = tuple(float(v) for v in expert_loss_weights)
        self.sa_target_mode = sa_target_mode
        self.expert_loss_reduction = expert_loss_reduction
        self.semantic_alignment_loss_weight = float(
            semantic_alignment_loss_weight
        )
        if self.semantic_alignment_loss_weight < 0:
            raise ValueError("semantic_alignment_loss_weight must be non-negative")
        self.x_distillation_weight = float(x_distillation_weight)
        self.x_distillation_box_weight = float(x_distillation_box_weight)
        self.x_distillation_score_threshold = float(
            x_distillation_score_threshold
        )
        self.x_distillation_max_queries = int(x_distillation_max_queries)

    def _x_set_distillation_loss(self, student, teacher):
        """Hungarian set distillation from frozen old-X aircraft outputs."""
        if self.x_distillation_weight <= 0:
            return {}
        pseudo_targets = []
        teacher_kept = []
        for logits, boxes in zip(teacher["pred_logits"], teacher["pred_boxes"]):
            aircraft_scores = logits[:, 4:24].sigmoid()
            confidence, relative_label = aircraft_scores.max(-1)
            finite = (
                torch.isfinite(aircraft_scores).all(-1)
                & torch.isfinite(boxes).all(-1)
            )
            keep = torch.nonzero(
                finite & (confidence >= self.x_distillation_score_threshold),
                as_tuple=True,
            )[0]
            if keep.numel() > self.x_distillation_max_queries:
                keep = keep[torch.topk(
                    confidence[keep], self.x_distillation_max_queries
                ).indices]
            kept_boxes = boxes[keep]
            labels = relative_label[keep] + 4
            rboxes = torch.cat((
                kept_boxes,
                kept_boxes.new_full((len(kept_boxes), 1), 0.5),
            ), -1)
            pseudo_targets.append({
                "labels": labels,
                "boxes": kept_boxes,
                "rboxes": rboxes,
                "obb_valid": torch.zeros(
                    len(kept_boxes), dtype=torch.bool, device=boxes.device
                ),
            })
            teacher_kept.append((keep, logits[keep], kept_boxes))
        matched = self.x_detection_criterion.matcher(
            {
                "pred_logits": student["pred_logits"],
                "pred_boxes": student["pred_boxes"],
                "pred_rboxes": student["pred_rboxes"],
            },
            pseudo_targets,
        )["indices"]
        classification, localization, count = [], [], 0
        for batch_index, (source, destination) in enumerate(matched):
            if source.numel() == 0:
                continue
            _, teacher_logits, teacher_boxes = teacher_kept[batch_index]
            source = source.to(student["pred_logits"].device)
            destination = destination.to(student["pred_logits"].device)
            student_logits = student["pred_logits"][batch_index, source, 4:24]
            student_boxes = student["pred_boxes"][batch_index, source]
            target_logits = teacher_logits[destination, 4:24]
            target_boxes = teacher_boxes[destination]
            valid = (
                torch.isfinite(student_logits).all(-1)
                & torch.isfinite(student_boxes).all(-1)
                & torch.isfinite(target_logits).all(-1)
                & torch.isfinite(target_boxes).all(-1)
            )
            if not valid.any():
                continue
            classification.append(F.binary_cross_entropy_with_logits(
                student_logits[valid].float(),
                target_logits[valid].float().sigmoid(),
                reduction="sum",
            ))
            localization.append(F.l1_loss(
                student_boxes[valid].float(),
                target_boxes[valid].float(),
                reduction="sum",
            ))
            count += int(valid.sum().item())
        if count == 0:
            zero = student["pred_logits"].sum() * 0.0
            return {"loss_distill_cls": zero, "loss_distill_box": zero}
        return {
            "loss_distill_cls": (
                torch.stack(classification).sum() / count
                * self.x_distillation_weight
            ),
            "loss_distill_box": (
                torch.stack(localization).sum() / count
                * self.x_distillation_weight
                * self.x_distillation_box_weight
            ),
        }

    def _semantic_alignment_loss(self, outputs, targets):
        if "semantic_logits" not in outputs:
            raise KeyError(
                "X expert output is missing gate-independent semantic_logits"
            )
        matched = self.detection_criterion.matcher(
            {
                "pred_logits": outputs["pred_logits"],
                "pred_boxes": outputs["pred_boxes"],
            },
            targets,
        )["indices"]
        batch_indices = torch.cat([
            torch.full_like(source, batch_index)
            for batch_index, (source, _) in enumerate(matched)
        ])
        query_indices = torch.cat([source for source, _ in matched])
        labels = torch.cat([
            target["labels"][target_indices]
            for target, (_, target_indices) in zip(targets, matched)
        ])
        semantic_logits = outputs["semantic_logits"]
        if labels.numel() == 0:
            return semantic_logits.sum() * 0.0
        layer_logits = [
            *outputs.get("semantic_aux_logits", []),
            semantic_logits,
        ]
        losses = [
            F.cross_entropy(
                logits[batch_indices, query_indices], labels
            )
            for logits in layer_logits
        ]
        return (
            torch.stack(losses).mean()
            * self.semantic_alignment_loss_weight
        )

    @staticmethod
    def _hard_targets(targets, device):
        missing = [
            index for index, target in enumerate(targets)
            if "sa_label" not in target
        ]
        if missing:
            raise KeyError(f"targets missing sa_label at indices {missing}")
        return torch.stack([
            torch.as_tensor(target["sa_label"], device=device).reshape(())
            for target in targets
        ]).long()

    @staticmethod
    def _soft_targets(targets, device):
        missing = [
            index for index, target in enumerate(targets)
            if "sa_soft_label" not in target
        ]
        if missing:
            raise KeyError(f"targets missing sa_soft_label at indices {missing}")
        probabilities = torch.stack([
            torch.as_tensor(
                target["sa_soft_label"], device=device, dtype=torch.float32
            ).reshape(3)
            for target in targets
        ])
        if (probabilities < 0).any() or not torch.allclose(
            probabilities.sum(dim=1),
            torch.ones(len(targets), device=device),
            atol=1e-6,
        ):
            raise ValueError("Invalid sa_soft_label probabilities")
        return probabilities

    def _sa_loss(self, logits, targets):
        if self.sa_loss_weight == 0:
            return logits.sum() * 0.0
        if self.sa_target_mode == "hard":
            return F.cross_entropy(
                logits, self._hard_targets(targets, logits.device)
            ) * self.sa_loss_weight
        probabilities = self._soft_targets(targets, logits.device)
        return (
            -(probabilities * F.log_softmax(logits, dim=1))
            .sum(dim=1)
            .mean()
            * self.sa_loss_weight
        )

    @staticmethod
    def _global_counts(targets, routes, device):
        local_samples = torch.zeros(3, dtype=torch.float32, device=device)
        local_boxes = torch.zeros(3, dtype=torch.float32, device=device)
        for route_id in range(3):
            indices = torch.nonzero(routes == route_id, as_tuple=True)[0]
            local_samples[route_id] = indices.numel()
            local_boxes[route_id] = sum(
                len(targets[index]["labels"]) for index in indices.tolist()
            )
        counts = torch.cat([local_samples, local_boxes])
        if is_dist_available_and_initialized():
            torch.distributed.all_reduce(counts)
        return counts[:3], counts[3:]

    def _branch_factor(self, route_id, global_samples, active_branches):
        if self.expert_loss_reduction == "sample":
            return (
                global_samples[route_id]
                / global_samples.sum().clamp_min(1.0)
            ).item()
        if self.expert_loss_reduction == "equal":
            return 1.0 / max(active_branches, 1)
        return 1.0

    def forward(self, outputs, targets, **kwargs):
        logits = outputs["sa_logits"]
        losses = {"loss_sa": self._sa_loss(logits, targets)}
        if self.detection_loss_weight == 0:
            return losses

        routes = torch.as_tensor(
            outputs["route_ids"], device=logits.device, dtype=torch.long
        )
        if routes.shape != (len(targets),):
            raise ValueError("outputs.route_ids does not match target batch")
        global_samples, global_boxes = self._global_counts(
            targets, routes, logits.device
        )
        normalizers = (global_boxes / get_world_size()).clamp_min(1.0)

        expert_outputs = outputs["expert_outputs"]
        active_branches = len(expert_outputs)
        zero = logits.sum() * 0.0
        template_keys = []
        computed = {}
        for route_id, name in enumerate(self.route_names):
            if name not in expert_outputs:
                continue
            routed = expert_outputs[name]
            indices = routed["indices"]
            selected_targets = [targets[index] for index in indices.tolist()]
            branch_criterion = (
                self.x_detection_criterion if name == "x"
                else self.detection_criterion
            )
            branch_losses = branch_criterion(
                routed["outputs"],
                selected_targets,
                num_boxes_override=normalizers[route_id].item(),
                **kwargs,
            )
            if name == "x" and self.semantic_alignment_loss_weight > 0:
                branch_losses["loss_semantic_align"] = (
                    self._semantic_alignment_loss(
                        routed["outputs"], selected_targets
                    )
                )
            if name == "x" and "teacher_outputs" in routed:
                branch_losses.update(self._x_set_distillation_loss(
                    routed["outputs"], routed["teacher_outputs"]
                ))
            for key in branch_losses:
                if key not in template_keys:
                    template_keys.append(key)
            branch_weight = (
                self.detection_loss_weight
                * self.expert_loss_weights[route_id]
                * self._branch_factor(
                    route_id, global_samples, active_branches
                )
            )
            computed[name] = {
                key: value * branch_weight
                for key, value in branch_losses.items()
            }

        if not template_keys:
            raise RuntimeError("No expert received samples in this batch")

        for name in self.route_names:
            branch_losses = computed.get(name)
            for key in template_keys:
                losses[f"{name}_{key}"] = (
                    branch_losses.get(key, zero)
                    if branch_losses is not None else zero
                )
        return losses
