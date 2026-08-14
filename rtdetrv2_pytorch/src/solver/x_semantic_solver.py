"""Official-aligned solver for the controlled X semantic-head experiment."""
import datetime
import json
import math
import time
from collections import defaultdict

import torch
from torchvision.ops import box_iou

from ..misc import dist_utils
from ._solver import BaseSolver
from .det_engine import evaluate, train_one_epoch

FOCUS_DEFAULT = (7, 21, 22, 29)


def _cxcywh_to_xyxy(boxes):
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack((cx-w/2, cy-h/2, cx+w/2, cy+h/2), -1)


def _iou_threshold(class_id):
    return 0.35 if 25 <= int(class_id) <= 30 else 0.50


def _finite_dict(values):
    return all(math.isfinite(float(value)) for value in values.values())


class XSemanticSolver(BaseSolver):
    def _module(self):
        return self.ema.module if self.ema else self.model

    @staticmethod
    def _decoder(module):
        module = dist_utils.de_parallel(module)
        return module.experts["x"].decoder

    def _evaluate(self, module):
        return evaluate(
            module, self.criterion, self.postprocessor, self.val_dataloader,
            self.evaluator, self.device,
            selection_score_threshold=self.cfg.selection_score_threshold,
            selection_iou_threshold=self.cfg.selection_iou_threshold,
            num_detection_classes=(
                len(self.cfg.detection_class_names)
                if self.cfg.detection_class_names else None
            ),
            detection_class_names=self.cfg.detection_class_names,
            competition_groups=self.cfg.competition_groups,
        )

    @staticmethod
    def _official(test_stats):
        class_precision = [float(v) for v in test_stats["det_class_precision"]]
        class_recall = [float(v) for v in test_stats["det_class_recall"]]
        class_fdr = [float(v) for v in test_stats["det_class_fdr"]]
        values = {
            "global_macro_precision": sum(class_precision) / len(class_precision),
            "global_macro_recall": sum(class_recall) / len(class_recall),
            "global_macro_fdr": sum(class_fdr) / len(class_fdr),
            "plane_macro_precision": float(test_stats["det_aircraft_precision"]),
            "plane_macro_recall": float(test_stats["det_aircraft_recall"]),
            "plane_macro_fdr": float(test_stats["det_aircraft_fdr"]),
            "ship_macro_precision": float(test_stats["det_ship_precision"]),
            "ship_macro_recall": float(test_stats["det_ship_recall"]),
            "vehicle_macro_precision": float(test_stats["det_vehicle_precision"]),
            "vehicle_macro_recall": float(test_stats["det_vehicle_recall"]),
        }
        values["j_official"] = sum([
            values["global_macro_recall"], values["global_macro_precision"],
            values["plane_macro_recall"], values["plane_macro_precision"],
            values["ship_macro_recall"], values["ship_macro_precision"],
            values["vehicle_macro_recall"], values["vehicle_macro_precision"],
        ]) / 8.0
        return values

    def _set_gate_override(self, module, value):
        decoder = self._decoder(module)
        if decoder.semantic_classifier_enabled:
            decoder.semantic_gate_override = value

    def _validate_optimizer_partition(self):
        module = dist_utils.de_parallel(self.model)
        names = {id(p): n for n, p in module.named_parameters() if p.requires_grad}
        counts = defaultdict(int)
        group_names = {}
        for group in self.optimizer.param_groups:
            group_name = group.get("name", "default")
            group_names[group_name] = []
            for parameter in group["params"]:
                if id(parameter) in names:
                    counts[id(parameter)] += 1
                    group_names[group_name].append(names[id(parameter)])
        bad = [names[pid] for pid, count in counts.items() if count != 1]
        if bad or len(counts) != len(names):
            raise RuntimeError(f"Optimizer partition is not one-to-one: {bad}")
        forbidden = [name for name in names.values() if not name.startswith("experts.x.")]
        if forbidden:
            raise RuntimeError(f"Non-X trainable parameters found: {forbidden}")
        semantic = [name for name in names.values() if "dec_semantic_proj" in name or "semantic_gate" in name]
        decoder = self._decoder(module)
        if decoder.semantic_classifier_enabled and not semantic:
            raise RuntimeError("Semantic classifier enabled but semantic parameters are absent")
        print("Validated optimizer partition:")
        for group_name, members in group_names.items():
            print(f"  {group_name}: {len(members)} tensors")
        print(f"  trainable tensors={len(names)}, semantic tensors={len(semantic)}")

    def _geometry_pass(self, module, fixed=None):
        module.eval()
        focus = tuple(int(v) for v in (self.cfg.semantic_focus_class_ids or FOCUS_DEFAULT))
        geometry = set() if fixed is None else fixed
        totals = {class_id: {"n": 0, "correct": 0, "margin": 0.0} for class_id in focus}
        matching = defaultdict(lambda: {"same": 0, "total": 0, "iou_sum": 0.0, "iou_n": 0})
        with torch.no_grad():
            for images, targets in self.val_dataloader:
                images = images.to(self.device)
                targets = [{k: v.to(self.device) for k, v in target.items()} for target in targets]
                decoder = self._decoder(module)
                decoder_loop_was_training = decoder.decoder.training
                if decoder.semantic_classifier_enabled:
                    decoder.decoder.train(True)
                outputs = module(images)
                decoder.decoder.train(decoder_loop_was_training)
                if decoder.semantic_classifier_enabled:
                    layer_indices = sorted(decoder.semantic_last_base_logits)
                    layer_outputs = [{"pred_logits": decoder.semantic_last_fused_logits[layer], "pred_boxes": decoder.semantic_last_bboxes[offset]} for offset, layer in enumerate(layer_indices)]
                    normalized_targets = []
                    scale_xyxy = images.new_tensor([images.shape[-1], images.shape[-2], images.shape[-1], images.shape[-2]])
                    for target in targets:
                        xyxy = target["boxes"] / scale_xyxy
                        normalized_targets.append({"labels": target["labels"], "boxes": torch.stack(((xyxy[:,0]+xyxy[:,2])/2, (xyxy[:,1]+xyxy[:,3])/2, xyxy[:,2]-xyxy[:,0], xyxy[:,3]-xyxy[:,1]), -1)})
                    matcher = self.criterion.detection_criterion.matcher
                    for layer_index, fused_output in zip(layer_indices, layer_outputs):
                        base_output = {"pred_logits": decoder.semantic_last_base_logits[layer_index], "pred_boxes": fused_output["pred_boxes"]}
                        base_indices = matcher(base_output, normalized_targets)["indices"]
                        fused_indices = matcher({"pred_logits": fused_output["pred_logits"], "pred_boxes": fused_output["pred_boxes"]}, normalized_targets)["indices"]
                        bucket = matching[layer_index]
                        for batch_index, ((bq,bg),(fq,fg)) in enumerate(zip(base_indices,fused_indices)):
                            base_pairs=set(zip(bq.tolist(),bg.tolist())); fused_pairs=set(zip(fq.tolist(),fg.tolist())); bucket["same"] += len(base_pairs & fused_pairs); bucket["total"] += len(base_pairs | fused_pairs)
                            if len(fq):
                                pred_xyxy=_cxcywh_to_xyxy(fused_output["pred_boxes"][batch_index,fq]); gt_xyxy=_cxcywh_to_xyxy(normalized_targets[batch_index]["boxes"][fg]); bucket["iou_sum"] += float(box_iou(pred_xyxy,gt_xyxy).diag().sum()); bucket["iou_n"] += len(fq)
                pred_boxes = _cxcywh_to_xyxy(outputs["pred_boxes"])
                scores = outputs["pred_logits"].sigmoid()
                scale = images.new_tensor([images.shape[-1], images.shape[-2], images.shape[-1], images.shape[-2]])
                for batch_index, target in enumerate(targets):
                    gt_boxes = target["boxes"] / scale
                    labels = target["labels"]
                    ious = box_iou(gt_boxes, pred_boxes[batch_index])
                    image_id = int(target["image_id"].item())
                    for gt_index, label_tensor in enumerate(labels):
                        label = int(label_tensor)
                        if label not in totals:
                            continue
                        qualified = ious[gt_index] >= _iou_threshold(label)
                        key = f"{image_id}:{gt_index}"
                        if fixed is None:
                            if bool(qualified.any()):
                                geometry.add(key)
                            else:
                                continue
                        elif key not in geometry:
                            continue
                        totals[label]["n"] += 1
                        if not bool(qualified.any()):
                            totals[label]["margin"] += -1.0
                            continue
                        candidate_scores = scores[batch_index][qualified]
                        correct_score = float(candidate_scores[:, label].max())
                        wrong = candidate_scores.clone()
                        wrong[:, label] = -1.0
                        wrong_score = float(wrong.max())
                        totals[label]["correct"] += int(correct_score >= wrong_score)
                        totals[label]["margin"] += correct_score - wrong_score
        per_class = {}
        for class_id, item in totals.items():
            n = item["n"]
            per_class[str(class_id)] = {
                "n": n,
                "accuracy": item["correct"] / n if n else 0.0,
                "margin": item["margin"] / n if n else 0.0,
            }
        present = [value for value in per_class.values() if value["n"]]
        score = sum(value["accuracy"] for value in present) / len(present) if present else 0.0
        margin = sum(value["margin"] for value in present) / len(present) if present else 0.0
        matching_report = {str(layer): {"assignment_jaccard": item["same"] / item["total"] if item["total"] else 1.0, "matched_mean_iou": item["iou_sum"] / item["iou_n"] if item["iou_n"] else 0.0} for layer, item in sorted(matching.items())}
        return geometry, {"j_semantic": score, "mean_margin": margin, "per_class": per_class, "matching": matching_report}

    def _eligible(self, current, baseline):
        cfg = self.cfg
        return (
            _finite_dict(current)
            and current["global_macro_fdr"] <= baseline["global_macro_fdr"] + cfg.selection_global_fdr_tolerance
            and current["plane_macro_recall"] >= baseline["plane_macro_recall"] - cfg.selection_plane_recall_tolerance
            and current["plane_macro_fdr"] <= baseline["plane_macro_fdr"] + cfg.selection_plane_fdr_tolerance
        )

    @staticmethod
    def _better(current, best, epoch):
        if best is None:
            return True
        key = (current["j_official"], current["global_macro_recall"],
               (current["ship_macro_recall"] + current["vehicle_macro_recall"]) / 2,
               -current["global_macro_fdr"], -epoch)
        old = (best["j_official"], best["global_macro_recall"],
               (best["ship_macro_recall"] + best["vehicle_macro_recall"]) / 2,
               -best["global_macro_fdr"], -best["epoch"])
        return key > old

    def fit(self):
        print("Start official-aligned X semantic/control training")
        self.train()
        if dist_utils.get_world_size() != 1:
            raise RuntimeError("X semantic experiment is single-card only")
        self._validate_optimizer_partition()
        args = self.cfg
        module = self._module()

        baseline_path = self.output_dir / "baseline_metrics.json"
        geometry_path = self.output_dir / "baseline_fixed_geometry.json"
        if args.resume and baseline_path.is_file() and geometry_path.is_file():
            baseline_payload = json.loads(baseline_path.read_text())
            baseline = baseline_payload["official"]
            baseline_diag = baseline_payload["semantic"]
            fixed_geometry = set(json.loads(geometry_path.read_text()))
            print("Reused immutable baseline and fixed geometry for resume")
        else:
            self._set_gate_override(module, 0.0)
            baseline_stats, _ = self._evaluate(module)
            baseline = self._official(baseline_stats)
            fixed_geometry, baseline_diag = self._geometry_pass(module)
            self._set_gate_override(module, None)
            if self.output_dir and dist_utils.is_main_process():
                baseline_path.write_text(
                    json.dumps({"official": baseline, "semantic": baseline_diag,
                                "fixed_geometry_count": len(fixed_geometry)}, indent=2) + "\n"
                )
                geometry_path.write_text(
                    json.dumps(sorted(fixed_geometry), indent=2) + "\n"
                )
        print("Baseline official:", baseline)
        print("Baseline fixed-geometry semantic:", baseline_diag)

        best = None
        best_diag = None
        selection_path = self.output_dir / "best_selection.json"
        if args.resume and selection_path.is_file():
            previous = json.loads(selection_path.read_text())
            best = previous.get("best_official")
            best_diag = previous.get("best_semantic_diag")
            print("Reused historical best selection for resume")
        instability = {"gate": 0, "residual": 0, "plane": 0}
        start_time = time.time()
        for epoch in range(self.last_epoch + 1, args.epoches):
            self.train_dataloader.set_epoch(epoch)
            train_stats = train_one_epoch(
                self.model, self.criterion, self.train_dataloader,
                self.optimizer, self.device, epoch,
                max_norm=args.clip_max_norm, print_freq=args.print_freq,
                ema=self.ema, scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer,
            )
            decoder = self._decoder(self.model)
            semantic_runtime = dict(decoder.semantic_diagnostics)
            grad_norms = {
                name: float(parameter.grad.float().norm())
                for name, parameter in dist_utils.de_parallel(self.model).named_parameters()
                if parameter.grad is not None and ("dec_semantic_proj" in name or "semantic_gate" in name)
            }
            if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                self.lr_scheduler.step()
            self.last_epoch += 1
            if self.output_dir:
                paths = [self.output_dir / "last.pth"]
                if (epoch + 1) % args.checkpoint_freq == 0:
                    paths.append(self.output_dir / f"checkpoint{epoch:04}.pth")
                for path in paths:
                    dist_utils.save_on_master(self.state_dict(), path)

            module = self._module()
            test_stats, coco_evaluator = self._evaluate(module)
            official = self._official(test_stats)
            gates = self._decoder(module).semantic_gate_values()
            runtime_values = list(semantic_runtime.values())
            finite_runtime = all(item.get("finite", False) for item in runtime_values)
            finite_gradients = all(math.isfinite(value) for value in grad_norms.values())
            if not _finite_dict(official) or not finite_runtime or not finite_gradients:
                raise FloatingPointError("NaN/Inf found in semantic training diagnostics")
            gate_saturated = gates is not None and bool((gates >= args.yaml_cfg.get("semantic_gate_stop", 0.495)).all())
            residual_excess = bool(runtime_values) and max(item["residual_base_norm_ratio"] for item in runtime_values) > args.yaml_cfg.get("semantic_residual_ratio_stop", 1.0)
            plane_bad = (
                official["plane_macro_recall"]
                < baseline["plane_macro_recall"]
                - args.yaml_cfg.get("semantic_plane_recall_stop_tolerance", 0.02)
                or official["plane_macro_fdr"]
                > baseline["plane_macro_fdr"]
                + args.yaml_cfg.get("semantic_plane_fdr_stop_tolerance", 0.02)
            )
            for key, bad in (("gate", gate_saturated), ("residual", residual_excess), ("plane", plane_bad)):
                instability[key] = instability[key] + 1 if bad else 0
            patience = int(args.yaml_cfg.get("semantic_instability_patience", 3))
            if any(value >= patience for value in instability.values()):
                raise RuntimeError(f"Semantic instability persisted for {patience} epochs: {instability}")
            eligible = self._eligible(official, baseline)
            saved_official = eligible and self._better(official, best, epoch)
            if saved_official:
                best = {**official, "epoch": epoch}
                if self.output_dir:
                    dist_utils.save_on_master(self.state_dict(), self.output_dir / "best_official.pth")
                    dist_utils.save_on_master(self.state_dict(), self.output_dir / "best.pth")
            _, diagnostic = self._geometry_pass(module, fixed_geometry)
            saved_diag = (
                best_diag is None
                or (diagnostic["j_semantic"], diagnostic["mean_margin"])
                > (best_diag["j_semantic"], best_diag["mean_margin"])
            )
            if saved_diag:
                best_diag = {**diagnostic, "epoch": epoch}
                if self.output_dir:
                    dist_utils.save_on_master(self.state_dict(), self.output_dir / "best_semantic_diag.pth")
            selection = {"epoch": epoch, "eligible": eligible,
                         "saved_best_official": saved_official,
                         "saved_best_semantic_diag": saved_diag,
                         "official": official, "semantic": diagnostic,
                         "best_official": best, "best_semantic_diag": best_diag}
            log_stats = {**{f"train_{k}": v for k, v in train_stats.items()},
                         **{f"test_{k}": v for k, v in test_stats.items()},
                         **official, "semantic_diagnostic": diagnostic,
                         "semantic_runtime": semantic_runtime,
                         "semantic_gradient_norms": grad_norms,
                         "semantic_instability": dict(instability),
                         "selection_eligible": eligible, "epoch": epoch}
            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / "log.txt").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(log_stats) + "\n")
                (self.output_dir / "best_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
                with (self.output_dir / "train.log").open("a", encoding="utf-8") as handle:
                    gates = self._decoder(module).semantic_gate_values()
                    gate_text = "disabled" if gates is None else ",".join(f"{float(v):.6f}" for v in gates)
                    handle.write(
                        f"Epoch: {epoch}\nTrain Loss: {train_stats.get('loss', float('nan')):.6f}\n"
                        f"J_official={official['j_official']:.6f} eligible={eligible} saved={saved_official}\n"
                        f"Global Macro R={official['global_macro_recall']:.6f} FDR={official['global_macro_fdr']:.6f}\n"
                        f"Plane Macro R={official['plane_macro_recall']:.6f} FDR={official['plane_macro_fdr']:.6f}\n"
                        f"J_semantic={diagnostic['j_semantic']:.6f} margin={diagnostic['mean_margin']:.6f} saved_diag={saved_diag}\n"
                        f"Semantic gates={gate_text}\n\n"
                    )
                if coco_evaluator is not None and "bbox" in coco_evaluator.coco_eval:
                    (self.output_dir / "eval").mkdir(exist_ok=True)
                    torch.save(coco_evaluator.coco_eval["bbox"].eval,
                               self.output_dir / "eval" / "latest.pth")
            print("selection", selection)
        print("Training time", datetime.timedelta(seconds=int(time.time()-start_time)))

    def val(self):
        self.eval()
        stats, _ = self._evaluate(self._module())
        return stats
