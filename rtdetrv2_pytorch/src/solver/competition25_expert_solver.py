"""Support-aware checkpoint selection for fixed competition experts."""

import datetime
import json
import time

from ..misc import dist_utils
from ._solver import BaseSolver
from .det_engine import evaluate, train_one_epoch


def _vector(value):
    while (
        isinstance(value, (list, tuple))
        and len(value) == 1
        and isinstance(value[0], (list, tuple))
    ):
        value = value[0]
    return [float(item) for item in value]


def active_group_metrics(test_stats, competition_groups):
    """Macro-average represented fine classes, then represented groups."""
    per_class = {
        name: _vector(test_stats[f"det_class_{name}"])
        for name in ("precision", "recall", "fdr", "f1", "tp", "fp", "fn")
    }
    support = [
        int(tp + fn)
        for tp, fn in zip(per_class["tp"], per_class["fn"])
    ]
    output = {}
    active_groups = []
    for group_name, configured_ids in competition_groups.items():
        active_ids = [
            int(class_id) for class_id in configured_ids
            if support[int(class_id)] > 0
        ]
        if not active_ids:
            continue
        values = {
            name: sum(per_class[name][class_id] for class_id in active_ids)
            / len(active_ids)
            for name in ("precision", "recall", "fdr", "f1")
        }
        active_groups.append((str(group_name), values))
        output[f"det_active_{group_name}_class_ids"] = active_ids
        for name, value in values.items():
            output[f"det_active_{group_name}_{name}"] = value

    if not active_groups:
        raise ValueError("Validation bucket contains no represented group")
    for name in ("precision", "recall", "fdr", "f1"):
        output[f"det_active_overall_{name}"] = sum(
            values[name] for _, values in active_groups
        ) / len(active_groups)
    absent_ids = [index for index, count in enumerate(support) if count == 0]
    output["det_absent_class_ids"] = absent_ids
    output["det_absent_class_fp"] = int(sum(
        per_class["fp"][class_id] for class_id in absent_ids
    ))
    output["det_active_group_names"] = [name for name, _ in active_groups]
    return output


class Competition25ExpertSolver(BaseSolver):
    """Train one fixed expert and rank it by bucket-active overall F1."""

    @property
    def selection_groups(self):
        return self.cfg.selection_competition_groups or self.cfg.competition_groups

    def _evaluate(self, module):
        stats, evaluator = evaluate(
            module,
            self.criterion,
            self.postprocessor,
            self.val_dataloader,
            self.evaluator,
            self.device,
            selection_score_threshold=self.cfg.selection_score_threshold,
            selection_iou_threshold=self.cfg.selection_iou_threshold,
            num_detection_classes=len(self.cfg.detection_class_names),
            detection_class_names=self.cfg.detection_class_names,
            competition_groups=self.cfg.competition_groups,
        )
        stats.update(active_group_metrics(stats, self.selection_groups))
        return stats, evaluator

    @staticmethod
    def _better(candidate, best, min_delta):
        current = float(candidate["det_active_overall_f1"])
        previous = float(best["det_active_overall_f1"])
        if current > previous + min_delta:
            return True
        if abs(current - previous) <= min_delta:
            current_fp = int(candidate["det_absent_class_fp"])
            previous_fp = int(best["det_absent_class_fp"])
            if current_fp != previous_fp:
                return current_fp < previous_fp
            return float(candidate["det_active_overall_recall"]) > float(
                best["det_active_overall_recall"]
            ) + min_delta
        return False

    @staticmethod
    def _compact(stats, epoch):
        return {
            "epoch": int(epoch),
            "det_active_overall_precision": float(
                stats["det_active_overall_precision"]
            ),
            "det_active_overall_recall": float(
                stats["det_active_overall_recall"]
            ),
            "det_active_overall_fdr": float(
                stats["det_active_overall_fdr"]
            ),
            "det_active_overall_f1": float(stats["det_active_overall_f1"]),
            "det_absent_class_fp": int(stats["det_absent_class_fp"]),
        }

    @staticmethod
    def _aircraft_compact(stats, epoch):
        return {
            "epoch": int(epoch),
            "f1": float(stats["det_active_aircraft_f1"]),
            "recall": float(stats["det_active_aircraft_recall"]),
        }

    @staticmethod
    def _better_aircraft(candidate, best, min_delta):
        current = float(candidate["det_active_aircraft_f1"])
        if current > float(best["f1"]) + min_delta:
            return True
        if abs(current - float(best["f1"])) <= min_delta:
            return float(candidate["det_active_aircraft_recall"]) > (
                float(best["recall"]) + min_delta
            )
        return False

    @staticmethod
    def _write_selection_state(path, baseline_absent_fp, best, best_aircraft):
        payload = {
            "baseline_absent_fp": int(baseline_absent_fp),
            "best": best,
            "best_aircraft": best_aircraft,
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(path)

    def _summary(self, path, epoch, train_stats, stats, eligible, saved_best):
        lines = [
            f"Epoch: {epoch}",
            (
                f"Train Loss: {train_stats.get('loss', float('nan')):.6f} | "
                f"LR: {train_stats.get('lr', float('nan')):.8f}"
            ),
            (
                "Fixed expert threshold: "
                f"score={stats['selection_score_threshold']:.3f}, "
                f"IoU={stats['selection_iou_threshold']:.3f}"
            ),
        ]
        for group_name in stats["det_active_group_names"]:
            lines.append(
                f"Val Active {group_name.title()}: "
                f"classes={stats[f'det_active_{group_name}_class_ids']}, "
                f"P={stats[f'det_active_{group_name}_precision']:.6f}, "
                f"R={stats[f'det_active_{group_name}_recall']:.6f}, "
                f"FDR={stats[f'det_active_{group_name}_fdr']:.6f}, "
                f"F1={stats[f'det_active_{group_name}_f1']:.6f}"
            )
        lines.extend([
            (
                "Val Bin-Active Overall: "
                f"P={stats['det_active_overall_precision']:.6f}, "
                f"R={stats['det_active_overall_recall']:.6f}, "
                f"FDR={stats['det_active_overall_fdr']:.6f}, "
                f"F1={stats['det_active_overall_f1']:.6f}"
            ),
            (
                f"Absent classes={stats['det_absent_class_ids']}, "
                f"FP={stats['det_absent_class_fp']}"
            ),
            (
                "Val Micro (diagnostic): "
                f"P={stats['det_micro_precision']:.6f}, "
                f"R={stats['det_micro_recall']:.6f}, "
                f"FDR={stats['det_micro_fdr']:.6f}, "
                f"F1={stats['det_micro_f1']:.6f}"
            ),
            f"Selection: eligible={eligible}, saved_best={saved_best}",
            "",
        ])
        with path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines))

    def fit(self):
        print("Start competition25 fixed-expert adaptation")
        self.train()
        args = self.cfg
        if dist_utils.get_world_size() != 1:
            raise RuntimeError("Fixed-expert adaptation must use one process")

        n_parameters = sum(
            parameter.numel() for parameter in self.model.parameters()
            if parameter.requires_grad
        )
        min_delta = float(args.yaml_cfg.get("selection_min_delta", 1e-6))
        max_absent_increase = int(
            args.yaml_cfg.get("selection_max_absent_fp_increase", 2)
        )
        min_epochs = int(args.yaml_cfg.get("selection_min_epochs", args.epoches))
        patience = int(args.yaml_cfg.get("selection_patience", args.epoches))
        print(f"number of trainable parameters: {n_parameters}")
        selection_state_path = (
            self.output_dir / "selection_state.json"
            if self.output_dir else None
        )
        resumed_selection = bool(
            self.last_epoch >= 0
            and selection_state_path is not None
            and selection_state_path.is_file()
        )
        print("Evaluating current checkpoint before adaptation/resume")
        module = self.ema.module if self.ema else self.model
        baseline_stats, _ = self._evaluate(module)
        if resumed_selection:
            saved_state = json.loads(
                selection_state_path.read_text(encoding="utf-8")
            )
            baseline_absent_fp = int(saved_state["baseline_absent_fp"])
            best_stat = saved_state["best"]
            best_aircraft_stat = saved_state["best_aircraft"]
            last_improved_epoch = int(best_stat["epoch"])
            print(
                "Resuming with preserved global selections: "
                f"overall_epoch={best_stat['epoch']}, "
                f"aircraft_epoch={best_aircraft_stat['epoch']}"
            )
        else:
            baseline_absent_fp = int(baseline_stats["det_absent_class_fp"])
            best_stat = self._compact(baseline_stats, -1)
            best_aircraft_stat = self._aircraft_compact(baseline_stats, -1)
            last_improved_epoch = -1
        if self.output_dir and not resumed_selection:
            dist_utils.save_on_master(
                self.state_dict(), self.output_dir / "best.pth"
            )
            dist_utils.save_on_master(
                self.state_dict(), self.output_dir / "best_aircraft.pth"
            )
            self._write_selection_state(
                selection_state_path,
                baseline_absent_fp,
                best_stat,
                best_aircraft_stat,
            )
            self._summary(
                self.output_dir / "train.log", -1, {}, baseline_stats,
                True, True,
            )
        print(f"baseline_stat: {best_stat}")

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
            if (
                self.lr_warmup_scheduler is None
                or self.lr_warmup_scheduler.finished()
            ):
                self.lr_scheduler.step()
            self.last_epoch += 1
            if self.output_dir:
                paths = [self.output_dir / "last.pth"]
                if (epoch + 1) % args.checkpoint_freq == 0:
                    paths.append(self.output_dir / f"checkpoint{epoch:04}.pth")
                for path in paths:
                    dist_utils.save_on_master(self.state_dict(), path)

            module = self.ema.module if self.ema else self.model
            stats, coco_evaluator = self._evaluate(module)
            eligible = int(stats["det_absent_class_fp"]) <= (
                baseline_absent_fp + max_absent_increase
            )
            saved_best = eligible and self._better(stats, best_stat, min_delta)
            saved_aircraft = eligible and self._better_aircraft(
                stats, best_aircraft_stat, min_delta
            )
            if saved_best:
                best_stat = self._compact(stats, epoch)
                last_improved_epoch = epoch
                if self.output_dir:
                    dist_utils.save_on_master(
                        self.state_dict(), self.output_dir / "best.pth"
                    )
            if saved_aircraft:
                best_aircraft_stat = self._aircraft_compact(stats, epoch)
                if self.output_dir:
                    dist_utils.save_on_master(
                        self.state_dict(), self.output_dir / "best_aircraft.pth"
                    )
            if self.output_dir and (saved_best or saved_aircraft):
                self._write_selection_state(
                    selection_state_path,
                    baseline_absent_fp,
                    best_stat,
                    best_aircraft_stat,
                )
            stats["selection_eligible"] = eligible
            stats["selection_saved_best"] = saved_best
            stats["selection_saved_best_aircraft"] = saved_aircraft
            stats["selection_metric"] = "det_active_overall_f1"
            print(f"best_stat: {best_stat}")
            log_stats = {
                **{f"train_{key}": value for key, value in train_stats.items()},
                **{f"test_{key}": value for key, value in stats.items()},
                "epoch": epoch,
                "n_parameters": n_parameters,
            }
            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / "log.txt").open(
                    "a", encoding="utf-8"
                ) as handle:
                    handle.write(json.dumps(log_stats) + "\n")
                self._summary(
                    self.output_dir / "train.log", epoch, train_stats,
                    stats, eligible, saved_best,
                )
                if coco_evaluator is not None and "bbox" in coco_evaluator.coco_eval:
                    (self.output_dir / "eval").mkdir(exist_ok=True)
                    import torch
                    torch.save(
                        coco_evaluator.coco_eval["bbox"].eval,
                        self.output_dir / "eval" / "latest.pth",
                    )
            completed = epoch + 1
            if (
                completed >= min_epochs
                and epoch - last_improved_epoch >= patience
            ):
                print(
                    f"Early stopping at epoch {epoch}: no eligible active-F1 "
                    f"improvement for {patience} epochs"
                )
                break

        elapsed = datetime.timedelta(seconds=int(time.time() - start_time))
        print(f"Training time {elapsed}")

    def val(self):
        self.eval()
        module = self.ema.module if self.ema else self.model
        stats, _ = self._evaluate(module)
        print(json.dumps(active_group_metrics(
            stats, self.selection_groups
        ), indent=2))
        return stats
