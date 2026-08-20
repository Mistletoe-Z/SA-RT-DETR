"""Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import time
import json
import datetime

import torch

from ..misc import dist_utils, profiler_utils

from ._solver import BaseSolver
from .det_engine import train_one_epoch, evaluate


def _metric_scalar(value):
    while isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("Cannot select an empty metric")
        value = value[0]
    return float(value)


def _write_metric(writer, name, value, epoch):
    if value is None:
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _write_metric(writer, f"{name}_{index}", item, epoch)
    else:
        writer.add_scalar(name, value, epoch)



def _constrained_best_decision(
    test_stats,
    best_stat,
    min_competition_recall,
    max_competition_fdr,
):
    required = {
        "det_competition_recall",
        "det_competition_fdr",
        "det_competition_f1",
    }
    missing = required.difference(test_stats)
    if missing:
        raise KeyError(
            "Missing constrained-selection metrics: "
            f"{sorted(missing)}"
        )
    eligible = (
        test_stats["det_competition_recall"] >= min_competition_recall
        and test_stats["det_competition_fdr"] <= max_competition_fdr
    )
    current = float(test_stats["det_competition_f1"])
    previous = best_stat.get("det_competition_f1")
    improved = eligible and (
        previous is None or current > previous
    )
    if not improved:
        return eligible, False, best_stat

    return eligible, True, {
        "epoch": None,
        "det_competition_f1": current,
        "det_competition_recall": float(
            test_stats["det_competition_recall"]
        ),
        "det_competition_fdr": float(test_stats["det_competition_fdr"]),
        "sa_valid_route_rate": float(
            test_stats.get("sa_valid_route_rate", float("nan"))
        ),
        "sa_dominant_route_agreement": float(
            test_stats.get(
                "sa_dominant_route_agreement", float("nan")
            )
        ),
    }

def _append_epoch_summary(path, epoch, train_stats, test_stats):
    lines = [
        f"Epoch: {epoch}",
        (
            f"Train Loss: {train_stats.get('loss', float('nan')):.6f} | "
            f"LR: {train_stats.get('lr', float('nan')):.8f}"
        ),
    ]
    if "selection_score_threshold" in test_stats:
        lines.append(
            "Deployment threshold: "
            f"score={test_stats['selection_score_threshold']:.3f}, "
            f"IoU={test_stats['selection_iou_threshold']:.3f}"
        )
        for route in ("x", "l", "m"):
            lines.append(
                f"Val {route.upper()}: "
                f"Precision={test_stats[f'det_{route}_precision']:.6f}, "
                f"Recall={test_stats[f'det_{route}_recall']:.6f}, "
                f"FDR={test_stats[f'det_{route}_fdr']:.6f}, "
                f"F1={test_stats[f'det_{route}_f1']:.6f}, "
                f"mIoU={test_stats[f'det_{route}_miou']:.6f}"
            )
        lines.append(
            "Val Route Macro (diagnostic): "
            f"Precision={test_stats['det_macro_precision']:.6f}, "
            f"Recall={test_stats['det_macro_recall']:.6f}, "
            f"FDR={test_stats['det_macro_fdr']:.6f}, "
            f"F1={test_stats['det_macro_f1']:.6f}, "
            f"mIoU={test_stats['det_macro_miou']:.6f}"
        )
        for group in _competition_group_names(test_stats):
            lines.append(
                f"Val Competition {group.title()}: "
                f"Precision={test_stats[f'det_{group}_precision']:.6f}, "
                f"Recall={test_stats[f'det_{group}_recall']:.6f}, "
                f"FDR={test_stats[f'det_{group}_fdr']:.6f}, "
                f"F1={test_stats[f'det_{group}_f1']:.6f}"
            )
        lines.extend([
            (
                "Val Competition Overall: "
                f"Precision={test_stats['det_competition_precision']:.6f}, "
                f"Recall={test_stats['det_competition_recall']:.6f}, "
                f"FDR={test_stats['det_competition_fdr']:.6f}, "
                f"F1={test_stats['det_competition_f1']:.6f}"
            ),
            (
                "Val Micro (diagnostic): "
                f"Precision={test_stats['det_micro_precision']:.6f}, "
                f"Recall={test_stats['det_micro_recall']:.6f}, "
                f"FDR={test_stats['det_micro_fdr']:.6f}, "
                f"F1={test_stats['det_micro_f1']:.6f}, "
                f"mIoU={test_stats['det_micro_miou']:.6f}"
            ),
            (
                "SA soft routing: "
                f"CE={test_stats.get('sa_soft_ce', float('nan')):.6f}, "
                f"KL={test_stats.get('sa_soft_kl', float('nan')):.6f}, "
                f"L1={test_stats.get('sa_soft_l1', float('nan')):.6f}, "
                f"valid_rate="
                f"{test_stats.get('sa_valid_route_rate', float('nan')):.6f}, "
                f"dominant_agreement="
                f"{test_stats.get('sa_dominant_route_agreement', float('nan')):.6f}"
            ),
            (
                "Selection: "
                f"eligible={test_stats.get('selection_eligible', False)}, "
                f"saved_best={test_stats.get('selection_saved_best', False)}"
            ),
        ])
    elif "sa_soft_ce" in test_stats:
        lines.append(
            "SA soft routing: "
            f"CE={test_stats['sa_soft_ce']:.6f}, "
            f"KL={test_stats['sa_soft_kl']:.6f}, "
            f"L1={test_stats['sa_soft_l1']:.6f}, "
            f"valid_rate={test_stats['sa_valid_route_rate']:.6f}, "
            f"dominant_agreement="
            f"{test_stats['sa_dominant_route_agreement']:.6f}"
        )
        lines.append(
            f"Saved best: {test_stats.get('selection_saved_best', False)}"
        )

    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n\n")


def _validation_log_aliases(test_stats):
    aliases = {}
    for key, value in test_stats.items():
        if key.startswith("det_"):
            aliases[f"val_{key[4:]}"] = value
        elif key.startswith("sa_"):
            aliases[f"val_{key}"] = value
        elif key.startswith("selection_"):
            aliases[key] = value
    return aliases


def _competition_group_names(test_stats):
    excluded = {
        "class", "competition", "macro", "micro", "present",
        "x", "l", "m",
    }
    names = []
    for key in test_stats:
        if not key.startswith("det_") or not key.endswith("_precision"):
            continue
        name = key[len("det_"):-len("_precision")]
        if name not in excluded:
            names.append(name)
    return sorted(set(names))


class DetSolver(BaseSolver):

    def fit(self, ):
        print("Start training")
        self.train()
        args = self.cfg

        n_parameters = sum([
            p.numel() for p in self.model.parameters() if p.requires_grad
        ])
        print(f'number of trainable parameters: {n_parameters}')

        best_stat = {'epoch': -1}

        start_time = time.time()
        start_epcoch = self.last_epoch + 1

        for epoch in range(start_epcoch, args.epoches):

            self.train_dataloader.set_epoch(epoch)
            if dist_utils.is_dist_available_and_initialized():
                self.train_dataloader.sampler.set_epoch(epoch)

            train_stats = train_one_epoch(
                self.model,
                self.criterion,
                self.train_dataloader,
                self.optimizer,
                self.device,
                epoch,
                max_norm=args.clip_max_norm,
                print_freq=args.print_freq,
                ema=self.ema,
                scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler,
                writer=self.writer
            )

            if (
                self.lr_warmup_scheduler is None
                or self.lr_warmup_scheduler.finished()
            ):
                self.lr_scheduler.step()

            self.last_epoch += 1

            if self.output_dir:
                checkpoint_paths = [self.output_dir / 'last.pth']
                if (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(
                        self.output_dir / f'checkpoint{epoch:04}.pth'
                    )
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(
                        self.state_dict(), checkpoint_path
                    )

            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = evaluate(
                module,
                self.criterion,
                self.postprocessor,
                self.val_dataloader,
                self.evaluator,
                self.device,
                selection_score_threshold=(
                    args.selection_score_threshold
                    if args.selection_enabled else None
                ),
                selection_iou_threshold=args.selection_iou_threshold,
                selection_vehicle_iou_threshold=getattr(
                    args, "selection_vehicle_iou_threshold", None
                ),
                selection_vehicle_class_ids=getattr(
                    args, "selection_vehicle_class_ids", ()
                ),
                num_detection_classes=(
                    len(args.detection_class_names)
                    if args.detection_class_names else None
                ),
                detection_class_names=args.detection_class_names,
                competition_groups=args.competition_groups,
            )

            saved_best = False
            if args.selection_enabled:
                eligible, improved, candidate = (
                    _constrained_best_decision(
                        test_stats,
                        best_stat,
                        args.selection_min_competition_recall,
                        args.selection_max_competition_fdr,
                    )
                )
                test_stats.update({
                    "selection_min_competition_recall": float(
                        args.selection_min_competition_recall
                    ),
                    "selection_max_competition_fdr": float(
                        args.selection_max_competition_fdr
                    ),
                    "selection_eligible": bool(eligible),
                })
                if improved:
                    candidate["epoch"] = epoch
                    best_stat = candidate
                    if self.output_dir:
                        dist_utils.save_on_master(
                            self.state_dict(),
                            self.output_dir / "best.pth",
                        )
                    saved_best = True
            elif args.best_metric:
                if args.best_metric not in test_stats:
                    raise KeyError(
                        f"Configured best_metric={args.best_metric!r} is absent "
                        f"from validation stats: {sorted(test_stats)}"
                    )
                current = _metric_scalar(test_stats[args.best_metric])
                previous = best_stat.get(args.best_metric)
                if args.best_mode == 'max':
                    improved = previous is None or current > previous
                elif args.best_mode == 'min':
                    improved = previous is None or current < previous
                else:
                    raise ValueError(
                        f"Unsupported best_mode={args.best_mode!r}"
                    )
                if improved:
                    best_stat = {
                        'epoch': epoch,
                        args.best_metric: current,
                    }
                    if self.output_dir:
                        dist_utils.save_on_master(
                            self.state_dict(),
                            self.output_dir / 'best.pth',
                        )
                    saved_best = True
            else:
                improved = False
                for key in test_stats:
                    current = _metric_scalar(test_stats[key])
                    if key not in best_stat or current > best_stat[key]:
                        best_stat[key] = current
                        best_stat['epoch'] = epoch
                        improved = True
                if improved and self.output_dir:
                    dist_utils.save_on_master(
                        self.state_dict(),
                        self.output_dir / 'best.pth',
                    )
                    saved_best = True

            test_stats["selection_saved_best"] = saved_best
            for key, value in test_stats.items():
                if self.writer and dist_utils.is_main_process():
                    _write_metric(
                        self.writer, f'Test/{key}', value, epoch
                    )

            print(f'best_stat: {best_stat}')

            log_stats = {
                **{
                    f'train_{key}': value
                    for key, value in train_stats.items()
                },
                **{
                    f'test_{key}': value
                    for key, value in test_stats.items()
                },
                **_validation_log_aliases(test_stats),
                'epoch': epoch,
                'n_parameters': n_parameters,
            }

            if self.output_dir and dist_utils.is_main_process():
                with (
                    self.output_dir / "log.txt"
                ).open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(log_stats) + "\n")
                _append_epoch_summary(
                    self.output_dir / "train.log",
                    epoch,
                    train_stats,
                    test_stats,
                )

                if coco_evaluator is not None:
                    (self.output_dir / 'eval').mkdir(exist_ok=True)
                    if "bbox" in coco_evaluator.coco_eval:
                        filenames = ['latest.pth']
                        if epoch % 50 == 0:
                            filenames.append(f'{epoch:03}.pth')
                        for name in filenames:
                            torch.save(
                                coco_evaluator.coco_eval["bbox"].eval,
                                self.output_dir / "eval" / name,
                            )

        total_time = time.time() - start_time
        total_time_str = str(
            datetime.timedelta(seconds=int(total_time))
        )
        print(f'Training time {total_time_str}')

    def val(self, ):
        self.eval()

        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = evaluate(
            module,
            self.criterion,
            self.postprocessor,
            self.val_dataloader,
            self.evaluator,
            self.device,
            selection_score_threshold=(
                self.cfg.selection_score_threshold
                if self.cfg.selection_enabled else None
            ),
            selection_iou_threshold=self.cfg.selection_iou_threshold,
            selection_vehicle_iou_threshold=getattr(
                self.cfg, "selection_vehicle_iou_threshold", None
            ),
            selection_vehicle_class_ids=getattr(
                self.cfg, "selection_vehicle_class_ids", ()
            ),
            num_detection_classes=(
                len(self.cfg.detection_class_names)
                if self.cfg.detection_class_names else None
            ),
            detection_class_names=self.cfg.detection_class_names,
            competition_groups=self.cfg.competition_groups,
        )

        if self.output_dir:
            dist_utils.save_on_master(
                coco_evaluator.coco_eval["bbox"].eval,
                self.output_dir / "eval.pth",
            )

        return test_stats
