"""Solver isolated for X/M expert adaptation.

Unlike det_solver.DetSolver, this solver always ranks checkpoints by fixed
threshold micro F1 and never applies SA-router or competition-wide constraints.
"""

import datetime
import json
import time

from ..misc import dist_utils
from ._solver import BaseSolver
from .det_engine import evaluate, train_one_epoch


def _scalar(value):
    while isinstance(value, (list, tuple)):
        value = value[0]
    return float(value)


class ExpertAdaptSolver(BaseSolver):
    """Single-card solver for a fixed expert and its native validation bucket."""

    def _evaluate(self, module):
        return evaluate(
            module,
            self.criterion,
            self.postprocessor,
            self.val_dataloader,
            self.evaluator,
            self.device,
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
    def _summary(path, epoch, train_stats, test_stats, saved_best):
        text = [
            f"Epoch: {epoch}",
            (
                f"Train Loss: {train_stats.get('loss', float('nan')):.6f} | "
                f"LR: {train_stats.get('lr', float('nan')):.8f}"
            ),
            (
                "Fixed expert deployment metric: "
                f"score={test_stats['selection_score_threshold']:.3f}, "
                f"IoU={test_stats['selection_iou_threshold']:.3f}"
            ),
            (
                "Val Micro: "
                f"Precision={test_stats['det_micro_precision']:.6f}, "
                f"Recall={test_stats['det_micro_recall']:.6f}, "
                f"FDR={test_stats['det_micro_fdr']:.6f}, "
                f"F1={test_stats['det_micro_f1']:.6f}, "
                f"mIoU={test_stats['det_micro_miou']:.6f}"
            ),
            f"Selection: metric=det_micro_f1, saved_best={saved_best}",
            "",
        ]
        with path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(text))

    def fit(self):
        print("Start isolated expert-adaptation training")
        self.train()
        args = self.cfg
        if dist_utils.get_world_size() != 1:
            raise RuntimeError("Expert adaptation is intentionally single-card only")

        n_parameters = sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if parameter.requires_grad
        )
        print(f"number of trainable parameters: {n_parameters}")
        print(
            "Checkpoint selection: fixed-threshold native-bucket micro F1 "
            f"(score={args.selection_score_threshold}, "
            f"IoU={args.selection_iou_threshold})"
        )

        best_stat = {"epoch": -1, "det_micro_f1": None}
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
                checkpoint_paths = [self.output_dir / "last.pth"]
                if (epoch + 1) % args.checkpoint_freq == 0:
                    checkpoint_paths.append(
                        self.output_dir / f"checkpoint{epoch:04}.pth"
                    )
                for checkpoint_path in checkpoint_paths:
                    dist_utils.save_on_master(self.state_dict(), checkpoint_path)

            module = self.ema.module if self.ema else self.model
            test_stats, coco_evaluator = self._evaluate(module)
            current = _scalar(test_stats["det_micro_f1"])
            saved_best = (
                best_stat["det_micro_f1"] is None
                or current > best_stat["det_micro_f1"]
            )
            if saved_best:
                best_stat = {"epoch": epoch, "det_micro_f1": current}
                if self.output_dir:
                    dist_utils.save_on_master(
                        self.state_dict(), self.output_dir / "best.pth"
                    )
            test_stats["selection_saved_best"] = saved_best
            test_stats["selection_metric"] = "det_micro_f1"
            print(f"best_stat: {best_stat}")

            log_stats = {
                **{f"train_{key}": value for key, value in train_stats.items()},
                **{f"test_{key}": value for key, value in test_stats.items()},
                "epoch": epoch,
                "n_parameters": n_parameters,
            }
            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / "log.txt").open(
                    "a", encoding="utf-8"
                ) as handle:
                    handle.write(json.dumps(log_stats) + "\n")
                self._summary(
                    self.output_dir / "train.log",
                    epoch, train_stats, test_stats, saved_best,
                )
                if coco_evaluator is not None and "bbox" in coco_evaluator.coco_eval:
                    (self.output_dir / "eval").mkdir(exist_ok=True)
                    import torch
                    torch.save(
                        coco_evaluator.coco_eval["bbox"].eval,
                        self.output_dir / "eval" / "latest.pth",
                    )

        elapsed = datetime.timedelta(seconds=int(time.time() - start_time))
        print(f"Training time {elapsed}")

    def val(self):
        self.eval()
        module = self.ema.module if self.ema else self.model
        test_stats, coco_evaluator = self._evaluate(module)
        if self.output_dir and coco_evaluator is not None:
            import torch
            dist_utils.save_on_master(
                coco_evaluator.coco_eval["bbox"].eval,
                self.output_dir / "eval.pth",
            )
        return test_stats

