"""Single-card M refinement ranked by present-class macro F1."""

import datetime
import json
import time

from ..misc import dist_utils
from ._solver import BaseSolver
from .det_engine import evaluate, train_one_epoch


def _vector(value):
    while isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(
        value[0], (list, tuple)
    ):
        value = value[0]
    return [float(item) for item in value]


def present_class_macro_metrics(test_stats, present_class_ids):
    """Equal-weight metrics over fine classes represented by validation GT."""
    if not present_class_ids:
        raise ValueError("Validation set has no represented detection classes")
    precision_values = _vector(test_stats["det_class_precision"])
    recall_values = _vector(test_stats["det_class_recall"])
    fdr_values = _vector(test_stats["det_class_fdr"])
    precision = sum(precision_values[index] for index in present_class_ids) / len(
        present_class_ids
    )
    recall = sum(recall_values[index] for index in present_class_ids) / len(
        present_class_ids
    )
    fdr = sum(fdr_values[index] for index in present_class_ids) / len(
        present_class_ids
    )
    f1 = 0.0 if precision + recall == 0 else (
        2.0 * precision * recall / (precision + recall)
    )
    return {
        "det_present_macro_precision": precision,
        "det_present_macro_recall": recall,
        "det_present_macro_fdr": fdr,
        "det_present_macro_f1": f1,
        "det_present_class_ids": list(present_class_ids),
    }


class MExpertRefineSolver(BaseSolver):
    """Refine only M; require macro FDR compliance before saving best."""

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

    def _present_class_ids(self):
        dataset = self.val_dataloader.dataset
        coco = getattr(dataset, "coco", None)
        if coco is None:
            raise RuntimeError("M refinement validation dataset has no COCO API")
        return sorted({
            int(annotation["category_id"])
            for annotation in coco.dataset.get("annotations", [])
        })

    @staticmethod
    def _summary(path, epoch, train_stats, test_stats, eligible, saved_best):
        text = [
            f"Epoch: {epoch}",
            (
                f"Train Loss: {train_stats.get('loss', float('nan')):.6f} | "
                f"LR: {train_stats.get('lr', float('nan')):.8f}"
            ),
            (
                "Fixed M deployment metric: "
                f"score={test_stats['selection_score_threshold']:.3f}, "
                f"IoU={test_stats['selection_iou_threshold']:.3f}"
            ),
            (
                "Val Present-Class Macro: "
                f"Precision={test_stats['det_present_macro_precision']:.6f}, "
                f"Recall={test_stats['det_present_macro_recall']:.6f}, "
                f"FDR={test_stats['det_present_macro_fdr']:.6f}, "
                f"F1={test_stats['det_present_macro_f1']:.6f}"
            ),
            (
                "Val Micro (diagnostic): "
                f"Precision={test_stats['det_micro_precision']:.6f}, "
                f"Recall={test_stats['det_micro_recall']:.6f}, "
                f"FDR={test_stats['det_micro_fdr']:.6f}, "
                f"F1={test_stats['det_micro_f1']:.6f}"
            ),
            f"Selection: eligible={eligible}, saved_best={saved_best}",
            "",
        ]
        with path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(text))

    def fit(self):
        print("Start frozen-backbone M-expert refinement")
        self.train()
        args = self.cfg
        if dist_utils.get_world_size() != 1:
            raise RuntimeError("M refinement is intentionally single-card only")

        n_parameters = sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if parameter.requires_grad
        )
        present_class_ids = self._present_class_ids()
        max_macro_fdr = float(
            args.yaml_cfg.get("refine_max_macro_fdr", 0.20)
        )
        print(f"number of trainable parameters: {n_parameters}")
        print(f"present validation class ids: {present_class_ids}")
        print(
            "Checkpoint selection: present-class macro F1 with "
            f"macro FDR <= {max_macro_fdr} "
            f"(score={args.selection_score_threshold}, "
            f"IoU={args.selection_iou_threshold})"
        )

        best_stat = {"epoch": -1, "det_present_macro_f1": None}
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
            test_stats.update(
                present_class_macro_metrics(test_stats, present_class_ids)
            )
            current = float(test_stats["det_present_macro_f1"])
            eligible = (
                float(test_stats["det_present_macro_fdr"])
                <= max_macro_fdr
            )
            saved_best = eligible and (
                best_stat["det_present_macro_f1"] is None
                or current > best_stat["det_present_macro_f1"]
            )
            if saved_best:
                best_stat = {
                    "epoch": epoch,
                    "det_present_macro_f1": current,
                    "det_present_macro_recall": float(
                        test_stats["det_present_macro_recall"]
                    ),
                    "det_present_macro_fdr": float(
                        test_stats["det_present_macro_fdr"]
                    ),
                }
                if self.output_dir:
                    dist_utils.save_on_master(
                        self.state_dict(), self.output_dir / "best.pth"
                    )
            test_stats["selection_eligible"] = eligible
            test_stats["selection_saved_best"] = saved_best
            test_stats["selection_metric"] = "det_present_macro_f1"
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
                    self.output_dir / "train.log", epoch, train_stats,
                    test_stats, eligible, saved_best,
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
        test_stats, _ = self._evaluate(module)
        test_stats.update(
            present_class_macro_metrics(test_stats, self._present_class_ids())
        )
        return test_stats
