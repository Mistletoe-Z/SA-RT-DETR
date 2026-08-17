"""Single-card SA-router refinement ranked by soft-routing fit."""

import datetime
import json
import time

import torch

from ..misc import dist_utils
from ._solver import BaseSolver
from .det_engine import compute_soft_sa_metrics, train_one_epoch


class RouterRefineSolver(BaseSolver):
    """Train SA routing only and retain a full compatible model checkpoint."""

    def _evaluate_router(self, module):
        module.eval()
        records = []
        with torch.no_grad():
            for images, targets in self.val_dataloader:
                images = images.to(self.device)
                targets = [
                    {key: value.to(self.device) for key, value in target.items()}
                    for target in targets
                ]
                outputs = module(images)
                for target, probabilities in zip(targets, outputs["sa_probs"]):
                    records.append((
                        int(target["image_id"].item()),
                        target["sa_soft_label"].detach().cpu().tolist(),
                        probabilities.detach().cpu().tolist(),
                    ))
        num_routes = len(records[0][1]) if records else 0
        stats = compute_soft_sa_metrics(records, num_routes=num_routes)
        if not stats:
            raise RuntimeError("Router validation returned no samples")
        recalls = stats["sa_soft_recall"]
        target = stats["sa_target_mass_ratio"]
        predicted = stats["sa_pred_route_ratio"]
        gaps = [
            predicted[index] - target[index] for index in range(num_routes)
        ]
        total = stats["sa_num_images"]
        expected_counts = [value * total for value in target]
        actual_counts = [value * total for value in predicted]
        actual_vs_expected_pct = [
            100.0 * actual / expected if expected > 0 else float("nan")
            for actual, expected in zip(actual_counts, expected_counts)
        ]
        stats.update({
            "sa_macro_soft_recall": sum(recalls) / len(recalls),
            "sa_route_mass_gap": gaps,
            "sa_route_mass_l1": sum(abs(gap) for gap in gaps) / len(gaps),
            # A hard-route calibration diagnostic only. The selection objective
            # remains per-image soft KL, not these aggregate counts.
            "sa_route_expected_count": expected_counts,
            "sa_route_actual_count": actual_counts,
            "sa_route_actual_vs_expected_pct": actual_vs_expected_pct,
        })
        return stats

    @staticmethod
    def _write_summary(path, epoch, train_stats, stats):
        recalls = stats["sa_soft_recall"]
        lines = [
            f"Epoch: {epoch}",
            f"Train Loss: {train_stats.get('loss', float('nan')):.6f} | "
            f"LR: {train_stats.get('lr', float('nan')):.8f}",
            "SA soft fit: "
            f"CE={stats['sa_soft_ce']:.6f}, KL={stats['sa_soft_kl']:.6f}, "
            f"L1={stats['sa_soft_l1']:.6f}",
            "SA soft recall [FSC,X,L,M]: "
            f"values={recalls}, Macro={stats['sa_macro_soft_recall']:.6f}",
            "SA hard-route calibration: "
            f"expected_count={stats['sa_route_expected_count']}, "
            f"actual_count={stats['sa_route_actual_count']}, "
            f"actual_vs_expected_pct={stats['sa_route_actual_vs_expected_pct']}",
            "SA route mass: "
            f"target={stats['sa_target_mass_ratio']}, "
            f"predicted={stats['sa_pred_route_ratio']}, "
            f"gap={stats['sa_route_mass_gap']}, "
            f"mean_abs_gap={stats['sa_route_mass_l1']:.6f}",
            "SA hard diagnostics: "
            f"valid_rate={stats['sa_valid_route_rate']:.6f}, "
            f"dominant_agreement={stats['sa_dominant_route_agreement']:.6f}",
            "Selection: "
            f"eligible={stats['selection_eligible']}, "
            f"saved_best={stats['selection_saved_best']}",
            "",
        ]
        with path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines))

    def fit(self):
        self.train()
        args = self.cfg
        if dist_utils.get_world_size() != 1:
            raise RuntimeError("Router refinement is intentionally single-card only")
        print("Start isolated SA-router refinement")
        print("Router best: minimise validation soft KL (the full per-image "
              "SA probability distribution against its soft target)")
        best = {"epoch": -1, "sa_soft_kl": None}
        started = time.time()
        for epoch in range(self.last_epoch + 1, args.epoches):
            self.train_dataloader.set_epoch(epoch)
            train_stats = train_one_epoch(
                self.model, self.criterion, self.train_dataloader,
                self.optimizer, self.device, epoch, max_norm=args.clip_max_norm,
                print_freq=args.print_freq, ema=self.ema, scaler=self.scaler,
                lr_warmup_scheduler=self.lr_warmup_scheduler, writer=self.writer,
            )
            if self.lr_warmup_scheduler is None or self.lr_warmup_scheduler.finished():
                self.lr_scheduler.step()
            self.last_epoch += 1
            if self.output_dir:
                paths = [self.output_dir / "last.pth"]
                if (epoch + 1) % args.checkpoint_freq == 0:
                    paths.append(self.output_dir / f"checkpoint{epoch:04}.pth")
                for path in paths:
                    dist_utils.save_on_master(self.state_dict(), path)
            module = self.ema.module if self.ema else self.model
            stats = self._evaluate_router(module)
            # Soft KL is the single routing objective: it directly measures
            # the full predicted X/L/M distribution against each image's
            # instance-ratio soft label. No hard-route recall gate is applied.
            eligible = True
            saved_best = (
                best["sa_soft_kl"] is None
                or stats["sa_soft_kl"] < best["sa_soft_kl"]
            )
            if saved_best:
                best = {
                    "epoch": epoch, "sa_soft_kl": stats["sa_soft_kl"],
                    "sa_soft_recall": stats["sa_soft_recall"],
                    "sa_macro_soft_recall": stats["sa_macro_soft_recall"],
                }
                if self.output_dir:
                    dist_utils.save_on_master(self.state_dict(), self.output_dir / "best.pth")
            stats.update({
                "selection_eligible": eligible,
                "selection_saved_best": saved_best,
                "selection_metric": "sa_soft_kl",
            })
            print("best_stat:", best)
            log_stats = {
                **{f"train_{key}": value for key, value in train_stats.items()},
                **{f"test_{key}": value for key, value in stats.items()},
                "epoch": epoch,
            }
            if self.output_dir and dist_utils.is_main_process():
                with (self.output_dir / "log.txt").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(log_stats) + "\n")
                self._write_summary(self.output_dir / "train.log", epoch, train_stats, stats)
        print("Training time", datetime.timedelta(seconds=int(time.time() - started)))

    def val(self):
        self.eval()
        return self._evaluate_router(self.ema.module if self.ema else self.model)
