import unittest

import torch
import torch.nn as nn

from src.zoo.rtdetr.sa_rtdetr import SARoutedRTDETR
from src.zoo.rtdetr.sa_router import SARouter
from src.zoo.rtdetr.sa_rtdetr_criterion import SARoutedRTDETRCriterion
from src.zoo.rtdetr.o2_rotated_decoder import ForegroundDetachedAuxLinear

from src.solver.det_engine import (
    compute_branch_detection_metrics,
    compute_competition_detection_metrics,
    compute_sa_metrics,
    compute_soft_sa_metrics,
    match_fixed_threshold_detections,
)
from src.core.yaml_utils import load_config
from src.solver.det_solver import _constrained_best_decision

LEGACY_GROUPS_31 = {
    "aircraft": list(range(15)),
    "ship": list(range(15, 25)),
    "vehicle": list(range(25, 31)),
}

class FakeBackbone(nn.Module):
    def forward(self, images):
        batch = images.shape[0]
        return [
            images.new_zeros(batch, 512, 8, 8),
            images.new_zeros(batch, 1024, 4, 4),
            images.new_zeros(batch, 2048, 2, 2),
        ]


class FakeEncoder(nn.Module):
    def forward(self, features):
        return features


class FakeDecoder(nn.Module):
    def __init__(self, marker):
        super().__init__()
        self.marker = marker

    def forward(self, features, targets=None):
        batch = features[0].shape[0]
        return {
            "pred_logits": features[0].new_full((batch, 5, 31), self.marker),
            "pred_boxes": features[0].new_full((batch, 5, 4), self.marker),
        }


class FixedRouter(nn.Module):
    def __init__(self, routes):
        super().__init__()
        self.register_buffer("routes", torch.tensor(routes))

    def forward(self, features):
        batch = features.shape[0]
        routes = self.routes[:batch].to(features.device)
        logits = torch.nn.functional.one_hot(routes, 3).to(features.dtype) * 10
        return {
            "logits": logits,
            "probs": logits.softmax(1),
            "route_ids": routes,
        }


def build_fake_model(router):
    return SARoutedRTDETR(
        FakeBackbone(),
        router,
        FakeEncoder(), FakeDecoder(0.0),
        FakeEncoder(), FakeDecoder(1.0),
        FakeEncoder(), FakeDecoder(2.0),
    )


class SARouterTest(unittest.TestCase):
    def test_shape_and_probability(self):
        router = SARouter(in_channels=2048, num_routes=3)
        output = router(torch.randn(2, 2048, 3, 3), return_pixel_probs=True)
        self.assertEqual(output["logits"].shape, (2, 3))
        self.assertEqual(output["pixel_probs"].shape, (2, 3, 3, 3))
        self.assertTrue(torch.allclose(output["probs"].sum(1), torch.ones(2)))


    def test_sa_metrics_deduplicate_images(self):
        metrics = compute_sa_metrics([
            (1, 0, 0),
            (2, 0, 1),
            (3, 1, 1),
            (4, 2, 0),
            (4, 2, 0),
        ])
        self.assertAlmostEqual(metrics["sa_accuracy"], 0.5)
        self.assertEqual(metrics["sa_recall"], [0.5, 1.0, 0.0])
        self.assertEqual(metrics["sa_confusion_matrix"], [
            [1, 1, 0],
            [0, 1, 0],
            [1, 0, 0],
        ])
        self.assertEqual(metrics["sa_num_images"], 4)

    def test_soft_sa_metrics_measure_distribution_and_valid_route(self):
        metrics = compute_soft_sa_metrics([
            (1, [1.0, 0.0, 0.0], [0.8, 0.1, 0.1]),
            (2, [0.0, 0.25, 0.75], [0.6, 0.3, 0.1]),
            (2, [0.0, 0.25, 0.75], [0.6, 0.3, 0.1]),
        ])
        self.assertAlmostEqual(metrics["sa_valid_route_rate"], 0.5)
        self.assertAlmostEqual(metrics["sa_dominant_route_agreement"], 0.5)
        self.assertEqual(metrics["sa_num_images"], 2)
        for actual, expected in zip(
            metrics["sa_target_mass_ratio"], [0.5, 0.125, 0.375]
        ):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(metrics["sa_pred_route_ratio"], [1.0, 0.0, 0.0])
        self.assertEqual(metrics["sa_soft_recall"], [1.0, 0.0, 0.0])




class ConfigIsolationTest(unittest.TestCase):
    def test_separately_loaded_stages_do_not_leak_sampler(self):
        root = "configs/rtdetrv2/sa_v2/"
        stage2 = load_config(root + "stage2_oracle_experts.yml")
        stage1 = load_config(root + "stage1_soft_router.yml")
        self.assertEqual(
            stage2["train_dataloader"]["sampler"]["type"],
            "SARouteBalancedSampler",
        )
        self.assertNotIn("sampler", stage1["train_dataloader"])

class ZeroDetectionCriterion(nn.Module):
    def forward(self, outputs, targets, **kwargs):
        return {"loss_bbox": outputs["pred_boxes"].sum() * 0.0}


class EmptyDistillationMatcher:
    def __call__(self, outputs, targets):
        assert all(len(target["labels"]) == 0 for target in targets)
        empty = torch.empty(0, dtype=torch.long)
        return {"indices": [(empty, empty) for _ in targets]}


class DistillationFiniteQueryTest(unittest.TestCase):
    def test_nonfinite_teacher_box_is_filtered_before_matching(self):
        detection = ZeroDetectionCriterion()
        detection.matcher = EmptyDistillationMatcher()
        criterion = SARoutedRTDETRCriterion(
            detection,
            x_detection_criterion=detection,
            x_distillation_weight=0.5,
        )
        student = {
            "pred_logits": torch.zeros(1, 2, 32, requires_grad=True),
            "pred_boxes": torch.zeros(1, 2, 4, requires_grad=True),
            "pred_rboxes": torch.zeros(1, 2, 5, requires_grad=True),
        }
        teacher = {
            "pred_logits": torch.full((1, 2, 25), 10.0),
            "pred_boxes": torch.full((1, 2, 4), float("nan")),
        }
        losses = criterion._x_set_distillation_loss(student, teacher)
        self.assertTrue(all(torch.isfinite(loss) for loss in losses.values()))
        self.assertEqual(sum(losses.values()).item(), 0.0)


class FSCDetachedAuxiliaryTest(unittest.TestCase):
    def test_auxiliary_rows_do_not_update_query_features(self):
        source = nn.Linear(4, 6)
        layer = ForegroundDetachedAuxLinear(source, foreground_num_classes=3)
        features = torch.randn(2, 4, requires_grad=True)
        output = layer(features)
        output[:, 3:].sum().backward()
        self.assertEqual(torch.count_nonzero(features.grad).item(), 0)
        self.assertGreater(torch.count_nonzero(layer.weight.grad[3:]).item(), 0)
        self.assertEqual(torch.count_nonzero(layer.weight.grad[:3]).item(), 0)


class SoftCriterionTest(unittest.TestCase):
    def test_soft_cross_entropy(self):
        criterion = SARoutedRTDETRCriterion(
            ZeroDetectionCriterion(), sa_target_mode="soft",
            detection_loss_weight=0.0,
        )
        logits = torch.tensor([[0.0, 0.0, 0.0]])
        targets = [{"sa_soft_label": torch.tensor([0.2, 0.3, 0.5])}]
        loss = criterion({"sa_logits": logits}, targets)["loss_sa"]
        self.assertAlmostEqual(loss.item(), torch.log(torch.tensor(3.0)).item())


class ConstrainedBestDecisionTest(unittest.TestCase):
    @staticmethod
    def _stats(recall, fdr, f1):
        return {
            "det_competition_recall": recall,
            "det_competition_fdr": fdr,
            "det_competition_f1": f1,
        }

    def test_ineligible_epoch_never_improves(self):
        eligible, improved, best = _constrained_best_decision(
            self._stats(0.81, 0.19, 0.9),
            {"epoch": -1},
            0.82,
            0.20,
        )
        self.assertFalse(eligible)
        self.assertFalse(improved)
        self.assertEqual(best, {"epoch": -1})

    def test_eligible_epoch_improves_by_macro_f1_only(self):
        eligible, improved, best = _constrained_best_decision(
            self._stats(0.85, 0.18, 0.8),
            {"epoch": -1},
            0.82,
            0.20,
        )
        self.assertTrue(eligible)
        self.assertTrue(improved)
        self.assertAlmostEqual(best["det_competition_f1"], 0.8)

        eligible, improved, unchanged = _constrained_best_decision(
            self._stats(0.90, 0.10, 0.79),
            best,
            0.82,
            0.20,
        )
        self.assertTrue(eligible)
        self.assertFalse(improved)
        self.assertIs(unchanged, best)

class FixedThresholdDetectionMetricsTest(unittest.TestCase):
    @staticmethod
    def _target(box, label=1, route=0):
        return {
            "image_id": torch.tensor([1]),
            "sa_label": torch.tensor(route),
            "orig_size": torch.tensor([640, 640]),
            "boxes": torch.tensor([box], dtype=torch.float32),
            "labels": torch.tensor([label]),
        }

    def test_score_and_iou_thresholds_are_inclusive(self):
        target = self._target([0.0, 0.0, 2.0, 2.0])
        result = {
            "boxes": torch.tensor([
                [0.0, 0.0, 1.0, 2.0],
                [0.0, 0.0, 2.0, 2.0],
            ]),
            "labels": torch.tensor([1, 1]),
            "scores": torch.tensor([0.5, 0.49]),
        }
        record = match_fixed_threshold_detections(
            result,
            target,
            (640, 640),
            score_threshold=0.5,
            iou_threshold=0.5,
            num_classes=31,
        )
        self.assertEqual(record[2:5], (1, 0, 0))
        self.assertAlmostEqual(record[5], 0.5)

    def test_wrong_class_and_duplicate_prediction_are_false_alarms(self):
        target = self._target([100.0, 100.0, 200.0, 200.0])
        result = {
            "boxes": torch.tensor([
                [100.0, 100.0, 200.0, 200.0],
                [100.0, 100.0, 200.0, 200.0],
                [100.0, 100.0, 200.0, 200.0],
            ]),
            "labels": torch.tensor([1, 1, 2]),
            "scores": torch.tensor([0.9, 0.8, 0.7]),
        }
        record = match_fixed_threshold_detections(
            result,
            target,
            (640, 640),
            num_classes=31,
        )
        self.assertEqual(record[2:5], (1, 2, 0))

    def test_original_image_coordinate_scaling(self):
        target = self._target([100.0, 100.0, 200.0, 200.0])
        target["orig_size"] = torch.tensor([1280, 1280])
        result = {
            "boxes": torch.tensor([[200.0, 200.0, 400.0, 400.0]]),
            "labels": torch.tensor([1]),
            "scores": torch.tensor([0.9]),
        }
        record = match_fixed_threshold_detections(
            result,
            target,
            (640, 640),
            num_classes=31,
        )
        self.assertEqual(record[2:5], (1, 0, 0))
        self.assertAlmostEqual(record[5], 1.0)

    def test_branch_macro_metrics_do_not_expose_raw_counts(self):
        metrics = compute_branch_detection_metrics([
            (1, 0, 1, 1, 0, 0.8),
            (2, 1, 1, 0, 1, 0.6),
            (3, 2, 0, 1, 1, 0.0),
        ])
        self.assertAlmostEqual(metrics["det_x_precision"], 0.5)
        self.assertAlmostEqual(metrics["det_x_recall"], 1.0)
        self.assertAlmostEqual(metrics["det_l_recall"], 0.5)
        self.assertAlmostEqual(metrics["det_m_fdr"], 1.0)
        self.assertAlmostEqual(metrics["det_macro_recall"], 0.5)
        self.assertAlmostEqual(metrics["det_macro_fdr"], 0.5)
        self.assertAlmostEqual(metrics["det_macro_f1"], 4.0 / 9.0)
        self.assertFalse(any(
            key.endswith(("_tp", "_fp", "_fn")) for key in metrics
        ))

    def test_competition_metrics_use_equal_major_group_weight(self):
        class_counts = []
        class_counts.extend([(1, 0, 0)] * 15)
        class_counts.extend([(1, 1, 1)] * 10)
        class_counts.extend([(0, 1, 1)] * 6)
        metrics = compute_competition_detection_metrics([
            (1, 0, 25, 16, 16, 0.0, tuple(class_counts)),
        ], 31, LEGACY_GROUPS_31)
        self.assertAlmostEqual(metrics["det_aircraft_recall"], 1.0)
        self.assertAlmostEqual(metrics["det_ship_recall"], 0.5)
        self.assertAlmostEqual(metrics["det_vehicle_recall"], 0.0)
        self.assertAlmostEqual(metrics["det_competition_recall"], 0.5)
        self.assertAlmostEqual(metrics["det_competition_fdr"], 0.5)
        self.assertAlmostEqual(metrics["det_competition_f1"], 0.5)
        self.assertEqual(len(metrics["det_class_recall"]), 31)
        self.assertNotAlmostEqual(
            metrics["det_competition_recall"],
            sum(metrics["det_class_recall"]) / 31,
        )

    def test_competition_f1_uses_overall_precision_and_recall(self):
        class_counts = []
        class_counts.extend([(1, 0, 1)] * 15)
        class_counts.extend([(1, 1, 0)] * 10)
        class_counts.extend([(1, 3, 0)] * 6)
        metrics = compute_competition_detection_metrics([
            (1, 0, 31, 28, 15, 0.0, tuple(class_counts)),
        ], 31, LEGACY_GROUPS_31)
        precision = (1.0 + 0.5 + 0.25) / 3
        recall = (0.5 + 1.0 + 1.0) / 3
        expected_f1 = 2 * precision * recall / (precision + recall)
        self.assertAlmostEqual(
            metrics["det_competition_precision"], precision
        )
        self.assertAlmostEqual(metrics["det_competition_recall"], recall)
        self.assertAlmostEqual(metrics["det_competition_f1"], expected_f1)

class RoutedModelTest(unittest.TestCase):
    def test_eval_scatter_preserves_batch_order(self):
        model = build_fake_model(FixedRouter([2, 0, 1, 2])).eval()
        output = model(torch.randn(4, 3, 32, 32))
        markers = output["pred_boxes"][:, 0, 0]
        self.assertTrue(torch.equal(markers, torch.tensor([2.0, 0.0, 1.0, 2.0])))

    def test_training_uses_oracle_routes(self):
        model = build_fake_model(FixedRouter([2, 2, 2])).train()
        targets = [
            {"sa_label": torch.tensor(0)},
            {"sa_label": torch.tensor(1)},
            {"sa_label": torch.tensor(2)},
        ]
        output = model(torch.randn(3, 3, 32, 32), targets)
        self.assertEqual(set(output["expert_outputs"]), {"x", "l", "m"})
        self.assertTrue(torch.equal(output["route_ids"], torch.tensor([0, 1, 2])))

    def test_soft_sample_routes_respect_one_hot_soft_targets(self):
        model = build_fake_model(FixedRouter([2, 2, 2])).train()
        model.training_route_mode = "soft_sample"
        targets = [
            {"sa_soft_label": torch.tensor([1.0, 0.0, 0.0])},
            {"sa_soft_label": torch.tensor([0.0, 1.0, 0.0])},
            {"sa_soft_label": torch.tensor([0.0, 0.0, 1.0])},
        ]
        output = model(torch.randn(3, 3, 32, 32), targets)
        self.assertTrue(torch.equal(output["route_ids"], torch.tensor([0, 1, 2])))

    def test_mixed_probability_one_uses_predicted_routes(self):
        model = build_fake_model(FixedRouter([2, 0, 1])).train()
        model.training_route_mode = "mixed"
        model.predicted_route_probability = 1.0
        targets = [
            {"sa_soft_label": torch.tensor([1.0, 0.0, 0.0])},
            {"sa_soft_label": torch.tensor([0.0, 1.0, 0.0])},
            {"sa_soft_label": torch.tensor([0.0, 0.0, 1.0])},
        ]
        output = model(torch.randn(3, 3, 32, 32), targets)
        self.assertTrue(torch.equal(output["route_ids"], torch.tensor([2, 0, 1])))


if __name__ == "__main__":
    unittest.main()
