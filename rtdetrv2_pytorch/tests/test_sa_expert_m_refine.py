import unittest

import torch
import torch.nn as nn

from src.solver.m_expert_refine_solver import present_class_macro_metrics
from src.zoo.rtdetr.sa_expert_m_refine_criterion import (
    SAExpertMRefineCriterion,
)
from src.zoo.rtdetr.sa_expert_m_refine_rtdetr import SAExpertMRefineRTDETR


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))

    def forward(self, images):
        return [images * self.weight for _ in range(3)]


class FakeRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))


class FakeEncoder(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(scale)))

    def forward(self, features):
        return [feature * self.scale for feature in features]


class FakeDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))

    def forward(self, features, targets=None):
        batch = features[0].shape[0]
        return {
            "pred_logits": self.weight * torch.ones(batch, 2, 3),
            "pred_boxes": self.weight * torch.ones(batch, 2, 4),
        }


class FakeMatcher:
    def __call__(self, outputs, targets):
        device = outputs["pred_logits"].device
        return {"indices": [
            (
                torch.arange(len(target["labels"]), device=device),
                torch.arange(len(target["labels"]), device=device),
            )
            for target in targets
        ]}


class FakeDetectionCriterion(nn.Module):
    alpha = 0.75
    gamma = 2.0

    def __init__(self):
        super().__init__()
        self.matcher = FakeMatcher()

    def forward(self, outputs, targets, **kwargs):
        return {"loss_vfl": outputs["pred_logits"].sum() * 0.0}


class MRefineTest(unittest.TestCase):
    def _model(self):
        return SAExpertMRefineRTDETR(
            FakeBackbone(), FakeRouter(),
            FakeEncoder(1), FakeDecoder(),
            FakeEncoder(2), FakeDecoder(),
            FakeEncoder(3), FakeDecoder(),
        )

    def test_only_m_is_trainable(self):
        model = self._model().train()
        trainable = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        self.assertTrue(trainable)
        self.assertTrue(all(name.startswith("experts.m.") for name in trainable))
        self.assertFalse(model.backbone.training)
        self.assertFalse(model.experts["l"].training)

    def test_teacher_is_detached_and_m_receives_gradient(self):
        model = self._model().train()
        targets = [{
            "labels": torch.tensor([1]),
            "boxes": torch.ones(1, 4),
        }]
        outputs = model(torch.ones(1, 3, 2, 2), targets)
        criterion = SAExpertMRefineCriterion(FakeDetectionCriterion())
        losses = criterion(outputs, targets)
        sum(losses.values()).backward()
        self.assertIsNotNone(model.experts["m"].encoder.scale.grad)
        self.assertIsNone(model.experts["l"].encoder.scale.grad)
        self.assertIsNone(model.backbone.weight.grad)

    def test_present_class_macro_ignores_absent_classes(self):
        metrics = present_class_macro_metrics({
            "det_class_precision": [0.5, 0.0, 1.0],
            "det_class_recall": [1.0, 0.0, 0.5],
            "det_class_fdr": [0.5, 0.0, 0.0],
        }, [0, 2])
        self.assertAlmostEqual(metrics["det_present_macro_precision"], 0.75)
        self.assertAlmostEqual(metrics["det_present_macro_recall"], 0.75)
        self.assertAlmostEqual(metrics["det_present_macro_fdr"], 0.25)
        self.assertAlmostEqual(metrics["det_present_macro_f1"], 0.75)


if __name__ == "__main__":
    unittest.main()
