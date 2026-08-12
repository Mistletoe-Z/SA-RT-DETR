import unittest

import torch
import torch.nn as nn

from src.zoo.rtdetr.sa_expert_m_output_distill_rtdetr import SAExpertMOutputDistillRTDETR
from src.zoo.rtdetr.sa_expert_m_output_distill_criterion import SAExpertMOutputDistillCriterion


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))
    def forward(self, images):
        return [images * self.weight for _ in range(3)]

class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))

class Encoder(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(float(value)))
    def forward(self, features):
        return [feature * self.weight for feature in features]

class Decoder(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(float(value)))
    def forward(self, features, targets=None):
        batch = features[0].shape[0]
        logits = torch.zeros(batch, 2, 3, device=features[0].device)
        logits[..., 1] = self.weight
        boxes = torch.tensor([0.5, 0.5, 0.4, 0.4], device=features[0].device)
        return {"pred_logits": logits, "pred_boxes": boxes.view(1, 1, 4).repeat(batch, 2, 1)}

class Matcher:
    def __call__(self, outputs, targets):
        device = outputs["pred_logits"].device
        return {"indices": [(torch.arange(len(t["labels"]), device=device),
                             torch.arange(len(t["labels"]), device=device)) for t in targets]}

class DetectionCriterion(nn.Module):
    alpha, gamma = 0.75, 2.0
    def __init__(self):
        super().__init__()
        self.matcher = Matcher()
    def forward(self, outputs, targets, **kwargs):
        return {"loss_vfl": outputs["pred_logits"].sum() * 0.0}

class OutputDistillTest(unittest.TestCase):
    def test_l_is_frozen_and_correct_teacher_supervises_m(self):
        model = SAExpertMOutputDistillRTDETR(
            Backbone(), Router(), Encoder(1), Decoder(0),
            Encoder(2), Decoder(6), Encoder(3), Decoder(1)).train()
        trainable = [name for name, p in model.named_parameters() if p.requires_grad]
        self.assertTrue(all(name.startswith("experts.m.") for name in trainable))
        self.assertFalse(model.experts["l"].training)
        targets = [{"labels": torch.tensor([1]),
                    "boxes": torch.tensor([[0.5, 0.5, 0.4, 0.4]])}]
        losses = SAExpertMOutputDistillCriterion(
            DetectionCriterion(), macro_classification_weight=0.0)(model(torch.ones(1, 3, 2, 2), targets), targets)
        self.assertGreater(losses["m_loss_output_class_distill"].item(), 0.0)
        sum(losses.values()).backward()
        self.assertIsNotNone(model.experts["m"].decoder.weight.grad)
        self.assertIsNone(model.experts["l"].decoder.weight.grad)
        self.assertIsNone(model.backbone.weight.grad)

if __name__ == "__main__":
    unittest.main()
