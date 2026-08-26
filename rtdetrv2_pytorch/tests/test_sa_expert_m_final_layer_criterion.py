import unittest

import torch
import torch.nn as nn

from src.zoo.rtdetr.sa_expert_m_final_layer_criterion import (
    SAExpertMFinalLayerCriterion,
)


class Matcher:
    def __call__(self, outputs, targets):
        device = outputs["pred_logits"].device
        return {"indices": [(
            torch.tensor([0], device=device),
            torch.tensor([0], device=device),
        ) for _ in targets]}


class DetectionCriterion(nn.Module):
    def __init__(self):
        super().__init__()
        self.matcher = Matcher()

    def forward(self, outputs, targets, **kwargs):
        zero = outputs["pred_logits"].sum() * 0.0
        return {
            "loss_vfl": zero + 1.0,
            "loss_vfl_aux_0": zero + 2.0,
            "loss_vfl_aux_1": zero + 4.0,
            "loss_vfl_dn_0": zero + 8.0,
            "loss_vfl_dn_5": zero + 16.0,
        }


class FinalLayerCriterionTest(unittest.TestCase):
    def test_scales_auxiliary_losses_and_aligns_correct_bin3_query(self):
        first_logits = torch.tensor([[[0.0, 6.0, 0.0]]])
        first_boxes = torch.tensor([[[0.5, 0.5, 0.4, 0.4]]])
        final_logits = torch.zeros(1, 1, 3, requires_grad=True)
        final_boxes = torch.tensor(
            [[[0.55, 0.5, 0.4, 0.4]]], requires_grad=True
        )
        predictions = {
            "pred_logits": final_logits,
            "pred_boxes": final_boxes,
            "aux_outputs": [{
                "pred_logits": first_logits,
                "pred_boxes": first_boxes,
            }],
        }
        outputs = {"expert_outputs": {"m": {
            "indices": torch.tensor([0]), "outputs": predictions,
        }}}
        targets = [{
            "labels": torch.tensor([1]),
            "boxes": torch.tensor([[0.5, 0.5, 0.4, 0.4]]),
            "sa_valid_mask": torch.tensor([False, False, True]),
        }]
        losses = SAExpertMFinalLayerCriterion(
            DetectionCriterion()
        )(outputs, targets)
        self.assertEqual(losses["m_loss_vfl_aux_0"].item(), 2.0)
        self.assertEqual(losses["m_loss_vfl_aux_1"].item(), 1.0)
        self.assertEqual(losses["m_loss_vfl_dn_0"].item(), 2.0)
        self.assertEqual(losses["m_loss_vfl_dn_5"].item(), 16.0)
        self.assertGreater(
            losses["m_loss_layer_consistency_class"].item(), 0.0
        )
        sum(losses.values()).backward()
        self.assertIsNotNone(final_logits.grad)
        self.assertIsNotNone(final_boxes.grad)

    def test_empty_consistency_is_finite_with_large_fp16_logits(self):
        logits = torch.full((1, 300, 25), 100.0, dtype=torch.float16,
                            requires_grad=True)
        boxes = torch.full((1, 300, 4), 0.5, dtype=torch.float16,
                           requires_grad=True)
        predictions = {
            "pred_logits": logits,
            "pred_boxes": boxes,
            "aux_outputs": [{
                "pred_logits": logits.detach(),
                "pred_boxes": boxes.detach(),
            }],
        }
        outputs = {"expert_outputs": {"m": {
            "indices": torch.tensor([0]), "outputs": predictions,
        }}}
        targets = [{
            "labels": torch.tensor([1]),
            "boxes": torch.tensor([[0.5, 0.5, 0.4, 0.4]]),
            "sa_valid_mask": torch.tensor([False, True, False]),
        }]
        losses = SAExpertMFinalLayerCriterion(
            DetectionCriterion()
        )(outputs, targets)
        consistency = [
            value for name, value in losses.items()
            if "consistency" in name
        ]
        self.assertTrue(all(torch.isfinite(value) for value in consistency))


if __name__ == "__main__":
    unittest.main()
