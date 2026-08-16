import unittest

import torch
import torch.nn as nn

from src.zoo.rtdetr.rtdetrv2_decoder import RTDETRTransformerv2
from src.zoo.rtdetr.sa_expert_adapt_criterion import SAExpertAdaptCriterion
from src.zoo.rtdetr.sa_expert_adapt_rtdetr import SAExpertAdaptRTDETR
from src.solver.det_engine import train_one_epoch


class _CaptureDecoder(nn.Module):
    def __init__(self, layers, classes):
        super().__init__()
        self.layers = layers
        self.classes = classes
        self.attn_mask = None

    def forward(self, target, reference_points_unact, memory, spatial_shapes,
                bbox_head, score_head, query_pos_head,
                semantic_score_fn=None, attn_mask=None, memory_mask=None):
        self.attn_mask = (
            None if attn_mask is None else attn_mask.detach().clone()
        )
        batch, queries, _ = target.shape
        boxes = target.new_zeros((self.layers, batch, queries, 4))
        logits = target.new_zeros(
            (self.layers, batch, queries, self.classes)
        )
        return boxes, logits


class _RecordingCriterion(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, outputs, targets, **kwargs):
        self.calls.append([
            (target["labels"].clone(), target["boxes"].clone())
            for target in targets
        ])
        return {"loss_vfl": outputs["pred_logits"].sum() * 0.0 + 1.0}


class _ScalarModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, samples, targets=None):
        return self.weight * samples


class _ScalarCriterion(nn.Module):
    def forward(self, outputs, targets, **kwargs):
        expected = torch.stack([target["value"] for target in targets])
        return {"loss_scalar": ((outputs - expected) ** 2).sum()}


class _TwoBatchLoader:
    def __len__(self):
        return 2

    def __iter__(self):
        yield torch.tensor([1.0]), [{"value": torch.tensor(0.0)}]
        yield torch.tensor([3.0]), [{"value": torch.tensor(0.0)}]


class _TinyModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))


class FSCH2HybridMatchingTest(unittest.TestCase):
    def _decoder(self, enabled):
        decoder = RTDETRTransformerv2(
            num_classes=25,
            hidden_dim=32,
            feat_channels=[16, 32, 64],
            feat_strides=[8, 16, 32],
            nhead=8,
            num_layers=2,
            num_queries=10,
            num_denoising=0,
            eval_spatial_size=[64, 64],
            hybrid_matching_enabled=enabled,
            hybrid_aux_num_queries=12,
        )
        capture = _CaptureDecoder(2, 25)
        decoder.decoder = capture
        return decoder, capture

    def test_query_groups_are_isolated_and_training_only(self):
        model, capture = self._decoder(True)
        feats = [
            torch.rand(1, 16, 8, 8),
            torch.rand(1, 32, 4, 4),
            torch.rand(1, 64, 2, 2),
        ]
        targets = [{
            "labels": torch.tensor([24]),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
        }]
        model.train()
        output = model(feats, targets)
        self.assertEqual(tuple(output["pred_logits"].shape), (1, 10, 25))
        self.assertEqual(
            tuple(output["hybrid_outputs"]["pred_logits"].shape),
            (1, 12, 25),
        )
        self.assertTrue(capture.attn_mask[:10, 10:].all())
        self.assertTrue(capture.attn_mask[10:, :10].all())
        self.assertFalse(capture.attn_mask[:10, :10].any())
        self.assertFalse(capture.attn_mask[10:, 10:].any())

        model.eval()
        output = model(feats)
        self.assertNotIn("hybrid_outputs", output)
        self.assertEqual(tuple(output["pred_logits"].shape), (1, 10, 25))

    def test_fsc_is_k4_and_other_classes_are_k1(self):
        detection = _RecordingCriterion()
        criterion = SAExpertAdaptCriterion(
            detection,
            expert_name="x",
            hybrid_matching_enabled=True,
            hybrid_focus_class_id=24,
            hybrid_focus_repeat=4,
            hybrid_other_repeat=1,
            hybrid_loss_weight=1.0,
        )
        targets = [{
            "labels": torch.tensor([3, 24, 7, 24]),
            "boxes": torch.rand(4, 4),
        }]
        outputs = {
            "expert_outputs": {
                "x": {
                    "indices": torch.tensor([0]),
                    "outputs": {
                        "pred_logits": torch.zeros(1, 10, 25),
                        "pred_boxes": torch.zeros(1, 10, 4),
                        "hybrid_outputs": {
                            "pred_logits": torch.zeros(1, 12, 25),
                            "pred_boxes": torch.zeros(1, 12, 4),
                        },
                    },
                }
            }
        }
        losses = criterion(outputs, targets)
        self.assertEqual(set(losses), {"x_loss_vfl", "x_h2_loss_vfl"})
        repeated_labels = detection.calls[1][0][0]
        self.assertEqual(int((repeated_labels == 24).sum()), 8)
        self.assertEqual(int((repeated_labels == 3).sum()), 1)
        self.assertEqual(int((repeated_labels == 7).sum()), 1)
        self.assertEqual(criterion.hybrid_diagnostics["matched_total"], 10.0)
        self.assertEqual(criterion.hybrid_diagnostics["unique_focus"], 2.0)

    def test_gradient_accumulation_has_one_effective_step(self):
        model = _ScalarModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        train_one_epoch(
            model,
            _ScalarCriterion(),
            _TwoBatchLoader(),
            optimizer,
            torch.device("cpu"),
            epoch=0,
            max_norm=0.0,
            print_freq=10,
            accumulation_steps=2,
        )
        # Averaged gradients: (2 + 18) / 2 = 10, hence 1 - .1*10 = 0.
        self.assertAlmostEqual(float(model.weight), 0.0, places=6)

    def test_backbone_tuning_is_explicit_and_router_stays_frozen(self):
        backbone = _TinyModule()
        router = _TinyModule()
        model = SAExpertAdaptRTDETR(
            backbone, router,
            _TinyModule(), _TinyModule(),
            _TinyModule(), _TinyModule(),
            _TinyModule(), _TinyModule(),
            fixed_expert="x", train_backbone=True,
        )
        model.train()
        self.assertTrue(backbone.weight.requires_grad)
        self.assertTrue(backbone.training)
        self.assertFalse(router.weight.requires_grad)
        self.assertFalse(router.training)


if __name__ == "__main__":
    unittest.main()
