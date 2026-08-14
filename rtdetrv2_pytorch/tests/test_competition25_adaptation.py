import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.data.sa_sampler import SARouteBalancedSampler
from src.zoo.rtdetr.sa_rtdetr import SARoutedRTDETR
from src.zoo.rtdetr.rtdetrv2_decoder import RTDETRTransformerv2
from tools.convert_sa_checkpoint_31_to_comp25 import load_taxonomy, map_rows


ROOT = Path(__file__).resolve().parents[1]
TAXONOMY_PATH = ROOT / "configs/competition/sa_competition25.yml"
EXPECTED_NAMES = [
    "HM", "LQS", "QHS", "MS", "A1_SU-35", "A2_C-130",
    "A3_C-17", "A4_C-5", "A5_F-16", "A6_TU-160", "A7_E-3",
    "A8_B-52", "A9_P-3C", "A10_B-1B", "A11_E-8", "A12_TU-22",
    "A13_F-15", "A14_KC-135", "A15_F-22", "A16_FA-18",
    "A17_TU-95", "A18_KC-10", "A19_SU-34", "A20_SU-24", "FSC",
]


class CompetitionTaxonomyTest(unittest.TestCase):
    def setUp(self):
        self.taxonomy = load_taxonomy(TAXONOMY_PATH)
        self.mapping = {
            int(key): value
            for key, value in self.taxonomy["competition_class_mapping"].items()
        }

    def test_target_order_and_critical_mappings_are_authoritative(self):
        self.assertEqual(self.taxonomy["detection_class_names"], EXPECTED_NAMES)
        self.assertEqual(self.mapping[3]["source_ids"], [16])
        self.assertEqual(self.mapping[3]["strategy"], "copy")
        self.assertEqual(self.mapping[2]["source_ids"], [17, 19])
        self.assertEqual(
            [key for key, value in self.mapping.items()
             if value["strategy"] == "aircraft_centroid"],
            [7, 9, 14, 18, 21],
        )

    def test_row_mapping_preserves_ids_and_separates_new_aircraft(self):
        source = torch.arange(31 * 8, dtype=torch.float32).reshape(31, 8)
        converted = map_rows(source, self.mapping, seed=3407, noise_scale=0.01)
        self.assertEqual(tuple(converted.shape), (25, 8))
        self.assertTrue(torch.equal(converted[3], source[16]))
        self.assertTrue(torch.equal(converted[24], source[30]))
        new_aircraft = converted[[7, 9, 14, 18, 21]]
        self.assertEqual(torch.unique(new_aircraft, dim=0).shape[0], 5)
        repeated = map_rows(source, self.mapping, seed=3407, noise_scale=0.01)
        self.assertTrue(torch.equal(converted, repeated))


class SoftRouteSamplerTest(unittest.TestCase):
    def test_soft_labels_supply_route_balance_buckets(self):
        payload = {
            "images": [
                {"id": 10, "sa_soft_label": [1.0, 0.0, 0.0]},
                {"id": 11, "sa_soft_label": [0.1, 0.8, 0.1]},
                {"id": 12, "sa_soft_label": [0.0, 0.0, 1.0]},
            ],
            "annotations": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            sampler = SARouteBalancedSampler(path, num_samples=6, seed=3407)
            self.assertEqual(list(sampler), [0, 1, 2, 0, 1, 2])


class _ClassHeadDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc_score_head = nn.Linear(4, 25)
        self.dec_score_head = nn.ModuleList([nn.Linear(4, 25)])
        self.denoising_class_embed = nn.Embedding(26, 4)


class ClassRowMaskTest(unittest.TestCase):
    def test_b1_mask_keeps_unselected_rows_bit_exact(self):
        model = SARoutedRTDETR(
            nn.Linear(1, 1), nn.Linear(1, 1),
            nn.Identity(), _ClassHeadDecoder(),
            nn.Identity(), _ClassHeadDecoder(),
            nn.Identity(), _ClassHeadDecoder(),
            trainable_parameter_patterns=[
                r"experts\..*\.(?:enc_score_head|dec_score_head|denoising_class_embed)"
            ],
            trainable_class_rows=[2, 7],
        )
        before = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters()
             if parameter.requires_grad],
            lr=0.1,
            weight_decay=0.0,
        )
        loss = sum(
            parameter.sum() for parameter in model.parameters()
            if parameter.requires_grad
        )
        loss.backward()
        optimizer.step()
        for name, parameter in model.named_parameters():
            if name not in before:
                continue
            unselected = [
                row for row in range(parameter.shape[0])
                if row not in (2, 7)
            ]
            self.assertTrue(torch.equal(
                parameter.detach()[unselected], before[name][unselected]
            ), name)


class SemanticAlignmentTest(unittest.TestCase):
    def test_centered_logits_remove_common_sigmoid_bias(self):
        decoder = RTDETRTransformerv2.__new__(RTDETRTransformerv2)
        nn.Module.__init__(decoder)
        decoder.dec_semantic_proj = nn.ModuleList([
            nn.Linear(4, 3, bias=False)
        ])
        decoder.register_buffer(
            "semantic_prototypes",
            F.normalize(torch.tensor([
                [1.0, 0.8, 0.0],
                [1.0, 0.9, 0.1],
                [1.0, 0.7, -0.1],
            ]), dim=-1),
        )
        decoder.semantic_temperature = 0.07
        decoder.semantic_classifier_enabled = True
        decoder.semantic_center_logits = True
        decoder.semantic_share_projection = False
        decoder.semantic_gate_max = 0.5
        decoder.semantic_gate_override = None
        decoder._semantic_strict_zero_init = False
        decoder.semantic_gate = nn.Parameter(torch.full((1,), -2.1972246))
        decoder.semantic_training_logits = {}
        decoder.semantic_last_base_logits = {}
        decoder.semantic_last_fused_logits = {}
        decoder.semantic_diagnostics = {}
        decoder.train()
        query = torch.randn(2, 5, 4)
        base = torch.randn(2, 5, 3)
        decoder._semantic_score(0, query, base)
        logits = decoder.semantic_training_logits[0]
        self.assertTrue(torch.allclose(
            logits.mean(dim=-1), torch.zeros(2, 5), atol=1e-5
        ))
        F.cross_entropy(
            logits.reshape(-1, 3), torch.zeros(10, dtype=torch.long)
        ).backward()
        self.assertGreater(
            float(decoder.dec_semantic_proj[0].weight.grad.norm()), 0.0
        )


if __name__ == "__main__":
    unittest.main()
