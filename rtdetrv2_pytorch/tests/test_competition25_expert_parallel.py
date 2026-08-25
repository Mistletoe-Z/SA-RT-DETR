import json
import tempfile
import unittest
from pathlib import Path

from src.data.competition25_expert_sampler import Competition25ExpertSampler
from src.solver.competition25_expert_solver import active_group_metrics


class Competition25ExpertSamplerTest(unittest.TestCase):
    def test_focus_quota_is_exact_and_source_variants_are_supported(self):
        payload = {
            "images": [
                {"id": 1, "file_name": "fsc_a__aug_rot90.jpg"},
                {"id": 2, "file_name": "fsc_a__aug_noise.jpg"},
                {"id": 3, "file_name": "aircraft.jpg"},
                {"id": 4, "file_name": "ship.jpg"},
            ],
            "annotations": [
                {"image_id": 1, "category_id": 24},
                {"image_id": 2, "category_id": 24},
                {"image_id": 3, "category_id": 4},
                {"image_id": 4, "category_id": 3},
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "instances.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            sampler = Competition25ExpertSampler(
                path, num_samples=100, seed=3407,
                focus_class_id=24, focus_fraction=0.25,
            )
            samples = list(sampler)
        self.assertEqual(len(samples), 100)
        self.assertEqual(sum(index in (0, 1) for index in samples), 25)


class ActiveGroupMetricTest(unittest.TestCase):
    def test_absent_classes_and_groups_do_not_depress_overall(self):
        stats = {
            "det_class_precision": [0.0, 0.8, 0.6, 0.9, 0.7],
            "det_class_recall": [0.0, 0.6, 0.4, 0.8, 0.5],
            "det_class_fdr": [1.0, 0.2, 0.4, 0.1, 0.3],
            "det_class_f1": [0.0, 0.7, 0.5, 0.85, 0.6],
            "det_class_tp": [0, 6, 4, 8, 5],
            "det_class_fp": [3, 2, 4, 1, 3],
            "det_class_fn": [0, 4, 6, 2, 5],
        }
        groups = {"ship": [0, 1, 2], "aircraft": [3, 4], "fsc": []}
        # Empty configured groups are not used by production taxonomy, so
        # represent an absent FSC group with a supported id that has no GT.
        groups["fsc"] = [0]
        result = active_group_metrics(stats, groups)
        self.assertEqual(result["det_active_ship_class_ids"], [1, 2])
        self.assertEqual(result["det_active_group_names"], ["ship", "aircraft"])
        self.assertAlmostEqual(result["det_active_ship_f1"], 0.6)
        self.assertAlmostEqual(result["det_active_aircraft_f1"], 0.725)
        self.assertAlmostEqual(result["det_active_overall_f1"], 0.6625)
        self.assertEqual(result["det_absent_class_ids"], [0])
        self.assertEqual(result["det_absent_class_fp"], 3)

    def test_supported_group_can_be_excluded_from_selection_overall(self):
        stats = {
            "det_class_precision": [0.8, 0.6, 0.1],
            "det_class_recall": [0.7, 0.5, 0.2],
            "det_class_fdr": [0.2, 0.4, 0.9],
            "det_class_f1": [0.75, 0.55, 0.13],
            "det_class_tp": [7, 5, 2],
            "det_class_fp": [2, 4, 18],
            "det_class_fn": [3, 5, 8],
        }
        result = active_group_metrics(
            stats, {"ship": [0], "aircraft": [1]}
        )
        self.assertEqual(result["det_active_group_names"], ["ship", "aircraft"])
        self.assertAlmostEqual(result["det_active_overall_f1"], 0.65)


if __name__ == "__main__":
    unittest.main()
