"""Audit the strict QueryDet port without starting training."""

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.zoo.rtdetr.querydet_strict_fsc import QueryDetStrictFSCHead  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    head = QueryDetStrictFSCHead().to(args.device)
    q = head.querydet
    report = {
        "vendor_commit": "feebf218d53d59ba054132dfa6ef84159f793967",
        "official_detector_class": type(q).__name__,
        "backbone_container": type(q.backbone).__name__,
        "replaced_bottom_up": type(q.backbone.bottom_up).__name__,
        "fpn_output_features": list(q.in_features),
        "det_head": type(q.det_head).__name__,
        "query_head": type(q.query_head).__name__,
        "matcher": type(q.matcher).__name__,
        "anchor_generator": type(q.anchor_generator).__name__,
        "query_anchor_generator": type(q.query_anchor_generator).__name__,
        "anchor_api_compatibility_shim": (
            "Only _create_grid_offsets reference argument changed from "
            "base_anchors.device to base_anchors; anchor math is unchanged"
        ),
        "spconv_api_compatibility_shim": (
            "Only sparse-kernel storage is transposed from the original "
            "spconv-1 layout to the installed spconv-2 layout"
        ),
        "query_infer": type(q.qInfer).__name__,
        "query_train_levels": list(q.query_layer_train),
        "whole_test_levels": list(q.layers_whole_test),
        "value_test_levels": list(q.layers_value_test),
        "official_head_checkpoint_available": head.pretrained_audit["available"],
        "parameter_count": sum(value.numel() for value in head.parameters()),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
