"""Audit YOLO11L-P2 structure and inherited strict-L initialization."""

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.zoo.rtdetr.yolo11l_p2_fsc import (  # noqa: E402
    YOLO11LP2FSCHead,
    _checkpoint_model_state,
)
from src.zoo.rtdetr.yolo11l_strict_fsc import YOLO11LStrictFSCHead  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", required=True)
    parser.add_argument("--strict-best", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    head = YOLO11LP2FSCHead(args.official, args.strict_best).to(args.device)
    strict = YOLO11LStrictFSCHead(args.official).to(args.device)
    strict_source = _checkpoint_model_state(args.strict_best)
    strict_target = strict.state_dict()
    strict_loaded = {
        name[len("fsc_head."):]: value
        for name, value in strict_source.items()
        if name.startswith("fsc_head.")
        and name[len("fsc_head."):] in strict_target
        and value.shape == strict_target[name[len("fsc_head."):]].shape
    }
    strict.load_state_dict(strict_loaded, strict=False)
    head.train()
    strict.train()
    features = [
        torch.randn(1, 256, 160, 160, device=args.device),
        torch.randn(1, 512, 80, 80, device=args.device),
        torch.randn(1, 1024, 40, 40, device=args.device),
        torch.randn(1, 2048, 20, 20, device=args.device),
    ]
    with torch.no_grad():
        output = head(features, (640, 640))
        strict_output = strict(features[1:], (640, 640))
    # P2 contributes 160*160 positions first. Every existing P3-P5 raw value
    # must remain bit-exact for a controlled add-P2 experiment.
    p2_positions = 160 * 160
    inherited_diffs = {
        "boxes": float((
            output["yolo_raw"]["boxes"][..., p2_positions:]
            - strict_output["yolo_raw"]["boxes"]
        ).abs().max()),
        "scores": float((
            output["yolo_raw"]["scores"][..., p2_positions:]
            - strict_output["yolo_raw"]["scores"]
        ).abs().max()),
        "features": max(
            float((new - old).abs().max())
            for new, old in zip(
                output["yolo_raw"]["feats"][1:],
                strict_output["yolo_raw"]["feats"],
            )
        ),
    }
    if max(inherited_diffs.values()) != 0.0:
        raise RuntimeError(f"P3-P5 path changed after adding P2: {inherited_diffs}")
    report = {
        "head_module_count": len(head.official),
        "detect_strides": head.detect.stride.tolist(),
        "adapter_shapes": [list(module.weight.shape) for module in head.adapters],
        "official_initialized_tensors": len(head.pretrained_audit["official_loaded"]),
        "strict_best_initialized_tensors": len(head.pretrained_audit["strict_adapted_loaded"]),
        "inherited_p3_p5_max_abs_diff": inherited_diffs,
        "raw_shapes": {
            key: list(value.shape)
            for key, value in output["yolo_raw"].items()
            if torch.is_tensor(value)
        },
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
