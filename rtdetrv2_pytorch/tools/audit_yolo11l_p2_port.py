"""Audit YOLO11L-P2 structure and inherited strict-L initialization."""

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.zoo.rtdetr.yolo11l_p2_fsc import YOLO11LP2FSCHead  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", required=True)
    parser.add_argument("--strict-best", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    head = YOLO11LP2FSCHead(args.official, args.strict_best).to(args.device)
    head.train()
    features = [
        torch.randn(1, 256, 160, 160, device=args.device),
        torch.randn(1, 512, 80, 80, device=args.device),
        torch.randn(1, 1024, 40, 40, device=args.device),
        torch.randn(1, 2048, 20, 20, device=args.device),
    ]
    with torch.no_grad():
        output = head(features, (640, 640))
    report = {
        "head_module_count": len(head.official),
        "detect_strides": head.detect.stride.tolist(),
        "adapter_shapes": [list(module.weight.shape) for module in head.adapters],
        "official_initialized_tensors": len(head.pretrained_audit["official_loaded"]),
        "strict_best_initialized_tensors": len(head.pretrained_audit["strict_adapted_loaded"]),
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
