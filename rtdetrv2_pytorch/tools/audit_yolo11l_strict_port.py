"""Audit the strict YOLO11L port without starting training."""

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "ultralytics"))

from src.zoo.rtdetr.yolo11l_strict_fsc import YOLO11LStrictFSCHead  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    head = YOLO11LStrictFSCHead(args.checkpoint).to(args.device)
    head.train()
    features = [
        torch.randn(1, 512, 80, 80, device=args.device),
        torch.randn(1, 1024, 40, 40, device=args.device),
        torch.randn(1, 2048, 20, 20, device=args.device),
    ]
    with torch.no_grad():
        output = head(features, (640, 640))
    official_names = [module.__class__.__name__ for module in head.official]
    trainable = {name: value.numel() for name, value in head.named_parameters() if value.requires_grad}
    report = {
        "vendor_commit": "cb8f42cba42a4f6f2c0c1906106e6481b3ca382d",
        "official_layers_11_23": official_names,
        "official_layer_count": len(official_names),
        "adapter_shapes": [list(module.weight.shape) for module in head.adapters],
        "shape_loaded_tensors": len(head.pretrained_audit["shape_loaded"]),
        "mapped_class_tensors": list(head.pretrained_audit["class_mapped"]),
        "raw_shapes": {key: list(value.shape) for key, value in output["yolo_raw"].items() if torch.is_tensor(value)},
        "trainable_parameter_count": sum(trainable.values()),
        "trainable_parameters": trainable,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

