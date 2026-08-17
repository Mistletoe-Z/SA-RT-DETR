"""Instantiate the four-route router stage and verify its real first batch."""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core import YAMLConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    config = YAMLConfig(str(args.config))
    model = config.model
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    incompatible = model.load_state_dict(checkpoint["model"], strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch: {incompatible}")
    trainable = [name for name, value in model.named_parameters() if value.requires_grad]
    if not trainable or any(not name.startswith("sa_router.") for name in trainable):
        raise RuntimeError(f"Unexpected trainable parameters: {trainable}")
    loader = config.train_dataloader
    images, targets = next(iter(loader))
    labels = torch.stack([target["sa_soft_label"] for target in targets])
    if labels.ndim != 2 or labels.shape[1] != 4:
        raise RuntimeError(f"Expected four-route labels, got {labels.shape}")
    model.train()
    outputs = model(images, targets)
    losses = config.criterion(outputs, targets)
    loss = sum(losses.values())
    loss.backward()
    gradients = {
        name: float(parameter.grad.abs().max())
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is not None
    }
    if set(gradients) != set(trainable) or not all(
        torch.isfinite(torch.tensor(value)) for value in gradients.values()
    ):
        raise RuntimeError(
            f"Missing or invalid router gradients: trainable={trainable}, "
            f"gradients={gradients}"
        )
    print({
        "model": type(model).__name__,
        "num_routes": model.sa_router.num_routes,
        "sampler": type(loader.sampler).__name__,
        "dataset_images": len(loader.dataset),
        "batch_shape": tuple(images.shape),
        "batch_route_mass": labels.sum(dim=0).tolist(),
        "trainable_parameters": trainable,
        "loss": float(loss.detach()),
        "max_abs_grad": gradients,
    })


if __name__ == "__main__":
    main()
