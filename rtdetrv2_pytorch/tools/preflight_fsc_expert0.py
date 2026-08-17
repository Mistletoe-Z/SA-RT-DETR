"""Run a real bin0 forward/backward/eval preflight for an FSC expert0."""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.core import YAMLConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    config = YAMLConfig(args.config)
    model = config.model
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    incompatible = model.load_state_dict(state["model"], strict=False)
    unexpected = list(incompatible.unexpected_keys)
    missing = list(incompatible.missing_keys)
    if unexpected or any(not key.startswith("fsc_head.") for key in missing):
        raise RuntimeError(f"Unsafe checkpoint mismatch: {incompatible}")
    trainable = [name for name, value in model.named_parameters() if value.requires_grad]
    if not trainable or any(not name.startswith("fsc_head.") for name in trainable):
        raise RuntimeError(f"Unexpected trainable parameters: {trainable}")
    optimizer = config.optimizer
    optimized_ids = [
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]
    trainable_ids = [id(parameter) for parameter in model.parameters() if parameter.requires_grad]
    if len(optimized_ids) != len(set(optimized_ids)) or set(optimized_ids) != set(trainable_ids):
        raise RuntimeError("Optimizer parameters do not exactly match the FSC head")
    scheduler = config.lr_scheduler
    warmup = config.lr_warmup_scheduler
    loader = config.train_dataloader
    images, targets = next(iter(loader))
    if any(target["labels"].numel() and (target["labels"] != 24).any() for target in targets):
        raise RuntimeError("A bin0 batch contains non-FSC annotations")
    device = torch.device(args.device)
    model.to(device)
    config.criterion.to(device)
    images = images.to(device)
    targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
    model.train()
    outputs = model(images, targets)
    losses = config.criterion(outputs, targets)
    total = sum(losses.values())
    if not torch.isfinite(total):
        raise RuntimeError(f"Non-finite preflight loss: {losses}")
    total.backward()
    gradients = [
        parameter.grad for name, parameter in model.named_parameters()
        if name.startswith("fsc_head.") and parameter.requires_grad
    ]
    if not gradients or not any(
        value is not None and torch.isfinite(value).all() and value.abs().max() > 0
        for value in gradients
    ):
        raise RuntimeError("FSC head did not receive a finite non-zero gradient")
    model.eval()
    with torch.no_grad():
        eval_outputs = model(images[:1])
        results = config.postprocessor(eval_outputs, torch.stack([targets[0]["orig_size"]]))
    print({
        "model": type(model).__name__,
        "head": type(model.fsc_head).__name__,
        "dataset_images": len(loader.dataset),
        "batch_shape": tuple(images.shape),
        "instances": sum(len(target["labels"]) for target in targets),
        "missing_new_head_keys": len(missing),
        "trainable_tensor_count": len(trainable),
        "optimizer": type(optimizer).__name__,
        "optimizer_group_count": len(optimizer.param_groups),
        "scheduler": type(scheduler).__name__,
        "warmup": type(warmup).__name__,
        "losses": {key: float(value.detach()) for key, value in losses.items()},
        "eval_candidates_after_nms": len(results[0]["scores"]),
    })


if __name__ == "__main__":
    main()
