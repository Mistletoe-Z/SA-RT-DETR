"""Strict, non-training preflight for the O2-X primary experiment."""

import argparse
import os
import sys

import torch

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)

from src.core import YAMLConfig


def state_dict(payload):
    if isinstance(payload.get("ema"), dict):
        module = payload["ema"].get("module")
        if isinstance(module, dict):
            return module
    return payload.get("model", payload)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-root", required=True)
    parser.add_argument("--config-name", default="train_full_o2x_1e4.yml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def assert_exact_baseline(initial, baseline):
    checked = 0
    for target_key, target_value in initial.items():
        source_key = None
        if target_key.startswith("x_teacher."):
            source_key = target_key.replace("x_teacher.", "experts.x.", 1)
        elif target_key.startswith(("backbone.", "sa_router.", "experts.l.", "experts.m.")):
            source_key = target_key
        if source_key is None:
            continue
        if source_key not in baseline:
            raise AssertionError(f"Missing baseline tensor {source_key}")
        if not torch.equal(target_value.cpu(), baseline[source_key].cpu()):
            difference = (target_value.cpu() - baseline[source_key].cpu()).abs().max()
            raise AssertionError(
                f"Baseline tensor changed: {target_key}, max_abs_diff={difference}"
            )
        checked += 1
    print(f"exact baseline/teacher tensors: {checked}")


def main():
    args = parse_args()
    names = (args.config_name,)
    configs = []
    for name in names:
        config = YAMLConfig(os.path.join(args.config_root, name))
        model = config.model
        optimizer = config.optimizer
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        grouped = sum(len(group["params"]) for group in optimizer.param_groups)
        if grouped != len(trainable):
            raise AssertionError(f"{name}: optimizer coverage {grouped}/{len(trainable)}")
        if any(parameter.requires_grad for parameter in model.x_teacher.parameters()):
            raise AssertionError(f"{name}: teacher is not frozen")
        if any(parameter.requires_grad for parameter in model.backbone.parameters()):
            raise AssertionError(f"{name}: backbone is not frozen")
        if any(parameter.requires_grad for parameter in model.sa_router.parameters()):
            raise AssertionError(f"{name}: SA router is not frozen")
        for expert_name in ("l", "m"):
            if any(
                parameter.requires_grad
                for parameter in model.experts[expert_name].parameters()
            ):
                raise AssertionError(f"{name}: {expert_name.upper()} is not frozen")
        print(
            name,
            "trainable_tensors=", len(trainable),
            "optimizer_groups=", [
                (group.get("name", "unnamed"), len(group["params"]), group["lr"])
                for group in optimizer.param_groups
            ],
            "warmup=", type(config.lr_warmup_scheduler).__name__
            if config.lr_warmup_scheduler is not None else None,
        )
        configs.append(config)

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    initial = state_dict(payload)
    baseline = state_dict(torch.load(args.baseline, map_location="cpu", weights_only=False))
    configs[0].model.load_state_dict(initial, strict=True)
    assert_exact_baseline(initial, baseline)

    config = configs[0]
    model = config.model.to(args.device).train()
    criterion = config.criterion.to(args.device).train()
    samples, targets = next(iter(config.train_dataloader))
    samples = samples.to(args.device)
    targets = [
        {key: value.to(args.device) if hasattr(value, "to") else value for key, value in target.items()}
        for target in targets
    ]
    forbidden_calls = {"router": 0, "l": 0, "m": 0}
    hooks = [
        model.sa_router.register_forward_hook(
            lambda *_: forbidden_calls.__setitem__(
                "router", forbidden_calls["router"] + 1
            )
        ),
        model.experts["l"].register_forward_hook(
            lambda *_: forbidden_calls.__setitem__("l", forbidden_calls["l"] + 1)
        ),
        model.experts["m"].register_forward_hook(
            lambda *_: forbidden_calls.__setitem__("m", forbidden_calls["m"] + 1)
        ),
    ]
    outputs = model(samples, targets)
    for hook in hooks:
        hook.remove()
    if any(forbidden_calls.values()):
        raise AssertionError(f"Forbidden branch executed: {forbidden_calls}")
    if set(outputs["expert_outputs"]) != {"x"}:
        raise AssertionError("O2-X experiment executed a non-X expert")
    if not torch.equal(outputs["route_ids"], torch.zeros_like(outputs["route_ids"])):
        raise AssertionError("O2-X experiment did not force every sample to X")
    if outputs["expert_outputs"]["x"]["outputs"]["pred_logits"].shape[-1] != 32:
        raise AssertionError("O2-X does not emit 32 training classes")
    losses = criterion(outputs, targets)
    total = sum(value for value in losses.values())
    if not torch.isfinite(total):
        raise AssertionError(f"Non-finite loss: {losses}")
    total.backward()
    finite_nonzero = 0
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.grad is not None:
            if not torch.isfinite(parameter.grad).all():
                raise AssertionError("Non-finite gradient")
            finite_nonzero += int(torch.count_nonzero(parameter.grad).item() > 0)
    if finite_nonzero == 0:
        raise AssertionError("No trainable tensor received a non-zero gradient")
    if config.postprocessor.foreground_num_classes != 25:
        raise AssertionError("Deployment foreground filtering is not 25 classes")
    if config.postprocessor.num_classes != 32:
        raise AssertionError("Postprocessor does not accept all 32 training classes")
    print("batch_size=", samples.shape[0], "loss=", float(total.detach().cpu()))
    print("nonzero_gradient_tensors=", finite_nonzero)
    print("O2-X primary preflight passed")


if __name__ == "__main__":
    main()
