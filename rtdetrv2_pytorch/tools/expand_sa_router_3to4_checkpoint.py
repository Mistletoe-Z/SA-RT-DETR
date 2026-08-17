"""Expand a trained X/L/M SA router to FSC/X/L/M without touching experts."""

import argparse
import copy
import json
from pathlib import Path

import torch


ROUTER_ROW_KEYS = (
    "sa_router.asam.conv.weight",
    "sa_router.asam.conv.bias",
    "sa_router.sdm.classifier.weight",
    "sa_router.sdm.classifier.bias",
)


def expand_tensor(tensor, noise_std, generator):
    if tensor.shape[0] != 3:
        raise ValueError(f"Expected a three-row router tensor, got {tensor.shape}")
    output = tensor.new_empty((4,) + tensor.shape[1:])
    output[1:].copy_(tensor)
    output[0].copy_(tensor[0])
    if noise_std > 0:
        noise = torch.randn(
            output[0].shape, generator=generator, dtype=torch.float32
        ).to(output[0].dtype)
        scale = tensor.float().std().clamp_min(1e-8) * float(noise_std)
        output[0].add_(noise.to(output.device) * scale.to(output.dtype))
    return output


def expand_state(state, noise_std, seed):
    result = copy.deepcopy(state)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    changed = {}
    for suffix in ROUTER_ROW_KEYS:
        matches = [key for key in result if key.endswith(suffix)]
        if len(matches) != 1:
            raise KeyError(f"Expected exactly one {suffix!r}, found {matches}")
        key = matches[0]
        old = result[key]
        result[key] = expand_tensor(old, noise_std, generator)
        changed[key] = {
            "old_shape": list(old.shape),
            "new_shape": list(result[key].shape),
            "new_x_vs_old_x_max_abs_diff": float(
                (result[key][1] - old[0]).abs().max()
            ),
            "new_l_vs_old_l_max_abs_diff": float(
                (result[key][2] - old[1]).abs().max()
            ),
            "new_m_vs_old_m_max_abs_diff": float(
                (result[key][3] - old[2]).abs().max()
            ),
            "new_fsc_vs_old_x_max_abs_diff": float(
                (result[key][0] - old[0]).abs().max()
            ),
        }
    return result, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--noise-std", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    checkpoint = torch.load(args.input, map_location="cpu", weights_only=False)
    if "model" not in checkpoint:
        raise KeyError("Checkpoint does not contain model")
    output = {key: value for key, value in checkpoint.items() if key in ("model", "ema")}
    output["model"], report = expand_state(
        checkpoint["model"], args.noise_std, args.seed
    )
    if "ema" in checkpoint:
        ema = copy.deepcopy(checkpoint["ema"])
        if isinstance(ema, dict) and "module" in ema:
            ema["module"], ema_report = expand_state(
                ema["module"], args.noise_std, args.seed
            )
            output["ema"] = ema
            report["ema"] = ema_report
        else:
            # BaseSolver tuning consumes model; omit an unknown EMA container
            # instead of silently corrupting it.
            output.pop("ema", None)
    output["route4_migration"] = {
        "source": str(args.input),
        "route_order": ["fsc", "x", "l", "m"],
        "noise_std_relative_to_old_x": args.noise_std,
        "seed": args.seed,
        "tensors": report,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)
    print(json.dumps(output["route4_migration"], indent=2))


if __name__ == "__main__":
    main()
