"""Build the shared-R50 SA-RT-DETRv2 initialization checkpoint.

Only EMA parameters are read from the four agreed source checkpoints. The
R101 backbone in the X checkpoint is deliberately ignored.
"""

import argparse
import gc
import sys
from datetime import datetime
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parents[1]
WEIGHT_ROOT = WORKSPACE_ROOT / "RT-DETRv2_pth"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core import YAMLConfig

DEFAULT_CONFIG = (
    PROJECT_ROOT / "configs/rtdetrv2/sa_rtdetrv2_r50vd_xlm_all_31.yml"
)
DEFAULT_OUTPUT = WEIGHT_ROOT / "sa_rtdetrv2_r50vd_xlm_init.pth"

SOURCES = (
    (
        "shared_r50",
        WEIGHT_ROOT / "L/base/best2.pth",
        "backbone.",
        "backbone.",
    ),
    (
        "x_encoder",
        WEIGHT_ROOT / "X/3_sep_bin_1/best.pth",
        "encoder.",
        "experts.x.encoder.",
    ),
    (
        "x_decoder",
        WEIGHT_ROOT / "X/3_sep_bin_1/best.pth",
        "decoder.",
        "experts.x.decoder.",
    ),
    (
        "l_encoder",
        WEIGHT_ROOT / "L/3_sep_bin_2/best.pth",
        "encoder.",
        "experts.l.encoder.",
    ),
    (
        "l_decoder",
        WEIGHT_ROOT / "L/3_sep_bin_2/best.pth",
        "decoder.",
        "experts.l.decoder.",
    ),
    (
        "m_encoder",
        WEIGHT_ROOT / "M/3_sep_bin_3/best.pth",
        "encoder.",
        "experts.m.encoder.",
    ),
    (
        "m_decoder",
        WEIGHT_ROOT / "M/3_sep_bin_3/best.pth",
        "decoder.",
        "experts.m.decoder.",
    ),
)


def ema_module(checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    try:
        state = checkpoint["ema"]["module"]
    except (KeyError, TypeError) as exc:
        raise KeyError(f"{checkpoint_path} has no ema.module state") from exc
    return checkpoint, state


def expected_model_shapes(config_path):
    config = YAMLConfig(str(config_path))
    model = config.model
    shapes = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    del model, config
    gc.collect()
    return shapes


def build_checkpoint(config_path, output_path):
    expected_shapes = expected_model_shapes(config_path)
    assembled = {}
    provenance = {}

    # Load each physical checkpoint only once while mapping its components.
    grouped = {}
    for component, path, source_prefix, target_prefix in SOURCES:
        grouped.setdefault(path, []).append((component, source_prefix, target_prefix))

    for path, mappings in grouped.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        checkpoint, source_state = ema_module(path)
        for component, source_prefix, target_prefix in mappings:
            source_keys = [key for key in source_state if key.startswith(source_prefix)]
            expected_keys = [key for key in expected_shapes if key.startswith(target_prefix)]
            mapped = {}
            for source_key in source_keys:
                target_key = target_prefix + source_key[len(source_prefix):]
                if target_key not in expected_shapes:
                    raise KeyError(f"Unexpected mapped key for {component}: {target_key}")
                source_shape = tuple(source_state[source_key].shape)
                if source_shape != expected_shapes[target_key]:
                    raise ValueError(
                        f"Shape mismatch for {target_key}: source={source_shape}, "
                        f"expected={expected_shapes[target_key]}"
                    )
                mapped[target_key] = source_state[source_key]

            missing = sorted(set(expected_keys) - set(mapped))
            if missing:
                raise KeyError(f"{component} is missing {len(missing)} keys: {missing[:10]}")
            overlap = set(assembled).intersection(mapped)
            if overlap:
                raise KeyError(f"Duplicate target keys while loading {component}: {sorted(overlap)[:10]}")
            assembled.update(mapped)
            provenance[component] = {
                "checkpoint": str(path),
                "checkpoint_last_epoch": checkpoint.get("last_epoch"),
                "source": "ema.module",
                "source_prefix": source_prefix,
                "target_prefix": target_prefix,
                "num_tensors": len(mapped),
            }
        del checkpoint, source_state
        gc.collect()

    if any(key.startswith("sa_router.") for key in assembled):
        raise AssertionError("SA router must remain newly initialized")
    x_r101_keys = [
        key for key in assembled
        if key.startswith("experts.x.") and ".backbone." in key
    ]
    if x_r101_keys:
        raise AssertionError("X R101 backbone leaked into the assembled checkpoint")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "date": datetime.now().isoformat(),
        "model": assembled,
        "meta": {
            "architecture": "shared R50 + SA(3 routes) + X/L/M experts",
            "route_mapping": {0: "x_small", 1: "l_medium", 2: "m_large"},
            "config": str(config_path),
            "provenance": provenance,
            "sa_router": "newly initialized by the target model",
        },
    }, output_path)
    return assembled, provenance


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.dry_run:
        shapes = expected_model_shapes(args.config)
        print(f"Config model is valid: {len(shapes)} state tensors")
        for component, path, source_prefix, target_prefix in SOURCES:
            expected = sum(key.startswith(target_prefix) for key in shapes)
            print(
                f"{component}: {path} | {source_prefix} -> {target_prefix} "
                f"({expected} expected tensors)"
            )
        return

    assembled, provenance = build_checkpoint(args.config, args.output)
    print(f"Saved {len(assembled)} tensors to {args.output}")
    for component, info in provenance.items():
        print(f"{component}: {info['num_tensors']} tensors from {info['source']}")


if __name__ == "__main__":
    main()
