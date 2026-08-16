#!/usr/bin/env python3
"""Merge X and XLL's independent bin3 L-capacity expert into Stage-G."""

import argparse
import copy
import hashlib
import json
from datetime import datetime
from pathlib import Path

import torch


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--x", required=True)
    parser.add_argument(
        "--l-bin3", dest="l_bin3", required=True,
        help="Checkpoint trained on bin3; stored under XLL namespace experts.m",
    )
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def module_state(checkpoint, key):
    if key == "model":
        return checkpoint["model"]
    return checkpoint["ema"]["module"]


def replace_namespace(target, source, prefix):
    expected = {name for name in target if name.startswith(prefix)}
    available = {name for name in source if name.startswith(prefix)}
    if expected != available:
        raise ValueError(
            f"Namespace mismatch for {prefix}: missing={sorted(expected-available)}, "
            f"extra={sorted(available-expected)}"
        )
    for name in sorted(expected):
        if target[name].shape != source[name].shape:
            raise ValueError(
                f"Shape mismatch for {name}: {tuple(target[name].shape)} vs "
                f"{tuple(source[name].shape)}"
            )
        target[name] = source[name].detach().clone()
    return sorted(expected)


def main():
    args = arguments()
    paths = {name: Path(value).resolve() for name, value in vars(args).items()}
    if paths["output"].exists():
        raise FileExistsError(f"Refusing to overwrite {paths['output']}")
    for name in ("base", "x", "l_bin3"):
        if not paths[name].is_file():
            raise FileNotFoundError(paths[name])

    checkpoints = {
        name: torch.load(paths[name], map_location="cpu", weights_only=False)
        for name in ("base", "x", "l_bin3")
    }
    merged = {
        "date": datetime.now().isoformat(),
        "last_epoch": -1,
        "model": copy.deepcopy(checkpoints["base"]["model"]),
        "ema": copy.deepcopy(checkpoints["base"]["ema"]),
    }
    copied = {}
    for state_key in ("model", "ema"):
        target = module_state(merged, state_key)
        copied[f"{state_key}.x"] = replace_namespace(
            target, module_state(checkpoints["x"], state_key), "experts.x."
        )
        copied[f"{state_key}.l_bin3"] = replace_namespace(
            target, module_state(checkpoints["l_bin3"], state_key), "experts.m."
        )

    paths["output"].parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, paths["output"])
    manifest = {
        "created_at": merged["date"],
        "base": {"path": str(paths["base"]), "sha256": sha256(paths["base"])},
        "x": {"path": str(paths["x"]), "sha256": sha256(paths["x"])},
        "l_bin3": {
            "path": str(paths["l_bin3"]),
            "sha256": sha256(paths["l_bin3"]),
            "checkpoint_namespace": "experts.m.*",
            "architecture": "full L-capacity XLL bin3 expert",
        },
        "output": {
            "path": str(paths["output"]),
            "sha256": sha256(paths["output"]),
        },
        "copied_tensor_counts": {
            key: len(names) for key, names in copied.items()
        },
        "preserved_from_base": [
            "backbone.*", "sa_router.*", "experts.l.*", "all other tensors"
        ],
        "optimizer_state_included": False,
    }
    manifest_path = paths["output"].with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
