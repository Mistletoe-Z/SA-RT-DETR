"""Convert a 31-class SA-RT-DETR checkpoint to competition class order.

The target ids are always the 0..24 ids declared in
configs/competition/sa_competition25.yml. Legacy ids are used only to select
initialization rows. The output intentionally drops optimizer and scheduler
state so competition adaptation starts as a fresh tuning run.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Mapping, Tuple

import torch
import yaml


CLASS_CONFIG = Path("configs/competition/sa_competition25.yml")
CLASSIFIER_MARKERS = (
    ".enc_score_head.weight",
    ".enc_score_head.bias",
    ".dec_score_head.",
)
DN_SUFFIX = ".denoising_class_embed.weight"
SEMANTIC_SUFFIX = ".semantic_prototypes"
SEMANTIC_GATE_SUFFIX = ".semantic_gate"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_taxonomy(path: Path) -> dict:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    num_classes = int(payload["num_classes"])
    names = list(payload["detection_class_names"])
    mapping = {
        int(target_id): value
        for target_id, value in payload["competition_class_mapping"].items()
    }
    legacy_names = list(payload["legacy_class_names"])
    if num_classes != 25 or len(names) != num_classes:
        raise ValueError("Competition taxonomy must define exactly 25 classes")
    if list(mapping) != list(range(num_classes)):
        raise ValueError("Class mapping must be an ordered complete 0..24 mapping")
    if len(legacy_names) != 31:
        raise ValueError("Legacy taxonomy must define exactly 31 classes")
    for target_id, item in mapping.items():
        strategy = item.get("strategy")
        source_ids = [int(value) for value in item.get("source_ids", [])]
        if strategy not in {"copy", "normalized_mean", "aircraft_centroid"}:
            raise ValueError(f"Unsupported strategy for target {target_id}: {strategy}")
        if not source_ids or any(not 0 <= value < 31 for value in source_ids):
            raise ValueError(f"Invalid source ids for target {target_id}")
        if strategy == "copy" and len(source_ids) != 1:
            raise ValueError(f"Copy strategy requires one source for target {target_id}")
    return payload


def validate_semantic_assets(
    prototypes_path: Path,
    prompts_path: Path,
    class_names,
) -> torch.Tensor:
    prototypes = torch.load(
        prototypes_path, map_location="cpu", weights_only=True
    )
    if isinstance(prototypes, Mapping):
        prototypes = prototypes.get("prototypes")
    prototypes = torch.as_tensor(prototypes, dtype=torch.float32)
    expected_shape = (len(class_names), 512)
    if tuple(prototypes.shape) != expected_shape:
        raise ValueError(
            f"Expected semantic prototypes {expected_shape}, got "
            f"{tuple(prototypes.shape)}"
        )
    if not torch.isfinite(prototypes).all():
        raise ValueError("Semantic prototypes contain NaN or Inf")
    norms = prototypes.norm(dim=-1)
    if not torch.allclose(norms, torch.ones_like(norms), atol=1e-5):
        raise ValueError("Every semantic prototype row must be L2-normalized")

    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    classes = prompts.get("classes")
    if not isinstance(classes, list):
        raise ValueError("Semantic prompts JSON must contain a classes list")
    ids = [item.get("id") for item in classes]
    names = [item.get("dataset_name") for item in classes]
    if ids != list(range(len(class_names))) or names != list(class_names):
        raise ValueError(
            "Semantic prompt ids/names do not exactly match competition 0..24"
        )
    return prototypes


def _centroid_row(
    source_rows: torch.Tensor,
    strategy: str,
    target_id: int,
    seed: int,
    noise_scale: float,
) -> torch.Tensor:
    centroid = source_rows.mean(dim=0)
    if source_rows.ndim == 1 or strategy == "copy":
        return centroid.clone()
    source_norm = source_rows.flatten(1).norm(dim=1).mean()
    flat = centroid.flatten()
    if float(flat.norm()) > 0:
        centroid = centroid * (source_norm / flat.norm())
    if strategy == "aircraft_centroid" and noise_scale > 0:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed) + 1009 * int(target_id))
        noise = torch.randn(
            centroid.shape, generator=generator, dtype=torch.float32
        ).to(dtype=centroid.dtype)
        noise_norm = noise.flatten().norm().clamp_min(1e-12)
        noise = noise * (source_norm * float(noise_scale) / noise_norm)
        centroid = centroid + noise
        norm = centroid.flatten().norm().clamp_min(1e-12)
        centroid = centroid * (source_norm / norm)
    return centroid


def map_rows(
    tensor: torch.Tensor,
    mapping: Mapping[int, Mapping],
    seed: int,
    noise_scale: float,
) -> torch.Tensor:
    if tensor.shape[0] != 31:
        raise ValueError(f"Expected 31 source rows, got {tuple(tensor.shape)}")
    rows = []
    for target_id in range(25):
        item = mapping[target_id]
        source_ids = torch.tensor(item["source_ids"], dtype=torch.long)
        source_rows = tensor.index_select(0, source_ids)
        rows.append(_centroid_row(
            source_rows,
            str(item["strategy"]),
            target_id,
            seed,
            noise_scale,
        ))
    return torch.stack(rows).to(dtype=tensor.dtype)


def is_classifier_tensor(name: str) -> bool:
    return (
        name.endswith(CLASSIFIER_MARKERS[:2])
        or ".dec_score_head." in name
    )


def convert_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    mapping: Mapping[int, Mapping],
    semantic_prototypes: torch.Tensor,
    seed: int = 3407,
    noise_scale: float = 0.01,
    semantic_gate_init: float = 0.05,
    semantic_gate_max: float = 0.50,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    if not 0.0 < float(semantic_gate_init) < float(semantic_gate_max):
        raise ValueError("semantic_gate_init must be between zero and gate max")
    gate_ratio = float(semantic_gate_init) / float(semantic_gate_max)
    raw_semantic_gate = math.log(gate_ratio / (1.0 - gate_ratio))
    converted = copy.copy(state_dict)
    converted_keys = []
    for name, tensor in state_dict.items():
        if is_classifier_tensor(name) and tensor.shape[0] == 31:
            converted[name] = map_rows(tensor, mapping, seed, noise_scale)
            converted_keys.append(name)
        elif name.endswith(DN_SUFFIX) and tensor.shape[0] == 32:
            class_rows = map_rows(tensor[:-1], mapping, seed, noise_scale)
            converted[name] = torch.cat([class_rows, tensor[-1:].clone()], dim=0)
            converted_keys.append(name)
        elif name.endswith(SEMANTIC_SUFFIX):
            if tensor.shape[0] != 31:
                raise ValueError(
                    f"Expected legacy semantic tensor in {name}, got "
                    f"{tuple(tensor.shape)}"
                )
            if tensor.shape[1] != semantic_prototypes.shape[1]:
                raise ValueError("Semantic prototype dimension changed")
            converted[name] = semantic_prototypes.to(dtype=tensor.dtype).clone()
            converted_keys.append(name)
        elif name.endswith(SEMANTIC_GATE_SUFFIX):
            # The old gate collapsed around 0.01 for a different prototype
            # space. Reset it so the new alignment warmup does not inherit
            # that suppressive state.
            converted[name] = torch.full_like(tensor, raw_semantic_gate)
            converted_keys.append(name)

    leftovers = [
        name for name, tensor in converted.items()
        if (
            (is_classifier_tensor(name) and tensor.shape[0] == 31)
            or (name.endswith(DN_SUFFIX) and tensor.shape[0] == 32)
            or (name.endswith(SEMANTIC_SUFFIX) and tensor.shape[0] == 31)
        )
    ]
    if leftovers:
        raise RuntimeError(f"Unconverted class-dependent tensors: {leftovers}")
    expected_minimum = 47
    if len(converted_keys) < expected_minimum:
        raise RuntimeError(
            f"Converted only {len(converted_keys)} class tensors; expected at "
            f"least {expected_minimum} for three experts plus X semantics"
        )
    return converted, {
        "converted_tensor_count": len(converted_keys),
        "converted_tensor_names": converted_keys,
    }


def convert_checkpoint(
    source_path: Path,
    output_path: Path,
    taxonomy_path: Path,
    prototypes_path: Path,
    prompts_path: Path,
    seed: int = 3407,
    noise_scale: float = 0.01,
    semantic_gate_init: float = 0.05,
    semantic_gate_max: float = 0.50,
) -> dict:
    taxonomy = load_taxonomy(taxonomy_path)
    names = taxonomy["detection_class_names"]
    mapping = {
        int(key): value
        for key, value in taxonomy["competition_class_mapping"].items()
    }
    prototypes = validate_semantic_assets(prototypes_path, prompts_path, names)
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    if "model" not in source:
        raise KeyError("Source checkpoint has no model state")

    model, model_report = convert_state_dict(
        source["model"], mapping, prototypes, seed, noise_scale,
        semantic_gate_init, semantic_gate_max,
    )
    ema_source = source.get("ema", {}).get("module", source["model"])
    ema, ema_report = convert_state_dict(
        ema_source, mapping, prototypes, seed, noise_scale,
        semantic_gate_init, semantic_gate_max,
    )
    output = {
        "date": dt.datetime.now(dt.timezone.utc).isoformat(),
        "last_epoch": -1,
        "model": model,
        "criterion": {},
        "postprocessor": {},
        "ema": {"module": ema, "updates": 0},
        "adaptation": {
            "source_checkpoint": str(source_path.name),
            "source_checkpoint_sha256": sha256_file(source_path),
            "taxonomy": str(taxonomy_path.as_posix()),
            "target_class_names": names,
            "seed": int(seed),
            "aircraft_centroid_noise_scale": float(noise_scale),
            "semantic_gate_init": float(semantic_gate_init),
            "semantic_gate_max": float(semantic_gate_max),
            "semantic_prototypes_sha256": sha256_file(prototypes_path),
            "semantic_prompts_sha256": sha256_file(prompts_path),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, output_path)
    report = {
        **output["adaptation"],
        "output_checkpoint": str(output_path),
        "output_checkpoint_sha256": sha256_file(output_path),
        "model": model_report,
        "ema": ema_report,
        "mapping": {
            str(target_id): {
                "target_name": names[target_id],
                "strategy": item["strategy"],
                "source_ids": item["source_ids"],
                "source_names": [
                    taxonomy["legacy_class_names"][int(source_id)]
                    for source_id in item["source_ids"]
                ],
            }
            for target_id, item in mapping.items()
        },
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, default=CLASS_CONFIG)
    parser.add_argument("--semantic-prototypes", type=Path, required=True)
    parser.add_argument("--semantic-prompts", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--aircraft-noise-scale", type=float, default=0.01)
    parser.add_argument("--semantic-gate-init", type=float, default=0.05)
    parser.add_argument("--semantic-gate-max", type=float, default=0.50)
    return parser.parse_args()


def main():
    args = parse_args()
    report = convert_checkpoint(
        args.source,
        args.output,
        args.taxonomy,
        args.semantic_prototypes,
        args.semantic_prompts,
        seed=args.seed,
        noise_scale=args.aircraft_noise_scale,
        semantic_gate_init=args.semantic_gate_init,
        semantic_gate_max=args.semantic_gate_max,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
