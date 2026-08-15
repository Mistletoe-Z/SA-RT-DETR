"""Convert a 25-class XLM checkpoint to XLL by cloning L expert weights into M.

XLL makes the M expert architecturally identical to L. Optimizer, scheduler,
and scaler state is deliberately not retained because model parameters change.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Mapping

import torch


L_PREFIX = "experts.l."
M_PREFIX = "experts.m."


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clone_l_to_m(state_dict: Mapping[str, torch.Tensor]) -> tuple[dict, dict]:
    """Make the M subtree a bit-exact clone of the complete L subtree."""
    l_items = {
        name[len(L_PREFIX):]: value
        for name, value in state_dict.items()
        if name.startswith(L_PREFIX)
    }
    old_m_keys = [name for name in state_dict if name.startswith(M_PREFIX)]
    if not l_items or not old_m_keys:
        raise ValueError("Source must contain both L and M expert state")

    converted = {
        name: value.clone() if torch.is_tensor(value) else value
        for name, value in state_dict.items()
        if not name.startswith(M_PREFIX)
    }
    for suffix, value in l_items.items():
        converted[f"{M_PREFIX}{suffix}"] = value.clone()

    for suffix, value in l_items.items():
        cloned = converted[f"{M_PREFIX}{suffix}"]
        if cloned.shape != value.shape or not torch.equal(cloned, value):
            raise RuntimeError(f"M clone verification failed: {suffix}")
    return converted, {
        "l_tensor_count": len(l_items),
        "removed_legacy_m_tensor_count": len(old_m_keys),
        "created_xll_m_tensor_count": len(l_items),
    }


def ema_state(source: Mapping, fallback: Mapping[str, torch.Tensor]):
    ema = source.get("ema", {})
    if isinstance(ema, Mapping) and isinstance(ema.get("module"), Mapping):
        return ema["module"], int(ema.get("updates", 0))
    return fallback, 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        raise ValueError("Output must not overwrite source")

    source = torch.load(args.source, map_location="cpu", weights_only=False)
    if not isinstance(source, Mapping) or not isinstance(source.get("model"), Mapping):
        raise ValueError("Source checkpoint must contain model state")
    source_hash = sha256_file(args.source)
    model, model_report = clone_l_to_m(source["model"])
    source_ema, updates = ema_state(source, source["model"])
    ema, ema_report = clone_l_to_m(source_ema)
    output = {
        "date": dt.datetime.now(dt.timezone.utc).isoformat(),
        "last_epoch": -1,
        "model": model,
        "criterion": {},
        "postprocessor": {},
        "ema": {"module": ema, "updates": 0},
        "adaptation": {
            "conversion": "competition25_xlm_to_xll",
            "source_checkpoint": args.source.name,
            "source_checkpoint_sha256": source_hash,
            "source_ema_updates": updates,
            "model": model_report,
            "ema": ema_report,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)
    manifest = {
        **output["adaptation"],
        "output_checkpoint": str(args.output),
        "output_checkpoint_sha256": sha256_file(args.output),
        "verification": "Every XLL M tensor is bit-exact to its L counterpart.",
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
