#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path

import torch


SEMANTIC_SUFFIXES = {
    *(f"experts.x.decoder.dec_semantic_proj.{index}.weight" for index in range(6)),
    "experts.x.decoder.semantic_gate",
    "experts.x.decoder.semantic_prototypes",
}


def state_dict(payload, name):
    state = payload[name]
    if isinstance(state, dict) and isinstance(state.get("module"), dict):
        return state["module"]
    if not isinstance(state, dict):
        raise TypeError(f"{name} is not a state dict")
    return state


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        raise SystemExit("input and output must differ")

    payload = torch.load(args.input, map_location="cpu", weights_only=False)
    removed = {}
    retained = {}
    for name in ("model", "ema"):
        state = state_dict(payload, name)
        matches = {key for key in state if key in SEMANTIC_SUFFIXES}
        if matches != SEMANTIC_SUFFIXES:
            raise RuntimeError(
                f"{name}: expected exactly {sorted(SEMANTIC_SUFFIXES)}, "
                f"found {sorted(matches)}"
            )
        retained[name] = {
            key: value.detach().clone() if torch.is_tensor(value) else value
            for key, value in state.items() if key not in matches
        }
        for key in sorted(matches):
            del state[key]
        removed[name] = sorted(matches)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    reloaded = torch.load(args.output, map_location="cpu", weights_only=False)
    for name in ("model", "ema"):
        state = state_dict(reloaded, name)
        unexpected = [key for key in state if "semantic" in key.lower()]
        if unexpected:
            raise RuntimeError(f"{name}: semantic keys remain: {unexpected}")
        if set(state) != set(retained[name]):
            raise RuntimeError(f"{name}: non-semantic key set changed")
        for key, before in retained[name].items():
            after = state[key]
            if torch.is_tensor(before):
                if not torch.equal(before, after):
                    raise RuntimeError(f"{name}: tensor changed: {key}")
            elif before != after:
                raise RuntimeError(f"{name}: value changed: {key}")

    report = {
        "status": "PASS",
        "input": str(args.input),
        "input_sha256": file_sha256(args.input),
        "output": str(args.output),
        "output_sha256": file_sha256(args.output),
        "removed": removed,
        "remaining_semantic_keys": {"model": [], "ema": []},
        "all_other_weights_bitwise_equal": True,
    }
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
