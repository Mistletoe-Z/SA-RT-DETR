"""Compose the immutable competition baseline with O2 epoch-130 weights."""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)

from src.core import YAMLConfig


CLASS_ROW_MAP = {
    0: (24,),
    1: (25,),
    2: (26,),
    # All five structural background labels derive from the O2
    # manmade-structure source class, including the added CV label.
    3: (27, 28, 29, 30, 31),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--o2-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    return parser.parse_args()


def state_dict(payload):
    if "ema" in payload and isinstance(payload["ema"], dict):
        module = payload["ema"].get("module")
        if isinstance(module, dict):
            return module
    for key in ("model", "state_dict"):
        if isinstance(payload.get(key), dict):
            return payload[key]
    return payload


def o2_target_key(source):
    prefix = "experts.x."
    if source.startswith("neck.convs."):
        value = source.replace("neck.convs.", prefix + "encoder.input_proj.", 1)
        return value.replace(".bn.", ".norm.")
    if source.startswith("encoder.transformer_blocks.0.layers.0."):
        value = source.replace(
            "encoder.transformer_blocks.0.layers.0.",
            prefix + "encoder.encoder.0.layers.0.",
            1,
        )
        replacements = {
            ".self_attn.attn.": ".self_attn.",
            ".ffn.layers.0.0.": ".linear1.",
            ".ffn.layers.1.": ".linear2.",
            ".norms.0.": ".norm1.",
            ".norms.1.": ".norm2.",
        }
        for old, new in replacements.items():
            value = value.replace(old, new)
        return value
    fpn_rules = {
        "encoder.fpn.reduce_layers.": prefix + "encoder.lateral_convs.",
        "encoder.fpn.downsamples.": prefix + "encoder.downsample_convs.",
        "encoder.fpn.top_down_blocks.": prefix + "encoder.fpn_blocks.",
        "encoder.fpn.bottom_up_blocks.": prefix + "encoder.pan_blocks.",
        "encoder.fpn.out_convs.": prefix + "decoder.input_proj.",
    }
    for old_prefix, new_prefix in fpn_rules.items():
        if source.startswith(old_prefix):
            value = source.replace(old_prefix, new_prefix, 1)
            replacements = {
                ".main_conv.": ".conv1.",
                ".short_conv.": ".conv2.",
                ".blocks.": ".bottlenecks.",
                ".rbr_dense.": ".conv1.",
                ".rbr_1x1.": ".conv2.",
                ".bn.": ".norm.",
            }
            for old, new in replacements.items():
                value = value.replace(old, new)
            return value
    if source.startswith("decoder.layers."):
        value = source.replace("decoder.layers.", prefix + "decoder.decoder.layers.", 1)
        replacements = {
            ".self_attn.attn.": ".self_attn.",
            ".ffn.layers.0.0.": ".linear1.",
            ".ffn.layers.1.": ".linear2.",
            ".norms.0.": ".norm1.",
            ".norms.1.": ".norm2.",
            ".norms.2.": ".norm3.",
        }
        for old, new in replacements.items():
            value = value.replace(old, new)
        return value
    if source.startswith("decoder.ref_point_head."):
        return source.replace(
            "decoder.ref_point_head.", prefix + "decoder.query_pos_head.", 1
        )
    if source.startswith("memory_trans_fc."):
        return source.replace(
            "memory_trans_fc.", prefix + "decoder.enc_output.proj.", 1
        )
    if source.startswith("memory_trans_norm."):
        return source.replace(
            "memory_trans_norm.", prefix + "decoder.enc_output.norm.", 1
        )
    match = re.match(r"bbox_head\.reg_branches\.(\d+)\.(0|2|4)\.(.+)", source)
    if match:
        branch, layer, suffix = int(match.group(1)), match.group(2), match.group(3)
        native_layer = {"0": 0, "2": 1, "4": 2}[layer]
        head = (
            f"dec_bbox_head.{branch}.layers.{native_layer}"
            if branch < 6 else f"enc_bbox_head.layers.{native_layer}"
        )
        return f"{prefix}decoder.{head}.{suffix}"
    return None


def copy_if_compatible(destination, target_key, value, report, source_key):
    if target_key not in destination:
        report["missing_target"].append((source_key, target_key))
        return False
    if destination[target_key].shape != value.shape:
        report["shape_mismatch"].append((
            source_key, target_key, tuple(value.shape), tuple(destination[target_key].shape)
        ))
        return False
    destination[target_key] = value.detach().clone()
    report["copied"].append((source_key, target_key))
    return True


def copy_class_rows(destination, target_key, source_value, report, source_key):
    if target_key not in destination:
        report["missing_target"].append((source_key, target_key))
        return
    target = destination[target_key].clone()
    for source_row, target_rows in CLASS_ROW_MAP.items():
        for target_row in target_rows:
            target[target_row] = source_value[source_row]
    destination[target_key] = target
    report["class_rows"].append((source_key, target_key, CLASS_ROW_MAP))


def main():
    args = parse_args()
    config = YAMLConfig(args.config)
    model = config.model
    destination = model.state_dict()
    baseline = state_dict(torch.load(args.baseline, map_location="cpu", weights_only=False))
    o2 = state_dict(torch.load(args.o2_checkpoint, map_location="cpu", weights_only=False))
    report = {key: [] for key in (
        "copied", "class_rows", "missing_target", "shape_mismatch", "baseline_missing"
    )}

    # Shared backbone/router and unchanged L/M are copied exactly.  Old X is
    # duplicated into the frozen teacher; the new O2 X never receives old-X weights.
    for target_key in list(destination):
        source_key = None
        if target_key.startswith("x_teacher."):
            source_key = target_key.replace("x_teacher.", "experts.x.", 1)
        elif not target_key.startswith("experts.x."):
            source_key = target_key
        if source_key is None:
            continue
        if source_key in baseline and baseline[source_key].shape == destination[target_key].shape:
            destination[target_key] = baseline[source_key].detach().clone()
            report["copied"].append((f"baseline:{source_key}", target_key))
        elif target_key not in ("experts.x.decoder.anchors", "experts.x.decoder.valid_mask"):
            report["baseline_missing"].append((source_key, target_key))

    for source_key, value in o2.items():
        target_key = o2_target_key(source_key)
        if target_key is not None:
            copy_if_compatible(destination, target_key, value, report, source_key)

    for branch in range(7):
        source_prefix = f"bbox_head.cls_branches.{branch}"
        target_prefix = (
            f"experts.x.decoder.dec_score_head.{branch}"
            if branch < 6 else "experts.x.decoder.enc_score_head"
        )
        for suffix in ("weight", "bias"):
            copy_class_rows(
                destination,
                f"{target_prefix}.{suffix}",
                o2[f"{source_prefix}.{suffix}"],
                report,
                f"{source_prefix}.{suffix}",
            )
    copy_class_rows(
        destination,
        "experts.x.decoder.denoising_class_embed.weight",
        o2["dn_query_generator.label_embedding.weight"],
        report,
        "dn_query_generator.label_embedding.weight",
    )

    critical_prefixes = (
        "experts.x.encoder.input_proj.",
        "experts.x.encoder.encoder.",
        "experts.x.encoder.fpn_blocks.",
        "experts.x.encoder.pan_blocks.",
        "experts.x.decoder.decoder.layers.",
        "experts.x.decoder.query_pos_head.",
        "experts.x.decoder.enc_bbox_head.",
        "experts.x.decoder.dec_bbox_head.",
    )
    copied_targets = {target for _, target in report["copied"]}
    uncovered = [
        key for key in destination
        if key.startswith(critical_prefixes)
        and not key.endswith("num_points_scale")
        and key not in copied_targets
    ]
    report["uncovered_critical"] = uncovered
    if uncovered:
        raise RuntimeError(
            "O2 critical tensors were not initialized:\n" + "\n".join(uncovered[:50])
        )

    model.load_state_dict(destination, strict=True)
    output = {
        "date": "O2_X_Primary deterministic composition",
        "last_epoch": -1,
        "model": destination,
        "ema": {"module": destination, "updates": 0},
        "provenance": {
            "baseline": str(Path(args.baseline).resolve()),
            "o2_checkpoint": str(Path(args.o2_checkpoint).resolve()),
            "class_row_map": CLASS_ROW_MAP,
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)
    serializable = {
        key: [list(item) for item in values]
        for key, values in report.items()
    }
    serializable["summary"] = {
        key: len(value) for key, value in report.items()
    }
    Path(args.report).write_text(
        json.dumps(serializable, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(serializable["summary"], indent=2))


if __name__ == "__main__":
    main()
