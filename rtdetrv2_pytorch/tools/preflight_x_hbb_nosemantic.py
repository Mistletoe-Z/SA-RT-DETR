#!/usr/bin/env python3
import json
import math
import os
import sys
from pathlib import Path

import torch


REPO = Path(os.environ.get(
    "X_HBB_PROJECT_DIR",
    "/mnt/disk/tzb/SA-RT-DETR-XM-X-HBB-NoSemantic/rtdetrv2_pytorch",
))
DATA = Path(os.environ.get(
    "SA_COMPETITION_DATA_ROOT",
    "/mnt/disk/tzb/data/数据集_8_2_recovered_3_sep_aug_v1",
))
CHECKPOINT = Path(os.environ.get(
    "SA_COMPETITION_EXPERT_INIT",
    "/mnt/disk/tzb/checkpoint/赛题XLM-XM强化/best_no_semantic.pth",
))
CONFIG = REPO / "configs/rtdetrv2/sa_competition25_expert_parallel/train_x_union_bin123_hbb_nosemantic.yml"
sys.path.insert(0, str(REPO))
os.chdir(REPO)
os.environ["SA_COMPETITION_DATA_ROOT"] = str(DATA)
os.environ["SA_COMPETITION_EXPERT_INIT"] = str(CHECKPOINT)

from src.core import YAMLConfig
from src.misc import dist_utils
from src.solver import TASKS


def checkpoint_state(payload, name):
    state = payload[name]
    if isinstance(state, dict) and isinstance(state.get("module"), dict):
        state = state["module"]
    return state


assert DATA.is_dir() and CHECKPOINT.is_file() and CONFIG.is_file()
payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
checkpoint_semantic = {
    name: [key for key in checkpoint_state(payload, name) if "semantic" in key.lower()]
    for name in ("model", "ema")
}
assert checkpoint_semantic == {"model": [], "ema": []}

cfg = YAMLConfig(
    str(CONFIG),
    output_dir="/tmp/x_hbb_nosemantic_preflight",
    device="cpu",
)
solver = TASKS[cfg.yaml_cfg["task"]](cfg)
solver._setup()
module = dist_utils.de_parallel(solver.model)

all_state_semantic = [key for key in module.state_dict() if "semantic" in key.lower()]
all_named_semantic = [name for name, _ in module.named_parameters() if "semantic" in name.lower()]
assert not all_state_semantic and not all_named_semantic
assert module.fixed_route_id == 0
x_expert = module.experts["x"]
assert x_expert.decoder.num_layers == 6
assert x_expert.decoder.decoder.eval_idx == 5
assert not hasattr(x_expert.decoder, "semantic_classifier_enabled")

trainable = [(name, parameter) for name, parameter in module.named_parameters() if parameter.requires_grad]
assert trainable and all(name.startswith("experts.x.") for name, _ in trainable)
assert any("encoder" in name for name, _ in trainable)
assert any("decoder" in name for name, _ in trainable)
assert not any(name.startswith("backbone.") for name, _ in trainable)
assert not any(name.startswith("sa_router.") for name, _ in trainable)
assert not any(name.startswith("experts.l.") or name.startswith("experts.m.") for name, _ in trainable)

optimizer = cfg.optimizer
optimizer_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
assert optimizer_ids == {id(p) for _, p in trainable}
assert all(math.isclose(group["lr"], 1e-4) for group in optimizer.param_groups)

sampler_cfg = cfg.yaml_cfg["train_dataloader"]["sampler"]
assert sampler_cfg["route_groups"] == [[0], [1, 2]]
assert sampler_cfg["route_ratios"] == [0.50, 0.50]
assert cfg.yaml_cfg["selection_competition_groups"] == {
    "ship": [0, 1, 2, 3],
    "aircraft": list(range(4, 24)),
}
sampler = cfg.train_dataloader.sampler
group_by_index = {}
for group, indices in enumerate(sampler.group_indices):
    for index in indices:
        group_by_index[index] = group
sampled_group_counts = [0] * len(sampler.group_indices)
for index in sampler:
    sampled_group_counts[group_by_index[index]] += 1
assert sampled_group_counts == [3900, 3900]

module.eval()
with torch.no_grad():
    output = module(torch.zeros(1, 3, 640, 640))
assert output["pred_logits"].shape == (1, 300, 25)
assert output["pred_boxes"].shape == (1, 300, 4)
assert torch.isfinite(output["pred_logits"]).all()
assert torch.isfinite(output["pred_boxes"]).all()

report = {
    "status": "PASS",
    "fixed_expert": "x",
    "fixed_route_id": module.fixed_route_id,
    "checkpoint_semantic_keys": checkpoint_semantic,
    "model_semantic_state_keys": all_state_semantic,
    "model_semantic_parameter_names": all_named_semantic,
    "trainable_tensors": len(trainable),
    "trainable_parameters": sum(p.numel() for _, p in trainable),
    "all_trainable_under_experts_x": True,
    "backbone_frozen": True,
    "decoder_eval_idx": x_expert.decoder.decoder.eval_idx,
    "route_groups": sampler_cfg["route_groups"],
    "route_ratios": sampler_cfg["route_ratios"],
    "sampled_group_counts_epoch0": sampled_group_counts,
    "forward_shapes": {
        "pred_logits": list(output["pred_logits"].shape),
        "pred_boxes": list(output["pred_boxes"].shape),
    },
    "forward_finite": True,
}
print("PREFLIGHT_OK")
print(json.dumps(report, ensure_ascii=False, indent=2))
