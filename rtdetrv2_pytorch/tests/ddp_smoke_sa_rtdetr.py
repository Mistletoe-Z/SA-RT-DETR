"""Two-rank smoke test where each rank receives a different route."""

import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from src.core import YAMLConfig
from src.misc import dist_utils
from src.solver.det_engine import compute_sa_metrics


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    config = YAMLConfig("configs/rtdetrv2/sa_rtdetrv2_r50vd_xlm_all_31.yml")
    model = config.model.to(device).train()
    criterion = config.criterion.to(device).train()
    model = DistributedDataParallel(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=True,
    )

    route = dist.get_rank() % 2
    images = torch.randn(1, 3, 320, 320, device=device)
    targets = [{
        "labels": torch.tensor([route], device=device),
        "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]], device=device),
        "sa_label": torch.tensor(route, device=device),
    }]
    with torch.autocast("cuda"):
        outputs = model(images, targets)
        losses = criterion(outputs, targets)
        total = sum(losses.values())
    total.backward()

    key_count = torch.tensor([len(losses)], device=device)
    gathered = [torch.zeros_like(key_count) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, key_count)
    if len({int(value.item()) for value in gathered}) != 1:
        raise AssertionError(f"Ranks returned different loss key counts: {gathered}")
    metric_records = (
        [(1, 0, 0), (2, 1, 1)]
        if dist.get_rank() == 0
        else [(2, 1, 1), (3, 2, 0)]
    )
    gathered_records = dist_utils.all_gather(metric_records)
    metrics = compute_sa_metrics(
        [record for rank_records in gathered_records for record in rank_records]
    )
    if metrics["sa_num_images"] != 3 or metrics["sa_confusion_matrix"] != [
        [1, 0, 0], [0, 1, 0], [1, 0, 0]
    ]:
        raise AssertionError(f"Incorrect distributed SA metrics: {metrics}")
    if dist.get_rank() == 0:
        print(f"DDP smoke passed: loss_keys={int(key_count.item())}, metrics={metrics}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
