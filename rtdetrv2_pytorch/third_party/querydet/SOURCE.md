# Vendored QueryDet source

- Upstream: https://github.com/ChenhongyiYang/QueryDet-PyTorch
- Commit: `feebf218d53d59ba054132dfa6ef84159f793967`
- License: MIT; see `LICENSE`
- Imported on: 2026-08-17

The `models/`, `utils/`, and `configs/` directories are unmodified copies of
the official repository. SA-RT-DETR integration lives outside this directory.

The upstream training configuration initializes only its ResNet-50 backbone
from `detectron2://ImageNetPretrained/MSRA/R-50.pkl`. The repository does not
publish a downloadable trained QueryDet `model_final.pth`; the README paths
refer to checkpoints produced by the user's own training run.

