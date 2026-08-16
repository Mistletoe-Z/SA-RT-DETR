# Competition25 HR-X960

This isolated high-resolution experiment starts from fixed-X `best.pth` and
uses complete bin1 annotations. It changes the input/evaluation resolution
from 640 to 960 while retaining the original 25 percent FSC sampler policy,
no crop, no zoom-out, and no H-DETR branch.

Only X and the shared PResNet backbone are trainable. PResNet BatchNorm is
already represented by frozen batch-normalization modules, so backbone tuning
does not update running statistics. The router, L, and M remain frozen.

Effective batch is 16 (`batch=8`, `accumulation_steps=2`). Epoch -1 is
protected; selection uses FSC F1 at score 0.60 / IoU 0.50 with aircraft and
ship guardrails.

Required environment variables:

```bash
export SA_COMPETITION_DATA_ROOT=/path/to/数据集_8_2_recovered_3_sep_aug_v1
export SA_COMPETITION_HR_X_INIT=/path/to/x_bin1/best.pth
```

Launch from `rtdetrv2_pytorch`:

```bash
CUDA_VISIBLE_DEVICES=0 bash tools/run_competition25_hr_x960.sh
```

