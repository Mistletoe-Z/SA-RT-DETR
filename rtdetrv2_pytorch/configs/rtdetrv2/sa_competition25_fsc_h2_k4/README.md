# Competition25 FSC H2-K4

This is an isolated, training-only H-DETR-style hybrid-matching experiment.
The deployed one-to-one branch remains 300 queries.  During training, an
isolated 600-query auxiliary group sees every non-FSC target once and every
FSC (class 24) target four times.  Decoder and heads are fully shared; the
auxiliary group is absent in evaluation and deployment.

The run starts from the completed fixed-X `best.pth`, trains only X, and keeps
the 640 bin1 data/augmentation/sampler policy unchanged.  Effective batch size
is 16 (`batch=8`, `accumulation_steps=2`).  Selection is FSC F1 at score 0.60
and IoU 0.50, guarded against aircraft/ship regression; epoch -1 is protected.

Required environment variables:

```bash
export SA_COMPETITION_DATA_ROOT=/path/to/数据集_8_2_recovered_3_sep_aug_v1
export SA_COMPETITION_H2_INIT=/path/to/x_bin1/best.pth
```

Single-process launch from `rtdetrv2_pytorch`:

```bash
CUDA_VISIBLE_DEVICES=0 bash tools/run_competition25_fsc_h2_k4.sh
```

