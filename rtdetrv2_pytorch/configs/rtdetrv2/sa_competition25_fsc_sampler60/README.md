# Competition25 FSC sampler 60%

This is a no-H2 control experiment that continues from fixed-X `best.pth`.
It retains the complete bin1 training set, annotations, 640 resolution, and
existing transforms.  The only data-policy change is that the existing
`Competition25ExpertSampler` draws 60 percent of its 3200 samples from images
containing FSC (class 24), while the remaining 40 percent stays class-aware
over all non-forced bin1 images.

Only X is trainable.  Backbone, router, L, and M remain frozen.  The decoder's
training-only hybrid branch is explicitly disabled.  Epoch -1 is protected;
best selection is FSC F1 at score 0.60 / IoU 0.50, with aircraft and ship
active-group F1 guardrails.

Required environment variables:

```bash
export SA_COMPETITION_DATA_ROOT=/path/to/数据集_8_2_recovered_3_sep_aug_v1
export SA_COMPETITION_FSC_SAMPLER_INIT=/path/to/x_bin1/best.pth
```

Launch from `rtdetrv2_pytorch`:

```bash
CUDA_VISIBLE_DEVICES=0 bash tools/run_competition25_fsc_sampler60.sh
```

