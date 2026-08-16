# Competition25 parallel X/M expert adaptation

Both runs start independently from the same Stage-G checkpoint.  They are
single-process jobs and must not use `torchrun`.

Required environment variables:

```bash
export SA_COMPETITION_DATA_ROOT=/path/to/数据集_8_2_recovered_3_sep_aug_v1
export SA_COMPETITION_EXPERT_INIT=/path/to/stage_g_joint/best.pth
```

GPU 0 trains the complete X expert on bin1.  Its sampler reserves 25 percent
of samples for FSC while sampling augmented FSC variants through their source
image group.  GPU 1 trains the complete M expert on bin3 with class-aware
sampling.  Backbone, router, and non-selected experts stay frozen and in eval
mode in both runs.

Checkpoint selection uses the represented fine classes in each validation
bucket.  It macro-averages fine-class metrics inside each represented major
group, then equally averages the represented groups.  Classes without GT do
not enter the score, but their false positives are reported and constrained.
The untouched initialization is evaluated and saved as epoch -1, so training
cannot silently replace it with a worse epoch.

Launch commands from `rtdetrv2_pytorch`:

```bash
CUDA_VISIBLE_DEVICES=0 bash tools/run_competition25_xm_parallel.sh x
CUDA_VISIBLE_DEVICES=1 bash tools/run_competition25_xm_parallel.sh m
```

After both runs finish, merge their EMA and model expert namespaces:

```bash
python tools/merge_competition25_xm_experts.py \
  --base ./output/competition25/stage_g_joint/best.pth \
  --x ./output/competition25_expert_parallel/x_bin1/best.pth \
  --m ./output/competition25_expert_parallel/m_bin3/best.pth \
  --output ./output/competition25_expert_parallel/best_XM_merged.pth
```
