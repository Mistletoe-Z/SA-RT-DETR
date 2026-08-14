# SA competition-25 adaptation

Run from `rtdetrv2_pytorch`. The repository contains no workstation-specific
dataset or checkpoint paths.

Required environment variables:

- `SA_COMPETITION_DATA_ROOT`: directory containing `bin_1_2_3`.
- `SA_COMPETITION_INIT_CHECKPOINT`: converted 25-class initialization used by
  stage B1.

Required semantic assets (not committed yet):

- `assets/competition25/remoteclip_prototypes_comp25_tensor.pth`
- `assets/competition25/remoteclip_prompts_comp25.json`

After those assets are present, create the initialization checkpoint from the
repository root (`rtdetrv2_pytorch`):

```bash
python tools/convert_sa_checkpoint_31_to_comp25.py \
  --source /path/to/best.pth \
  --output checkpoints/sa_competition25_init.pth \
  --semantic-prototypes assets/competition25/remoteclip_prototypes_comp25_tensor.pth \
  --semantic-prompts assets/competition25/remoteclip_prompts_comp25.json
```

The converter also writes `checkpoints/sa_competition25_init.manifest.json`.
Review this manifest before training; it records input/output hashes and every
target-to-source class mapping. Then export the two environment variables and
start B1:

```bash
export SA_COMPETITION_DATA_ROOT=/path/to/dataset_root
export SA_COMPETITION_INIT_CHECKPOINT=checkpoints/sa_competition25_init.pth
python tools/train.py -c configs/rtdetrv2/sa_competition25/stage_b1_new_rows.yml
```

Training order:

1. `stage_b1_new_rows.yml`
2. `stage_b2_all_class_heads.yml`
3. `stage_c_oracle_experts.yml` (soft labels are sampled; one-hot labels remain exact)
4. `stage_d1_unfreeze_c5.yml`
5. `stage_d2_unfreeze_c4_c5.yml`
6. `stage_e_router.yml`
7. `stage_f1_mixed25.yml`
8. `stage_f2_mixed50.yml`
9. `stage_f3_mixed75.yml`
10. `stage_g_joint.yml`

All configs use fixed 640 geometry and exclude RandomIoUCrop, RandomZoomOut,
Mosaic, and MixUp so SA scale supervision remains valid.
