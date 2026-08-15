# SA competition-25 adaptation (XLL)

This branch uses an XLL expert layout: the M expert is intentionally
architecturally identical to L. It is not checkpoint-compatible with the
former compact-M XLM layout. Convert an existing 25-class XLM checkpoint
before beginning a new XLL training chain:

```bash
python tools/convert_competition25_xlm_to_xll.py \
  --source /path/to/best_comp25_init.pth \
  --output /path/to/best_comp25_xll_init.pth
```

Run from `rtdetrv2_pytorch`. The repository contains no workstation-specific
dataset or checkpoint paths.

Required environment variables:

- `SA_COMPETITION_DATA_ROOT`: directory containing `bin_1_2_3`.
- `SA_COMPETITION_INIT_CHECKPOINT`: converted XLL initialization used by
  Stage A.

Required semantic assets:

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

The converter also resets the inherited semantic gate to `0.05` because the
old suppressed gate was learned against a different 31-class prototype space,
and writes `checkpoints/sa_competition25_init.manifest.json`.
Review the 31-to-25 manifest and the XLM-to-XLL manifest before training.
Then export the two environment variables and start the semantic alignment
warmup:

```bash
export SA_COMPETITION_DATA_ROOT=/path/to/dataset_root
export SA_COMPETITION_INIT_CHECKPOINT=checkpoints/best_comp25_xll_init.pth
python tools/train.py -c configs/rtdetrv2/sa_competition25/stage_a_semantic_alignment.yml
```

Training order:

1. `stage_a_semantic_alignment.yml` (projection-only, gate-independent CE)
2. `stage_b1_new_rows.yml`
3. `stage_b2_all_class_heads.yml`
4. `stage_c_oracle_experts.yml` (soft labels are sampled; one-hot labels remain exact)
5. `stage_d1_unfreeze_c5.yml`
6. `stage_d2_unfreeze_c4_c5.yml`
7. `stage_e_router.yml`
8. `stage_f1_mixed25.yml`
9. `stage_f2_mixed50.yml`
10. `stage_f3_mixed75.yml`
11. `stage_g_joint.yml`

Stage B1 deliberately consumes Stage A's `last.pth`: the standard evaluation
path reports deployment detection metrics rather than the projection-only
alignment objective, so selecting an earlier Stage A checkpoint by detection
F1 could silently discard alignment progress.

The semantic branch uses per-query class-logit centering to remove the large
common component shared by the RemoteCLIP prototypes. A positive-query
cross-entropy alignment loss remains active at a smaller weight after the
projection-only warmup, so projection learning cannot stop merely because the
fusion gate becomes small.

All configs use fixed 640 geometry and exclude RandomIoUCrop, RandomZoomOut,
Mosaic, and MixUp so SA scale supervision remains valid.
