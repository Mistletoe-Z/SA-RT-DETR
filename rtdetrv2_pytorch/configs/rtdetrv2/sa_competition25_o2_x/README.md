# O2-X primary experiment

This experiment changes only the X expert.  It starts from the immutable
`SaiTi_Adaption` commit `c510dd6` on the separate `O2_X_Primary` branch.

## Architecture boundary

- Shared PResNet-50-vd, SA router, L expert and M expert are loaded from the
  strengthened XM baseline and remain frozen.
- The former X expert is retained as a frozen teacher, including its
  RemoteCLIP projections, prototypes and learned gates.
- The student X expert is the complete O2 back half: 256-dimensional channel
  projection/hybrid encoder, O2 rotated query initialization and denoising,
  six-layer rotated decoder, 31-class heads, five-dimensional box regression,
  mixed matcher/criterion and deployment post-processing.
- The teacher supervises aircraft classes 4--23 with set-level class-logit and
  HBB-envelope distillation.  Student and teacher hidden features are never
  compared element by element.

## Labels and deployment

Classes 0--24 retain the competition IDs.  Classes 25--30 are train-only hard
negative classes and are removed **before** deployment top-K selection.

O2 checkpoint class-row initialization:

| O2 source | Competition student rows |
| --- | --- |
| 0 FSC | 24 FSC |
| 1 Track | 25 Track |
| 2 tubular_long_object | 26 long_object |
| 3 manmade_structure | 27 square_str, 28 shadow, 29 hole, 30 xie_po |

Real ship/FSC/background OBB labels receive rotated regression and KLD loss.
Aircraft weak HBB labels keep classification and envelope HBB regression, but
their angle loss is masked.  No artificial aircraft angle target is learned.

Model selection uses score 0.60.  FSC (class 24) uses IoU 0.35; all other
competition classes use IoU 0.50.  Train-only classes never enter aircraft,
ship, vehicle or overall competition metrics.

## Initialization

From `rtdetrv2_pytorch`:

```bash
export O2_X_DATA_ROOT=/mnt/sda/tzb/data/bin1_obb
export O2_X_BASELINE=/mnt/sda/tzb/SA-RT-DETRv2/RT-DETR/rtdetrv2_pytorch/output/competition25_expert_parallel/best_XM_merged.pth
export O2_X_SOURCE_CHECKPOINT=/mnt/sda/tzb/SA-RT-DETRv2/checkpoints/best_dota_FSC_F1_epoch_130.pth
export O2_X_INIT_CHECKPOINT=/mnt/sda/tzb/SA-RT-DETRv2/checkpoints/o2_x_primary_init.pth

python tools/build_o2_x_initial_checkpoint.py \
  --config configs/rtdetrv2/sa_competition25_o2_x/stage_0_head_warmup.yml \
  --baseline "$O2_X_BASELINE" \
  --o2-checkpoint "$O2_X_SOURCE_CHECKPOINT" \
  --output "$O2_X_INIT_CHECKPOINT" \
  --report /mnt/sda/tzb/SA-RT-DETRv2/checkpoints/o2_x_primary_init_report.json
```

The builder fails if any critical O2 encoder/decoder/regression tensor is not
mapped.  Its JSON report is the auditable initialization record.

## Training schedule

The three stages total 72 epochs:

1. `stage_0_head_warmup.yml`: 6 epochs, class heads only, LR 2e-4 and 2000
   iteration linear warmup.
2. `stage_1_full_o2x.yml`: 48 epochs, full O2-X back half, class heads 2e-4,
   other O2-X parameters 1e-4, cosine decay to 2e-5.
3. `stage_2_finetune.yml`: 18 epochs, full O2-X back half at 2e-5, cosine
   decay to 5e-6.

Each epoch is validated.  The shared backbone, router, L/M and teacher stay
frozen in every stage.  To run serially on one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 bash tools/run_o2_x_primary_pipeline.sh
```

