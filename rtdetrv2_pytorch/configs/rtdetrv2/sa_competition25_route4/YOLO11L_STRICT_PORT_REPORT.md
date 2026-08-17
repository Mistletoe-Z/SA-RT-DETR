# YOLO11L strict expert0 port report

## Scope and provenance

- Branch: `FSC_Route4_YOLO11L_Strict`
- Upstream: `ultralytics/ultralytics`
- Upstream commit: `cb8f42cba42a4f6f2c0c1906106e6481b3ca382d`
- Package version at that commit: 8.4.120
- License: AGPL-3.0
- Official checkpoint: `yolo11l.pt`
- Checkpoint SHA256:
  `9ebd0e09d59811db4b1d61e2bc6730649608b1ac47f8dd01e2da6bca7c20023f`
- Training config: `yolo11l_strict_fsc0.yml`

The vendored Ultralytics Python package is byte-equivalent to the selected
upstream commit. Integration code is outside the vendor tree.

## Exact official components retained

The checkpoint's resolved scale is asserted to be `l`. A one-class YOLO11L is
constructed by the official `DetectionModel`, and official graph layers 11-23
are retained and executed unchanged:

`Upsample, Concat, C3k2, Upsample, Concat, C3k2, Conv, Concat, C3k2, Conv,
Concat, C3k2, Detect`.

Training directly calls the vendored official `v8DetectionLoss`, including its
Task-Aligned Assigner, box loss, classification loss, and DFL. Evaluation
directly calls the vendored official `non_max_suppression`.

## Deliberate integration boundary

The original YOLO11L backbone (layers 0-10) is replaced by the shared PResNet.
Three unavoidable 1x1 adapters provide the feature contract expected at the
official head's three saved backbone inputs:

- 512 -> 512
- 1024 -> 512
- 2048 -> 512

The adapters are the only newly defined feature-processing layers. The outer
wrapper converts competition FSC class 24 to local class 0 for training, then
maps official local class-0 detections back to global class 24 and rescales
boxes to the original image size.

PResNet, the four-way router, and X/L/M experts are loaded from the router-best
checkpoint and remain frozen. Only adapters plus the official YOLO11L
neck/Detect modules under `fsc_head.*` belong to the optimizer.

## Pretrained transfer audit

- All 511 shape-compatible tensors in the actually executed official head have
  `max_abs_diff = 0` against `yolo11l.pt`.
- The three Detect scales contain six final classification tensors
  (weight+bias). COCO zero-based class 7 (`truck`) is copied to local FSC class
  0, and every mapped tensor has `max_abs_diff = 0`.
- There are zero unmatched tensors in official layers 11-23.
- The three input adapters are necessarily new and randomly initialized; they
  have no counterpart in the official checkpoint.

## Verification completed on real bin0 data

- Dataset size: 216 images
- Batch: 8 images at 640x640, FSC-only labels checked
- Trainable tensors: 268, all and only under `fsc_head.*`
- Optimizer: SGD, one nonempty group, no duplicate or omitted trainable tensor
- Scheduler: CosineAnnealingLR plus LinearWarmup
- Raw official prediction shapes: boxes `[1,64,8400]`, scores `[1,1,8400]`
- Forward, official loss, backward, finite nonzero expert0 gradient, decoded
  inference, and official NMS all passed
- Formal training was not started during port validation

## Remaining scientific caveat

The official neck/Detect weights transfer exactly, but their input distribution
changes from YOLO11L backbone features to PResNet features. The three adapters
must learn that alignment. Therefore an initially empty high-confidence
prediction set is expected and is not evidence that the pretrained head failed
to load.
