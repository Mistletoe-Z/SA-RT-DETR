# QueryDet strict expert0 port report

## Scope and provenance

- Branch: `FSC_Route4_QueryDet_Strict`
- Upstream: `ChenhongyiYang/QueryDet-PyTorch`
- Upstream commit: `feebf218d53d59ba054132dfa6ef84159f793967`
- License: MIT
- Training config: `querydet_strict_fsc0.yml`
- CSQ evaluation config: `querydet_strict_csq_eval.yml`

The vendored `models/`, `utils/`, and `configs/` trees are byte-equivalent to
the selected upstream commit. Integration code is outside the vendor tree.

## Exact official components retained

- `RetinaNetQueryDet` meta-architecture
- Detectron2 FPN, including P2-P7 and its top block
- `RetinaNetHead_3x3` detection head
- `Head_3x3` query head
- `LoopMatcher`
- detection and query anchor generators
- official detection and query target assignment
- official focal, box-regression, and query losses
- official dense inference and NMS
- official `QueryInfer` CSQ sparse inference

## Deliberate integration boundary

Only the original ResNet bottom-up below FPN is replaced. PResNet S2-S5 are
exposed as `res2`-`res5` with channels 256/512/1024/2048 and strides 4/8/16/32.
No learned feature adapter is needed because these channel dimensions match the
official FPN input contract.

The remaining integration code only:

1. converts normalized competition boxes and global FSC class 24 to Detectron2
   `Instances` with local class 0;
2. converts official QueryDet detections back to global class 24;
3. rescales official post-NMS boxes to the original image size without running
   a second NMS.

PResNet, the four-way router, and X/L/M experts are loaded from the router-best
checkpoint and remain frozen. Only `fsc_head.*` belongs to the optimizer.

## Compatibility shims, not algorithm changes

Two old-library API differences are handled outside the vendor tree:

- Detectron2 0.6 expects the anchor reference tensor rather than its
  `torch.device`. The original anchor-coordinate formula is unchanged.
- spconv 2.x stores sparse kernels as `[out,k,k,in]` rather than the spconv 1.x
  `[k,k,in,out]` layout. The same dense Conv2d weights are transposed into the
  installed storage layout; CSQ selection and convolution semantics are
  unchanged.

## Weight initialization truth

The official QueryDet repository does not publish a downloadable trained
`model_final.pth`. Its public configs initialize only the original ResNet-50
bottom-up from `detectron2://ImageNetPretrained/MSRA/R-50.pkl`. That bottom-up is
the component deliberately replaced by PResNet, so it cannot initialize the
retained QueryDet heads.

Consequently the official FPN/detection/query heads currently use their exact
official initialization, but are not pretrained detection heads. The wrapper
supports an optional compatible official QueryDet checkpoint later; if one is
provided, shape-compatible tensors are loaded and a selected COCO class row is
mapped to local FSC class 0. No nonexistent pretrained weights are fabricated.

## Verification completed on real bin0 data

- Dataset size: 216 images
- Batch: 8 images at 640x640, FSC-only labels checked
- Trainable tensors: 50, all and only under `fsc_head.*`
- Optimizer: SGD, one nonempty group, no duplicate or omitted trainable tensor
- Scheduler: MultiStepLR plus LinearWarmup
- Dense path: forward, official three-loss computation, backward, finite
  nonzero expert0 gradient, and official inference all passed
- CSQ path: sparse spconv inference at batch size 1 passed
- Formal training was not started during port validation

## Remaining scientific caveat

This branch is structurally faithful, but unlike the YOLO11L branch it does not
start from an officially trained detection head. Its comparison therefore
measures the QueryDet architecture/training mechanism after sufficient expert0
training, not a pretrained QueryDet head transfer.
