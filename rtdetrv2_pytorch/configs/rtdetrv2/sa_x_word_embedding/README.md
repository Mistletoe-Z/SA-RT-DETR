# X RemoteCLIP semantic residual experiment

This branch changes only X decoder classification logits. Backbone, SA router, X boxes, encoder Top-300, L/M experts, DN, auxiliary losses and postprocessor remain unchanged.

All runs initialize from `output/sa_v2_shared_backbone_expert_alignment_expand/best.pth` and use the native augmented bin1 train/val split. Control and Semantic share 40 epochs, seed, augmentations, X base LR `5e-6`, scheduler and checkpoint selection. Semantic adds six `384 -> 512` projections plus six gates (one parameter tensor), with LR `5e-5`.

Always pass `--use-amp`; the current train CLI otherwise overrides YAML AMP with false.

Main selection is `best_official.pth` (`best.pth` alias): maximize the eight-term official proxy after baseline FDR/plane constraints. `best_semantic_diag.pth` is research-only and never replaces deployment best automatically. Baseline metrics and the fixed geometry set are generated before epoch 0.

Run seed 3407 Control before Semantic. Only run seeds 3408 and 3409 if Semantic beats same-seed Control under the acceptance criteria.
