# QHS / MS disambiguation experiment

Classes:

- QHS: 2
- MS: 3

The experiment adds two independent controls:

1. A continuous Hungarian matching cost penalizes a QHS candidate in proportion
   to its MS probability, and vice versa. It does not use an argmax decision.
2. A differentiable pairwise margin loss increases the matched target logit and
   decreases the paired confuser logit.

Primary configuration:

`train_l_qhs_ms_disambiguation.yml`

Loss-only ablation:

`train_l_qhs_ms_loss_only.yml`

Initial conservative values:

- matching confusion cost: 0.5
- pairwise loss weight: 0.25
- logit margin: 1.0

External QHS data must be added only to the training annotation. The original
bin123 validation images and annotations remain unchanged. Run the following
comparisons with the same initialization and seed:

1. Current baseline.
2. External QHS training data only.
3. Pairwise loss only.
4. External QHS data plus matcher and pairwise loss.

Selection should use ship and aircraft metrics without FSC. In addition to the
overall score, report the QHS-to-MS and MS-to-QHS confusion counts, QHS/MS
precision, recall and FDR.
