#!/usr/bin/env bash
set -euo pipefail

: "${SA_COMPETITION_DATA_ROOT:?set SA_COMPETITION_DATA_ROOT}"
: "${SA_COMPETITION_H2_INIT:?set SA_COMPETITION_H2_INIT}"

python tools/train.py \
  -c configs/rtdetrv2/sa_competition25_fsc_h2_k4/train_fsc_h2_k4.yml \
  --use-amp
