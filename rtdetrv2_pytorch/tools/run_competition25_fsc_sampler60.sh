#!/usr/bin/env bash
set -euo pipefail

: "${SA_COMPETITION_DATA_ROOT:?set SA_COMPETITION_DATA_ROOT}"
: "${SA_COMPETITION_FSC_SAMPLER_INIT:?set SA_COMPETITION_FSC_SAMPLER_INIT}"

python tools/train.py \
  -c configs/rtdetrv2/sa_competition25_fsc_sampler60/train_fsc_sampler60.yml \
  --use-amp
