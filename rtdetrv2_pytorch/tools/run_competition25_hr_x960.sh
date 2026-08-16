#!/usr/bin/env bash
set -euo pipefail

: "${SA_COMPETITION_DATA_ROOT:?set SA_COMPETITION_DATA_ROOT}"
: "${SA_COMPETITION_HR_X_INIT:?set SA_COMPETITION_HR_X_INIT}"

python tools/train.py \
  -c configs/rtdetrv2/sa_competition25_hr_x960/train_hr_x960.yml \
  --use-amp
