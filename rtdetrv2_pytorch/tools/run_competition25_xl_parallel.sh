#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

if [[ -z "${SA_COMPETITION_DATA_ROOT:-}" ]]; then
  echo "SA_COMPETITION_DATA_ROOT must point to the competition dataset root" >&2
  exit 2
fi
export SA_COMPETITION_EXPERT_INIT="${SA_COMPETITION_EXPERT_INIT:-${PROJECT_DIR}/output/competition25_xll/stage_g_joint/best.pth}"
CONDA_BIN="${CONDA_BIN:-/home/ices/miniconda3/bin/conda}"
CONDA_ENV="${CONDA_ENV:-mmfs}"

case "${1:-}" in
  x)
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    config=configs/rtdetrv2/sa_competition25_expert_parallel/train_x_bin1.yml
    ;;
  l-bin3)
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
    config=configs/rtdetrv2/sa_competition25_expert_parallel/train_l_bin3.yml
    ;;
  *)
    echo "Usage: $0 {x|l-bin3}" >&2
    exit 2
    ;;
esac

for required in \
  "${CONDA_BIN}" \
  "${SA_COMPETITION_EXPERT_INIT}" \
  "${SA_COMPETITION_DATA_ROOT}" \
  "${config}"; do
  if [[ ! -e "${required}" ]]; then
    echo "Required path does not exist: ${required}" >&2
    exit 1
  fi
done

echo "Config: ${config}"
echo "Initialization: ${SA_COMPETITION_EXPERT_INIT}"
echo "Data: ${SA_COMPETITION_DATA_ROOT}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
exec "${CONDA_BIN}" run --no-capture-output -n "${CONDA_ENV}" \
  python tools/train.py -c "${config}" --use-amp
