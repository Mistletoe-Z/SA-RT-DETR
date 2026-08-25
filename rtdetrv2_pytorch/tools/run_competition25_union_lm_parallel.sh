#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

export SA_COMPETITION_DATA_ROOT="${SA_COMPETITION_DATA_ROOT:-/mnt/disk/tzb/data/数据集_8_2_recovered_3_sep_aug_v1}"
export SA_COMPETITION_EXPERT_INIT="${SA_COMPETITION_EXPERT_INIT:-/mnt/disk/tzb/checkpoint/赛题XLM-XM强化/best.pth}"
CONDA_BIN="${CONDA_BIN:-/home/ices/miniconda3/bin/conda}"
CONDA_ENV="${CONDA_ENV:-mmfs}"
OPEN_FILE_LIMIT="${OPEN_FILE_LIMIT:-65535}"
export TORCH_MULTIPROCESSING_SHARING_STRATEGY="${TORCH_MULTIPROCESSING_SHARING_STRATEGY:-file_system}"
ulimit -n "${OPEN_FILE_LIMIT}"

case "${1:-}" in
  l)
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    config=configs/rtdetrv2/sa_competition25_expert_parallel/train_l_union_bin123.yml
    ;;
  m)
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
    config=configs/rtdetrv2/sa_competition25_expert_parallel/train_m_union_bin123.yml
    ;;
  *)
    echo "Usage: $0 {l|m}" >&2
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
echo "Open-file limit: $(ulimit -n)"
echo "Torch sharing strategy: ${TORCH_MULTIPROCESSING_SHARING_STRATEGY}"
exec "${CONDA_BIN}" run --no-capture-output -n "${CONDA_ENV}" \
  python -u tools/train.py -c "${config}" --use-amp
