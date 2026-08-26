#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=${X_HBB_PROJECT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
DATA_ROOT=${SA_COMPETITION_DATA_ROOT:-/mnt/disk/tzb/data/数据集_8_2_recovered_3_sep_aug_v1}
INIT_CKPT=${SA_COMPETITION_EXPERT_INIT:-/mnt/disk/tzb/checkpoint/赛题XLM-XM强化/best_no_semantic.pth}
CONFIG=configs/rtdetrv2/sa_competition25_expert_parallel/train_x_union_bin123_hbb_nosemantic.yml
OUTPUT=${PROJECT_DIR}/output/competition25_expert_parallel/x_union_bin123_hbb_nosemantic_20260826
RESUME=${OUTPUT}/last.pth
SELECTION_STATE=${OUTPUT}/selection_state.json
CONDA_BIN=${CONDA_BIN:-/home/ices/miniconda3/bin/conda}
GPU_ID=${GPU_ID:-0}

cd "${PROJECT_DIR}"
for required in "${DATA_ROOT}" "${INIT_CKPT}" "${CONFIG}" "${RESUME}" \
  "${SELECTION_STATE}" "${CONDA_BIN}"; do
  [[ -e "${required}" ]] || { echo "Missing required path: ${required}" >&2; exit 1; }
done

export SA_COMPETITION_DATA_ROOT="${DATA_ROOT}"
export SA_COMPETITION_EXPERT_INIT="${INIT_CKPT}"
export TORCH_MULTIPROCESSING_SHARING_STRATEGY=file_system
ulimit -n 65535

nohup env CUDA_VISIBLE_DEVICES="${GPU_ID}" "${CONDA_BIN}" run --no-capture-output -n mmfs \
  python -u tools/train.py -c "${CONFIG}" -r "${RESUME}" --use-amp \
  >> "${OUTPUT}/console.log" 2>&1 &
PID=$!
echo "${PID}" > "${OUTPUT}/launcher.pid"
printf 'X_PID=%s\nGPU_ID=%s\n' "${PID}" "${GPU_ID}"
