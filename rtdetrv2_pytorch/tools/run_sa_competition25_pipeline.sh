#!/usr/bin/env bash
# Run only Stage A of the 25-class SA competition adaptation on one GPU.
# Later stages must be started explicitly after Stage A is reviewed.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

# These defaults describe the current workstation.  Override them at launch
# time when moving the project or data; project YAML files remain portable.
export SA_COMPETITION_DATA_ROOT="${SA_COMPETITION_DATA_ROOT:-/mnt/sda/tzb/data/数据集_8_2_recovered_3_sep_aug_v1}"
export SA_COMPETITION_INIT_CHECKPOINT="${SA_COMPETITION_INIT_CHECKPOINT:-/mnt/sda/tzb/SA-RT-DETRv2/WordEmbedding/checkpoints/best_comp25_init.pth}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

CONDA_BIN="${CONDA_BIN:-/home/ices/miniconda3/bin/conda}"
CONDA_ENV="${CONDA_ENV:-mmfs}"

readonly DATASET_DIR="${SA_COMPETITION_DATA_ROOT}/bin_1_2_3"
readonly TRAIN_IMAGES="${DATASET_DIR}/train/images"
readonly VAL_IMAGES="${DATASET_DIR}/val/images"
readonly TRAIN_ANN="${DATASET_DIR}/sa_annotations/instances_train.json"
readonly VAL_ANN="${DATASET_DIR}/sa_annotations/instances_val.json"

require_path() {
    local path="$1"
    if [[ ! -e "${path}" ]]; then
        echo "Required path does not exist: ${path}" >&2
        exit 1
    fi
}

require_path "${CONDA_BIN}"
require_path "${SA_COMPETITION_INIT_CHECKPOINT}"
require_path "${TRAIN_IMAGES}"
require_path "${VAL_IMAGES}"
require_path "${TRAIN_ANN}"
require_path "${VAL_ANN}"

stages=(
    stage_a_semantic_alignment
)

echo "Project: ${PROJECT_DIR}"
echo "Data root: ${SA_COMPETITION_DATA_ROOT}"
echo "Initialization checkpoint: ${SA_COMPETITION_INIT_CHECKPOINT}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "Conda environment: ${CONDA_ENV}; single-card Stage A"

for stage in "${stages[@]}"; do
    config="configs/rtdetrv2/sa_competition25/${stage}.yml"
    require_path "${config}"
    echo
    echo "========== Starting ${stage} at $(date '+%F %T %Z') =========="
    "${CONDA_BIN}" run --no-capture-output -n "${CONDA_ENV}" \
        python tools/train.py -c "${config}" --use-amp
    echo "========== Finished ${stage} at $(date '+%F %T %Z') =========="
done

echo "Stage A completed successfully."
