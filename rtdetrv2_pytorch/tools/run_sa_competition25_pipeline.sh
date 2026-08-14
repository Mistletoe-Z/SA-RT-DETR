#!/usr/bin/env bash
# Run the 25-class SA competition adaptation stages serially on one GPU.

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
    stage_b1_new_rows
    stage_b2_all_class_heads
    stage_c_oracle_experts
    stage_d1_unfreeze_c5
    stage_d2_unfreeze_c4_c5
    stage_e_router
    stage_f1_mixed25
    stage_f2_mixed50
    stage_f3_mixed75
    stage_g_joint
)

# Each entry is the checkpoint required by the following stage, except the
# final entry, which verifies that Stage G itself completed.
expected_checkpoints=(
    ./output/competition25/stage_a_semantic_alignment/last.pth
    ./output/competition25/stage_b1_new_rows/best.pth
    ./output/competition25/stage_b2_all_class_heads/best.pth
    ./output/competition25/stage_c_oracle_experts/best.pth
    ./output/competition25/stage_d1_unfreeze_c5/best.pth
    ./output/competition25/stage_d2_unfreeze_c4_c5/best.pth
    ./output/competition25/stage_e_router/best.pth
    ./output/competition25/stage_f1_mixed25/best.pth
    ./output/competition25/stage_f2_mixed50/best.pth
    ./output/competition25/stage_f3_mixed75/best.pth
    ./output/competition25/stage_g_joint/last.pth
)

if [[ "${#stages[@]}" -ne "${#expected_checkpoints[@]}" ]]; then
    echo "Internal stage/checkpoint list mismatch" >&2
    exit 1
fi

echo "Project: ${PROJECT_DIR}"
echo "Data root: ${SA_COMPETITION_DATA_ROOT}"
echo "Initialization checkpoint: ${SA_COMPETITION_INIT_CHECKPOINT}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "Conda environment: ${CONDA_ENV}; single-card serial A-to-G"

for index in "${!stages[@]}"; do
    stage="${stages[$index]}"
    config="configs/rtdetrv2/sa_competition25/${stage}.yml"
    require_path "${config}"
    stage_output="./output/competition25/${stage}"
    if [[ -d "${stage_output}" ]] && find "${stage_output}" -maxdepth 1 -type f -name "*.pth" -print -quit | grep -q .; then
        echo "Refusing to overwrite existing checkpoint in ${stage_output}" >&2
        exit 1
    fi
    echo
    echo "========== Starting ${stage} at $(date +%F_%T_%Z) =========="
    "${CONDA_BIN}" run --no-capture-output -n "${CONDA_ENV}" \
        python tools/train.py -c "${config}" --use-amp
    require_path "${expected_checkpoints[$index]}"
    echo "Verified checkpoint: ${expected_checkpoints[$index]}"
    echo "========== Finished ${stage} at $(date +%F_%T_%Z) =========="
done

echo "All competition stages completed successfully."
