#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

export O2_X_DATA_ROOT="${O2_X_DATA_ROOT:-/mnt/sda/tzb/data/bin1_obb}"
export O2_X_BASELINE="${O2_X_BASELINE:-/mnt/sda/tzb/SA-RT-DETRv2/RT-DETR/rtdetrv2_pytorch/output/competition25_expert_parallel/best_XM_merged.pth}"
export O2_X_SOURCE_CHECKPOINT="${O2_X_SOURCE_CHECKPOINT:-/mnt/sda/tzb/SA-RT-DETRv2/checkpoints/best_dota_FSC_F1_epoch_130.pth}"
export O2_X_INIT_CHECKPOINT="${O2_X_INIT_CHECKPOINT:-/mnt/sda/tzb/SA-RT-DETRv2/checkpoints/o2_x_primary_init.pth}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

CONDA_BIN="${CONDA_BIN:-/home/ices/miniconda3/bin/conda}"
CONDA_ENV="${CONDA_ENV:-mmfs}"
CONFIG_ROOT=configs/rtdetrv2/sa_competition25_o2_x

require_path() {
    [[ -e "$1" ]] || { echo "Required path does not exist: $1" >&2; exit 1; }
}

for path in \
    "${CONDA_BIN}" \
    "${O2_X_DATA_ROOT}/images/train" \
    "${O2_X_DATA_ROOT}/images/val" \
    "${O2_X_DATA_ROOT}/sa_coco_obb/instances_train.json" \
    "${O2_X_DATA_ROOT}/sa_coco_obb/instances_val.json" \
    "${O2_X_BASELINE}" \
    "${O2_X_SOURCE_CHECKPOINT}"; do
    require_path "${path}"
done

if [[ ! -e "${O2_X_INIT_CHECKPOINT}" ]]; then
    "${CONDA_BIN}" run --no-capture-output -n "${CONDA_ENV}" \
        python tools/build_o2_x_initial_checkpoint.py \
        --config "${CONFIG_ROOT}/stage_0_head_warmup.yml" \
        --baseline "${O2_X_BASELINE}" \
        --o2-checkpoint "${O2_X_SOURCE_CHECKPOINT}" \
        --output "${O2_X_INIT_CHECKPOINT}" \
        --report "${O2_X_INIT_CHECKPOINT%.pth}_report.json"
fi
require_path "${O2_X_INIT_CHECKPOINT}"

stages=(stage_0_head_warmup stage_1_full_o2x stage_2_finetune)
expected=(
    output/competition25_o2_x/stage_0_head_warmup/best.pth
    output/competition25_o2_x/stage_1_full_o2x/best.pth
    output/competition25_o2_x/stage_2_finetune/best.pth
)

for index in "${!stages[@]}"; do
    stage="${stages[$index]}"
    output_dir="output/competition25_o2_x/${stage}"
    if [[ -d "${output_dir}" ]] && find "${output_dir}" -maxdepth 1 -name '*.pth' -print -quit | grep -q .; then
        echo "Refusing to overwrite an existing checkpoint in ${output_dir}" >&2
        exit 1
    fi
    echo "Starting ${stage} at $(date +%F_%T_%Z)"
    "${CONDA_BIN}" run --no-capture-output -n "${CONDA_ENV}" \
        python tools/train.py -c "${CONFIG_ROOT}/${stage}.yml" --use-amp
    require_path "${expected[$index]}"
done

echo "O2-X primary 72-epoch pipeline completed."
