#!/usr/bin/env bash
# Fail-closed four-stage SA-RT-DETRv2 refinement pipeline.
# Every stage is single-card on physical GPU 1. A later stage never uses
# last.pth/checkpointXXXX.pth in place of a required predecessor best.pth.

set -Eeuo pipefail

usage() {
    cat <<'EOF'
Usage: bash tools/run_sa_v2_expand_pipeline.sh [--dry-run]

Run the four-stage expanded-data refinement pipeline serially on GPU 1:
  1. X small-object confidence/macro-class refinement
  2. SA soft-router refinement
  3. Shared-backbone + three-expert low-LR alignment
  4. Final SA-router recalibration

A completed stage is skipped only when best.pth exists. An interrupted stage
resumes from its own last.pth. --dry-run validates static inputs and prints the
four intended commands without creating output.
EOF
}

dry_run=0
case "${1:-}" in
    "") ;;
    --dry-run) dry_run=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/.." && pwd)"
cd "$repo_dir"

python_bin="${PYTHON_BIN:-python}"
gpu="1"
pipeline_dir="output/sa_v2_refinement_pipeline_expand"
pipeline_log="$pipeline_dir/pipeline.log"

x_dir="output/sa_expert_x_small_object_expand"
router_dir="output/sa_router_refine_expand"
alignment_dir="output/sa_v2_shared_backbone_expert_alignment_expand"
recalibration_dir="output/sa_router_recalibration_expand"
initial_checkpoint="output/sa_v2_stage3b_route_robustness_50_expand/best.pth"

x_config="configs/rtdetrv2/sa_expert_x_small_object_expand/refine_x_small.yml"
router_config="configs/rtdetrv2/sa_router_refine_expand/refine_router.yml"
alignment_config="configs/rtdetrv2/sa_v2_expand_refine/shared_backbone_expert_alignment.yml"
recalibration_config="configs/rtdetrv2/sa_router_refine_expand/recalibrate_router.yml"

say() { printf '[%(%F %T)T] %s\n' -1 "$*"; }
die() { say "ERROR: $*" >&2; exit 1; }
require_file() { [[ -f "$1" ]] || die "required file is missing: $1"; }
require_config() { [[ -f "$1" ]] || die "config is missing: $1"; }

ensure_fresh_output() {
    local output_dir="$1"
    if [[ -e "$output_dir" ]] && find "$output_dir" -mindepth 1 -print -quit | grep -q .; then
        die "refusing to overwrite non-empty output directory: $output_dir"
    fi
}

print_command() {
    local config="$1"
    local checkpoint="$2"
    local mode="$3"
    local checkpoint_flag="-t"
    [[ "$mode" == "resume" ]] && checkpoint_flag="-r"
    say "CUDA_VISIBLE_DEVICES=${gpu} PYTHONDONTWRITEBYTECODE=1 $python_bin -u tools/train.py --use-amp -c $config $checkpoint_flag $checkpoint"
}

run_train() {
    local stage_name="$1"
    local config="$2"
    local checkpoint="$3"
    local output_dir="$4"
    local mode="$5"

    require_config "$config"
    require_file "$checkpoint"
    if (( dry_run )); then
        say "DRY-RUN [$stage_name]"
        print_command "$config" "$checkpoint" "$mode"
        return 0
    fi

    if [[ "$mode" == "resume" ]]; then
        require_file "$output_dir/last.pth"
    else
        ensure_fresh_output "$output_dir"
    fi

    say "START [$stage_name]"
    print_command "$config" "$checkpoint" "$mode"
    if [[ "$mode" == "resume" ]]; then
        CUDA_VISIBLE_DEVICES=${gpu} PYTHONDONTWRITEBYTECODE=1 \
            "$python_bin" -u tools/train.py --use-amp -c "$config" -r "$checkpoint"
    else
        CUDA_VISIBLE_DEVICES=${gpu} PYTHONDONTWRITEBYTECODE=1 \
            "$python_bin" -u tools/train.py --use-amp -c "$config" -t "$checkpoint"
    fi
    require_file "$output_dir/best.pth"
    say "COMPLETE [$stage_name]: $output_dir/best.pth"
}

run_or_resume_stage() {
    local stage_name="$1"
    local config="$2"
    local predecessor_best="$3"
    local output_dir="$4"

    if [[ -f "$output_dir/best.pth" ]]; then
        say "SKIP [$stage_name]: existing $output_dir/best.pth"
    elif [[ -f "$output_dir/last.pth" ]]; then
        run_train "$stage_name (resume)" "$config" "$output_dir/last.pth" "$output_dir" resume
    else
        run_train "$stage_name" "$config" "$predecessor_best" "$output_dir" tuning
    fi
}

if (( dry_run )); then
    command -v "$python_bin" >/dev/null || die "python executable not found: $python_bin"
    require_file "$initial_checkpoint"
    for config in "$x_config" "$router_config" "$alignment_config" "$recalibration_config"; do
        require_config "$config"
    done
    say "DRY-RUN: static inputs are valid; GPU is fixed to physical GPU 1."
    print_command "$x_config" "$initial_checkpoint" tuning
    print_command "$router_config" "$x_dir/best.pth" tuning
    print_command "$alignment_config" "$router_dir/best.pth" tuning
    print_command "$recalibration_config" "$alignment_dir/best.pth" tuning
    exit 0
fi

mkdir -p "$pipeline_dir"
exec > >(tee -a "$pipeline_log") 2>&1
say "pipeline started; physical GPU=1; log=$pipeline_log"

run_or_resume_stage "Stage 1 X small-object refinement" \
    "$x_config" "$initial_checkpoint" "$x_dir"
run_or_resume_stage "Stage 2 SA router refinement" \
    "$router_config" "$x_dir/best.pth" "$router_dir"
run_or_resume_stage "Stage 3 shared backbone/expert alignment" \
    "$alignment_config" "$router_dir/best.pth" "$alignment_dir"
run_or_resume_stage "Stage 4 final SA router recalibration" \
    "$recalibration_config" "$alignment_dir/best.pth" "$recalibration_dir"

say "PIPELINE COMPLETE: final checkpoint is $recalibration_dir/best.pth"
