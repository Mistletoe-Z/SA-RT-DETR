#!/usr/bin/env bash
set -euo pipefail

: "${ROUTER_SESSION:?set ROUTER_SESSION}"
: "${QUERYDET_WORKTREE:?set QUERYDET_WORKTREE}"
: "${YOLO_WORKTREE:?set YOLO_WORKTREE}"
: "${SA_COMPETITION_ROUTE4_DATA_ROOT:?set SA_COMPETITION_ROUTE4_DATA_ROOT}"
: "${SA_COMPETITION_ROUTE4_ROUTER_CHECKPOINT:?set SA_COMPETITION_ROUTE4_ROUTER_CHECKPOINT}"
: "${CONDA_EXE:?set CONDA_EXE}"

while tmux has-session -t "${ROUTER_SESSION}" 2>/dev/null; do
  sleep 30
done

test -s "${SA_COMPETITION_ROUTE4_ROUTER_CHECKPOINT}"
test -d "${QUERYDET_WORKTREE}/rtdetrv2_pytorch"
test -d "${YOLO_WORKTREE}/rtdetrv2_pytorch"

query_output="${QUERYDET_WORKTREE}/rtdetrv2_pytorch/output/competition25_route4/querydet_fsc0"
yolo_output="${YOLO_WORKTREE}/rtdetrv2_pytorch/output/competition25_route4/yolo11l_fsc0"
test ! -e "${query_output}"
test ! -e "${yolo_output}"
if tmux has-session -t route4_querydet 2>/dev/null; then
  echo "route4_querydet tmux session already exists" >&2
  exit 2
fi
if tmux has-session -t route4_yolo11l 2>/dev/null; then
  echo "route4_yolo11l tmux session already exists" >&2
  exit 2
fi

tmux new-session -d -s route4_querydet "
  cd '${QUERYDET_WORKTREE}/rtdetrv2_pytorch' &&
  export CUDA_VISIBLE_DEVICES=0 &&
  export SA_COMPETITION_ROUTE4_DATA_ROOT='${SA_COMPETITION_ROUTE4_DATA_ROOT}' &&
  export SA_COMPETITION_ROUTE4_ROUTER_CHECKPOINT='${SA_COMPETITION_ROUTE4_ROUTER_CHECKPOINT}' &&
  '${CONDA_EXE}' run --no-capture-output -n mmfs python tools/train.py \
    -c configs/rtdetrv2/sa_competition25_route4/querydet_fsc0.yml --use-amp \
    2>&1 | tee route4_querydet_console.log
"

tmux new-session -d -s route4_yolo11l "
  cd '${YOLO_WORKTREE}/rtdetrv2_pytorch' &&
  export CUDA_VISIBLE_DEVICES=1 &&
  export SA_COMPETITION_ROUTE4_DATA_ROOT='${SA_COMPETITION_ROUTE4_DATA_ROOT}' &&
  export SA_COMPETITION_ROUTE4_ROUTER_CHECKPOINT='${SA_COMPETITION_ROUTE4_ROUTER_CHECKPOINT}' &&
  '${CONDA_EXE}' run --no-capture-output -n mmfs python tools/train.py \
    -c configs/rtdetrv2/sa_competition25_route4/yolo11l_fsc0.yml --use-amp \
    2>&1 | tee route4_yolo11l_console.log
"

echo "Started route4_querydet on GPU0 and route4_yolo11l on GPU1"
