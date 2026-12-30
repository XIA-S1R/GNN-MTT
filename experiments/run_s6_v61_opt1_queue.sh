#!/usr/bin/env bash
set -uo pipefail

# Unattended 2-run Option 1 queue for S6 v6.1 (MATE-4v8-9-mobile-hard.yaml)
# Uses default --comm-x-norm-mode soft_rms (c=1.0) + Bug #1 O(g^2) Pulse-and-Hold fix
# + AdamW decoupled weight decay (prevents scheduler coupled-L2 weight annihilation).
# NO comm_budget.
# Jobs (~4.6h total):
#   1. hard-ours-v61-mem-r2  (learned, freeze=150, USE_COMM_MEMORY=1)
#   2. hard-full-v61-mem-r1  (full,    freeze=30,  USE_COMM_MEMORY=1)
# Usage:
#   nohup setsid bash experiments/run_s6_v61_opt1_queue.sh > runs/s6_v61_opt1_queue_seed0.log 2>&1 < /dev/null &

cd /home/sim/matev2 || exit 1

ITERS="${ITERS:-1200}"
SEED="${SEED:-0}"
CONFIG="${CONFIG:-MATE-4v8-9-mobile-hard.yaml}"
LR_START="${LR_START:-7e-4}"
LR_END="${LR_END:-1.5e-4}"

mkdir -p runs
SUMMARY=()

run_job() {
  local run_tag="$1"
  local graph_mode="$2"
  local freeze_iters="$3"

  local run_name="v5-stage1-p0-${run_tag}-${ITERS}iter-seed${SEED}"
  local out_dir="runs/${run_name}"
  local log_file="runs/${run_name}.log"

  if [[ -f "${out_dir}/checkpoint_latest.pt" ]]; then
    echo "[$(date '+%F %T')] SKIP ${run_name} (checkpoint_latest.pt exists)"
    SUMMARY+=("SKIP  | ${run_name} | existing")
    return 0
  fi

  echo "[$(date '+%F %T')] START ${run_name} | config=${CONFIG} graph=${graph_mode} freeze=${freeze_iters} comm_mem=1 xnorm=soft_rms budget=none lr=${LR_START}->${LR_END}"
  local t0
  t0=$(date +%s)

  (
    STAGE1_PHASE=v5_p0 \
    CONFIG="$CONFIG" \
    RUN_TAG="$run_tag" \
    ITERS="$ITERS" \
    SEED="$SEED" \
    HIDE_OBS_PROGRESS=1 \
    LR_START="$LR_START" \
    LR_END="$LR_END" \
    SAFETY_BUDGET=0.003 \
    SAFETY_LAMBDA_INIT=1.5 \
    SAFETY_LAMBDA_MIN=0.5 \
    COLLISION_HIT_COST=2.5 \
    CLEARANCE_COST_WEIGHT_END=0.05 \
    GRAPH_MODE="$graph_mode" \
    CRITIC_MODE=centralized \
    COMM_AGG=attention \
    FREEZE_ITERS="$freeze_iters" \
    USE_COMM_MEMORY=1 \
    bash experiments/stage1_v3_base.sh
  ) > "$log_file" 2>&1
  local rc=$?

  local t1 elapsed
  t1=$(date +%s)
  elapsed=$((t1 - t0))

  if [[ $rc -eq 0 ]]; then
    echo "[$(date '+%F %T')] OK    ${run_name} (${elapsed}s)"
    SUMMARY+=("OK    | ${run_name} | ${elapsed}s")
  else
    echo "[$(date '+%F %T')] FAIL  ${run_name} (rc=${rc}, ${elapsed}s) see ${log_file}"
    SUMMARY+=("FAIL(${rc}) | ${run_name} | ${elapsed}s")
  fi

  sleep 5
  return 0
}

echo "[$(date '+%F %T')] === S6 v6.1 Option 1 Queue BEGIN (ITERS=${ITERS}, SEED=${SEED}, CONFIG=${CONFIG}, LR=${LR_START}->${LR_END}) ==="

run_job "hard-ours-v61-mem-r2" "learned" "150"
run_job "hard-full-v61-mem-r1" "full"    "30"

echo "[$(date '+%F %T')] === S6 v6.1 Option 1 Queue SUMMARY ==="
for line in "${SUMMARY[@]}"; do
  echo "  $line"
done
echo "[$(date '+%F %T')] === S6 v6.1 Option 1 Queue END ==="
