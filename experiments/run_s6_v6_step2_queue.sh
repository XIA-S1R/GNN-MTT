#!/usr/bin/env bash
set -uo pipefail

# Unattended 3-run Option C queue for S6 v6 Step 2 (MATE-4v8-9-mobile-hard.yaml)
# NO comm_budget: tests whether spontaneous sparse graphs and Pulse-and-Hold memory surpass Full-v6.
# Jobs:
#   1. hard-ours-v6-r1      (learned, freeze=150, USE_COMM_MEMORY=0)
#   2. hard-full-v6-mem-r1  (full,    freeze=30,  USE_COMM_MEMORY=1)
#   3. hard-ours-v6-mem-r1  (learned, freeze=150, USE_COMM_MEMORY=1)
# Usage:
#   nohup setsid bash experiments/run_s6_v6_step2_queue.sh > runs/s6_v6_step2_queue_seed0.log 2>&1 < /dev/null &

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
  local use_comm_memory="$4"

  local run_name="v5-stage1-p0-${run_tag}-${ITERS}iter-seed${SEED}"
  local out_dir="runs/${run_name}"
  local log_file="runs/${run_name}.log"

  if [[ -f "${out_dir}/checkpoint_latest.pt" ]]; then
    echo "[$(date '+%F %T')] SKIP ${run_name} (checkpoint_latest.pt exists)"
    SUMMARY+=("SKIP  | ${run_name} | existing")
    return 0
  fi

  echo "[$(date '+%F %T')] START ${run_name} | config=${CONFIG} graph=${graph_mode} freeze=${freeze_iters} comm_mem=${use_comm_memory} budget=none lr=${LR_START}->${LR_END}"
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
    USE_COMM_MEMORY="$use_comm_memory" \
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

echo "[$(date '+%F %T')] === S6 v6 Step 2 Option C Queue BEGIN (ITERS=${ITERS}, SEED=${SEED}, CONFIG=${CONFIG}, LR=${LR_START}->${LR_END}) ==="

run_job "hard-ours-v6-r1"     "learned" "150" "0"
run_job "hard-full-v6-mem-r1" "full"    "30"  "1"
run_job "hard-ours-v6-mem-r1" "learned" "150" "1"

echo "[$(date '+%F %T')] === S6 v6 Step 2 Option C Queue SUMMARY ==="
for line in "${SUMMARY[@]}"; do
  echo "  $line"
done
echo "[$(date '+%F %T')] === S6 v6 Step 2 Option C Queue END ==="
