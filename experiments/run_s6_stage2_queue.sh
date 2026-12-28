#!/usr/bin/env bash
set -uo pipefail

# Unattended sequential queue for Stage 2 S6 (MATE-4v8-9-mobile-hard.yaml)
# Runs all 6 same-backbone configurations back-to-back; one failure does not abort the rest.
# Usage:
#   nohup setsid bash experiments/run_s6_stage2_queue.sh > runs/s6_stage2_queue_seed0.log 2>&1 < /dev/null &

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
  local critic_mode="$3"
  local comm_agg="$4"
  local freeze_iters="$5"
  local comm_budget="$6"
  local comm_warmup_iters="$7"

  local run_name="v5-stage1-p0-${run_tag}-${ITERS}iter-seed${SEED}"
  local out_dir="runs/${run_name}"
  local log_file="runs/${run_name}.log"

  if [[ -f "${out_dir}/checkpoint_latest.pt" ]]; then
    echo "[$(date '+%F %T')] SKIP ${run_name} (checkpoint_latest.pt exists)"
    SUMMARY+=("SKIP  | ${run_name} | existing")
    return 0
  fi

  echo "[$(date '+%F %T')] START ${run_name} | config=${CONFIG} graph=${graph_mode} critic=${critic_mode} agg=${comm_agg} freeze=${freeze_iters} budget=${comm_budget:-none} warmup=${comm_warmup_iters:-none} lr=${LR_START}->${LR_END}"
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
    CRITIC_MODE="$critic_mode" \
    COMM_AGG="$comm_agg" \
    FREEZE_ITERS="$freeze_iters" \
    COMM_BUDGET="$comm_budget" \
    COMM_WARMUP_ITERS="$comm_warmup_iters" \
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

echo "[$(date '+%F %T')] === S6 Stage 2 Queue BEGIN (ITERS=${ITERS}, SEED=${SEED}, CONFIG=${CONFIG}, LR=${LR_START}->${LR_END}) ==="

run_job "hard-ours-r1"     "learned" "centralized" "attention" "30"  ""    ""
run_job "hard-nocomm-r1"   "zero"    "centralized" "attention" "30"  ""    ""
run_job "hard-full-r1"     "full"    "centralized" "attention" "30"  ""    ""
run_job "hard-commnet-r1"  "full"    "centralized" "mean"      "30"  ""    ""
run_job "hard-ippo-r1"     "zero"    "local"       "attention" "30"  ""    ""
run_job "hard-ours-b03-r1" "learned" "centralized" "attention" "150" "0.3" "150"

echo "[$(date '+%F %T')] === S6 Stage 2 Queue SUMMARY ==="
for line in "${SUMMARY[@]}"; do
  echo "  $line"
done
echo "[$(date '+%F %T')] === S6 Stage 2 Queue END ==="
