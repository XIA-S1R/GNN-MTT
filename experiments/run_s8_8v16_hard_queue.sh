#!/usr/bin/env bash
set -uo pipefail

# Unattended 3-run single-variable queue for S8 iso-density 8v16 hard benchmark
# (MATE-8v16-18-mobile-hard.yaml: 2800x2800 arena, R=450, s=180, 18 obstacles, ~8.1% FOV).
# All 3 runs share identical hyperparameters (USE_COMM_MEMORY=1, SoftRMSNorm, AdamW,
# safety_budget=0.003, hide_obs_progress=1, NO comm_budget), differing ONLY in graph mode:
#   1. s8-8v16-nocomm-r1     (zero,    freeze=0,   grad=st,  open_bias="")
#   2. s8-8v16-full-mem-r1   (full,    freeze=30,  grad=st,  open_bias="")
#   3. s8-8v16-ours-gppo-r1  (learned, freeze=300, grad=ppo, open_bias=0.8)
# Usage:
#   nohup setsid bash experiments/run_s8_8v16_hard_queue.sh > runs/s8_8v16_hard_queue_seed0.log 2>&1 < /dev/null &

cd /home/sim/matev2 || exit 1

CONFIG="${CONFIG:-MATE-8v16-18-mobile-hard.yaml}"
ITERS="${ITERS:-1200}"
SEED="${SEED:-0}"
LR_START="${LR_START:-7e-4}"
LR_END="${LR_END:-1.5e-4}"
NUM_MINIBATCHES="${NUM_MINIBATCHES:-4}"

mkdir -p runs
SUMMARY=()

run_job() {
  local run_tag="$1"
  local graph_mode="$2"
  local freeze_iters="$3"
  local grad_mode="$4"
  local open_bias="$5"

  local run_name="v5-stage1-p0-${run_tag}-${ITERS}iter-seed${SEED}"
  local out_dir="runs/${run_name}"
  local log_file="runs/${run_name}.log"

  if [[ -f "${out_dir}/checkpoint_latest.pt" ]]; then
    echo "[$(date '+%F %T')] SKIP ${run_name} (checkpoint_latest.pt exists)"
    SUMMARY+=("SKIP  | ${run_name} | existing")
    return 0
  fi

  echo "[$(date '+%F %T')] START ${run_name} | config=${CONFIG} graph=${graph_mode} freeze=${freeze_iters} grad=${grad_mode} open_bias=${open_bias:-none} mb=${NUM_MINIBATCHES} comm_mem=1 budget=none"
  local t0
  t0=$(date +%s)

  (
    STAGE1_PHASE=v5_p0 \
    CONFIG="$CONFIG" \
    RUN_TAG="$run_tag" \
    ITERS="$ITERS" \
    LR_DECAY_ITERS="$ITERS" \
    SEED="$SEED" \
    NUM_MINIBATCHES="$NUM_MINIBATCHES" \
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
    SCHEDULER_INIT_OPEN_BIAS="$open_bias" \
    GRAPH_GRAD_MODE="$grad_mode" \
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

echo "[$(date '+%F %T')] === S8 8v16 Iso-Density Hard Queue BEGIN (ITERS=${ITERS}, SEED=${SEED}, MB=${NUM_MINIBATCHES}, LR=${LR_START}->${LR_END}) ==="

run_job "s8-8v16-nocomm-r1"    "zero"    "0"   "st"  ""
run_job "s8-8v16-full-mem-r1"  "full"    "30"  "st"  ""
run_job "s8-8v16-ours-gppo-r1" "learned" "300" "ppo" "0.8"

echo "[$(date '+%F %T')] === S8 8v16 Iso-Density Hard Queue SUMMARY ==="
for line in "${SUMMARY[@]}"; do
  echo "  $line"
done
echo "[$(date '+%F %T')] === S8 8v16 Iso-Density Hard Queue END ==="
