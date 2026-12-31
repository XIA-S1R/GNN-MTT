#!/usr/bin/env bash
set -uo pipefail

# Unattended fair A/B comparison queue for S6 v6.3 (MATE-4v8-9-mobile-hard.yaml)
# Zero short-horizon bias:
#   - Stage 0 (shared warmup, iter 1..300, ~35m): identical full-graph warmup under the
#     uncompressed 1200-iter LR, 500-iter entropy, and 800-iter clearance schedules.
#   - Arm A (st_epoch0, iter 301..700, ~46m): resumes exact Stage-0 checkpoint/optimizer/RNG,
#     locks rollout graph across PPO epochs, ST grad on Epoch 0 only.
#   - Arm B (ppo,       iter 301..700, ~46m): resumes exact Stage-0 checkpoint/optimizer/RNG,
#     locks rollout graph across PPO epochs, Discrete-Graph PPO using receiver CMDP advantage.
# Both arms run 400 post-unfreeze iters (4x the v6.2 iter 330..400 collapse window) and are
# directly resumable straight to 1200 iters!
# Usage:
#   nohup setsid bash experiments/run_s6_v63_ab_queue.sh > runs/s6_v63_ab_queue_seed0.log 2>&1 < /dev/null &

cd /home/sim/matev2 || exit 1

SEED="${SEED:-0}"
CONFIG="${CONFIG:-MATE-4v8-9-mobile-hard.yaml}"
LR_START="${LR_START:-7e-4}"
LR_END="${LR_END:-1.5e-4}"
LR_DECAY_ITERS="${LR_DECAY_ITERS:-1200}"
WARMUP_ITERS="${WARMUP_ITERS:-300}"
BRANCH_ITERS="${BRANCH_ITERS:-400}"

WARMUP_NAME="v5-stage1-p0-hard-ours-v63-warmup${WARMUP_ITERS}-seed${SEED}"
WARMUP_CKPT="runs/${WARMUP_NAME}/checkpoint_latest.pt"

mkdir -p runs
SUMMARY=()

run_stage() {
  local run_name="$1"
  local iters="$2"
  local grad_mode="$3"
  local resume_ckpt="$4"

  local out_dir="runs/${run_name}"
  local log_file="runs/${run_name}.log"

  if [[ -f "${out_dir}/checkpoint_latest.pt" ]]; then
    if [[ -n "$resume_ckpt" ]]; then
      echo "[$(date '+%F %T')] SKIP ${run_name} (checkpoint_latest.pt exists)"
      SUMMARY+=("SKIP  | ${run_name} | existing")
      return 0
    else
      echo "[$(date '+%F %T')] SKIP ${run_name} (warmup checkpoint_latest.pt exists)"
      SUMMARY+=("SKIP  | ${run_name} | existing")
      return 0
    fi
  fi

  if [[ -n "$resume_ckpt" && ! -f "$resume_ckpt" ]]; then
    echo "[$(date '+%F %T')] FAIL  ${run_name} (missing resume ckpt ${resume_ckpt})"
    SUMMARY+=("FAIL  | ${run_name} | missing resume ckpt")
    return 1
  fi

  echo "[$(date '+%F %T')] START ${run_name} | config=${CONFIG} iters=${iters} lr_decay=${LR_DECAY_ITERS} freeze=${WARMUP_ITERS} open_bias=0.8 grad_mode=${grad_mode} resume=${resume_ckpt:-none}"
  local t0
  t0=$(date +%s)

  (
    STAGE1_PHASE=v5_p0 \
    CONFIG="$CONFIG" \
    RUN_NAME_OVERRIDE="$run_name" \
    ITERS="$iters" \
    LR_DECAY_ITERS="$LR_DECAY_ITERS" \
    SEED="$SEED" \
    HIDE_OBS_PROGRESS=1 \
    LR_START="$LR_START" \
    LR_END="$LR_END" \
    SAFETY_BUDGET=0.003 \
    SAFETY_LAMBDA_INIT=1.5 \
    SAFETY_LAMBDA_MIN=0.5 \
    COLLISION_HIT_COST=2.5 \
    CLEARANCE_COST_WEIGHT_END=0.05 \
    GRAPH_MODE=learned \
    CRITIC_MODE=centralized \
    COMM_AGG=attention \
    FREEZE_ITERS="$WARMUP_ITERS" \
    USE_COMM_MEMORY=1 \
    SCHEDULER_INIT_OPEN_BIAS=0.8 \
    GRAPH_GRAD_MODE="$grad_mode" \
    RESUME_CKPT="$resume_ckpt" \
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
  return $rc
}

echo "[$(date '+%F %T')] === S6 v6.3 Fair A/B Queue BEGIN (WARMUP=${WARMUP_ITERS}, BRANCH=${BRANCH_ITERS}, LR_DECAY=${LR_DECAY_ITERS}, SEED=${SEED}) ==="

if run_stage "${WARMUP_NAME}" "${WARMUP_ITERS}" "st" ""; then
  run_stage "v5-stage1-p0-hard-ours-v63-step0-r1-$((WARMUP_ITERS + BRANCH_ITERS))iter-seed${SEED}" "${BRANCH_ITERS}" "st_epoch0" "${WARMUP_CKPT}" || true
  run_stage "v5-stage1-p0-hard-ours-v63-gppo-r1-$((WARMUP_ITERS + BRANCH_ITERS))iter-seed${SEED}"  "${BRANCH_ITERS}" "ppo"       "${WARMUP_CKPT}" || true
fi

echo "[$(date '+%F %T')] === S6 v6.3 Fair A/B Queue SUMMARY ==="
for line in "${SUMMARY[@]}"; do
  echo "  $line"
done
echo "[$(date '+%F %T')] === S6 v6.3 Fair A/B Queue END ==="
