#!/usr/bin/env bash
set -euo pipefail

# Stage 1: V4 structural validation & full baseline on MATE-4v8-9-mobile.yaml
# Usage (ONLY after user approval):
#   STAGE1_PHASE=v4a_entity    bash experiments/stage1_v3_base.sh   # 250-iter Entity-Attention + Psi/Psi_m
#   STAGE1_PHASE=v4a_full      bash experiments/stage1_v3_base.sh   # 800-iter Entity-Attention + Route A (fixed beta=3.0)
#   STAGE1_PHASE=v4b_pid       bash experiments/stage1_v3_base.sh   # 250-iter + PID-Lagrangian + soft clearance
#   STAGE1_PHASE=full          bash experiments/stage1_v3_base.sh   # 1200-iter full V4 baseline (PID-Lagrangian)
#   STAGE1_PHASE=v4_harvest_ft   bash experiments/stage1_v3_base.sh # 250-iter warm-start harvest reward check
#   STAGE1_PHASE=v4_harvest_full bash experiments/stage1_v3_base.sh # 1200-iter from-scratch harvest reward + PID baseline
#   STAGE1_PHASE=v4_pbrs         bash experiments/stage1_v3_base.sh # 1200-iter PBRS (B=40, alpha=0.5) + 128-Actor + 256-Critic
#   STAGE1_PHASE=v4_pbrs_anneal  bash experiments/stage1_v3_base.sh # 1400-iter Dense->PBRS (B=80) annealed reward + 128-Actor + 256-Critic

cd /home/sim/matev2
PYTHON_BIN="${PYTHON_BIN:-/home/sim/venvs/mate_swanlab_20261201/bin/python}"
PHASE="${STAGE1_PHASE:-v4b_pid}"
SEED="${SEED:-0}"
RUN_TAG="${RUN_TAG:-r1}"

extra_safety_args=()
case "$PHASE" in
  v4a_entity)
    ITERS=250
    RUN_NAME="v4-stage1a-entity-${RUN_TAG}-250iter-seed${SEED}"
    extra_safety_args+=(
      --cost-advantage-weight 3.0
      --collision-stick-cost 0.25
      --clearance-cost-weight 0.10
      --clearance-safe-margin 50.0
    )
    ;;
  v4a_full)
    ITERS=800
    RUN_NAME="v4-stage1a-entity-${RUN_TAG}-800iter-seed${SEED}"
    extra_safety_args+=(
      --cost-advantage-weight 3.0
      --collision-stick-cost 0.25
      --clearance-cost-weight 0.10
      --clearance-safe-margin 50.0
    )
    ;;
  v4b_pid)
    ITERS=250
    RUN_NAME="v4-stage1b-pid-${RUN_TAG}-250iter-seed${SEED}"
    extra_safety_args+=(
      --safety-budget 0.05
      --safety-pid-kp 2.0
      --safety-pid-ki 0.2
      --safety-pid-kd 2.0
      --safety-pid-ema 0.8
      --safety-lambda-init 1.0
      --safety-lambda-max 8.0
      --safety-warmup-iterations 30
      --soft-cost-weight 1.0
      --collision-stick-cost 0.25
      --clearance-cost-weight 0.10
      --clearance-cost-weight-end 0.02
      --clearance-decay-iterations 250
      --clearance-safe-margin 50.0
    )
    ;;
  full)
    ITERS="${ITERS:-1200}"
    RUN_NAME="v4-stage1-pid-${RUN_TAG}-${ITERS}iter-seed${SEED}"
    extra_safety_args+=(
      --safety-budget 0.05
      --safety-pid-kp 2.0
      --safety-pid-ki 0.2
      --safety-pid-kd 2.0
      --safety-pid-ema 0.8
      --safety-lambda-init 1.0
      --safety-lambda-max 8.0
      --safety-warmup-iterations 30
      --soft-cost-weight 1.0
      --boundary-overflow-cost 0.8
      --collision-stick-cost 0.25
      --clearance-cost-weight 0.10
      --clearance-cost-weight-end 0.02
      --clearance-decay-iterations 800
      --clearance-safe-margin 50.0
    )
    ;;
  quarantine)
    ITERS=250
    RUN_NAME="v4-stage1-quarantine-${RUN_TAG}-250iter-seed${SEED}"
    extra_safety_args+=(
      --safety-budget 0.05
      --safety-pid-kp 2.0
      --safety-pid-ki 0.2
      --safety-pid-kd 2.0
      --safety-pid-ema 0.8
      --safety-lambda-init 1.0
      --safety-lambda-max 8.0
      --safety-warmup-iterations 30
      --soft-cost-weight 1.0
      --collision-stick-cost 0.25
      --clearance-cost-weight 0.10
      --clearance-cost-weight-end 0.02
      --clearance-decay-iterations 250
      --clearance-safe-margin 50.0
    )
    ;;
  v4_harvest_ft)
    ITERS="${ITERS:-250}"
    RUN_NAME="v4-harvest-ft-${RUN_TAG}-${ITERS}iter-seed${SEED}"
    INIT_CKPT="${INIT_CKPT:-runs/v4-stage1-pid-r1-1200iter-seed0/checkpoint_best.pt}"
    HIDDEN_DIM=128
    LR_START=6e-4
    LR_END=2e-4
    CRITIC_LR=1.5e-3
    ENTROPY_START=0.005
    ENTROPY_END=0.001
    ENTROPY_DECAY="${ITERS}"
    FREEZE_ITERS=0
    BONUS=15.0
    extra_safety_args+=(
      --init-weights "$INIT_CKPT"
      --tracking-base-reward 0.8
      --tracking-progress-reward 0.8
      --safety-budget 0.05
      --safety-pid-kp 2.0
      --safety-pid-ki 0.2
      --safety-pid-kd 2.0
      --safety-pid-ema 0.8
      --safety-lambda-init 0.5
      --safety-lambda-max 8.0
      --safety-warmup-iterations 15
      --soft-cost-weight 1.0
      --boundary-overflow-cost 0.8
      --collision-stick-cost 0.25
      --clearance-cost-weight 0.05
      --clearance-cost-weight-end 0.02
      --clearance-decay-iterations "$ITERS"
      --clearance-safe-margin 50.0
    )
    ;;
  v4_harvest_full)
    ITERS="${ITERS:-1200}"
    SAFETY_LAMBDA_MIN="${SAFETY_LAMBDA_MIN:-0.25}"
    RUN_NAME="v4-stage1-harvest-${RUN_TAG}-${ITERS}iter-seed${SEED}"
    BONUS=15.0
    extra_safety_args+=(
      --tracking-base-reward 0.8
      --tracking-progress-reward 0.8
      --safety-budget 0.05
      --safety-pid-kp 2.0
      --safety-pid-ki 0.2
      --safety-pid-kd 2.0
      --safety-pid-ema 0.8
      --safety-lambda-init 1.0
      --safety-lambda-min "$SAFETY_LAMBDA_MIN"
      --safety-lambda-max 8.0
      --safety-warmup-iterations 30
      --soft-cost-weight 1.0
      --boundary-overflow-cost 0.8
      --collision-stick-cost 0.25
      --clearance-cost-weight 0.10
      --clearance-cost-weight-end 0.02
      --clearance-decay-iterations 800
      --clearance-safe-margin 50.0
    )
    ;;
  v4_pbrs)
    ITERS="${ITERS:-1200}"
    HIDDEN_DIM="${HIDDEN_DIM:-128}"
    CRITIC_TASK_HIDDEN_DIM="${CRITIC_TASK_HIDDEN_DIM:-256}"
    CRITIC_COST_HIDDEN_DIM="${CRITIC_COST_HIDDEN_DIM:-128}"
    SAFETY_LAMBDA_MIN="${SAFETY_LAMBDA_MIN:-0.25}"
    RUN_NAME="v4-stage1-pbrs-${RUN_TAG}-${ITERS}iter-seed${SEED}"
    extra_safety_args+=(
      --pbrs-reward
      --pbrs-bonus 40.0
      --pbrs-alpha 0.5
      --pbrs-gamma 0.99
      --safety-budget 0.05
      --safety-pid-kp 2.0
      --safety-pid-ki 0.2
      --safety-pid-kd 2.0
      --safety-pid-ema 0.8
      --safety-lambda-init 1.0
      --safety-lambda-min "$SAFETY_LAMBDA_MIN"
      --safety-lambda-max 8.0
      --safety-warmup-iterations 30
      --soft-cost-weight 1.0
      --boundary-overflow-cost 0.8
      --collision-stick-cost 0.25
      --clearance-cost-weight 0.10
      --clearance-cost-weight-end 0.02
      --clearance-decay-iterations 800
      --clearance-safe-margin 50.0
    )
    ;;
  v4_pbrs_anneal)
    ITERS="${ITERS:-1400}"
    HIDDEN_DIM="${HIDDEN_DIM:-128}"
    CRITIC_TASK_HIDDEN_DIM="${CRITIC_TASK_HIDDEN_DIM:-256}"
    CRITIC_COST_HIDDEN_DIM="${CRITIC_COST_HIDDEN_DIM:-128}"
    SAFETY_LAMBDA_MIN="${SAFETY_LAMBDA_MIN:-0.25}"
    ENTROPY_DECAY="${ENTROPY_DECAY:-700}"
    BONUS=15.0
    PBRS_BONUS="${PBRS_BONUS:-80.0}"
    PBRS_ANNEAL_START="${PBRS_ANNEAL_START:-250}"
    PBRS_ANNEAL_END="${PBRS_ANNEAL_END:-650}"
    RUN_NAME="v4-stage1-pbrs-anneal-${RUN_TAG}-${ITERS}iter-seed${SEED}"
    extra_safety_args+=(
      --tracking-base-reward 0.8
      --tracking-progress-reward 0.8
      --pbrs-reward
      --pbrs-bonus "$PBRS_BONUS"
      --pbrs-alpha 0.5
      --pbrs-gamma 0.99
      --pbrs-anneal-start "$PBRS_ANNEAL_START"
      --pbrs-anneal-end "$PBRS_ANNEAL_END"
      --safety-budget 0.05
      --safety-pid-kp 2.0
      --safety-pid-ki 0.2
      --safety-pid-kd 2.0
      --safety-pid-ema 0.8
      --safety-lambda-init 1.0
      --safety-lambda-min "$SAFETY_LAMBDA_MIN"
      --safety-lambda-max 8.0
      --safety-warmup-iterations 30
      --soft-cost-weight 1.0
      --boundary-overflow-cost 0.8
      --collision-stick-cost 0.25
      --clearance-cost-weight 0.10
      --clearance-cost-weight-end 0.02
      --clearance-decay-iterations 800
      --clearance-safe-margin 50.0
    )
    ;;
  v5_p0)
    ITERS="${ITERS:-1200}"
    HIDDEN_DIM="${HIDDEN_DIM:-128}"
    CRITIC_TASK_HIDDEN_DIM="${CRITIC_TASK_HIDDEN_DIM:-256}"
    CRITIC_COST_HIDDEN_DIM="${CRITIC_COST_HIDDEN_DIM:-128}"
    LR_START="${LR_START:-1e-3}"
    LR_END="${LR_END:-2e-4}"
    ENTROPY_DECAY="${ENTROPY_DECAY:-500}"
    SAFETY_BUDGET="${SAFETY_BUDGET:-0.02}"
    SAFETY_LAMBDA_INIT="${SAFETY_LAMBDA_INIT:-1.5}"
    SAFETY_LAMBDA_MIN="${SAFETY_LAMBDA_MIN:-0.5}"
    COLLISION_HIT_COST="${COLLISION_HIT_COST:-0.5}"
    CLEARANCE_COST_WEIGHT_END="${CLEARANCE_COST_WEIGHT_END:-0.02}"
    BONUS="${BONUS:-15.0}"
    TASK_LOCAL_WEIGHT="${TASK_LOCAL_WEIGHT:-0.7}"
    HIDE_OBS_PROGRESS="${HIDE_OBS_PROGRESS:-0}"
    RUN_NAME="v5-stage1-p0-${RUN_TAG}-${ITERS}iter-seed${SEED}"
    extra_safety_args+=(
      --action-head-mode factorized
      --tracking-base-reward 0.8
      --tracking-progress-reward 0.8
      --task-local-weight "$TASK_LOCAL_WEIGHT"
      --safety-budget "$SAFETY_BUDGET"
      --safety-pid-kp 2.0
      --safety-pid-ki 0.2
      --safety-pid-kd 2.0
      --safety-pid-ema 0.8
      --safety-lambda-init "$SAFETY_LAMBDA_INIT"
      --safety-lambda-min "$SAFETY_LAMBDA_MIN"
      --safety-lambda-max 8.0
      --safety-warmup-iterations 30
      --soft-cost-weight 1.0
      --boundary-overflow-cost 0.8
      --collision-hit-cost "$COLLISION_HIT_COST"
      --collision-stick-cost 0.25
      --clearance-cost-weight 0.10
      --clearance-cost-weight-end "$CLEARANCE_COST_WEIGHT_END"
      --clearance-decay-iterations 800
      --clearance-safe-margin 50.0
    )
    if [[ "$HIDE_OBS_PROGRESS" == "1" || "$HIDE_OBS_PROGRESS" == "true" ]]; then
      extra_safety_args+=(--hide-obs-progress)
    fi
    ;;
  *)
    echo "Unknown STAGE1_PHASE=$PHASE (expected v4a_entity, v4a_full, v4b_pid, full, quarantine, v4_harvest_ft, v4_harvest_full, v4_pbrs, v4_pbrs_anneal, or v5_p0)" >&2
    exit 1
    ;;
esac

OUTPUT_DIR="runs/${RUN_NAME}"
if [[ -n "${RUN_NAME_OVERRIDE:-}" ]]; then
  RUN_NAME="${RUN_NAME_OVERRIDE}"
  OUTPUT_DIR="runs/${RUN_NAME}"
fi
HIDDEN_DIM="${HIDDEN_DIM:-256}"
CRITIC_TASK_HIDDEN_DIM="${CRITIC_TASK_HIDDEN_DIM:-256}"
CRITIC_COST_HIDDEN_DIM="${CRITIC_COST_HIDDEN_DIM:-128}"
LR_START="${LR_START:-2e-3}"
LR_END="${LR_END:-4e-4}"
LR_DECAY_ITERS="${LR_DECAY_ITERS:-$ITERS}"
NUM_MINIBATCHES="${NUM_MINIBATCHES:-2}"
CRITIC_LR_ARG=()
if [[ -n "${CRITIC_LR:-}" ]]; then
  CRITIC_LR_ARG=(--critic-lr "$CRITIC_LR")
fi
ENTROPY_START="${ENTROPY_START:-0.01}"
ENTROPY_END="${ENTROPY_END:-0.001}"
ENTROPY_DECAY="${ENTROPY_DECAY:-400}"
FREEZE_ITERS="${FREEZE_ITERS:-30}"
BONUS="${BONUS:-3.0}"
GRAPH_MODE="${GRAPH_MODE:-learned}"
CRITIC_MODE="${CRITIC_MODE:-centralized}"
COMM_AGG="${COMM_AGG:-attention}"
FIXED_GRAPH_DENSITY="${FIXED_GRAPH_DENSITY:-}"
COMM_BUDGET="${COMM_BUDGET:-}"
COMM_WARMUP_ITERS="${COMM_WARMUP_ITERS:-}"
USE_COMM_MEMORY="${USE_COMM_MEMORY:-0}"
SCHEDULER_INIT_OPEN_BIAS="${SCHEDULER_INIT_OPEN_BIAS:-}"
GRAPH_GRAD_MODE="${GRAPH_GRAD_MODE:-st}"
RESUME_CKPT="${RESUME_CKPT:-}"
extra_graph_args=()
if [[ -n "$FIXED_GRAPH_DENSITY" ]]; then
  extra_graph_args+=(--fixed-graph-density "$FIXED_GRAPH_DENSITY")
fi
if [[ -n "$COMM_BUDGET" ]]; then
  extra_graph_args+=(--comm-budget "$COMM_BUDGET")
fi
if [[ -n "$COMM_WARMUP_ITERS" ]]; then
  extra_graph_args+=(--comm-warmup-iterations "$COMM_WARMUP_ITERS")
fi
if [[ "$USE_COMM_MEMORY" == "1" || "$USE_COMM_MEMORY" == "true" ]]; then
  extra_graph_args+=(--use-comm-memory)
fi
if [[ -n "$SCHEDULER_INIT_OPEN_BIAS" ]]; then
  extra_graph_args+=(--scheduler-init-open-bias "$SCHEDULER_INIT_OPEN_BIAS")
fi
extra_graph_args+=(--graph-grad-mode "$GRAPH_GRAD_MODE")
if [[ -n "$RESUME_CKPT" ]]; then
  extra_graph_args+=(--resume "$RESUME_CKPT")
fi

CONFIG="${CONFIG:-MATE-4v8-9-mobile.yaml}"
exec "$PYTHON_BIN" -u -m mate.algorithms.train \
  --config "$CONFIG" \
  --num-envs 16 \
  --steps 600 \
  --iterations "$ITERS" \
  --device cuda \
  --seed "$SEED" \
  --encoder-type entity \
  --hidden-dim "$HIDDEN_DIM" \
  --critic-task-hidden-dim "$CRITIC_TASK_HIDDEN_DIM" \
  --critic-cost-hidden-dim "$CRITIC_COST_HIDDEN_DIM" \
  --learning-rate "$LR_START" \
  --lr-end "$LR_END" \
  --lr-decay-iterations "$LR_DECAY_ITERS" \
  --lr-schedule cosine \
  --scheduler-lr 2e-4 \
  --scheduler-weight-decay 1e-4 \
  --ppo-epochs 5 \
  --num-minibatches "$NUM_MINIBATCHES" \
  --target-kl 0.06 \
  --boundary-overflow-cost 0.4 \
  --task-completion-bonus "$BONUS" \
  --freeze-graph-iterations "$FREEZE_ITERS" \
  --graph-mode "$GRAPH_MODE" \
  --critic-mode "$CRITIC_MODE" \
  --comm-agg "$COMM_AGG" \
  --entropy-coef-start "$ENTROPY_START" \
  --entropy-coef-end "$ENTROPY_END" \
  --entropy-decay-iterations "$ENTROPY_DECAY" \
  --eval-every 10 \
  --eval-episodes 16 \
  --eval-envs 16 \
  --swanlab \
  --swanlab-project MultiTargetTracking \
  --swanlab-workspace AXia_Boy \
  --swanlab-mode online \
  --swanlab-name "$RUN_NAME" \
  --output-dir "$OUTPUT_DIR" \
  "${CRITIC_LR_ARG[@]}" \
  "${extra_graph_args[@]}" \
  "${extra_safety_args[@]}"
