#!/usr/bin/env bash
set -euo pipefail

# Stage 1: V4 structural validation & full baseline on MATE-4v8-9-mobile.yaml
# Usage (ONLY after user approval):
#   STAGE1_PHASE=v4a_entity bash experiments/stage1_v3_base.sh   # 250-iter Entity-Attention + Psi/Psi_m
#   STAGE1_PHASE=v4b_pid    bash experiments/stage1_v3_base.sh   # 250-iter + PID-Lagrangian + soft clearance
#   STAGE1_PHASE=full       bash experiments/stage1_v3_base.sh   # 800-iter full V4 baseline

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
    ITERS=800
    RUN_NAME="v4-stage1-base-${RUN_TAG}-800iter-seed${SEED}"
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
      --clearance-decay-iterations 600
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
  *)
    echo "Unknown STAGE1_PHASE=$PHASE (expected v4a_entity, v4b_pid, full, or quarantine)" >&2
    exit 1
    ;;
esac

OUTPUT_DIR="runs/${RUN_NAME}"

exec "$PYTHON_BIN" -u -m mate.algorithms.train \
  --config MATE-4v8-9-mobile.yaml \
  --num-envs 16 \
  --steps 600 \
  --iterations "$ITERS" \
  --device cuda \
  --seed "$SEED" \
  --encoder-type entity \
  --learning-rate 2e-3 \
  --lr-end 4e-4 \
  --lr-decay-iterations "$ITERS" \
  --lr-schedule cosine \
  --scheduler-lr 2e-4 \
  --scheduler-weight-decay 1e-4 \
  --ppo-epochs 5 \
  --num-minibatches 2 \
  --target-kl 0.06 \
  --boundary-overflow-cost 0.4 \
  --task-completion-bonus 3.0 \
  --freeze-graph-iterations 30 \
  --graph-mode learned \
  --entropy-coef-start 0.01 \
  --entropy-coef-end 0.001 \
  --entropy-decay-iterations 400 \
  --eval-every 10 \
  --eval-episodes 16 \
  --eval-envs 16 \
  --swanlab \
  --swanlab-project MultiTargetTracking \
  --swanlab-workspace AXia_Boy \
  --swanlab-mode online \
  --swanlab-name "$RUN_NAME" \
  --output-dir "$OUTPUT_DIR" \
  "${extra_safety_args[@]}"
