#!/usr/bin/env bash
set -euo pipefail

# Stage 1: V3-Base validation on MATE-4v8-9-mobile.yaml
# Usage (ONLY after user approval):
#   STAGE1_PHASE=quarantine bash experiments/stage1_v3_base.sh   # 250-iter health check
#   STAGE1_PHASE=full       bash experiments/stage1_v3_base.sh   # 800-iter full baseline

cd /home/sim/matev2
PYTHON_BIN="${PYTHON_BIN:-/home/sim/venvs/mate_swanlab_20261201/bin/python}"
PHASE="${STAGE1_PHASE:-quarantine}"
SEED="${SEED:-0}"
RUN_TAG="${RUN_TAG:-r2}"

if [[ "$PHASE" == "quarantine" ]]; then
  ITERS=250
  RUN_NAME="v3-stage1-quarantine-${RUN_TAG}-250iter-seed${SEED}"
elif [[ "$PHASE" == "full" ]]; then
  ITERS=800
  RUN_NAME="v3-stage1-base-${RUN_TAG}-800iter-seed${SEED}"
else
  echo "Unknown STAGE1_PHASE=$PHASE (expected quarantine or full)" >&2
  exit 1
fi

OUTPUT_DIR="runs/${RUN_NAME}"

exec "$PYTHON_BIN" -u -m mate.algorithms.train \
  --config MATE-4v8-9-mobile.yaml \
  --num-envs 16 \
  --steps 600 \
  --iterations "$ITERS" \
  --device cuda \
  --seed "$SEED" \
  --learning-rate 2e-3 \
  --lr-end 4e-4 \
  --lr-decay-iterations "$ITERS" \
  --lr-schedule cosine \
  --scheduler-lr 2e-4 \
  --scheduler-weight-decay 1e-4 \
  --ppo-epochs 5 \
  --num-minibatches 2 \
  --target-kl 0.06 \
  --cost-advantage-weight 3.0 \
  --boundary-overflow-cost 0.4 \
  --collision-stick-cost 0.30 \
  --clearance-safe-margin 80.0 \
  --clearance-cost-weight 0.20 \
  --task-completion-bonus 3.0 \
  --freeze-graph-iterations 30 \
  --graph-mode learned \
  --entropy-coef-start 0.01 \
  --entropy-coef-end 0.001 \
  --entropy-decay-iterations 200 \
  --eval-every 10 \
  --eval-episodes 16 \
  --eval-envs 16 \
  --swanlab \
  --swanlab-project MultiTargetTracking \
  --swanlab-workspace AXia_Boy \
  --swanlab-mode online \
  --swanlab-name "$RUN_NAME" \
  --output-dir "$OUTPUT_DIR"
