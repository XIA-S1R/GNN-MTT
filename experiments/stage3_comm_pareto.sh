#!/usr/bin/env bash
set -euo pipefail

# Stage 3: Dual-Constraint CMDP Communication Budget Pareto Sweep
# Usage (ONLY after user approval):
#   BUDGETS="0.50 0.30 0.15" SEED=0 bash experiments/stage3_comm_pareto.sh

cd /home/sim/matev2
PYTHON_BIN="${PYTHON_BIN:-/home/sim/venvs/mate_swanlab_20261201/bin/python}"
ITERS="${ITERS:-1200}"
SEED="${SEED:-0}"
BUDGETS=(${BUDGETS:-0.50 0.30 0.15})

for rho in "${BUDGETS[@]}"; do
  rho_tag="${rho//./p}"
  RUN_NAME="v4-stage3-budget-${rho_tag}-${ITERS}iter-seed${SEED}"
  OUTPUT_DIR="runs/${RUN_NAME}"
  if [[ -f "${OUTPUT_DIR}/checkpoint_latest.pt" ]]; then
    echo "SKIP existing ${OUTPUT_DIR}"
    continue
  fi

  echo "=== START ${RUN_NAME} (comm_budget=${rho}) ==="
  "$PYTHON_BIN" -u -m mate.algorithms.train \
    --config MATE-4v8-9-mobile.yaml \
    --num-envs 16 \
    --steps 600 \
    --iterations "$ITERS" \
    --device cuda \
    --seed "$SEED" \
    --encoder-type entity \
    --hidden-dim 256 \
    --critic-task-hidden-dim 256 \
    --critic-cost-hidden-dim 128 \
    --learning-rate 2e-3 \
    --lr-end 4e-4 \
    --lr-decay-iterations "$ITERS" \
    --lr-schedule cosine \
    --scheduler-lr 2e-4 \
    --scheduler-weight-decay 1e-4 \
    --ppo-epochs 5 \
    --num-minibatches 2 \
    --target-kl 0.06 \
    --safety-budget 0.05 \
    --safety-pid-kp 2.0 \
    --safety-pid-ki 0.2 \
    --safety-pid-kd 2.0 \
    --safety-pid-ema 0.8 \
    --safety-lambda-init 1.0 \
    --safety-lambda-max 8.0 \
    --safety-warmup-iterations 30 \
    --soft-cost-weight 1.0 \
    --collision-stick-cost 0.25 \
    --clearance-cost-weight 0.10 \
    --clearance-cost-weight-end 0.02 \
    --clearance-decay-iterations 800 \
    --clearance-safe-margin 50.0 \
    --boundary-overflow-cost 0.8 \
    --tracking-base-reward 0.8 \
    --tracking-progress-reward 0.8 \
    --task-completion-bonus 15.0 \
    --freeze-graph-iterations 30 \
    --graph-mode learned \
    --comm-budget "$rho" \
    --comm-warmup-iterations 50 \
    --comm-lambda-lr 0.02 \
    --comm-lambda-max 5.0 \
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
    --output-dir "$OUTPUT_DIR"
done
