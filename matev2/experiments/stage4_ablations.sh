#!/usr/bin/env bash
set -euo pipefail

# Stage 4: Component Ablations + Deterministic Replay Visualization
# Usage (ONLY after user approval):
#   ABLATIONS="no_bonus no_freeze no_lr_decay" SEED=0 bash experiments/stage4_ablations.sh

cd /home/sim/matev2
PYTHON_BIN="${PYTHON_BIN:-/home/sim/venvs/mate_swanlab_20261201/bin/python}"
ITERS="${ITERS:-800}"
SEED="${SEED:-0}"
ABLATIONS=(${ABLATIONS:-no_bonus no_freeze no_lr_decay})

for abl in "${ABLATIONS[@]}"; do
  RUN_NAME="v3-stage4-abl-${abl}-${ITERS}iter-seed${SEED}"
  OUTPUT_DIR="runs/${RUN_NAME}"
  if [[ -f "${OUTPUT_DIR}/checkpoint_latest.pt" ]]; then
    echo "SKIP existing ${OUTPUT_DIR}"
    continue
  fi

  extra_args=()
  case "$abl" in
    no_bonus)
      extra_args+=(--task-completion-bonus 0.0 --freeze-graph-iterations 30 --lr-end 4e-4 --lr-decay-iterations "$ITERS" --lr-schedule cosine)
      ;;
    no_freeze)
      extra_args+=(--task-completion-bonus 3.0 --freeze-graph-iterations 0 --lr-end 4e-4 --lr-decay-iterations "$ITERS" --lr-schedule cosine)
      ;;
    no_lr_decay)
      extra_args+=(--task-completion-bonus 3.0 --freeze-graph-iterations 30)
      ;;
    *)
      echo "Unknown ablation: $abl" >&2
      exit 1
      ;;
  esac

  echo "=== START ${RUN_NAME} ==="
  "$PYTHON_BIN" -u -m mate.algorithms.train \
    --config MATE-4v8-9-mobile.yaml \
    --num-envs 16 \
    --steps 600 \
    --iterations "$ITERS" \
    --device cuda \
    --seed "$SEED" \
    --learning-rate 2e-3 \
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
    --output-dir "$OUTPUT_DIR" \
    "${extra_args[@]}"
done

# Deterministic replay on best checkpoint (example for Stage 1 or Stage 3 checkpoint):
# "$PYTHON_BIN" analysis/replay_deterministic_eval.py \
#   --checkpoint runs/v3-stage1-base-r2-800iter-seed0/checkpoint_best.pt \
#   --episodes 16 --num-envs 16 --seed 100800 --device cuda
