#!/usr/bin/env bash
set -euo pipefail

# Stage 4: Component Ablations + Deterministic Replay Visualization
# Usage (ONLY after user approval):
#   ABLATIONS="mlp_encoder static_safety no_harvest no_freeze" SEED=0 bash experiments/stage4_ablations.sh

cd /home/sim/matev2
PYTHON_BIN="${PYTHON_BIN:-/home/sim/venvs/mate_swanlab_20261201/bin/python}"
ITERS="${ITERS:-1200}"
SEED="${SEED:-0}"
ABLATIONS=(${ABLATIONS:-mlp_encoder static_safety no_harvest no_freeze})

for abl in "${ABLATIONS[@]}"; do
  RUN_NAME="v4-stage4-abl-${abl}-${ITERS}iter-seed${SEED}"
  OUTPUT_DIR="runs/${RUN_NAME}"
  if [[ -f "${OUTPUT_DIR}/checkpoint_latest.pt" ]]; then
    echo "SKIP existing ${OUTPUT_DIR}"
    continue
  fi

  extra_args=()
  case "$abl" in
    mlp_encoder)
      extra_args+=(
        --encoder-type mlp
        --safety-budget 0.05 --safety-pid-kp 2.0 --safety-pid-ki 0.2 --safety-pid-kd 2.0
        --safety-pid-ema 0.8 --safety-lambda-init 1.0 --safety-lambda-max 8.0 --safety-warmup-iterations 30
        --soft-cost-weight 1.0 --clearance-cost-weight 0.10 --clearance-cost-weight-end 0.02
        --clearance-decay-iterations 800 --clearance-safe-margin 50.0
        --tracking-base-reward 0.8 --tracking-progress-reward 0.8
        --task-completion-bonus 15.0 --freeze-graph-iterations 30
      )
      ;;
    static_safety)
      extra_args+=(
        --encoder-type entity
        --cost-advantage-weight 3.0 --clearance-cost-weight 0.20 --clearance-safe-margin 80.0
        --tracking-base-reward 0.8 --tracking-progress-reward 0.8
        --task-completion-bonus 15.0 --freeze-graph-iterations 30
      )
      ;;
    no_harvest)
      extra_args+=(
        --encoder-type entity
        --safety-budget 0.05 --safety-pid-kp 2.0 --safety-pid-ki 0.2 --safety-pid-kd 2.0
        --safety-pid-ema 0.8 --safety-lambda-init 1.0 --safety-lambda-max 8.0 --safety-warmup-iterations 30
        --soft-cost-weight 1.0 --clearance-cost-weight 0.10 --clearance-cost-weight-end 0.02
        --clearance-decay-iterations 800 --clearance-safe-margin 50.0
        --tracking-base-reward 1.0 --tracking-progress-reward 0.0
        --task-completion-bonus 3.0 --freeze-graph-iterations 30
      )
      ;;
    no_bonus)
      extra_args+=(
        --encoder-type entity
        --safety-budget 0.05 --safety-pid-kp 2.0 --safety-pid-ki 0.2 --safety-pid-kd 2.0
        --safety-pid-ema 0.8 --safety-lambda-init 1.0 --safety-lambda-max 8.0 --safety-warmup-iterations 30
        --soft-cost-weight 1.0 --clearance-cost-weight 0.10 --clearance-cost-weight-end 0.02
        --clearance-decay-iterations 800 --clearance-safe-margin 50.0
        --tracking-base-reward 1.0 --tracking-progress-reward 0.0
        --task-completion-bonus 0.0 --freeze-graph-iterations 30
      )
      ;;
    no_freeze)
      extra_args+=(
        --encoder-type entity
        --safety-budget 0.05 --safety-pid-kp 2.0 --safety-pid-ki 0.2 --safety-pid-kd 2.0
        --safety-pid-ema 0.8 --safety-lambda-init 1.0 --safety-lambda-max 8.0 --safety-warmup-iterations 30
        --soft-cost-weight 1.0 --clearance-cost-weight 0.10 --clearance-cost-weight-end 0.02
        --clearance-decay-iterations 800 --clearance-safe-margin 50.0
        --tracking-base-reward 0.8 --tracking-progress-reward 0.8
        --task-completion-bonus 15.0 --freeze-graph-iterations 0
      )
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
    --collision-stick-cost 0.25 \
    --boundary-overflow-cost 0.8 \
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
    "${extra_args[@]}"
done

# Deterministic replay on best checkpoint:
# "$PYTHON_BIN" analysis/replay_deterministic_eval.py \
#   --checkpoint runs/v4-stage1-harvest-r1-1200iter-seed0/checkpoint_best.pt \
#   --episodes 16 --num-envs 16 --seed 100800 --device cuda
