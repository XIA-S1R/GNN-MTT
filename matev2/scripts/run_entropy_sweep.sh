#!/usr/bin/env bash
set -euo pipefail
trap 'status=$?; echo "LAUNCHER_EXIT status=$status time=$(date -Is)"' EXIT

cd /home/sim/matev2

base_checkpoint="runs/mate4v8-9-collision-feedback-100iter-seed0/checkpoint_best.pt"
output_root="runs/entropy-sweep-20261105"
total_iterations="${SWEEP_ITERATIONS:-60}"
python_bin="/home/sim/miniconda3/envs/sim/bin/python"
learning_rates=(0.0003 0.001 0.005)
ppo_epochs=(1 3 5)

mkdir -p "$output_root"

for learning_rate in "${learning_rates[@]}"; do
  lr_tag="${learning_rate//./p}"
  for epochs in "${ppo_epochs[@]}"; do
    run_dir="$output_root/lr-${lr_tag}-epochs-${epochs}"
    if [[ -f "$run_dir/checkpoint_latest.pt" ]]; then
      completed="$($python_bin -c "import torch; print(int(torch.load('$run_dir/checkpoint_latest.pt', map_location='cpu', weights_only=False).get('entropy_schedule_step', 0)))")"
      remaining=$((total_iterations - completed))
      if (( remaining <= 0 )); then
        echo "SKIP lr=$learning_rate epochs=$epochs completed=$completed"
        continue
      fi
      resume_checkpoint="$run_dir/checkpoint_latest.pt"
      reset_optimizer=0
    else
      remaining="$total_iterations"
      resume_checkpoint="$base_checkpoint"
      reset_optimizer=1
    fi

    echo "START lr=$learning_rate epochs=$epochs remaining=$remaining resume=$resume_checkpoint"
    command=(
      "$python_bin" -u -m mate.algorithms.train \
      --config MATE-4v8-9.yaml \
      --num-envs 32 \
      --steps 600 \
      --iterations "$remaining" \
      --device cuda \
      --seed 0 \
      --learning-rate "$learning_rate" \
      --ppo-epochs "$epochs" \
      --entropy-coef-start 0.01 \
      --entropy-coef-end 0.001 \
      --entropy-decay-iterations "$total_iterations" \
      --eval-every 10 \
      --eval-episodes 24 \
      --eval-envs 8 \
      --output-dir "$run_dir" \
      --resume "$resume_checkpoint"
    )
    if (( reset_optimizer )); then
      command+=(--reset-optimizer)
    fi
    "${command[@]}"
    echo "DONE lr=$learning_rate epochs=$epochs"
  done
done

echo "All learning-rate / PPO-epoch trials finished."
