# MATE

MATE is a self-contained, batched PyTorch implementation of the
Multi-Agent Tracking Environment. It executes many independent environments as
tensor operations on CPU or CUDA and does not depend on Gym or NumPy.

## Installation

Python 3.8 or newer is required. PyTorch and PyYAML are installed as package
dependencies.

```bash
pip install -e .
```

## PPO training

Run one 600-step PPO iteration with 32 parallel environments and deterministic
evaluation on eight episodes:

```bash
python -m mate.algorithms.train \
  --config MATE-4v8-9.yaml \
  --num-envs 32 \
  --steps 600 \
  --iterations 1 \
  --device cuda
```

The trainer writes `metrics.jsonl`, `run_config.json`, and latest/best
checkpoints under a timestamped directory in `runs/`. Continue a run with
`--resume path/to/checkpoint_latest.pt` and the same `--output-dir`.

## SwanLab training-time tracking

The trainer can send each completed PPO update directly to SwanLab using the
standard SDK calls `swanlab.init`, `swanlab.log`, and `swanlab.finish`. Log in on
the machine that runs training, install the SDK in that same environment, then
start training with `--swanlab`:

```bash
python -m pip install swanlab
python -m mate.algorithms.train \
  --config MATE-4v8-9-obstacles-moderate.yaml \
  --num-envs 32 --steps 600 --iterations 5000 --device cuda \
  --seed 20261125 \
  --zero-movement-penalty 0.02 \
  --entropy-coef-start 0.01 --entropy-coef-end 0.001 \
  --entropy-decay-iterations 60 \
  --eval-every 25 --eval-episodes 16 --eval-envs 4 \
  --output-dir runs/large-retrain-swanlab-20261201 \
  --swanlab --swanlab-project MultiTargetTracking \
  --swanlab-workspace AXia_Boy \
  --swanlab-name large-retrain-swanlab-20261201 --swanlab-mode online
```

The local JSONL/CSV files and checkpoints are still written as before. The
SwanLab run receives the initial evaluation and then one scalar batch after
each PPO update, with the update number used as the SwanLab step. The old
`scripts/import_to_swanlab.py` remains available only for legacy JSONL replay;
new training should use the direct integration above.
