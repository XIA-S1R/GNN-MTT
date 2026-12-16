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
