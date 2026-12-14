"""Import MATE JSONL training metrics into SwanLab.

The importer is intentionally separate from the trainer so an existing run can
be uploaded without rerunning training. With ``--follow`` it can also monitor
new records appended by a still-running trainer.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Optional


DEFAULT_METRICS = {
    "mean_return",
    "mean_reward",
    "raw_env_reward_mean",
    "movement_penalty_mean",
    "rollout_zero_movement_action_rate",
    "commanded_translation_norm_mean",
    "entropy_pan_zoom",
    "entropy_movement",
    "value_loss",
    "value_explained_variance",
    "value_prediction_rmse",
    "approx_kl",
    "clip_fraction",
    "grad_norm",
    "collision_episode_rate",
    "mean_first_collision_step",
    "completed_episode_coverage_rate",
    "completed_episode_success_rate",
    "eval_mean_return",
    "eval_collision_rate",
    "eval_coverage_rate",
    "eval_success_rate",
    "eval_movement_zero_rate",
    "eval_commanded_translation_norm_mean",
    "best_eval_return",
}


def _finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        value = float(value)
        return value if math.isfinite(value) else None
    return None


def _iter_records(path: Path, *, start_iteration: int) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            iteration = _finite_number(record.get("iteration"))
            if iteration is None or iteration < start_iteration:
                continue
            yield record


def _metric_payload(record: Dict[str, Any], *, include_action_rates: bool) -> Dict[str, float]:
    payload: Dict[str, float] = {}
    for key, value in record.items():
        if key in {"iteration", "seed", "num_envs", "rollout_steps", "environment_transitions", "agent_transitions"}:
            continue
        if not include_action_rates and "_action_" in key and key.endswith("_rate"):
            continue
        numeric = _finite_number(value)
        if numeric is not None:
            payload[key] = numeric
    return payload


def _default_payload(record: Dict[str, Any]) -> Dict[str, float]:
    payload = _metric_payload(record, include_action_rates=False)
    return {key: value for key, value in payload.items() if key in DEFAULT_METRICS}


def _load_config(run_dir: Path) -> Dict[str, Any]:
    config_path = run_dir / "run_config.json"
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    return config if isinstance(config, dict) else {}


def _load_swanlab() -> Any:
    try:
        return importlib.import_module("swanlab")
    except ImportError as exc:
        raise RuntimeError(
            "SwanLab SDK is not installed. Install it with "
            "`python -m pip install swanlab`, then rerun this command."
        ) from exc


def _start_run(
    swanlab: Any,
    *,
    project: str,
    experiment_name: str,
    config: Dict[str, Any],
    mode: Optional[str],
) -> None:
    init_kwargs = {
        "project": project,
        "name": experiment_name,
        "config": config,
    }
    if mode is not None:
        init_kwargs["mode"] = mode
    swanlab.init(
        **init_kwargs,
    )


def _send_record(
    swanlab: Any,
    record: Dict[str, Any],
    *,
    all_scalars: bool,
    include_action_rates: bool,
) -> None:
    payload = _metric_payload(record, include_action_rates=include_action_rates) if all_scalars else _default_payload(record)
    if not payload:
        return
    iteration = int(record["iteration"])
    payload["_phase"] = 0.0 if record.get("phase") == "train" else 1.0
    swanlab.log(payload, step=iteration)


def import_run(
    *,
    run_dir: Path,
    project: str,
    experiment_name: str,
    start_iteration: int,
    all_scalars: bool,
    include_action_rates: bool,
    follow: bool,
    poll_seconds: float,
    mode: Optional[str],
) -> int:
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"metrics file not found: {metrics_path}")

    swanlab = _load_swanlab()
    config = _load_config(run_dir)
    config["imported_from"] = str(metrics_path.resolve())
    config["importer"] = "matev2/scripts/import_to_swanlab.py"
    _start_run(
        swanlab,
        project=project,
        experiment_name=experiment_name,
        config=config,
        mode=mode,
    )

    sent = 0
    next_iteration = start_iteration
    while True:
        records = list(_iter_records(metrics_path, start_iteration=next_iteration))
        for record in records:
            _send_record(
                swanlab,
                record,
                all_scalars=all_scalars,
                include_action_rates=include_action_rates,
            )
            sent += 1
            next_iteration = int(record["iteration"]) + 1
        if not follow:
            break
        time.sleep(poll_seconds)

    finish = getattr(swanlab, "finish", None)
    if callable(finish) and not follow:
        finish()
    return sent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Run directory containing metrics.jsonl")
    parser.add_argument("--project", default="matev2-training")
    parser.add_argument("--experiment-name")
    parser.add_argument("--start-iteration", type=int, default=0)
    parser.add_argument(
        "--all-scalars",
        action="store_true",
        help="Log every numeric field instead of the compact supervision set.",
    )
    parser.add_argument(
        "--include-action-rates",
        action="store_true",
        help="Include the 25-bin action distribution fields.",
    )
    parser.add_argument(
        "--follow",
        action="store_true",
        help="Keep polling metrics.jsonl and log records appended by training.",
    )
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument(
        "--mode",
        choices=("online", "local", "offline", "disabled"),
        help="SwanLab run mode. Omit to use the SDK default (online).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.start_iteration < 0:
        raise SystemExit("--start-iteration must be nonnegative")
    if args.poll_seconds <= 0:
        raise SystemExit("--poll-seconds must be positive")
    experiment_name = args.experiment_name or args.run_dir.resolve().name
    sent = import_run(
        run_dir=args.run_dir,
        project=args.project,
        experiment_name=experiment_name,
        start_iteration=args.start_iteration,
        all_scalars=args.all_scalars,
        include_action_rates=args.include_action_rates,
        follow=args.follow,
        poll_seconds=args.poll_seconds,
        mode=args.mode,
    )
    print(f"SwanLab import complete: {sent} metric records")


if __name__ == "__main__":
    main()
