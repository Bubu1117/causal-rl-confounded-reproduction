from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from .experiments import DEFAULT_CONFIG, run_experiment


def run_sweep(
    seeds: Iterable[int],
    episodes: int,
    offline_episodes_grid: Iterable[int],
    confounder_strength_grid: Iterable[float],
    prior_strength: float,
    exploration: float,
    p_confounder: float,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for offline_episodes in offline_episodes_grid:
        for confounder_strength in confounder_strength_grid:
            _, summary = run_experiment(
                seeds=seeds,
                episodes=episodes,
                offline_episodes=offline_episodes,
                prior_strength=prior_strength,
                exploration=exploration,
                p_confounder=p_confounder,
                confounder_strength=confounder_strength,
            )
            for agent, metrics in summary["agents"].items():
                rows.append(
                    {
                        "agent": agent,
                        "episodes": episodes,
                        "offline_episodes": offline_episodes,
                        "p_confounder": p_confounder,
                        "confounder_strength": confounder_strength,
                        "optimal_value": summary["optimal_value"],
                        **metrics,
                    }
                )
    return rows


def write_csv(rows: List[Dict[str, object]], path: Path) -> None:
    fieldnames = [
        "agent",
        "episodes",
        "offline_episodes",
        "p_confounder",
        "confounder_strength",
        "optimal_value",
        "mean_final_cumulative_reward",
        "mean_final_cumulative_regret",
        "mean_final_expected_policy_value",
        "optimal_policy_match_rate",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_config(path: Path | None) -> Dict[str, Any]:
    if path is None:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a sensitivity sweep for the causal RL reproduction.")
    parser.add_argument("--config", type=Path, help="JSON config file. CLI flags override config values.")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--offline-episodes-grid", dest="offline_episodes_grid", type=int, nargs="+")
    parser.add_argument("--confounder-strength-grid", dest="confounder_strength_grid", type=float, nargs="+")
    parser.add_argument("--prior-strength", dest="prior_strength", type=float)
    parser.add_argument("--exploration", type=float)
    parser.add_argument("--p-confounder", dest="p_confounder", type=float)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("runs") / "sweep")
    return parser


def resolve_args(args: argparse.Namespace) -> Dict[str, Any]:
    config = {
        **DEFAULT_CONFIG,
        "offline_episodes_grid": [200, 800, 1500],
        "confounder_strength_grid": [0.0, 0.5, 1.0],
        **load_config(args.config),
    }
    for key in (
        "episodes",
        "offline_episodes_grid",
        "confounder_strength_grid",
        "prior_strength",
        "exploration",
        "p_confounder",
        "seeds",
    ):
        value = getattr(args, key, None)
        if value is not None:
            config[key] = value
    return config


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = resolve_args(args)
    args.out.mkdir(parents=True, exist_ok=True)

    rows = run_sweep(
        seeds=config["seeds"],
        episodes=config["episodes"],
        offline_episodes_grid=config["offline_episodes_grid"],
        confounder_strength_grid=config["confounder_strength_grid"],
        prior_strength=config["prior_strength"],
        exploration=config["exploration"],
        p_confounder=config["p_confounder"],
    )
    write_csv(rows, args.out / "sweep_summary.csv")
    (args.out / "sweep_summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
