from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List

from .agents import PlanningUcbAgent, expected_policy_value
from .envs import ConfoundedToyMDP, Transition, generate_observational_data
from .estimators import (
    estimate_backdoor_prior,
    estimate_naive_prior,
    estimate_observational_action_rates,
)
from .model import empty_prior
from .plotting import maybe_plot_results


def run_agent(
    agent: PlanningUcbAgent,
    seed: int,
    episodes: int,
    optimal_policy: Dict[tuple[int, int], int],
    optimal_value: float,
) -> List[Dict[str, object]]:
    env = ConfoundedToyMDP(seed=seed)
    rows: List[Dict[str, object]] = []
    cumulative_reward = 0.0
    cumulative_regret = 0.0

    for episode in range(1, episodes + 1):
        state = env.reset()
        episode_reward = 0.0
        for h in range(env.horizon):
            action = agent.act(h, state, episode)
            transition = env.step(action, source="online")
            hidden_transition = Transition(
                h=transition.h,
                state=transition.state,
                action=transition.action,
                reward=transition.reward,
                next_state=transition.next_state,
                confounder=-1,
                source="online",
            )
            agent.observe(hidden_transition)
            episode_reward += transition.reward
            state = transition.next_state

        policy = agent.greedy_policy(episode)
        policy_value = expected_policy_value(env, policy)
        cumulative_reward += episode_reward
        cumulative_regret += optimal_value - episode_reward
        policy_match = int(policy == optimal_policy)

        rows.append(
            {
                "seed": seed,
                "agent": agent.name,
                "episode": episode,
                "reward": episode_reward,
                "cumulative_reward": cumulative_reward,
                "cumulative_regret": cumulative_regret,
                "expected_policy_value": policy_value,
                "matches_optimal_policy": policy_match,
                "policy": json.dumps({f"{h}:{s}": a for (h, s), a in policy.items()}, sort_keys=True),
            }
        )
    return rows


def run_experiment(
    seeds: Iterable[int],
    episodes: int,
    offline_episodes: int,
    prior_strength: float,
    exploration: float,
) -> tuple[List[Dict[str, object]], Dict[str, object]]:
    all_rows: List[Dict[str, object]] = []
    env_for_oracle = ConfoundedToyMDP(seed=0)
    optimal_policy, optimal_value = env_for_oracle.optimal_policy()

    for seed in seeds:
        offline_rows = generate_observational_data(offline_episodes, seed=10_000 + seed)
        action_rates = estimate_observational_action_rates(offline_rows)

        agents = [
            PlanningUcbAgent(
                "online_ucb",
                prior=empty_prior(strength=1.0),
                seed=20_000 + seed,
                exploration=exploration,
            ),
            PlanningUcbAgent(
                "naive_observational_warmstart",
                prior=estimate_naive_prior(offline_rows, strength=prior_strength),
                seed=30_000 + seed,
                exploration=exploration,
            ),
            PlanningUcbAgent(
                "backdoor_causal_warmstart",
                prior=estimate_backdoor_prior(offline_rows, strength=prior_strength),
                seed=40_000 + seed,
                exploration=exploration,
            ),
        ]

        for agent in agents:
            all_rows.extend(
                run_agent(
                    agent,
                    seed=50_000 + seed,
                    episodes=episodes,
                    optimal_policy=optimal_policy,
                    optimal_value=optimal_value,
                )
            )

        all_rows.append(
            {
                "seed": seed,
                "agent": "observational_policy_rate",
                "episode": 0,
                "reward": "",
                "cumulative_reward": "",
                "cumulative_regret": "",
                "expected_policy_value": "",
                "matches_optimal_policy": "",
                "policy": json.dumps({f"{h}:{s}": rate for (h, s), rate in action_rates.items()}),
            }
        )

    summary = summarize(all_rows, episodes, optimal_policy, optimal_value)
    return all_rows, summary


def summarize(rows: List[Dict[str, object]], episodes: int, optimal_policy, optimal_value: float) -> Dict[str, object]:
    summary: Dict[str, object] = {
        "episodes": episodes,
        "optimal_value": optimal_value,
        "optimal_policy": {f"{h}:{s}": a for (h, s), a in optimal_policy.items()},
        "agents": {},
    }
    agents = sorted({row["agent"] for row in rows if row["episode"] == episodes})
    for agent in agents:
        final_rows = [row for row in rows if row["agent"] == agent and row["episode"] == episodes]
        if not final_rows:
            continue
        summary["agents"][agent] = {
            "mean_final_cumulative_reward": mean(float(row["cumulative_reward"]) for row in final_rows),
            "mean_final_cumulative_regret": mean(float(row["cumulative_regret"]) for row in final_rows),
            "mean_final_expected_policy_value": mean(float(row["expected_policy_value"]) for row in final_rows),
            "optimal_policy_match_rate": mean(float(row["matches_optimal_policy"]) for row in final_rows),
        }
    return summary


def write_csv(rows: List[Dict[str, object]], path: Path) -> None:
    fieldnames = [
        "seed",
        "agent",
        "episode",
        "reward",
        "cumulative_reward",
        "cumulative_regret",
        "expected_policy_value",
        "matches_optimal_policy",
        "policy",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the confounded causal RL reproduction.")
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--offline-episodes", type=int, default=1500)
    parser.add_argument("--prior-strength", type=float, default=90.0)
    parser.add_argument("--exploration", type=float, default=0.45)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", type=Path, default=Path("runs") / "default")
    parser.add_argument("--no-plot", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    rows, summary = run_experiment(
        seeds=args.seeds,
        episodes=args.episodes,
        offline_episodes=args.offline_episodes,
        prior_strength=args.prior_strength,
        exploration=args.exploration,
    )

    write_csv(rows, args.out / "results.csv")
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if not args.no_plot:
        maybe_plot_results(args.out / "results.csv", args.out / "learning_curve.png")

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
