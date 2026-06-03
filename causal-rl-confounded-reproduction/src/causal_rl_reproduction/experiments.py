from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List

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
    p_confounder: float = 0.5,
    confounder_strength: float = 1.0,
) -> List[Dict[str, object]]:
    env = ConfoundedToyMDP(
        seed=seed,
        p_confounder=p_confounder,
        confounder_strength=confounder_strength,
    )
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
                "p_confounder": p_confounder,
                "confounder_strength": confounder_strength,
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
    p_confounder: float = 0.5,
    confounder_strength: float = 1.0,
) -> tuple[List[Dict[str, object]], Dict[str, object]]:
    all_rows: List[Dict[str, object]] = []
    env_for_oracle = ConfoundedToyMDP(
        seed=0,
        p_confounder=p_confounder,
        confounder_strength=confounder_strength,
    )
    optimal_policy, optimal_value = env_for_oracle.optimal_policy()

    for seed in seeds:
        offline_rows = generate_observational_data(
            offline_episodes,
            seed=10_000 + seed,
            p_confounder=p_confounder,
            confounder_strength=confounder_strength,
        )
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
                    p_confounder=p_confounder,
                    confounder_strength=confounder_strength,
                )
            )

        all_rows.append(
            {
                "seed": seed,
                "agent": "observational_policy_rate",
                "episode": 0,
                "p_confounder": p_confounder,
                "confounder_strength": confounder_strength,
                "reward": "",
                "cumulative_reward": "",
                "cumulative_regret": "",
                "expected_policy_value": "",
                "matches_optimal_policy": "",
                "policy": json.dumps({f"{h}:{s}": rate for (h, s), rate in action_rates.items()}),
            }
        )

    summary = summarize(
        all_rows,
        episodes,
        optimal_policy,
        optimal_value,
        offline_episodes=offline_episodes,
        prior_strength=prior_strength,
        exploration=exploration,
        p_confounder=p_confounder,
        confounder_strength=confounder_strength,
    )
    return all_rows, summary


def summarize(
    rows: List[Dict[str, object]],
    episodes: int,
    optimal_policy,
    optimal_value: float,
    offline_episodes: int,
    prior_strength: float,
    exploration: float,
    p_confounder: float,
    confounder_strength: float,
) -> Dict[str, object]:
    summary: Dict[str, object] = {
        "episodes": episodes,
        "offline_episodes": offline_episodes,
        "prior_strength": prior_strength,
        "exploration": exploration,
        "p_confounder": p_confounder,
        "confounder_strength": confounder_strength,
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
        "p_confounder",
        "confounder_strength",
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


DEFAULT_CONFIG: Dict[str, Any] = {
    "episodes": 200,
    "offline_episodes": 800,
    "prior_strength": 90.0,
    "exploration": 0.45,
    "p_confounder": 0.5,
    "confounder_strength": 1.0,
    "seeds": [0, 1, 2],
}


def load_config(path: Path | None) -> Dict[str, Any]:
    if path is None:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_args(args: argparse.Namespace) -> Dict[str, Any]:
    config = {**DEFAULT_CONFIG, **load_config(args.config)}
    for key in DEFAULT_CONFIG:
        value = getattr(args, key, None)
        if value is not None:
            config[key] = value
    return config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the confounded causal RL reproduction.")
    parser.add_argument("--config", type=Path, help="JSON config file. CLI flags override config values.")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--offline-episodes", dest="offline_episodes", type=int)
    parser.add_argument("--prior-strength", dest="prior_strength", type=float)
    parser.add_argument("--exploration", type=float)
    parser.add_argument("--p-confounder", dest="p_confounder", type=float)
    parser.add_argument("--confounder-strength", dest="confounder_strength", type=float)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("runs") / "default")
    parser.add_argument("--no-plot", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    config = resolve_args(args)

    rows, summary = run_experiment(
        seeds=config["seeds"],
        episodes=config["episodes"],
        offline_episodes=config["offline_episodes"],
        prior_strength=config["prior_strength"],
        exploration=config["exploration"],
        p_confounder=config["p_confounder"],
        confounder_strength=config["confounder_strength"],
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
