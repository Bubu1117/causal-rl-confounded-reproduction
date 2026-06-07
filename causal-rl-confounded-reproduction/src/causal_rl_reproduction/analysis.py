from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List


MetricRow = Dict[str, object]


def load_sweep_csv(path: Path) -> List[MetricRow]:
    rows: List[MetricRow] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                {
                    "agent": row["agent"],
                    "episodes": int(row["episodes"]),
                    "offline_episodes": int(row["offline_episodes"]),
                    "p_confounder": float(row["p_confounder"]),
                    "confounder_strength": float(row["confounder_strength"]),
                    "optimal_value": float(row["optimal_value"]),
                    "mean_final_cumulative_reward": float(row["mean_final_cumulative_reward"]),
                    "mean_final_cumulative_regret": float(row["mean_final_cumulative_regret"]),
                    "mean_final_expected_policy_value": float(row["mean_final_expected_policy_value"]),
                    "optimal_policy_match_rate": float(row["optimal_policy_match_rate"]),
                }
            )
    return rows


def group_rows(rows: Iterable[MetricRow]) -> Dict[tuple[int, float], List[MetricRow]]:
    groups: Dict[tuple[int, float], List[MetricRow]] = defaultdict(list)
    for row in rows:
        key = (int(row["offline_episodes"]), float(row["confounder_strength"]))
        groups[key].append(row)
    return dict(groups)


def best_by_match_rate(rows: Iterable[MetricRow]) -> MetricRow:
    return max(
        rows,
        key=lambda row: (
            float(row["optimal_policy_match_rate"]),
            float(row["mean_final_expected_policy_value"]),
            float(row["mean_final_cumulative_reward"]),
        ),
    )


def summarize_sweep(rows: List[MetricRow]) -> Dict[str, object]:
    groups = group_rows(rows)
    cells = []
    for (offline_episodes, confounder_strength), group in sorted(groups.items()):
        winner = best_by_match_rate(group)
        cells.append(
            {
                "offline_episodes": offline_episodes,
                "confounder_strength": confounder_strength,
                "best_agent": winner["agent"],
                "best_match_rate": winner["optimal_policy_match_rate"],
                "best_expected_policy_value": winner["mean_final_expected_policy_value"],
            }
        )

    agent_totals: Dict[str, Dict[str, float]] = defaultdict(lambda: {"cells": 0.0, "match_rate": 0.0, "expected_value": 0.0})
    for row in rows:
        stats = agent_totals[str(row["agent"])]
        stats["cells"] += 1.0
        stats["match_rate"] += float(row["optimal_policy_match_rate"])
        stats["expected_value"] += float(row["mean_final_expected_policy_value"])

    agents = {}
    for agent, stats in sorted(agent_totals.items()):
        cells_count = max(stats["cells"], 1.0)
        agents[agent] = {
            "mean_match_rate": stats["match_rate"] / cells_count,
            "mean_expected_policy_value": stats["expected_value"] / cells_count,
        }

    return {"cells": cells, "agents": agents}


def render_markdown(summary: Dict[str, object]) -> str:
    lines = [
        "# Sweep Analysis Report",
        "",
        "## Agent Averages",
        "",
        "| Agent | Mean optimal-policy match rate | Mean expected policy value |",
        "| --- | ---: | ---: |",
    ]
    agents = summary["agents"]
    assert isinstance(agents, dict)
    for agent, stats in agents.items():
        lines.append(
            f"| {agent} | {stats['mean_match_rate']:.3f} | {stats['mean_expected_policy_value']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Best Agent by Sweep Cell",
            "",
            "| Offline episodes | Confounder strength | Best agent | Match rate | Expected value |",
            "| ---: | ---: | --- | ---: | ---: |",
        ]
    )
    cells = summary["cells"]
    assert isinstance(cells, list)
    for cell in cells:
        lines.append(
            "| {offline_episodes} | {confounder_strength:.1f} | {best_agent} | {best_match_rate:.3f} | {best_expected_policy_value:.3f} |".format(
                **cell
            )
        )

    lines.extend(
        [
            "",
            "## Reading",
            "",
            "When confounding is weak, naive observational warm-starts and backdoor-adjusted warm-starts should be close. As confounding grows, a robust reproduction should show naive warm-starts becoming less reliable while backdoor adjustment remains competitive.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize causal RL sweep results.")
    parser.add_argument("--input", type=Path, required=True, help="Path to sweep_summary.csv.")
    parser.add_argument("--output", type=Path, required=True, help="Markdown report output path.")
    parser.add_argument("--json-output", type=Path, help="Optional JSON summary output path.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    rows = load_sweep_csv(args.input)
    summary = summarize_sweep(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_markdown(summary), encoding="utf-8")
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
