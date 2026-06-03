from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def maybe_plot_results(csv_path: Path, output_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping plot generation.")
        return

    series = defaultdict(list)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if not row["episode"] or int(row["episode"]) <= 0:
                continue
            agent = row["agent"]
            episode = int(row["episode"])
            regret = float(row["cumulative_regret"])
            series[(agent, episode)].append(regret)

    agents = sorted({agent for agent, _ in series})
    plt.figure(figsize=(8, 5))
    for agent in agents:
        episodes = sorted(episode for a, episode in series if a == agent)
        values = [mean(series[(agent, episode)]) for episode in episodes]
        plt.plot(episodes, values, label=agent)
    plt.xlabel("Online episode")
    plt.ylabel("Mean cumulative regret")
    plt.title("Confounded offline data: naive vs causal warm start")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
