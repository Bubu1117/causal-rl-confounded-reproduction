import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causal_rl_reproduction.experiments import run_experiment


def test_smoke_experiment_runs():
    rows, summary = run_experiment(
        seeds=[0],
        episodes=20,
        offline_episodes=100,
        prior_strength=20.0,
        exploration=0.3,
    )

    assert rows
    assert summary["episodes"] == 20
    assert "backdoor_causal_warmstart" in summary["agents"]
