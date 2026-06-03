import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causal_rl_reproduction.experiments import main as experiment_main
from causal_rl_reproduction.sweep import run_sweep


def test_experiment_config_file_runs(tmp_path: Path):
    config = tmp_path / "config.json"
    out = tmp_path / "run"
    config.write_text(
        json.dumps(
            {
                "episodes": 10,
                "offline_episodes": 50,
                "prior_strength": 10.0,
                "exploration": 0.3,
                "p_confounder": 0.5,
                "confounder_strength": 0.5,
                "seeds": [0],
            }
        ),
        encoding="utf-8",
    )

    experiment_main(["--config", str(config), "--out", str(out), "--no-plot"])

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["episodes"] == 10
    assert summary["confounder_strength"] == 0.5


def test_sweep_returns_grid_rows():
    rows = run_sweep(
        seeds=[0],
        episodes=10,
        offline_episodes_grid=[20, 40],
        confounder_strength_grid=[0.0, 1.0],
        prior_strength=10.0,
        exploration=0.3,
        p_confounder=0.5,
    )

    agents = {row["agent"] for row in rows}
    assert "backdoor_causal_warmstart" in agents
    assert len(rows) == 2 * 2 * 3
