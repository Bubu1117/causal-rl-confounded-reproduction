import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causal_rl_reproduction.analysis import load_sweep_csv, render_markdown, summarize_sweep


def test_sweep_analysis_prefers_backdoor_on_strong_confounding():
    rows = load_sweep_csv(ROOT / "examples" / "v2_sweep" / "sweep_summary.csv")
    summary = summarize_sweep(rows)
    strong_cells = [
        cell
        for cell in summary["cells"]
        if cell["confounder_strength"] == 1.0 and cell["offline_episodes"] in {800, 1500}
    ]

    assert strong_cells
    assert all(cell["best_agent"] == "backdoor_causal_warmstart" for cell in strong_cells)


def test_sweep_markdown_report_contains_tables():
    rows = load_sweep_csv(ROOT / "examples" / "v2_sweep" / "sweep_summary.csv")
    report = render_markdown(summarize_sweep(rows))

    assert "Agent Averages" in report
    assert "Best Agent by Sweep Cell" in report
    assert "backdoor_causal_warmstart" in report
