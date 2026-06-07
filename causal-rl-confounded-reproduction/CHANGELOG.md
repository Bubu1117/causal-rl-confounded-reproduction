# Changelog

## v2.1.0 - 2026-06-05

### 中文

这次更新为 v2 sweep 增加了结果分析和报告生成能力。

- 新增 `src/causal_rl_reproduction/analysis.py`，用于读取 sweep CSV 并汇总每个参数格子的最佳方法。
- 新增 `scripts/summarize_sweep.py`，可将 sweep 结果转成 Markdown 报告。
- 新增 `examples/v2_sweep/sweep_report.md`，方便维护者快速查看实验结论。
- 新增测试，检查强混杂设置下 backdoor warm-start 是否保持优势。

### English

This update adds result analysis and report generation for v2 sweeps.

- Added `src/causal_rl_reproduction/analysis.py` for summarizing sweep CSV files.
- Added `scripts/summarize_sweep.py` for writing Markdown reports.
- Added `examples/v2_sweep/sweep_report.md` for quick maintainer review.
- Added tests that check whether backdoor warm-start remains preferred under strong confounding.

## v2.0.0 - 2026-06-03

### 中文

这次更新把项目从单次 toy reproduction 扩展为可维护的实验仓库。

- 新增 `confounder_strength` 参数，用于控制行为策略混杂和结果混杂的强度。
- 新增 `scripts/run_sweep.py`，支持批量运行不同混杂强度和离线数据规模的 sensitivity sweep。
- 新增 `configs/default.json` 和 `configs/v2_sweep.json`，使实验配置可以被复用和审查。
- 更新 CSV 输出，记录 `p_confounder` 和 `confounder_strength`。
- 新增 `releases/v2.0.0.md`、issue 模板、PR 模板和维护说明。
- 更新示例结果，加入 `examples/v2_sweep/`。

### English

This release turns the project from a single toy reproduction into a more maintainable experiment repository.

- Added the `confounder_strength` parameter for controlling behavior-policy confounding and outcome confounding.
- Added `scripts/run_sweep.py` for sensitivity sweeps across confounding strength and offline data size.
- Added reusable experiment configs in `configs/default.json` and `configs/v2_sweep.json`.
- Updated CSV outputs to include `p_confounder` and `confounder_strength`.
- Added release notes, issue templates, a pull request template, and maintenance notes.
- Added refreshed example outputs under `examples/v2_sweep/`.

## v0.1.0 - 2026-06-03

- Initial minimal reproduction of confounded observational warm-starts for causal reinforcement learning.
- Compared online UCB, naive observational warm-start, and backdoor-adjusted causal warm-start.
