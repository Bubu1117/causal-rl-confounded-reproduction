# Causal RL Confounded Reproduction

Current version: `v2.1.0`

This repository is a compact, runnable reproduction project for causal reinforcement learning with confounded observational data. It studies a practical offline-to-online learning problem: when historical logs are collected by a behavior policy that has access to hidden confounders, using those logs as if they came from randomized intervention can bias a reinforcement learning agent. A backdoor-adjusted warm start can make the same offline data more reliable.

The project is intentionally small enough to inspect, run, and maintain, while still keeping the core causal RL lesson visible.

## Version Overview

### v2.1.0: Sweep Analysis Reports

The `v2.1.0` update adds a lightweight analysis layer for sweep outputs.

New in `v2.1.0`:

- `src/causal_rl_reproduction/analysis.py` for summarizing sweep CSV files;
- `scripts/summarize_sweep.py` for generating Markdown reports;
- checked-in analysis output under `examples/v2_sweep/sweep_report.md`;
- tests that verify strong-confounding sweep cells prefer the backdoor-adjusted warm start.

This release makes the repository easier to maintain because sweep results can now be reviewed as a compact report instead of manually reading raw CSV rows.

### v0.1.0: Minimal Reproduction

The first version introduced a two-stage toy MDP with a hidden binary confounder `U`.

In the logged observational data:

- the behavior policy observes `U`;
- when `U=1`, the behavior policy is more likely to choose action 1;
- outcomes are also better when `U=1`.

Under the true intervention distribution, action 0 is better. This creates a mismatch between observational association and causal effect.

The initial version compared three learners:

- `online_ucb`: learns only from online interventional episodes;
- `naive_observational_warmstart`: uses observational logs as a model prior while ignoring confounding;
- `backdoor_causal_warmstart`: adjusts the observational log with the confounder before using it as a warm-start prior.

The main takeaway from `v0.1.0` was simple: naive observational warm-starts can be pulled toward the confounded behavior policy, while backdoor adjustment can recover a safer prior for online learning.

### v2.0.0: Configurable Experiments and Sensitivity Sweeps

The `v2.0.0` update turns the repository from a one-shot reproduction into a more maintainable experiment project.

New in `v2.0.0`:

- configurable experiment runs through `configs/default.json`;
- a tunable `confounder_strength` parameter;
- a sweep runner for varying offline data size and confounding strength;
- refreshed checked-in example results under `examples/sample_run/` and `examples/v2_sweep/`;
- release notes, changelog, maintenance notes, issue templates, PR template, and CI workflow.

The v2 sweep helps answer a maintenance question that matters in research code: does the result hold only for one hand-picked setting, or does it remain visible across a range of confounding strengths and offline data sizes?

## Repository Structure

```text
causal-rl-confounded-reproduction/
  README.md
  CHANGELOG.md
  pyproject.toml
  requirements.txt
  src/causal_rl_reproduction/
    analysis.py
    envs.py
    estimators.py
    model.py
    agents.py
    experiments.py
    sweep.py
    plotting.py
  scripts/
    run_experiment.py
    run_sweep.py
    summarize_sweep.py
  configs/
    default.json
    v2_sweep.json
  docs/
    method-notes.md
    maintenance.md
  releases/
    v2.0.0.md
  examples/
    sample_run/
    v2_sweep/
  tests/
```

## Quick Start

Install runtime dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the default v2 experiment:

```bash
python scripts/run_experiment.py --config configs/default.json --out runs/default
```

Run the v2 sensitivity sweep:

```bash
python scripts/run_sweep.py --config configs/v2_sweep.json --out runs/v2_sweep
```

Summarize a sweep into a Markdown report:

```bash
python scripts/summarize_sweep.py --input runs/v2_sweep/sweep_summary.csv --output runs/v2_sweep/sweep_report.md
```

Run tests:

```bash
python -m pip install -e ".[dev]"
pytest -q
```

## Example Result

In the checked-in default example, the strong-confounding setting gives the intended qualitative contrast:

- `backdoor_causal_warmstart` reaches optimal policy match rate `1.0`;
- `naive_observational_warmstart` reaches optimal policy match rate `0.0`;
- `online_ucb` learns from interaction only and is less sample-efficient in the early run.

The exact files are available in:

- `examples/sample_run/summary.json`
- `examples/v2_sweep/sweep_summary.csv`
- `examples/v2_sweep/sweep_report.md`

## References

- Wang et al., [Causal Reinforcement Learning using Observational and Interventional Data](https://arxiv.org/abs/2106.14421), 2021.
- OpenReview entry: [Causal Reinforcement Learning using Observational and Interventional Data](https://openreview.net/forum?id=RW_GTtTfHJ6).

## 中文介绍

当前版本：`v2.1.0`

这是一个因果强化学习复现实验仓库，主题是带混杂变量的离线观察数据如何影响在线强化学习。它关注一个很实际的问题：如果历史日志来自一个能看到隐藏混杂变量的行为策略，而在线智能体看不到这些变量，那么直接把这些日志当成随机干预数据来预热模型，可能会把策略带偏。使用 backdoor adjustment 后，同一份离线数据可以变成更可靠的在线学习先验。

这个项目刻意保持小而可查，方便运行、审查和继续维护，同时保留因果强化学习里最关键的现象。

## 版本概览

### v2.1.0：Sweep 分析报告

`v2.1.0` 新增了对 sweep 输出的轻量分析层。

这个版本新增：

- `src/causal_rl_reproduction/analysis.py`，用于汇总 sweep CSV；
- `scripts/summarize_sweep.py`，用于生成 Markdown 分析报告；
- 在 `examples/v2_sweep/sweep_report.md` 中保存示例分析结果；
- 新增测试，验证强混杂 sweep cell 中 backdoor-adjusted warm-start 表现更稳。

这次更新让仓库更容易维护，因为维护者可以阅读简洁报告，而不是逐行查看原始 CSV。

### v0.1.0：最小复现实验

第一个版本实现了一个两阶段 toy MDP，其中包含隐藏二值混杂变量 `U`。

在离线观察数据中：

- 历史行为策略能看到 `U`；
- 当 `U=1` 时，行为策略更倾向于选择 action 1；
- 同时，`U=1` 也会让结果更好。

但在真实干预分布下，action 0 才是更优动作。因此，观察相关性和真实因果效应之间会出现偏差。

初始版本比较了三种学习器：

- `online_ucb`：只使用在线交互数据；
- `naive_observational_warmstart`：直接把观察日志作为模型先验，不处理混杂；
- `backdoor_causal_warmstart`：先用混杂变量做 backdoor adjustment，再把校正后的模型作为在线学习先验。

`v0.1.0` 的核心结论是：朴素观察数据预热可能被混杂行为策略带偏，而因果校正可以为在线强化学习提供更稳的先验。

### v2.0.0：可配置实验与敏感性分析

`v2.0.0` 把项目从一次性复现实验升级为更适合维护的研究代码仓库。

这个版本新增：

- 通过 `configs/default.json` 运行可复用实验配置；
- 新增可调参数 `confounder_strength`；
- 新增 sweep runner，用于批量改变离线数据规模和混杂强度；
- 更新并保存示例结果到 `examples/sample_run/` 和 `examples/v2_sweep/`；
- 补充 release notes、changelog、维护说明、issue 模板、PR 模板和 CI workflow。

v2 的 sweep 主要回答一个维护研究代码时很重要的问题：结果是不是只在某一组手调参数下成立，还是能在不同混杂强度和不同离线数据规模下持续出现。

## 仓库结构

```text
causal-rl-confounded-reproduction/
  README.md
  CHANGELOG.md
  pyproject.toml
  requirements.txt
  src/causal_rl_reproduction/
    analysis.py
    envs.py
    estimators.py
    model.py
    agents.py
    experiments.py
    sweep.py
    plotting.py
  scripts/
    run_experiment.py
    run_sweep.py
    summarize_sweep.py
  configs/
    default.json
    v2_sweep.json
  docs/
    method-notes.md
    maintenance.md
  releases/
    v2.0.0.md
  examples/
    sample_run/
    v2_sweep/
  tests/
```

## 快速开始

安装运行依赖：

```bash
python -m pip install -r requirements.txt
```

运行默认 v2 实验：

```bash
python scripts/run_experiment.py --config configs/default.json --out runs/default
```

运行 v2 敏感性分析：

```bash
python scripts/run_sweep.py --config configs/v2_sweep.json --out runs/v2_sweep
```

将 sweep 结果汇总成 Markdown 报告：

```bash
python scripts/summarize_sweep.py --input runs/v2_sweep/sweep_summary.csv --output runs/v2_sweep/sweep_report.md
```

运行测试：

```bash
python -m pip install -e ".[dev]"
pytest -q
```

## 示例结果

在当前保存的默认示例中，强混杂设置给出了清晰对比：

- `backdoor_causal_warmstart` 的最优策略匹配率为 `1.0`；
- `naive_observational_warmstart` 的最优策略匹配率为 `0.0`；
- `online_ucb` 只依赖在线交互数据，前期样本效率较低。

示例结果文件：

- `examples/sample_run/summary.json`
- `examples/v2_sweep/sweep_summary.csv`
- `examples/v2_sweep/sweep_report.md`

## 参考文献

- Wang et al., [Causal Reinforcement Learning using Observational and Interventional Data](https://arxiv.org/abs/2106.14421), 2021.
- OpenReview entry: [Causal Reinforcement Learning using Observational and Interventional Data](https://openreview.net/forum?id=RW_GTtTfHJ6).
