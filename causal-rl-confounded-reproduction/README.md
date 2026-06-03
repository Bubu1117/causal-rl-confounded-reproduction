# Causal RL Confounded Reproduction

[中文](#中文介绍) | [English](#english-introduction)

## 中文介绍

当前版本：`v2.0.0`

这是一个因果强化学习复现实验项目，目标是复现一个常见但很关键的现象：当离线观察数据由带混杂变量的行为策略产生时，直接把这些数据当成随机干预数据来预训练强化学习模型，可能会把策略带偏；如果使用 backdoor adjustment 做因果校正，离线数据反而可以成为更可靠的在线学习先验。

项目基于一个两阶段 toy MDP。历史行为策略能看到隐藏混杂变量 `U`，在线智能体看不到它。`U=1` 时行为策略更倾向于选择 action 1，同时环境结果也更好；但真实干预效果中 action 0 才是更优动作。这个设置会让朴素观察估计高估 action 1，从而体现因果校正的价值。

这个仓库不是任何论文的官方实现，而是一个最小可运行复现，用于展示 causal RL 中“观察分布”和“干预分布”的差别。

### v2.0.0 更新

- 新增配置文件运行：`--config configs/default.json`。
- 新增混杂强度参数：`--confounder-strength`。
- 新增 sensitivity sweep：批量比较不同混杂强度和离线数据规模下的结果。
- 新增 `CHANGELOG.md`、`releases/v2.0.0.md`、issue 模板和 PR 模板，方便后续维护。
- 示例结果更新到 `examples/v2_sweep/`。

### 对比方法

- `online_ucb`：只使用在线交互数据的模型式 UCB 学习器。
- `naive_observational_warmstart`：把观察日志直接作为先验，不处理混杂。
- `backdoor_causal_warmstart`：用观察日志中的混杂变量做 backdoor adjustment，再作为先验。

### 项目结构

```text
causal-rl-confounded-reproduction/
  README.md
  pyproject.toml
  requirements.txt
  src/causal_rl_reproduction/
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

### 快速开始

```bash
python -m pip install -r requirements.txt
python scripts/run_experiment.py --config configs/default.json --out runs/default
```

运行后会生成：

- `runs/default/results.csv`
- `runs/default/summary.json`
- `runs/default/learning_curve.png`

运行 v2 sweep：

```bash
python scripts/run_sweep.py --config configs/v2_sweep.json --out runs/v2_sweep
```

运行后会生成：

- `runs/v2_sweep/sweep_summary.csv`
- `runs/v2_sweep/sweep_summary.json`

### 测试

```bash
python -m pip install -e ".[dev]"
pytest -q
```

### 参考文献

- Wang et al., [Causal Reinforcement Learning using Observational and Interventional Data](https://arxiv.org/abs/2106.14421), 2021.
- OpenReview entry: [Causal Reinforcement Learning using Observational and Interventional Data](https://openreview.net/forum?id=RW_GTtTfHJ6).

## English Introduction

Current version: `v2.0.0`

This repository contains a small causal reinforcement learning reproduction. It focuses on a simple but important effect: when offline observational data is collected under a behavior policy with access to confounders, treating that log as randomized interventional data can bias an RL agent. A backdoor-adjusted estimate can turn the same log into a safer warm start for online learning.

The project uses a two-stage toy MDP. The historical behavior policy observes a hidden confounder `U`, while the online agent does not. When `U=1`, the behavior policy is more likely to choose action 1, and outcomes are also better. Under the true intervention distribution, action 0 is better. This makes naive observational estimation overvalue action 1 and highlights why causal adjustment matters.

This repository is not an official implementation of any paper. It is a minimal, runnable reproduction of the difference between observational and interventional distributions in causal RL.

### v2.0.0 Update

- Added config-file execution with `--config configs/default.json`.
- Added a tunable `--confounder-strength` parameter.
- Added sensitivity sweeps across confounding strength and offline data size.
- Added `CHANGELOG.md`, `releases/v2.0.0.md`, issue templates, and a PR template for ongoing maintenance.
- Added refreshed example outputs under `examples/v2_sweep/`.

### Compared Methods

- `online_ucb`: a model-based UCB learner using online interventional data only.
- `naive_observational_warmstart`: initializes from observational logs while ignoring confounding.
- `backdoor_causal_warmstart`: applies backdoor adjustment using the logged confounder before warm-starting online learning.

### Repository Structure

```text
causal-rl-confounded-reproduction/
  README.md
  pyproject.toml
  requirements.txt
  src/causal_rl_reproduction/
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

### Quick Start

```bash
python -m pip install -r requirements.txt
python scripts/run_experiment.py --config configs/default.json --out runs/default
```

The run writes:

- `runs/default/results.csv`
- `runs/default/summary.json`
- `runs/default/learning_curve.png`

Run the v2 sensitivity sweep:

```bash
python scripts/run_sweep.py --config configs/v2_sweep.json --out runs/v2_sweep
```

The sweep writes:

- `runs/v2_sweep/sweep_summary.csv`
- `runs/v2_sweep/sweep_summary.json`

### Tests

```bash
python -m pip install -e ".[dev]"
pytest -q
```

### References

- Wang et al., [Causal Reinforcement Learning using Observational and Interventional Data](https://arxiv.org/abs/2106.14421), 2021.
- OpenReview entry: [Causal Reinforcement Learning using Observational and Interventional Data](https://openreview.net/forum?id=RW_GTtTfHJ6).
