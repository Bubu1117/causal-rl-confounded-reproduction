# Method Notes

## 中文

这个项目复现的是一个核心现象：离线观察数据中的行为策略可能看到智能体在线决策时看不到的混杂变量，因此直接把观察数据当成干预数据，会把 `P(outcome | action)` 误读成 `P(outcome | do(action))`。

本仓库的 toy MDP 有两个决策阶段。每个阶段都会采样一个隐藏二值混杂变量 `U`。历史行为策略能看到 `U`，且在 `U=1` 时更倾向于选择 action 1；同时 `U=1` 也让结果更好。真实干预效果中，action 0 才是更好的动作。

因此，三种学习器会出现不同表现：

- `online_ucb` 只使用在线交互数据，前期探索成本较高。
- `naive_observational_warmstart` 用观察数据预热模型，但忽略混杂，容易被错误先验拖累。
- `backdoor_causal_warmstart` 用 `U` 做 backdoor adjustment，把观察分布转成近似干预分布，再作为在线学习的先验。

这个实现不是官方复现，也不是完整论文算法，而是一个可运行的最小复现实验，用来检查因果校正对在线强化学习样本效率的影响。

### v2 参数

`confounder_strength` 控制隐藏混杂变量对行为策略和结果的影响。取值为 `0.0` 时，观察日志近似无混杂，naive warm-start 和 backdoor warm-start 应接近；取值升高时，观察相关性更容易偏离干预效果，naive warm-start 会更不稳定。

`scripts/run_sweep.py` 用于同时改变 `offline_episodes` 和 `confounder_strength`，检查结论是否只依赖单一参数组合。

## English

This project reproduces one central phenomenon: an offline behavior policy may observe confounders that are not available to the online learner. If observational logs are treated as interventional data, `P(outcome | action)` is mistaken for `P(outcome | do(action))`.

The toy MDP has two decision stages. At each stage, a hidden binary confounder `U` is sampled. The logged behavior policy observes `U` and is more likely to choose action 1 when `U=1`; outcomes are also better when `U=1`. Under intervention, action 0 is the better action.

The experiment compares three learners:

- `online_ucb`: learns only from online interventional episodes.
- `naive_observational_warmstart`: uses the observational log as a prior while ignoring confounding.
- `backdoor_causal_warmstart`: applies backdoor adjustment with `U`, then uses the adjusted model as a prior for online learning.

This is not an official implementation of any paper. It is a minimal, runnable reproduction of the qualitative effect that causal adjustment can make offline-to-online reinforcement learning more reliable.

### v2 Parameters

`confounder_strength` controls how strongly the hidden confounder affects both the logged behavior policy and the outcomes. When it is `0.0`, the observational log is close to unconfounded and naive warm-starts should be similar to backdoor warm-starts. As it increases, observational association moves further away from the intervention effect.

`scripts/run_sweep.py` varies `offline_episodes` and `confounder_strength` so the qualitative result can be checked across multiple settings instead of a single fixed example.

## References

- Buesing et al., "Woulda, Coulda, Shoulda: Counterfactually-Guided Policy Search", 2018.
- Wang et al., "Causal Reinforcement Learning using Observational and Interventional Data", 2021.
- Sutton and Barto, "Reinforcement Learning: An Introduction", 2nd edition.
