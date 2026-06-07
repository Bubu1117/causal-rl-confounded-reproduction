# Maintenance Notes

## 中文

这个仓库的维护重点是让实验结论可复查、可扩展、可复现。

### 发布流程

1. 更新代码和测试。
2. 运行 `pytest -q`。
3. 运行默认实验和 sweep 示例。
4. 如果更新了 sweep 输出，运行 `scripts/summarize_sweep.py` 生成报告。
5. 更新 `CHANGELOG.md` 和 `releases/` 下的版本说明。
6. 检查 README 中的命令是否仍然可运行。

### 评审重点

- 新增 estimator 是否有明确对比意义。
- 新参数是否写入 summary 和 CSV，避免实验记录不可追踪。
- 示例输出是否来自当前代码，而不是旧版本遗留。
- 文档是否区分了“官方论文实现”和“最小复现实验”。

## English

The repository should remain reviewable, extensible, and reproducible.

### Release Flow

1. Update code and tests.
2. Run `pytest -q`.
3. Run the default experiment and sweep example.
4. Run `scripts/summarize_sweep.py` for any updated sweep output.
5. Update `CHANGELOG.md` and the release note under `releases/`.
6. Check that README commands still run.

### Review Focus

- New estimators should have a clear comparison purpose.
- New parameters should be written to summaries and CSV outputs.
- Example outputs should be generated from the current code.
- Documentation should clearly distinguish this minimal reproduction from an official paper implementation.
