# v2 Sweep Example

This folder contains the checked-in output from:

```bash
python scripts/run_sweep.py --config configs/v2_sweep.json --out examples/v2_sweep
```

The sweep varies:

- offline data size: `200`, `800`, `1500`
- confounder strength: `0.0`, `0.5`, `1.0`

The strongest-confounding rows show the intended qualitative result: naive observational warm-starts are pulled toward the confounded behavior policy, while the backdoor-adjusted warm-start recovers the optimal policy more reliably.
