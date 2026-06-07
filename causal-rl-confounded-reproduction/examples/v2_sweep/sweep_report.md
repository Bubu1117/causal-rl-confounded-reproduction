# Sweep Analysis Report

## Agent Averages

| Agent | Mean optimal-policy match rate | Mean expected policy value |
| --- | ---: | ---: |
| backdoor_causal_warmstart | 0.963 | 0.451 |
| naive_observational_warmstart | 0.556 | 0.427 |
| online_ucb | 0.556 | 0.439 |

## Best Agent by Sweep Cell

| Offline episodes | Confounder strength | Best agent | Match rate | Expected value |
| ---: | ---: | --- | ---: | ---: |
| 200 | 0.0 | naive_observational_warmstart | 1.000 | 0.355 |
| 200 | 0.5 | backdoor_causal_warmstart | 1.000 | 0.453 |
| 200 | 1.0 | backdoor_causal_warmstart | 0.667 | 0.540 |
| 800 | 0.0 | naive_observational_warmstart | 1.000 | 0.355 |
| 800 | 0.5 | backdoor_causal_warmstart | 1.000 | 0.453 |
| 800 | 1.0 | backdoor_causal_warmstart | 1.000 | 0.550 |
| 1500 | 0.0 | naive_observational_warmstart | 1.000 | 0.355 |
| 1500 | 0.5 | backdoor_causal_warmstart | 1.000 | 0.453 |
| 1500 | 1.0 | backdoor_causal_warmstart | 1.000 | 0.550 |

## Reading

When confounding is weak, naive observational warm-starts and backdoor-adjusted warm-starts should be close. As confounding grows, a robust reproduction should show naive warm-starts becoming less reliable while backdoor adjustment remains competitive.
