import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from causal_rl_reproduction.envs import generate_observational_data
from causal_rl_reproduction.estimators import estimate_backdoor_prior, estimate_naive_prior


def test_backdoor_prior_identifies_action_zero_at_start():
    rows = generate_observational_data(episodes=5000, seed=7)
    naive = estimate_naive_prior(rows, strength=100.0)
    backdoor = estimate_backdoor_prior(rows, strength=100.0)

    naive_a0_good = naive.transition_probs((0, 0, 0))[2]
    naive_a1_good = naive.transition_probs((0, 0, 1))[2]
    backdoor_a0_good = backdoor.transition_probs((0, 0, 0))[2]
    backdoor_a1_good = backdoor.transition_probs((0, 0, 1))[2]

    assert naive_a1_good > naive_a0_good
    assert backdoor_a0_good > backdoor_a1_good


def test_backdoor_prior_identifies_action_zero_reward():
    rows = generate_observational_data(episodes=5000, seed=9)
    backdoor = estimate_backdoor_prior(rows, strength=100.0)

    for state in (1, 2):
        assert backdoor.reward_mean((1, state, 0)) > backdoor.reward_mean((1, state, 1))
