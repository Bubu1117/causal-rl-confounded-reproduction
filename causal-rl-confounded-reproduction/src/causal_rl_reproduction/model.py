from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Dict, Tuple

from .envs import ConfoundedToyMDP, ModelKey, State, Transition, iter_state_action_keys


@dataclass
class TabularModel:
    transition_counts: Dict[ModelKey, Dict[State, float]] = field(default_factory=dict)
    reward_sums: Dict[ModelKey, float] = field(default_factory=dict)
    visit_counts: Dict[ModelKey, float] = field(default_factory=dict)

    def copy(self) -> "TabularModel":
        return deepcopy(self)

    def add_transition(self, transition: Transition) -> None:
        key = (transition.h, transition.state, transition.action)
        self.visit_counts[key] = self.visit_counts.get(key, 0.0) + 1.0
        self.reward_sums[key] = self.reward_sums.get(key, 0.0) + transition.reward
        counts = self.transition_counts.setdefault(key, {})
        counts[transition.next_state] = counts.get(transition.next_state, 0.0) + 1.0

    def visit_count(self, key: ModelKey) -> float:
        return self.visit_counts.get(key, 0.0)

    def reward_mean(self, key: ModelKey) -> float:
        count = self.visit_count(key)
        if count <= 0:
            return 0.0
        return self.reward_sums.get(key, 0.0) / count

    def transition_probs(self, key: ModelKey) -> Dict[State, float]:
        counts = self.transition_counts.get(key, {})
        total = sum(counts.values())
        if total <= 0:
            return {}
        return {state: count / total for state, count in counts.items()}

    def merge(self, other: "TabularModel") -> "TabularModel":
        merged = self.copy()
        for key, count in other.visit_counts.items():
            merged.visit_counts[key] = merged.visit_counts.get(key, 0.0) + count
        for key, value in other.reward_sums.items():
            merged.reward_sums[key] = merged.reward_sums.get(key, 0.0) + value
        for key, counts in other.transition_counts.items():
            dst = merged.transition_counts.setdefault(key, {})
            for state, count in counts.items():
                dst[state] = dst.get(state, 0.0) + count
        return merged


def empty_prior(strength: float = 1.0) -> TabularModel:
    model = TabularModel()
    for key in iter_state_action_keys():
        h, _, _ = key
        model.visit_counts[key] = strength
        if h == 0:
            model.reward_sums[key] = 0.0
            model.transition_counts[key] = {1: 0.5 * strength, 2: 0.5 * strength}
        else:
            model.reward_sums[key] = 0.5 * strength
            model.transition_counts[key] = {ConfoundedToyMDP.terminal_state: strength}
    return model


def model_from_probabilities(
    transition_probs: Dict[ModelKey, Dict[State, float]],
    reward_means: Dict[ModelKey, float],
    strength: float,
) -> TabularModel:
    model = TabularModel()
    for key in iter_state_action_keys():
        probs = transition_probs.get(key, {})
        if not probs:
            _, _, _ = key
            probs = {ConfoundedToyMDP.terminal_state: 1.0}
        model.transition_counts[key] = {
            state: max(0.0, prob) * strength for state, prob in probs.items()
        }
        model.visit_counts[key] = strength
        model.reward_sums[key] = reward_means.get(key, 0.0) * strength
    return model


def true_model(env: ConfoundedToyMDP, strength: float = 1.0) -> TabularModel:
    transition_probs: Dict[ModelKey, Dict[State, float]] = {}
    reward_means: Dict[ModelKey, float] = {}
    for key in iter_state_action_keys():
        h, state, action = key
        if h == 0:
            transition_probs[key] = env.true_transition_probs(action)
            reward_means[key] = 0.0
        else:
            transition_probs[key] = {env.terminal_state: 1.0}
            reward_means[key] = env.true_reward_mean(state, action)
    return model_from_probabilities(transition_probs, reward_means, strength)
