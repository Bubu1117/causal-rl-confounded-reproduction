from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .envs import ConfoundedToyMDP, ModelKey, State, Transition
from .model import TabularModel, empty_prior


@dataclass
class PlannedValues:
    q_values: Dict[ModelKey, float]
    policy: Dict[Tuple[int, State], int]
    value: float


class PlanningUcbAgent:
    def __init__(
        self,
        name: str,
        prior: TabularModel | None = None,
        seed: int = 0,
        exploration: float = 0.45,
    ):
        self.name = name
        self.prior = prior.copy() if prior is not None else empty_prior()
        self.online = TabularModel()
        self.rng = np.random.default_rng(seed)
        self.exploration = exploration

    def posterior_model(self) -> TabularModel:
        return self.prior.merge(self.online)

    def observe(self, transition: Transition) -> None:
        self.online.add_transition(transition)

    def plan(self, episode: int) -> PlannedValues:
        model = self.posterior_model()
        log_term = math.log(max(episode + 2, 2))
        q_values: Dict[ModelKey, float] = {}
        policy: Dict[Tuple[int, State], int] = {}
        v1: Dict[State, float] = {}

        for state in ConfoundedToyMDP.states_by_h[1]:
            scored = []
            for action in ConfoundedToyMDP.actions:
                key = (1, state, action)
                n = max(1.0, model.visit_count(key))
                bonus = self.exploration * math.sqrt(log_term / n)
                q = min(1.0, model.reward_mean(key) + bonus)
                q_values[key] = q
                scored.append((q, self.rng.random(), action))
            _, _, best_action = max(scored)
            policy[(1, state)] = best_action
            v1[state] = q_values[(1, state, best_action)]

        scored_start = []
        for action in ConfoundedToyMDP.actions:
            key = (0, 0, action)
            n = max(1.0, model.visit_count(key))
            bonus = self.exploration * math.sqrt(log_term / n)
            probs = model.transition_probs(key)
            future_value = sum(prob * v1.get(next_state, 0.0) for next_state, prob in probs.items())
            q = min(1.0, model.reward_mean(key) + future_value + bonus)
            q_values[key] = q
            scored_start.append((q, self.rng.random(), action))
        _, _, best_start_action = max(scored_start)
        policy[(0, 0)] = best_start_action

        return PlannedValues(q_values=q_values, policy=policy, value=q_values[(0, 0, best_start_action)])

    def act(self, h: int, state: State, episode: int) -> int:
        plan = self.plan(episode)
        return plan.policy[(h, state)]

    def greedy_policy(self, episode: int) -> Dict[Tuple[int, State], int]:
        return self.plan(episode).policy


def expected_policy_value(env: ConfoundedToyMDP, policy: Dict[Tuple[int, State], int]) -> float:
    start_action = policy[(0, 0)]
    transition = env.true_transition_probs(start_action)
    return sum(
        prob * env.true_reward_mean(next_state, policy[(1, next_state)])
        for next_state, prob in transition.items()
    )
