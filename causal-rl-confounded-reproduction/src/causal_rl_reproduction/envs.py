from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np


Action = int
State = int
ModelKey = Tuple[int, State, Action]


@dataclass(frozen=True)
class Transition:
    h: int
    state: State
    action: Action
    reward: float
    next_state: State
    confounder: int
    source: str


class ConfoundedToyMDP:
    """Two-step MDP with hidden per-decision confounding.

    The logged behavior policy observes a binary confounder U and tends to take
    action 1 when U=1. Outcomes also improve when U=1. The true intervention
    effect favors action 0, so treating the logged data as randomized gives a
    biased warm start.
    """

    horizon = 2
    actions = (0, 1)
    states_by_h: Dict[int, Tuple[State, ...]] = {0: (0,), 1: (1, 2)}
    terminal_state = -1

    def __init__(
        self,
        seed: int | None = None,
        p_confounder: float = 0.5,
        confounder_strength: float = 1.0,
    ):
        self.rng = np.random.default_rng(seed)
        self.p_confounder = p_confounder
        self.confounder_strength = confounder_strength
        self.h = 0
        self.state = 0

    def reset(self) -> State:
        self.h = 0
        self.state = 0
        return self.state

    def sample_confounder(self) -> int:
        return int(self.rng.random() < self.p_confounder)

    def behavior_action_prob(self, h: int, state: State, confounder: int) -> float:
        shift = 0.32 * self.confounder_strength
        prob = 0.50 + shift if confounder == 1 else 0.50 - shift
        if h == 1 and state == 2:
            prob = min(0.92, prob + 0.08)
        return float(np.clip(prob, 0.05, 0.95))

    def sample_behavior_action(self, h: int, state: State, confounder: int) -> Action:
        return int(self.rng.random() < self.behavior_action_prob(h, state, confounder))

    def transition_prob_good(self, action: Action, confounder: int) -> float:
        # Action 0 is causally better, but the high-outcome confounder is more
        # likely to choose action 1 in logged data.
        prob = 0.35 - 0.10 * action + 0.30 * self.confounder_strength * confounder
        return float(np.clip(prob, 0.05, 0.95))

    def reward_prob(self, state: State, action: Action, confounder: int) -> float:
        prob = 0.25 + 0.30 * int(state == 2) - 0.10 * action + 0.30 * self.confounder_strength * confounder
        return float(np.clip(prob, 0.05, 0.95))

    def step(self, action: Action, source: str = "online") -> Transition:
        confounder = self.sample_confounder()
        state = self.state
        h = self.h

        if h == 0:
            good = self.rng.random() < self.transition_prob_good(action, confounder)
            next_state = 2 if good else 1
            reward = 0.0
            self.h = 1
            self.state = next_state
        elif h == 1:
            reward = float(self.rng.random() < self.reward_prob(state, action, confounder))
            next_state = self.terminal_state
            self.h = 2
            self.state = next_state
        else:
            raise RuntimeError("Episode is already finished. Call reset().")

        return Transition(
            h=h,
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            confounder=confounder,
            source=source,
        )

    def true_transition_probs(self, action: Action) -> Dict[State, float]:
        p_good = (
            (1 - self.p_confounder) * self.transition_prob_good(action, 0)
            + self.p_confounder * self.transition_prob_good(action, 1)
        )
        return {1: 1.0 - p_good, 2: p_good}

    def true_reward_mean(self, state: State, action: Action) -> float:
        return (
            (1 - self.p_confounder) * self.reward_prob(state, action, 0)
            + self.p_confounder * self.reward_prob(state, action, 1)
        )

    def optimal_policy(self) -> Tuple[Dict[Tuple[int, State], Action], float]:
        best_policy: Dict[Tuple[int, State], Action] = {}
        best_value = -1.0
        for a0 in self.actions:
            for a1_state1 in self.actions:
                for a1_state2 in self.actions:
                    transition = self.true_transition_probs(a0)
                    value = (
                        transition[1] * self.true_reward_mean(1, a1_state1)
                        + transition[2] * self.true_reward_mean(2, a1_state2)
                    )
                    if value > best_value:
                        best_value = value
                        best_policy = {
                            (0, 0): a0,
                            (1, 1): a1_state1,
                            (1, 2): a1_state2,
                        }
        return best_policy, best_value


def generate_observational_data(
    episodes: int,
    seed: int,
    p_confounder: float = 0.5,
    confounder_strength: float = 1.0,
) -> List[Transition]:
    env = ConfoundedToyMDP(
        seed=seed,
        p_confounder=p_confounder,
        confounder_strength=confounder_strength,
    )
    rows: List[Transition] = []
    for _ in range(episodes):
        state = env.reset()
        for h in range(env.horizon):
            confounder = env.sample_confounder()
            action = env.sample_behavior_action(h, state, confounder)
            if h == 0:
                good = env.rng.random() < env.transition_prob_good(action, confounder)
                next_state = 2 if good else 1
                reward = 0.0
            else:
                reward = float(env.rng.random() < env.reward_prob(state, action, confounder))
                next_state = env.terminal_state
            rows.append(
                Transition(
                    h=h,
                    state=state,
                    action=action,
                    reward=reward,
                    next_state=next_state,
                    confounder=confounder,
                    source="observational",
                )
            )
            state = next_state
    return rows


def iter_state_action_keys() -> Iterable[ModelKey]:
    for h, states in ConfoundedToyMDP.states_by_h.items():
        for state in states:
            for action in ConfoundedToyMDP.actions:
                yield h, state, action
