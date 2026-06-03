from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple

from .envs import ConfoundedToyMDP, ModelKey, State, Transition, iter_state_action_keys
from .model import TabularModel, model_from_probabilities


def _rows_for(rows: Iterable[Transition], h: int, state: State) -> List[Transition]:
    return [row for row in rows if row.h == h and row.state == state]


def _conditional_rows(
    rows: Iterable[Transition],
    h: int,
    state: State,
    action: int,
    confounder: int | None = None,
) -> List[Transition]:
    selected = [row for row in rows if row.h == h and row.state == state and row.action == action]
    if confounder is not None:
        selected = [row for row in selected if row.confounder == confounder]
    return selected


def _smoothed_transition(rows: List[Transition], outcomes: Tuple[State, ...]) -> Dict[State, float]:
    counts = Counter(row.next_state for row in rows)
    total = len(rows) + len(outcomes)
    return {outcome: (counts[outcome] + 1.0) / total for outcome in outcomes}


def _smoothed_reward(rows: List[Transition]) -> float:
    return (sum(row.reward for row in rows) + 1.0) / (len(rows) + 2.0)


def estimate_naive_prior(rows: List[Transition], strength: float = 80.0) -> TabularModel:
    transition_probs: Dict[ModelKey, Dict[State, float]] = {}
    reward_means: Dict[ModelKey, float] = {}

    for key in iter_state_action_keys():
        h, state, action = key
        selected = _conditional_rows(rows, h, state, action)
        if h == 0:
            transition_probs[key] = _smoothed_transition(selected, (1, 2))
            reward_means[key] = 0.0
        else:
            transition_probs[key] = {ConfoundedToyMDP.terminal_state: 1.0}
            reward_means[key] = _smoothed_reward(selected)

    return model_from_probabilities(transition_probs, reward_means, strength)


def estimate_backdoor_prior(rows: List[Transition], strength: float = 80.0) -> TabularModel:
    transition_probs: Dict[ModelKey, Dict[State, float]] = {}
    reward_means: Dict[ModelKey, float] = {}

    for key in iter_state_action_keys():
        h, state, action = key
        state_rows = _rows_for(rows, h, state)
        confounder_counts = Counter(row.confounder for row in state_rows)
        total_state_rows = max(1, sum(confounder_counts.values()))
        p_u = {
            confounder: (confounder_counts[confounder] + 1.0) / (total_state_rows + 2.0)
            for confounder in (0, 1)
        }

        if h == 0:
            mixed = defaultdict(float)
            for confounder in (0, 1):
                selected = _conditional_rows(rows, h, state, action, confounder)
                probs = _smoothed_transition(selected, (1, 2))
                for next_state, prob in probs.items():
                    mixed[next_state] += p_u[confounder] * prob
            transition_probs[key] = dict(mixed)
            reward_means[key] = 0.0
        else:
            transition_probs[key] = {ConfoundedToyMDP.terminal_state: 1.0}
            reward = 0.0
            for confounder in (0, 1):
                selected = _conditional_rows(rows, h, state, action, confounder)
                reward += p_u[confounder] * _smoothed_reward(selected)
            reward_means[key] = reward

    return model_from_probabilities(transition_probs, reward_means, strength)


def estimate_observational_action_rates(rows: List[Transition]) -> Dict[Tuple[int, State], float]:
    rates: Dict[Tuple[int, State], float] = {}
    for h, states in ConfoundedToyMDP.states_by_h.items():
        for state in states:
            selected = [row for row in rows if row.h == h and row.state == state]
            if not selected:
                rates[(h, state)] = 0.0
            else:
                rates[(h, state)] = sum(row.action for row in selected) / len(selected)
    return rates
