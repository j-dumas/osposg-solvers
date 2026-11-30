# Adapted from https://github.com/Kim-Hammar/SAB.jl

from itertools import combinations, product
import numpy as np
from scipy.sparse import coo_matrix
from game.game import Game


def _integer_compositions(
    n: int,
    k: int,
) -> list[tuple[int, ...]]:
    # Generate all k-tuples of nonnegative integers whose sum is n.
    # n stars and k bars principle
    # https://en.wikipedia.org/wiki/Stars_and_bars_(combinatorics)

    compositions = []

    # Place k - 1 separators among n + k - 1 positions.
    for separators in combinations(range(n + k - 1), k - 1):
        values = []
        previous = -1

        for separator in separators:
            values.append(separator - previous - 1)
            previous = separator

        values.append(n + k - 2 - previous)

        compositions.append(tuple(values))

    return compositions


def generate_aggregate_belief_space(
    belief_space_dimension: int,
    resolution: int,
) -> np.ndarray:
    # Generate a uniform discretization of the belief simplex.

    combinations = _integer_compositions(
        resolution,
        belief_space_dimension,
    )

    return np.asarray(combinations, dtype=float) / resolution


def find_nearest_neighbor_index(
    belief_space: np.ndarray,
    target_belief: np.ndarray,
) -> int:
    distances = np.linalg.norm(
        belief_space - target_belief,
        ord=2,
        axis=1,
    )

    return int(np.argmin(distances))


def aggregate_belief_transition(
    game: Game,
    belief_space: np.ndarray,
    current_belief: np.ndarray,
    defender_action: int,
    attacker_strategy: np.ndarray,
) -> np.ndarray:
    transition_probabilities = np.zeros(
        len(belief_space),
        dtype=float,
    )

    for observation in range(len(game.observations)):
        try:
            posterior, observation_probability = game.bayes_filter(
                current_belief,
                defender_action,
                attacker_strategy,
                observation,
            )
        except ValueError:
            # This observation is impossible under the current belief.
            continue

        representative_index = find_nearest_neighbor_index(
            belief_space,
            posterior,
        )

        transition_probabilities[representative_index] += observation_probability

    return transition_probabilities


# Sparse version to save memory space, got a 40GB vector when trying with resolution 5
def generate_aggregate_belief_transition_operator(
    game: Game,
    belief_space: np.ndarray,
    attacker_strategies: np.ndarray,
):
    num_defender_actions = len(game.defences)
    num_attacker_strategies = len(attacker_strategies)
    num_beliefs = len(belief_space)

    num_rows = num_defender_actions * num_attacker_strategies * num_beliefs

    rows = []
    cols = []
    data = []

    for belief_index, belief in enumerate(belief_space):
        for strategy_index, attacker_strategy in enumerate(attacker_strategies):
            for defender_action in range(num_defender_actions):

                transition = aggregate_belief_transition(
                    game,
                    belief_space,
                    belief,
                    defender_action,
                    attacker_strategy,
                )

                # Flatten (defender_action, strategy_index, belief_index).
                row_index = (
                    defender_action
                    + strategy_index * num_defender_actions
                    + belief_index * num_defender_actions * num_attacker_strategies
                )

                # Store only nonzero transition probabilities.
                next_beliefs = np.flatnonzero(transition)

                rows.extend([row_index] * len(next_beliefs))
                cols.extend(next_beliefs.tolist())
                data.extend(transition[next_beliefs].tolist())

    transition_operator = coo_matrix(
        (data, (rows, cols)),
        shape=(num_rows, num_beliefs),
        dtype=float,
    ).tocsr()

    return transition_operator


def aggregate_belief_reward(
    game: Game,
    aggregate_belief: np.ndarray,
    defender_action: int,
    attacker_strategy: np.ndarray,
) -> float:
    rewards = game.R[:, defender_action, :]

    expected_rewards = np.sum(
        attacker_strategy * rewards,
        axis=1,
    )

    return float(np.dot(aggregate_belief, expected_rewards))


def generate_aggregate_belief_reward_tensor(
    game: Game,
    belief_space: np.ndarray,
    attacker_strategies: np.ndarray,
) -> np.ndarray:
    num_defender_actions = len(game.defences)
    num_attacker_strategies = len(attacker_strategies)
    num_beliefs = len(belief_space)

    aggregate_rewards = np.zeros(
        (
            num_defender_actions,
            num_attacker_strategies,
            num_beliefs,
        ),
        dtype=float,
    )

    for belief_index, belief in enumerate(belief_space):
        for defender_action in range(num_defender_actions):
            for strategy_index, attacker_strategy in enumerate(attacker_strategies):
                aggregate_rewards[
                    defender_action,
                    strategy_index,
                    belief_index,
                ] = aggregate_belief_reward(
                    game,
                    belief,
                    defender_action,
                    attacker_strategy,
                )

    return aggregate_rewards


def generate_attacker_strategies(
    game: Game,
    resolution: int,
) -> np.ndarray:
    num_states = len(game.states)
    num_actions = len(game.attacks)

    # Generate the probability distributions available in each state.
    state_distributions = []

    for state in range(num_states):
        legal_actions = np.flatnonzero(game.attacker_legal[state])

        if len(legal_actions) == 0:
            raise ValueError(f"State {state} has no legal attacker actions.")

        distributions = []

        for composition in _integer_compositions(
            resolution,
            len(legal_actions),
        ):
            distribution = np.zeros(num_actions, dtype=float)

            distribution[legal_actions] = (
                np.asarray(composition, dtype=float) / resolution
            )

            distributions.append(distribution)

        state_distributions.append(distributions)

    # Combine one distribution per physical state into complete strategies.
    strategies = []

    for state_policy in product(*state_distributions):
        strategies.append(state_policy)

    return np.asarray(strategies, dtype=float)
