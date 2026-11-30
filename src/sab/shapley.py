# Adapted from https://github.com/Kim-Hammar/SAB.jl

import numpy as np
from scipy.optimize import linprog


def auxiliary_game2(
    gamma: float,
    aggregate_rewards: np.ndarray,
    expected_future_rewards: np.ndarray,
) -> np.ndarray:

    return aggregate_rewards + gamma * expected_future_rewards


def auxiliary_game(
    gamma: float,
    belief_index: int,
    aggregate_rewards: np.ndarray,
    expected_future_rewards: np.ndarray,
) -> np.ndarray:
    immediate_rewards = aggregate_rewards[:, :, belief_index]

    future_rewards = expected_future_rewards[:, :, belief_index]

    return immediate_rewards + gamma * future_rewards


def compute_matrix_game_value(
    payoff_matrix: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:

    num_defender_actions, num_attacker_strategies = payoff_matrix.shape

    # Variables: defender probabilities followed by game value.
    objective = np.zeros(num_defender_actions + 1)
    objective[-1] = -1.0

    # Each attacker strategy must yield at least v.
    inequality_matrix = np.column_stack(
        (-payoff_matrix.T, np.ones(num_attacker_strategies))
    )
    inequality_bounds = np.zeros(num_attacker_strategies)

    # Defender probabilities sum to 1.
    equality_matrix = np.zeros((1, num_defender_actions + 1))
    equality_matrix[0, :num_defender_actions] = 1.0
    equality_bounds = np.array([1.0])

    variable_bounds = [(0.0, None)] * num_defender_actions + [(None, None)]

    result = linprog(
        objective,
        A_ub=inequality_matrix,
        b_ub=inequality_bounds,
        A_eq=equality_matrix,
        b_eq=equality_bounds,
        bounds=variable_bounds,
        method="highs",
    )

    if not result.success:
        raise RuntimeError(f"Matrix game optimization failed: {result.message}")

    # Defender's optimal mixed strategy.
    defender_strategy = result.x[:num_defender_actions]

    # Attacker's optimal mixed strategy from the dual variables.
    attacker_strategy = -result.ineqlin.marginals

    # Remove insignificant numerical errors.
    attacker_strategy = np.maximum(attacker_strategy, 0.0)
    attacker_strategy /= attacker_strategy.sum()

    game_value = result.x[-1]

    return (
        float(game_value),
        defender_strategy,
        attacker_strategy,
    )


def shapley_iteration2(
    game: Game,
    belief_space: np.ndarray,
    aggregate_rewards: list[np.ndarray],
    transition_operator: csr_matrix,
    attacker_strategies_per_belief: list[np.ndarray],
    tolerance: float,
    max_iterations: int,
    initial_belief_index: int,
) -> tuple[np.ndarray, np.ndarray, int]:

    num_beliefs = len(belief_space)
    num_defender_actions = len(game.defences)

    # Calculate cumulative row offsets.
    offsets = np.zeros(num_beliefs + 1, dtype=np.int64)

    for b in range(num_beliefs):
        P_b = len(attacker_strategies_per_belief[b])
        offsets[b + 1] = offsets[b] + P_b * num_defender_actions

    # Verify transition operator dimensions.
    assert transition_operator.shape == (
        offsets[-1],
        num_beliefs,
    )

    value_function = np.zeros(num_beliefs, dtype=float)

    defender_strategies = np.zeros(
        (num_beliefs, num_defender_actions),
        dtype=float,
    )

    attacker_mixtures = [
        np.zeros(len(strategies), dtype=float)
        for strategies in attacker_strategies_per_belief
    ]

    for iteration in range(max_iterations):

        new_value_function = np.zeros_like(value_function)
        new_defender_strategies = np.zeros_like(defender_strategies)
        new_attacker_mixtures = [
            np.zeros_like(mixture) for mixture in attacker_mixtures
        ]

        # Calculate expected future rewards for every row.
        flat_future_rewards = transition_operator @ value_function

        for belief_index in range(num_beliefs):

            P_b = len(attacker_strategies_per_belief[belief_index])

            # Extract transitions belonging to this belief.
            start = offsets[belief_index]
            end = offsets[belief_index + 1]

            expected_future_rewards = (
                flat_future_rewards[start:end].reshape(P_b, num_defender_actions).T
            )

            # Construct the auxiliary game.
            payoff_matrix = auxiliary_game2(
                game.gamma,
                aggregate_rewards[belief_index],
                expected_future_rewards,
            )

            # Solve the matrix game.
            value, defender_strategy, attacker_strategy = compute_matrix_game_value(
                payoff_matrix
            )

            new_value_function[belief_index] = value
            new_defender_strategies[belief_index] = defender_strategy
            new_attacker_mixtures[belief_index] = attacker_strategy

        difference = np.max(np.abs(new_value_function - value_function))

        value_function = new_value_function
        defender_strategies = new_defender_strategies
        attacker_mixtures = new_attacker_mixtures

        if (iteration + 1) % 10 == 0:
            print(
                f"  - Iteration {iteration + 1:5d} | "
                f"Game value: {value_function[initial_belief_index]:10.6f} | "
                f"Delta: {difference:.8f}"
            )

        if difference < tolerance:
            print(
                f"\nConverged at iteration {iteration + 1} | "
                f"Game value: {value_function[initial_belief_index]:10.6f} | "
                f"(delta={difference:.8f})"
            )

            return value_function, defender_strategies, attacker_mixtures, iteration + 1

    raise RuntimeError(
        f"Shapley iteration did not converge after {max_iterations} iterations."
    )


def shapley_iteration(
    game: Game,
    belief_space: np.ndarray,
    aggregate_rewards: np.ndarray,
    transition_operator: np.ndarray,
    tolerance: float,
    max_iterations: int,
    initial_belief_index: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    num_beliefs = len(belief_space)
    num_defender_actions = len(game.defences)
    num_attacker_strategies = aggregate_rewards.shape[1]

    value_function = np.zeros(num_beliefs, dtype=float)
    defender_strategies = np.zeros(
        (num_beliefs, num_defender_actions),
        dtype=float,
    )

    for iteration in range(max_iterations):
        new_value_function = np.zeros_like(value_function)
        new_defender_strategies = np.zeros_like(defender_strategies)

        expected_future_rewards = (
            (transition_operator @ value_function)
            .reshape(
                num_beliefs,
                num_attacker_strategies,
                num_defender_actions,
            )
            .transpose(2, 1, 0)
        )

        for belief_index in range(num_beliefs):
            payoff_matrix = auxiliary_game(
                game.gamma,
                belief_index,
                aggregate_rewards,
                expected_future_rewards,
            )

            value, defender_strategy = compute_matrix_game_value(payoff_matrix)

            new_value_function[belief_index] = value
            new_defender_strategies[belief_index] = defender_strategy

        difference = np.max(np.abs(new_value_function - value_function))

        value_function = new_value_function
        defender_strategies = new_defender_strategies

        if (iteration + 1) % 10 == 0:
            print(
                f"  - Iteration {iteration + 1:5d} | "
                f"Game value: {value_function[initial_belief_index]:10.6f} | "
                f"Delta: {difference:.8f}"
            )

        if difference < tolerance:
            print(
                f"\nConverged at iteration {iteration + 1} | "
                f"Game value: {value_function[initial_belief_index]:10.6f} | "
                f"(delta={difference:.8f})"
            )
            return value_function, defender_strategies, iteration + 1

    raise RuntimeError(
        f"Shapley iteration did not converge after {max_iterations} iterations."
    )
