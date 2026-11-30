# Adapted from https://github.com/Kim-Hammar/SAB.jl

from .utils import (
    find_nearest_neighbor_index,
    generate_aggregate_belief_space,
    generate_attacker_strategies,
    generate_aggregate_belief_reward_tensor,
    generate_aggregate_belief_transition_operator,
)
from .shapley import shapley_iteration, compute_matrix_game_value
from game.game import Game
import numpy as np


def solve(
    game: Game,
    belief_resolution: int,
    attacker_resolution: int,
    tolerance: float = 0.01,
    max_iterations: int = 1000,
):
    # 1. Generate representative belief space.
    print("- Computing Aggregate Belief Space")
    belief_space = generate_aggregate_belief_space(
        len(game.states),
        belief_resolution,
    )
    print(f"  - Number of beliefs: {belief_space.shape[0]} representative beliefs")

    # 2. Generate candidate attacker strategies.
    print("- Computing Attacker's Strategies")
    attacker_strategies = generate_attacker_strategies(
        game,
        attacker_resolution,
    )
    print(
        f"  - Number of attacker's strategies: {attacker_strategies.shape[0]} representative strategies"
    )

    # 3. Precompute aggregate rewards.
    print("- Computing Aggregate Rewards")
    aggregate_rewards = generate_aggregate_belief_reward_tensor(
        game,
        belief_space,
        attacker_strategies,
    )

    # 4. Precompute aggregate transitions.
    print("- Computing Aggregate Transitions")
    transition_operator = generate_aggregate_belief_transition_operator(
        game,
        belief_space,
        attacker_strategies,
    )
    print(f"  - Transitions shape: {transition_operator.shape}")

    # 5. Run Shapley iteration.
    print("- Running Shapley Iteration")
    value_function, defender_strategies, iterations = shapley_iteration(
        game,
        belief_space,
        aggregate_rewards,
        transition_operator,
        tolerance,
        max_iterations,
    )

    # Print value at initial belief to compare
    initial_belief_index = find_nearest_neighbor_index(
        belief_space, game.initial_belief
    )
    print(
        f"SAB value at initial belief: " f"{value_function[initial_belief_index]:.6f}"
    )

    return {
        "belief_space": belief_space,
        "attacker_strategies": attacker_strategies,
        "value_function": value_function,
        "defender_strategies": defender_strategies,
        "iterations": iterations,
    }
