# Adapted from https://github.com/Kim-Hammar/SAB.jl

import numpy as np
from .utils import (
    find_nearest_neighbor_index,
    generate_aggregate_belief_space,
    generate_attacker_strategies_for_belief,
    generate_aggregate_belief_reward_tensor2,
    generate_aggregate_belief_transition_operator2,
)
from .shapley import shapley_iteration2
from game.game import Game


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

    attacker_strategies_per_belief = [
        generate_attacker_strategies_for_belief(game, belief, belief_resolution)
        for belief in belief_space
    ]
    num_strategies = sum(
        len(strategies) for strategies in attacker_strategies_per_belief
    )
    print(f"  - Number of attacker strategies supported: {num_strategies}")

    # attacker_strategies = generate_attacker_strategies(
    #     game,
    #     attacker_resolution,
    # )
    # print(
    #     f"  - Number of attacker's strategies: {attacker_strategies.shape[0]} representative strategies"
    # )

    # 3. Precompute aggregate rewards.
    print("- Computing Aggregate Rewards")
    aggregate_rewards = generate_aggregate_belief_reward_tensor2(
        game,
        belief_space,
        attacker_strategies_per_belief,
    )

    num_rewards = sum(
        rewards.shape[0] * rewards.shape[1] for rewards in aggregate_rewards
    )
    print(f"  - Number of rewards supported: {num_rewards}")

    # 4. Precompute aggregate transitions.
    print("- Computing Aggregate Transitions")
    transition_operator = generate_aggregate_belief_transition_operator2(
        game,
        belief_space,
        attacker_strategies_per_belief,
    )
    print(f"  - Number of non-zero transitions: {transition_operator.nnz}")

    # 5. Run Shapley iteration.
    print("- Running Shapley Iteration")
    initial_belief_index = find_nearest_neighbor_index(
        belief_space, game.initial_belief
    )
    value_function, defender_strategies, attacker_mixtures, iterations = (
        shapley_iteration2(
            game,
            belief_space,
            aggregate_rewards,
            transition_operator,
            attacker_strategies_per_belief,
            tolerance,
            max_iterations,
            initial_belief_index,
        )
    )

    attacker_strategies = [
        np.einsum(
            "p,psa->sa",
            attacker_mixtures[b],
            attacker_strategies_per_belief[b],
        )
        for b in range(len(belief_space))
    ]

    return {
        "belief_space": belief_space,
        "attacker_strategies": attacker_strategies,
        "value_function": value_function,
        "defender_strategies": defender_strategies,
        "iterations": iterations,
    }
