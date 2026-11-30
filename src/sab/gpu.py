import torch
import numpy as np
from scipy.sparse import csr_matrix


def prepare_gpu_data(game: Game, belief_space: np.ndarray) -> dict[str, torch.Tensor]:
    device = torch.device("cuda")

    return {
        "T": torch.as_tensor(game.T, dtype=torch.float32, device=device).permute(
            1, 0, 2, 3
        ),  # (D, S, A, S)
        "O": torch.as_tensor(game.O, dtype=torch.float32, device=device).T,  # (O, S)
        "R": torch.as_tensor(game.R, dtype=torch.float32, device=device),  # (S, D, A)
        "belief_space": torch.as_tensor(
            belief_space, dtype=torch.float32, device=device
        ),
    }


def compute_batched_belief_transitions(
    belief: np.ndarray,
    attacker_strategies: np.ndarray,
    gpu_data: dict[str, torch.Tensor],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    device = gpu_data["T"].device

    belief_t = torch.as_tensor(belief, dtype=torch.float32, device=device)

    strategies_t = torch.as_tensor(
        attacker_strategies, dtype=torch.float32, device=device
    )

    # (P, D, S)
    predicted = torch.einsum(
        "s,psa,dsat->pdt",
        belief_t,
        strategies_t,
        gpu_data["T"],
    )

    # Apply every observation.
    # (P, D, O, S)
    unnormalized = predicted.unsqueeze(2) * gpu_data["O"].unsqueeze(0).unsqueeze(0)

    # (P, D, O)
    observation_probabilities = unnormalized.sum(dim=-1)

    valid = observation_probabilities > 0

    if not torch.any(valid):
        raise ValueError("No observations have positive probability.")

    # Normalize only possible observations.
    # (number of valid observations, S)
    posteriors = unnormalized[valid] / observation_probabilities[valid].unsqueeze(-1)

    # Find the nearest representative belief.
    distances = torch.cdist(
        posteriors,
        gpu_data["belief_space"],
    )

    nearest_indices = distances.argmin(dim=1)

    # Transfer results to CPU for sparse matrix construction.
    nearest_indices = nearest_indices.cpu().numpy()
    probabilities = observation_probabilities[valid].cpu().numpy()
    valid = valid.cpu().numpy()

    P = len(attacker_strategies)
    D = gpu_data["T"].shape[0]

    next_belief_indices = []
    transition_probabilities = []

    index_offset = 0

    for p in range(P):
        for d in range(D):
            num_valid = int(valid[p, d].sum())

            if num_valid == 0:
                raise ValueError(
                    "No observations have positive probability " "for this transition."
                )

            indices = nearest_indices[index_offset : index_offset + num_valid]

            probs = probabilities[index_offset : index_offset + num_valid]

            index_offset += num_valid

            # Combine observations mapping to the same belief.
            unique_indices, inverse = np.unique(
                indices,
                return_inverse=True,
            )

            combined_probabilities = np.bincount(
                inverse,
                weights=probs,
            )

            next_belief_indices.append(unique_indices)
            transition_probabilities.append(combined_probabilities)

    return next_belief_indices, transition_probabilities


def generate_aggregate_belief_transition_operator_gpu(
    belief_space: np.ndarray,
    attacker_strategies_per_belief: list[np.ndarray],
    gpu_data: dict[str, torch.Tensor],
) -> csr_matrix:
    D = gpu_data["T"].shape[0]
    B = len(belief_space)
    O = gpu_data["O"].shape[0]

    P_per_belief = [len(strategies) for strategies in attacker_strategies_per_belief]

    # Each belief has a different number of attacker strategies.
    offsets = np.zeros(B + 1, dtype=np.int64)

    for b in range(B):
        offsets[b + 1] = offsets[b] + D * P_per_belief[b]

    num_rows = offsets[B]
    max_nnz = num_rows * O

    indices = np.empty(max_nnz, dtype=np.int32)
    data = np.empty(max_nnz, dtype=np.float32)
    indptr = np.empty(num_rows + 1, dtype=np.int64)

    nnz = 0

    for b, belief in enumerate(belief_space):
        strategies = attacker_strategies_per_belief[b]

        next_beliefs, probabilities = compute_batched_belief_transitions(
            belief,
            strategies,
            gpu_data,
        )

        for p in range(P_per_belief[b]):
            for d in range(D):
                row_index = offsets[b] + p * D + d
                entry_index = p * D + d

                indptr[row_index] = nnz

                next_indices = next_beliefs[entry_index]
                next_probabilities = probabilities[entry_index]

                num_entries = len(next_indices)

                indices[nnz : nnz + num_entries] = next_indices
                data[nnz : nnz + num_entries] = next_probabilities

                nnz += num_entries

    indptr[num_rows] = nnz

    return csr_matrix(
        (data[:nnz], indices[:nnz], indptr),
        shape=(num_rows, B),
    )


def compute_batched_rewards(
    belief: np.ndarray,
    attacker_strategies: np.ndarray,
    gpu_data: dict[str, torch.Tensor],
) -> np.ndarray:
    """Compute rewards for all strategies and defender actions."""

    device = gpu_data["R"].device

    belief_t = torch.as_tensor(belief, dtype=torch.float32, device=device)

    strategies_t = torch.as_tensor(
        attacker_strategies, dtype=torch.float32, device=device
    )

    # (D, P)
    rewards = torch.einsum(
        "s,psa,sda->dp",
        belief_t,
        strategies_t,
        gpu_data["R"],
    )

    return rewards.cpu().numpy()


def generate_aggregate_belief_reward_tensor_gpu(
    belief_space: np.ndarray,
    attacker_strategies_per_belief: list[np.ndarray],
    gpu_data: dict[str, torch.Tensor],
) -> list[np.ndarray]:
    aggregate_rewards = []

    for b, belief in enumerate(belief_space):
        rewards = compute_batched_rewards(
            belief,
            attacker_strategies_per_belief[b],
            gpu_data,
        )

        aggregate_rewards.append(rewards)

    return aggregate_rewards
