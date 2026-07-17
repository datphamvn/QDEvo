# Algorithm: QDEvo
# Problem: tsp_gls_2O
# Type: best_fitness
# Score: [-7.667884337291246, -0.3288648960151477]
# ---------------------------------------

def update_edge_distance(edge_distance: np.ndarray, local_opt_tour: np.ndarray, edge_n_used: np.ndarray) -> np.ndarray:
    """
    Design a novel algorithm to update the distance matrix.

    Args:
    edge_distance: A matrix of the distance.
    local_opt_tour: An array of the local optimal tour of IDs.
    edge_n_used: A matrix of the number of each edge used during permutation.

    Return:
    updated_edge_distance: A matrix of the updated distance.
    """
    updated_edge_distance = edge_distance.copy()

    # Define the adaptive factors
    penalty_factor = 1.5 + 0.1 * np.mean(edge_n_used)
    reward_factor = 0.7 - 0.05 * np.mean(edge_n_used)

    # Create a mask for the edges in the local optimal tour
    mask = np.zeros_like(edge_distance, dtype=bool)
    for i in range(len(local_opt_tour) - 1):
        current_node = local_opt_tour[i]
        next_node = local_opt_tour[i + 1]
        mask[current_node, next_node] = True
        mask[next_node, current_node] = True  # Maintain symmetry

    # Apply the adaptive factors using the mask
    updated_edge_distance[mask] *= penalty_factor
    updated_edge_distance[~mask] *= reward_factor

    # Introduce a dynamic perturbation to the updated edge distance matrix
    dynamic_perturbation = np.random.uniform(low=0.9 - 0.01 * np.mean(edge_n_used), high=1.1 + 0.01 * np.mean(edge_n_used), size=edge_distance.shape)
    updated_edge_distance *= dynamic_perturbation

    # Apply a non-linear transformation to the edge distance matrix with a decay factor
    decay_factor = 0.9 ** np.mean(edge_n_used)
    updated_edge_distance = np.exp(updated_edge_distance / np.max(updated_edge_distance)) * np.max(updated_edge_distance) * decay_factor

    # Normalize the edge distance matrix to maintain the same scale
    updated_edge_distance = updated_edge_distance / np.max(updated_edge_distance) * np.max(edge_distance)

    # Apply a vectorized operation to maintain symmetry
    updated_edge_distance = (updated_edge_distance + updated_edge_distance.T) / 2

    return updated_edge_distance

