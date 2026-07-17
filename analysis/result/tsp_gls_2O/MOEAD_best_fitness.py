# Algorithm: MOEAD
# Problem: tsp_gls_2O
# Type: best_fitness
# Score: [-7.667369893463411, -0.3321442733940785]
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
    n = len(local_opt_tour)

    # Compute dynamic scaling factors combining linear and exponential components
    max_usage = np.max(edge_n_used) + 1  # Avoid division by zero
    beta = 0.5  # Exponential decay factor
    alpha = 0.3  # Linear scaling factor
    scaling_factors = (1 + alpha * (max_usage - edge_n_used)) * np.exp(beta * (max_usage - edge_n_used))

    # Apply scaling to edges in the local optimal tour
    for i in range(n):
        u = local_opt_tour[i]
        v = local_opt_tour[(i + 1) % n]
        updated_edge_distance[u, v] *= scaling_factors[u, v]
        updated_edge_distance[v, u] *= scaling_factors[v, u]

    return updated_edge_distance

