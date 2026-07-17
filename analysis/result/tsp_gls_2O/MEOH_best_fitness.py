# Algorithm: MEOH
# Problem: tsp_gls_2O
# Type: best_fitness
# Score: [-7.667519946213209, -0.2717328202488716]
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

    # Compute usage-based scaling factor (decrease with usage)
    max_usage = edge_n_used.max() + 1e-6
    usage_factor = 1.0 / (1.0 + edge_n_used / max_usage)

    # Apply scaling to all edges, emphasizing underused edges
    updated_edge_distance = edge_distance * (1.0 + usage_factor)

    # Apply stronger scaling to edges in the local optimal tour
    for i in range(n):
        u = local_opt_tour[i]
        v = local_opt_tour[(i + 1) % n]
        updated_edge_distance[u, v] *= (1.0 + 1.5 * usage_factor[u, v])
        updated_edge_distance[v, u] = updated_edge_distance[u, v]  # Ensure symmetry

    return updated_edge_distance

