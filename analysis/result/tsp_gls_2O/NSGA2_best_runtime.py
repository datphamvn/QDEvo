# Algorithm: NSGA2
# Problem: tsp_gls_2O
# Type: best_runtime
# Score: [-7.942344211745001, -0.06606014069984667]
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
    max_usage = np.max(edge_n_used[local_opt_tour, np.roll(local_opt_tour, -1)])
    if max_usage == 0:
        return updated_edge_distance

    total_distance = sum(edge_distance[u, v] for u, v in zip(local_opt_tour, np.roll(local_opt_tour, -1)))
    temperature = np.exp(-0.01 * total_distance)

    for i in range(n):
        u = local_opt_tour[i]
        v = local_opt_tour[(i + 1) % n]
        current_usage = edge_n_used[u, v]
        if current_usage == 0:
            continue

        sigmoid_penalty = 1 / (1 + np.exp(-(current_usage / max_usage - 0.5) * 10))
        penalty = (1 - sigmoid_penalty) * temperature * 0.5
        updated_edge_distance[u, v] *= (1 + penalty)

    return updated_edge_distance

