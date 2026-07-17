# Algorithm: MOEAD
# Problem: tsp_gls_2O
# Type: best_runtime
# Score: [-7.942344211745001, -0.07476980736828409]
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
    for i in range(n):
        u = local_opt_tour[i]
        v = local_opt_tour[(i + 1) % n]
        if edge_n_used[u, v] > 0:
            updated_edge_distance[u, v] *= (1 + 0.1 * edge_n_used[u, v])
    return updated_edge_distance

