# Algorithm: QDEvo
# Problem: tsp_gls_2O
# Type: best_runtime
# Score: [-7.942344211745001, -0.06345620580395916]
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

    # Calculate the penalty based on the number of times each edge is used
    penalty = edge_n_used[local_opt_tour[:-1], local_opt_tour[1:]]

    # Apply the penalty to the edge distance matrix
    updated_edge_distance[local_opt_tour[:-1], local_opt_tour[1:]] += penalty

    return updated_edge_distance

