# Algorithm: MEOH
# Problem: tsp_gls_2O
# Type: best_runtime
# Score: [-7.942344211745001, -0.07341871099197306]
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

    # Calculate dynamic penalty based on square root of usage count
    penalty_factor = 1 + 0.2 * np.sqrt(edge_n_used)

    # Apply the penalty factor to the edge distances
    updated_edge_distance *= penalty_factor

    # Ensure no self-loops (diagonal remains zero)
    np.fill_diagonal(updated_edge_distance, 0)

    return updated_edge_distance

