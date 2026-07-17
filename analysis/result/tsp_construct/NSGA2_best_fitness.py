# Algorithm: NSGA2
# Problem: tsp_construct
# Type: best_fitness
# Score: [-6.373810371602041, -0.0011508166790008545]
# ---------------------------------------

def select_next_node(current_node: int, destination_node: int, unvisited_nodes: np.ndarray, distance_matrix: np.ndarray) -> int:
    """
    Design a novel algorithm to select the next node in each step.

    Args:
    current_node: ID of the current node.
    destination_node: ID of the destination node.
    unvisited_nodes: Array of IDs of unvisited nodes.
    distance_matrix: Distance matrix of nodes.

    Return:
    ID of the next node to visit.
    """
    if len(unvisited_nodes) == 0:
        return destination_node

    # Calculate distances
    current_to_dest = distance_matrix[current_node, destination_node]
    current_to_unvisited = distance_matrix[current_node, unvisited_nodes]
    unvisited_to_dest = distance_matrix[unvisited_nodes, destination_node]

    # Weighted score combining immediate distance and potential long-term gain
    weights = 0.6  # Higher weight for immediate distance
    scores = weights * current_to_unvisited + (1 - weights) * (current_to_dest - unvisited_to_dest)

    best_idx = np.argmin(scores)
    next_node = unvisited_nodes[best_idx]

    return next_node

