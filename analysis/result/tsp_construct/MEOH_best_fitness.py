# Algorithm: MEOH
# Problem: tsp_construct
# Type: best_fitness
# Score: [-6.371295896198959, -0.0009467899799346924]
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

    current_distances = distance_matrix[current_node, unvisited_nodes]
    dest_distances = distance_matrix[unvisited_nodes, destination_node]

    future_savings = dest_distances - current_distances

    # Calculate ratio of current distance to future savings, avoid division by zero
    ratio_scores = np.where(future_savings > 0, current_distances / future_savings, np.inf)

    next_node = unvisited_nodes[np.argmin(ratio_scores)]

    return next_node

