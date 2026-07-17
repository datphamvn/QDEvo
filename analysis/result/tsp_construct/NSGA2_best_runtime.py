# Algorithm: NSGA2
# Problem: tsp_construct
# Type: best_runtime
# Score: [-31.02993008025162, -0.0006911009550094604]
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

    scores = current_distances * dest_distances
    best_idx = np.argmax(scores)
    next_node = unvisited_nodes[best_idx]

    return next_node

