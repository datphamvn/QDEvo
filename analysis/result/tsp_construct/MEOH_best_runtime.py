# Algorithm: MEOH
# Problem: tsp_construct
# Type: best_runtime
# Score: [-7.536607038522583, -0.0006840676069259644]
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

    # Calculate product of current distance and remaining distance to destination
    product_scores = current_distances * dest_distances

    next_node = unvisited_nodes[np.argmin(product_scores)]

    return next_node

