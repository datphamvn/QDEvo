# Algorithm: MOEAD
# Problem: tsp_construct
# Type: best_runtime
# Score: [-8.078676183224074, -0.0006868541240692139]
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

    # Calculate local distances from current node
    local_distances = distance_matrix[current_node, unvisited_nodes]

    # Calculate global distances to destination node
    global_distances = distance_matrix[unvisited_nodes, destination_node]

    # Calculate the product of local distance and squared global distance
    combined_scores = local_distances * (global_distances ** 2)

    # Select the node with the minimum combined score
    next_node_index = np.argmin(combined_scores)
    next_node = unvisited_nodes[next_node_index]

    return next_node

