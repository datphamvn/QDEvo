# Algorithm: QDEvo
# Problem: tsp_construct
# Type: best_runtime
# Score: [-18.87846365675391, -0.0006480515003204346]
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

    # Vectorized calculation of distances to the destination node
    destination_distances = distance_matrix[destination_node][unvisited_nodes]

    # Select the node with the shortest distance to the destination node
    next_node_index = np.argmin(destination_distances)

    next_node = unvisited_nodes[next_node_index]

    return next_node

