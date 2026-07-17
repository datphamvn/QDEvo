# Algorithm: MOEAD
# Problem: tsp_construct
# Type: best_fitness
# Score: [-6.33982588745518, -0.0009501278400421143]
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

    immediate_distances = distance_matrix[current_node, unvisited_nodes]
    future_costs = distance_matrix[unvisited_nodes, destination_node]

    weights = 1.0 / (immediate_distances + 1e-6)  # Avoid division by zero
    scores = immediate_distances + weights * (immediate_distances - future_costs)

    next_node = unvisited_nodes[np.argmin(scores)]

    return next_node

