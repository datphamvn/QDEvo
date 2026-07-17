# Algorithm: NSGA2
# Problem: cvrp_construct
# Type: best_runtime
# Score: [-13.79129800151608, -0.000913575291633606]
# ---------------------------------------

def select_next_node(current_node: int, depot: int, unvisited_nodes: np.ndarray, rest_capacity: np.ndarray, demands: np.ndarray, distance_matrix: np.ndarray) -> int:
    """Design a novel algorithm to select the next node in each step.
    Args:
        current_node: ID of the current node.
        depot: ID of the depot.
        unvisited_nodes: Array of IDs of unvisited nodes.
        rest_capacity: rest capacity of vehicle
        demands: demands of nodes
        distance_matrix: Distance matrix of nodes.
    Return:
        ID of the next node to visit.
    """
    if len(unvisited_nodes) == 0:
        return depot

    distances = distance_matrix[current_node, unvisited_nodes]
    demand_ratios = demands[unvisited_nodes] / rest_capacity

    # Adjusted weighted score: emphasize demand more than distance
    scores = 0.3 * (1 / (distances + 1e-6)) + 0.7 * demand_ratios

    next_node_idx = np.argmax(scores)
    return unvisited_nodes[next_node_idx]

