# Algorithm: QDEvo
# Problem: cvrp_construct
# Type: best_runtime
# Score: [-14.27444195831109, -0.0009015500545501709]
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
    costs = distance_matrix[current_node][unvisited_nodes] * (1 + (demands[unvisited_nodes] / rest_capacity))

    # Find the node with the minimum cost using built-in NumPy function
    next_node_index = np.argmin(costs)
    next_node = unvisited_nodes[next_node_index]

    return next_node

