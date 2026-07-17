# Algorithm: MEOH
# Problem: cvrp_construct
# Type: best_runtime
# Score: [-29.815230933444926, -0.0010328590869903564]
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
    feasible_nodes = unvisited_nodes[demands[unvisited_nodes] <= rest_capacity]
    if len(feasible_nodes) == 0:
        return depot

    dist_to_current = distance_matrix[current_node, feasible_nodes]
    dist_to_depot = distance_matrix[feasible_nodes, depot]

    # Calculate the ratio of distance to current node to the distance to depot
    efficiency_ratio = dist_to_current / (dist_to_depot + 1e-10)  # Avoid division by zero

    # Combine efficiency with the actual distance to current node
    combined_score = 0.5 * dist_to_current + 0.5 * (1 / efficiency_ratio)

    selected_index = np.argmin(combined_score)
    return feasible_nodes[selected_index]

