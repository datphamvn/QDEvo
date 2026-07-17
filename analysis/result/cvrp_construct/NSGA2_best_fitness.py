# Algorithm: NSGA2
# Problem: cvrp_construct
# Type: best_fitness
# Score: [-13.05569935124774, -0.00224323570728302]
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
    best_node = None
    best_score = -float('inf')

    for node in unvisited_nodes:
        if demands[node] > rest_capacity:
            continue

        immediate_cost = distance_matrix[current_node, node]
        depot_distance = distance_matrix[node, depot]
        capacity_ratio = rest_capacity / (demands[node] + 1e-6)
        dynamic_weight = 1.0 / (1.0 + np.exp(-capacity_ratio + 0.5 * depot_distance))

        score = -immediate_cost + dynamic_weight * depot_distance

        if score > best_score:
            best_score = score
            best_node = node

    return best_node if best_node is not None else depot

