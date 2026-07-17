# Algorithm: MEOH
# Problem: cvrp_construct
# Type: best_fitness
# Score: [-12.796043374654896, -0.003673925995826721]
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
    feasible_nodes = [node for node in unvisited_nodes if demands[node] <= rest_capacity]
    if not feasible_nodes:
        return depot

    best_node = None
    best_score = -float('inf')

    for node in feasible_nodes:
        immediate_cost = distance_matrix[current_node][node]
        future_cost = distance_matrix[node][depot] * (1 - rest_capacity / max(demands))  # Dynamic weighting based on remaining capacity
        score = -immediate_cost - 0.3 * future_cost  # Negative to maximize the score

        if score > best_score:
            best_score = score
            best_node = node

    return best_node

