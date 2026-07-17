# Algorithm: MOEAD
# Problem: cvrp_construct
# Type: best_fitness
# Score: [-13.443502697736646, -0.005153670907020569]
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
    feasible_nodes = unvisited_nodes[demands[unvisited_nodes] <= rest_capacity]

    if len(feasible_nodes) == 0:
        return depot

    scores = np.zeros(len(feasible_nodes))
    for i, node in enumerate(feasible_nodes):
        distance = distance_matrix[current_node, node]
        demand = demands[node]
        capacity_ratio = demand / rest_capacity
        dynamic_weight = 1 / (1 + np.exp(-5 * (rest_capacity / np.max(demands) - 0.5)))
        decay_factor = 1 - (rest_capacity / np.max(demands)) ** 2
        scores[i] = dynamic_weight * distance + (1 - dynamic_weight) * (1 - capacity_ratio) * decay_factor

    best_index = np.argmin(scores)
    return feasible_nodes[best_index]

