# Algorithm: MOEAD
# Problem: cvrp_construct
# Type: best_runtime
# Score: [-15.038005452835502, -0.0008827447891235352]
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

    feasible_nodes = unvisited_nodes[demands[unvisited_nodes] <= rest_capacity]
    if len(feasible_nodes) == 0:
        return depot

    distances = distance_matrix[current_node, feasible_nodes]
    demand_ratios = demands[feasible_nodes] / distances
    best_index = np.argmax(demand_ratios)
    return feasible_nodes[best_index]

