# Algorithm: QDEvo
# Problem: cvrp_construct
# Type: best_fitness
# Score: [-12.942396145549525, -0.001127883791923523]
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
        return depot  # Return to depot if no feasible nodes are available

    # Calculate immediate distance and potential savings
    immediate_distance = distance_matrix[current_node][feasible_nodes]
    potential_savings = distance_matrix[feasible_nodes, depot] - distance_matrix[current_node, depot]

    # Calculate exploration factor based on distance from current node to depot
    depot_distance = distance_matrix[current_node][depot]
    exploration_factor = np.exp(-depot_distance / np.max(distance_matrix))

    # Calculate cost function considering immediate distance, potential savings, and exploration factor
    costs = immediate_distance - potential_savings * exploration_factor

    # Introduce a new exploration threshold based on remaining capacity ratio
    remaining_capacity_ratio = rest_capacity / np.sum(demands)
    exploration_threshold = 0.7

    # If remaining capacity is high, encourage exploration by choosing a node with a high exploration factor
    if remaining_capacity_ratio > exploration_threshold:
        next_node = np.random.choice(feasible_nodes)
    else:
        # If remaining capacity is low, choose the node with the minimum cost
        next_node = feasible_nodes[np.argmin(costs)]

    return next_node

