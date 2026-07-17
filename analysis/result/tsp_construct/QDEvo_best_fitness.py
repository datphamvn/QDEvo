# Algorithm: QDEvo
# Problem: tsp_construct
# Type: best_fitness
# Score: [-6.358961561448354, -0.008553653955459595]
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
    avg_distance = np.mean(distance_matrix[unvisited_nodes, :][:, unvisited_nodes])

    # Calculate the dynamic bias factor based on the number of unvisited nodes
    bias_factor = 1 - (len(unvisited_nodes) / (len(unvisited_nodes) + 1))

    # Calculate the exploration potential factor based on the number of unvisited nodes
    exploration_factor = len(unvisited_nodes) / (len(unvisited_nodes) + 1)

    # Calculate the combined score for each unvisited node
    scores = []
    for node in unvisited_nodes:
        # Distance to the current node
        distance_to_current = distance_matrix[current_node, node]

        # Distance to the destination node
        distance_to_destination = distance_matrix[node, destination_node]

        # Potential for future exploration
        potential_exploration = avg_distance - np.mean(distance_matrix[node, unvisited_nodes])

        # Normalize the distances
        normalized_distance_to_current = distance_to_current / np.max(distance_matrix[current_node, unvisited_nodes])
        normalized_distance_to_destination = distance_to_destination / np.max(distance_matrix[unvisited_nodes, destination_node])

        # Combined score with dynamic bias, exploration potential, and normalized distances
        combined_score = (1 - bias_factor) * normalized_distance_to_current + bias_factor * normalized_distance_to_destination + exploration_factor * potential_exploration

        scores.append(combined_score)

    # Select the node with the lowest combined score
    next_node = unvisited_nodes[np.argmin(scores)]

    return next_node

