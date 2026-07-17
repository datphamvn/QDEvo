# Algorithm: QDEvo
# Problem: bi_tsp
# Type: best_runtime
# Score: [0.9526694133746484, -0.06266719102859497]
# ---------------------------------------

def select_neighbor(archive: List[Tuple[np.ndarray, Tuple[float, float]]], instance: np.ndarray, distance_matrix_1: np.ndarray, distance_matrix_2: np.ndarray) -> np.ndarray:
    """
    Select a promising solution from the archive and generate a neighbor solution from it.

    Args:
    archive: List of (solution, objective) pairs. Each solution is a numpy array of node IDs.
             Each objective is a tuple of two float values (cost in each space).
    instance: Numpy array of shape (N, 4). Each row corresponds to a node and contains its coordinates in two 2D spaces: (x1, y1, x2, y2).
    distance_matrix_1: Distance matrix in the first objective space.
    distance_matrix_2: Distance matrix in the second objective space.

    Returns:
    A new neighbor solution (numpy array).
    """
    tournament_size = min(5, len(archive))
    selected_solution, _ = random.choice(random.sample(archive, tournament_size))
    neighbor_solution = selected_solution.copy()

    # Calculate the total cost in each objective space using vectorized operations
    objective_1 = np.sum(distance_matrix_1[selected_solution[:-1], selected_solution[1:]])
    objective_2 = np.sum(distance_matrix_2[selected_solution[:-1], selected_solution[1:]])

    # Calculate the weights for each objective space based on the relative performance
    total_objective = objective_1 + objective_2
    weight_1 = objective_2 / total_objective
    weight_2 = objective_1 / total_objective

    # Create a list of edges with their weighted costs and indices using vectorized operations
    indices = np.arange(len(neighbor_solution))
    next_indices = (indices + 1) % len(neighbor_solution)
    nodes_a = neighbor_solution[indices]
    nodes_b = neighbor_solution[next_indices]
    costs = weight_1 * distance_matrix_1[nodes_a, nodes_b] + weight_2 * distance_matrix_2[nodes_a, nodes_b]
    edges = list(zip(nodes_a, nodes_b, costs, indices))

    # Sort edges by their weighted costs in descending order
    edges.sort(key=lambda x: x[2], reverse=True)

    # Select a random edge to remove from the top 30% of edges
    edge_to_remove = random.choice(edges[:max(2, int(len(edges) * 0.3))])
    node_a, node_b, _, index_a = edge_to_remove

    # Find the index of node_b in the solution
    index_b = (index_a + 1) % len(neighbor_solution)

    # Remove the selected edge using in-place operations
    if index_a < index_b:
        neighbor_solution = np.concatenate((neighbor_solution[:index_a+1], neighbor_solution[index_b:]))
    else:
        neighbor_solution = np.concatenate((neighbor_solution[:index_b+1], neighbor_solution[index_a:]))

    # Find the best insertion point for the removed edge using a simplified insertion strategy
    best_cost = float('inf')
    best_insertion_index = -1

    for i in range(len(neighbor_solution)):
        node_x = neighbor_solution[i]
        node_y = neighbor_solution[(i + 1) % len(neighbor_solution)]

        # Calculate the cost of inserting the edge (node_a, node_b) between node_x and node_y using vectorized operations
        cost = weight_1 * (distance_matrix_1[node_x, node_a] + distance_matrix_1[node_b, node_y]) + weight_2 * (distance_matrix_2[node_x, node_a] + distance_matrix_2[node_b, node_y])

        if cost < best_cost:
            best_cost = cost
            best_insertion_index = i + 1

    # Insert the edge at the best insertion point using in-place operations
    neighbor_solution = np.insert(neighbor_solution, best_insertion_index, [node_a, node_b])

    # Apply a simplified mutation operator: swap two random nodes
    if random.random() < 0.3:  # 30% chance to apply the mutation
        i, j = random.sample(range(len(neighbor_solution)), 2)
        neighbor_solution[i], neighbor_solution[j] = neighbor_solution[j], neighbor_solution[i]

    # Apply a simplified local search operator: 2-opt move to further improve the solution
    if random.random() < 0.3:  # 30% chance to apply the 2-opt move
        # Select two random edges to consider for the 2-opt move
        edge_indices = random.sample(range(len(neighbor_solution)), 2)
        edge_indices.sort()

        i, j = edge_indices
        node_a, node_b = neighbor_solution[i], neighbor_solution[(i + 1) % len(neighbor_solution)]
        node_c, node_d = neighbor_solution[j], neighbor_solution[(j + 1) % len(neighbor_solution)]

        # Calculate the cost of the current configuration
        current_cost = weight_1 * (distance_matrix_1[node_a, node_b] + distance_matrix_1[node_c, node_d]) + weight_2 * (distance_matrix_2[node_a, node_b] + distance_matrix_2[node_c, node_d])

        # Evaluate the new configuration
        new_cost = weight_1 * (distance_matrix_1[node_a, node_c] + distance_matrix_1[node_b, node_d]) + weight_2 * (distance_matrix_2[node_a, node_c] + distance_matrix_2[node_b, node_d])

        # Update the neighbor solution if the new configuration is better
        if new_cost < current_cost:
            neighbor_solution[i] = node_a
            neighbor_solution[(i + 1) % len(neighbor_solution)] = node_c
            neighbor_solution[j] = node_b
            neighbor_solution[(j + 1) % len(neighbor_solution)] = node_d

    return neighbor_solution

