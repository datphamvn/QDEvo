# Algorithm: QDEvo
# Problem: bi_tsp
# Type: best_fitness
# Score: [1.047849852329875, -0.47393375635147095]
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
    objectives = np.array([obj for _, obj in archive])
    normalized_objectives = (objectives - objectives.min(axis=0)) / (objectives.max(axis=0) - objectives.min(axis=0) + 1e-6)

    # Calculate knee points and crowding distances using vectorization
    distances = np.sqrt(((normalized_objectives[:, np.newaxis, :] - normalized_objectives[np.newaxis, :, :])**2).sum(axis=-1))
    knee_points = distances.sum(axis=1)

    sorted_indices = np.argsort(normalized_objectives[:, 0])
    crowding_distances = np.zeros(len(archive))

    for i in range(1, len(sorted_indices) - 1):
        crowding_distances[sorted_indices[i]] = normalized_objectives[sorted_indices[i + 1], 0] - normalized_objectives[sorted_indices[i - 1], 0]

    # Combine knee points and crowding distances to select the most promising solution
    combined_scores = knee_points + crowding_distances
    selected_index = np.argmin(combined_scores)
    selected_solution, _ = archive[selected_index]

    # Step 2: Generate a neighbor solution using a hybrid local search operator
    def hybrid_local_search(solution: np.ndarray, instance: np.ndarray, distance_matrix_1: np.ndarray, distance_matrix_2: np.ndarray) -> np.ndarray:
        n = len(solution)
        neighbor = solution.copy()

        # Step 2.1: Edge insertion with targeted strategy
        # Select edges that have a high potential for improvement in both objectives
        edge_potentials = distance_matrix_1[solution, solution[np.roll(solution, -1)]] + distance_matrix_2[solution, solution[np.roll(solution, -1)]]
        sorted_edges = np.argsort(edge_potentials)[::-1]
        selected_edges = sorted_edges[:max(2, int(0.2 * n))]

        for i in selected_edges:
            j = (i + 1) % n
            # Insert a new path between the selected edges
            new_path = np.concatenate((solution[:i+1], solution[j:], solution[i+1:j]))

            # Step 2.2: Path relinking with vectorization
            # Relink the new path to the original solution
            for k in range(i+1, j):
                # Find the best insertion point for node k in the new path using vectorization
                insertion_costs = np.zeros(len(new_path))

                for l in range(len(new_path)):
                    if l == 0:
                        insertion_costs[l] = distance_matrix_1[new_path[-1], new_path[l]] + distance_matrix_1[new_path[l], k] + distance_matrix_1[k, new_path[l+1]] + \
                                             distance_matrix_2[new_path[-1], new_path[l]] + distance_matrix_2[new_path[l], k] + distance_matrix_2[k, new_path[l+1]]
                    elif l == len(new_path) - 1:
                        insertion_costs[l] = distance_matrix_1[new_path[l-1], new_path[l]] + distance_matrix_1[new_path[l], k] + distance_matrix_1[k, new_path[0]] + \
                                             distance_matrix_2[new_path[l-1], new_path[l]] + distance_matrix_2[new_path[l], k] + distance_matrix_2[k, new_path[0]]
                    else:
                        insertion_costs[l] = distance_matrix_1[new_path[l-1], new_path[l]] + distance_matrix_1[new_path[l], k] + distance_matrix_1[k, new_path[l+1]] + \
                                             distance_matrix_2[new_path[l-1], new_path[l]] + distance_matrix_2[new_path[l], k] + distance_matrix_2[k, new_path[l+1]]

                best_insertion = np.argmin(insertion_costs)
                new_path = np.insert(new_path, best_insertion, k)

            # Ensure the new path is a valid tour
            if not np.array_equal(np.unique(new_path), np.arange(n)):
                raise ValueError("Invalid tour generated")

            neighbor = new_path

        return neighbor

    neighbor = hybrid_local_search(selected_solution, instance, distance_matrix_1, distance_matrix_2)

    return neighbor

