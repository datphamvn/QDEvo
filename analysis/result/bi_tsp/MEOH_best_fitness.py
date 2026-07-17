# Algorithm: MEOH
# Problem: bi_tsp
# Type: best_fitness
# Score: [1.0335281765348692, -1.8822309970855713]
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
    if not archive:
        raise ValueError("Archive is empty")

    # Select solution based on objective diversity and quality
    objectives = np.array([obj for _, obj in archive])
    normalized_obj = (objectives - objectives.min(axis=0)) / (objectives.max(axis=0) - objectives.min(axis=0) + 1e-10)
    diversity = np.std(normalized_obj, axis=1)
    scores = normalized_obj[:, 0] + normalized_obj[:, 1] - 0.5 * diversity
    selected_idx = np.argmax(scores)
    selected_solution = archive[selected_idx][0].copy()

    # Hybrid local search: segment reversal with biased edge swaps
    n = len(selected_solution)
    new_solution = selected_solution.copy()

    # Select segment for reversal based on high-cost edges
    costs = []
    for i in range(n):
        j = (i + 1) % n
        cost1 = distance_matrix_1[new_solution[i], new_solution[j]]
        cost2 = distance_matrix_2[new_solution[i], new_solution[j]]
        costs.append(cost1 + cost2)
    costs = np.array(costs)
    segment_start = np.argmax(costs)
    segment_end = (segment_start + random.randint(2, min(5, n-2))) % n

    if segment_start < segment_end:
        segment = new_solution[segment_start:segment_end + 1]
        new_solution[segment_start:segment_end + 1] = segment[::-1]
    else:
        segment1 = new_solution[segment_start:]
        segment2 = new_solution[:segment_end + 1]
        reversed_segment = np.concatenate([segment1[::-1], segment2[::-1]])
        new_solution = np.concatenate([reversed_segment, new_solution[segment_end + 1:segment_start]])

    # Biased edge insertion based on objective improvement
    for _ in range(2):
        best_improvement = 0
        best_move = None

        for i in range(n):
            for j in range(n):
                if i == j or (i + 1) % n == j or (j + 1) % n == i:
                    continue

                # Calculate potential improvement
                old_cost1 = distance_matrix_1[new_solution[i], new_solution[(i+1)%n]] + distance_matrix_1[new_solution[j], new_solution[(j+1)%n]]
                old_cost2 = distance_matrix_2[new_solution[i], new_solution[(i+1)%n]] + distance_matrix_2[new_solution[j], new_solution[(j+1)%n]]

                new_cost1 = distance_matrix_1[new_solution[i], new_solution[j]] + distance_matrix_1[new_solution[(i+1)%n], new_solution[(j+1)%n]]
                new_cost2 = distance_matrix_2[new_solution[i], new_solution[j]] + distance_matrix_2[new_solution[(i+1)%n], new_solution[(j+1)%n]]

                improvement = (old_cost1 - new_cost1) + (old_cost2 - new_cost2)

                if improvement > best_improvement:
                    best_improvement = improvement
                    best_move = (i, j)

        if best_move is not None:
            i, j = best_move
            node = new_solution[j]
            new_solution = np.concatenate([new_solution[:i+1], [node], new_solution[i+1:j], new_solution[j+1:]])

    return new_solution

