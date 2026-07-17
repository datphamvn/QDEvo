# Algorithm: MOEAD
# Problem: bi_tsp
# Type: best_runtime
# Score: [0.7735434149518317, -0.05762273073196411]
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
        raise ValueError("Archive is empty.")

    # Pareto-dominance inspired selection with non-linear objective combination
    objectives = np.array([obj for _, obj in archive])
    normalized_objectives = (objectives - objectives.min(axis=0)) / (objectives.max(axis=0) - objectives.min(axis=0) + 1e-10)
    weights = np.random.dirichlet(np.ones(2) * 0.5)
    scores = np.sum(normalized_objectives * weights, axis=1) - 0.2 * np.min(normalized_objectives, axis=1)
    selected_idx = np.argmin(scores)
    selected_solution = archive[selected_idx][0].copy()

    # Hybrid local search: multi-segment inversion with dynamic edge insertion
    n = len(selected_solution)
    new_solution = selected_solution.copy()

    # Multi-segment inversion
    segment_length = np.random.randint(2, min(5, n//3))
    a = np.random.randint(0, n - segment_length)
    segment = new_solution[a:a+segment_length]
    new_solution = np.concatenate([new_solution[:a], segment[::-1], new_solution[a+segment_length:]])

    # Dynamic edge insertion
    for _ in range(2):
        i = np.random.randint(0, n-1)
        j = np.random.randint(i+1, n)
        if j < len(new_solution) - 1:
            # Insert edge (i, j) between (i, i+1) and (j, j+1)
            new_solution = np.concatenate([
                new_solution[:i+1],
                [new_solution[j]],
                new_solution[i+1:j],
                [new_solution[i]],
                new_solution[j+1:]
            ])

    return new_solution

