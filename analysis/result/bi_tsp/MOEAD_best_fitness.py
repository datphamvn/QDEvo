# Algorithm: MOEAD
# Problem: bi_tsp
# Type: best_fitness
# Score: [1.075545187346256, -0.1809523105621338]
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

    # Normalize objectives and compute product
    objectives = np.array([obj for _, obj in archive])
    max_obj = np.max(objectives, axis=0)
    normalized_obj = objectives / max_obj
    product_normalized = np.prod(normalized_obj, axis=1)
    selected_idx = np.argmax(product_normalized)
    selected_solution = archive[selected_idx][0].copy()

    n = len(selected_solution)
    neighbor = selected_solution.copy()

    # Randomly select four distinct segments
    a, b, c, d = sorted(np.random.choice(range(1, n), 4, replace=False))
    segment1 = neighbor[:a]
    segment2 = neighbor[a:b]
    segment3 = neighbor[b:c]
    segment4 = neighbor[c:d]
    segment5 = neighbor[d:]

    # Apply 4-opt style move with segment rotation
    new_order = np.concatenate([
        segment1,
        segment3,  # Rotate segments
        segment2,
        segment5,
        segment4
    ])

    # Apply novel swap strategy
    swap_pos1, swap_pos2 = np.random.choice(range(n), 2, replace=False)
    new_order[swap_pos1], new_order[swap_pos2] = new_order[swap_pos2], new_order[swap_pos1]

    # Ensure validity
    unique_nodes = np.unique(new_order)
    if len(unique_nodes) != n:
        new_order = selected_solution.copy()

    neighbor = new_order
    return neighbor

