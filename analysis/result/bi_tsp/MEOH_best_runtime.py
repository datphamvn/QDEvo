# Algorithm: MEOH
# Problem: bi_tsp
# Type: best_runtime
# Score: [0.7726952679904822, -0.03585773706436157]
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

    # Sort solutions by their objective values (lexicographical order)
    archive_sorted = sorted(archive, key=lambda x: (x[1][0], x[1][1]))

    # Select top 30% solutions with high diversity
    top_solutions = archive_sorted[:max(1, len(archive_sorted) // 3)]
    selected_solution = random.choice(top_solutions)[0].copy()

    # Step 2: Apply hybrid local search
    n = len(selected_solution)
    neighbor = selected_solution.copy()

    # Randomly choose a segment to modify
    segment_start = random.randint(0, n - 1)
    segment_length = random.randint(2, min(5, n // 2))
    segment_end = (segment_start + segment_length) % n

    # Extract the segment
    if segment_start < segment_end:
        segment = neighbor[segment_start:segment_end + 1]
    else:
        segment = np.concatenate([neighbor[segment_start:], neighbor[:segment_end + 1]])

    # Rotate the segment (circular shift)
    rotation_amount = random.randint(1, segment_length - 1)
    rotated_segment = np.concatenate([segment[rotation_amount:], segment[:rotation_amount]])

    # Insert the rotated segment back
    if segment_start < segment_end:
        neighbor[segment_start:segment_end + 1] = rotated_segment
    else:
        neighbor[segment_start:] = rotated_segment[:n - segment_start]
        neighbor[:segment_end + 1] = rotated_segment[n - segment_start:]

    # Optional: Apply node relinking for further improvement
    for _ in range(2):  # Perform 2 random node relinks
        i, j = random.sample(range(n), 2)
        if i > j:
            i, j = j, i
        if j - i > 1:  # Ensure we're not just swapping adjacent nodes
            node = neighbor[i]
            neighbor = np.concatenate([neighbor[:i], neighbor[i+1:j], neighbor[j+1:], [node]])

    return neighbor

