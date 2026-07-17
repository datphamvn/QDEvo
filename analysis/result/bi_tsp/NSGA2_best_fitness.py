# Algorithm: NSGA2
# Problem: bi_tsp
# Type: best_fitness
# Score: [1.0403496011288533, -8.189838945865631]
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

    # Select solution with highest diversity score (distance from archive centroid)
    solutions = np.array([sol for sol, _ in archive])
    centroid = np.mean(solutions, axis=0)
    diversity_scores = [np.linalg.norm(sol - centroid) for sol in solutions]
    selected_idx = np.argmax(diversity_scores)
    selected_solution, _ = archive[selected_idx]
    tour = selected_solution.copy()

    n = len(tour)
    if n <= 3:
        return tour

    # Hybrid local search: Segment inversion followed by adaptive insertion
    # Step 1: Invert a random segment
    a, b = sorted(random.sample(range(n), 2))
    inverted_tour = np.concatenate([tour[:a], tour[a:b][::-1], tour[b:]])
    tour = inverted_tour

    # Step 2: Adaptive insertion with another random solution
    other_idx = random.randint(0, len(archive)-1)
    other_solution, _ = archive[other_idx]

    # Find the best insertion point in the current tour
    best_insertion = None
    best_improvement = 0

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # Try inserting node j from other solution into position i
            candidate_tour = np.concatenate([tour[:i], [other_solution[j]], tour[i:]])

            # Ensure feasibility
            if len(np.unique(candidate_tour)) != n:
                continue

            # Calculate costs
            cost1 = distance_matrix_1[candidate_tour[-1], candidate_tour[0]] + np.sum(distance_matrix_1[candidate_tour[:-1], candidate_tour[1:]])
            cost2 = distance_matrix_2[candidate_tour[-1], candidate_tour[0]] + np.sum(distance_matrix_2[candidate_tour[:-1], candidate_tour[1:]])

            # Calculate improvement (sum of normalized improvements)
            old_cost1 = distance_matrix_1[tour[-1], tour[0]] + np.sum(distance_matrix_1[tour[:-1], tour[1:]])
            old_cost2 = distance_matrix_2[tour[-1], tour[0]] + np.sum(distance_matrix_2[tour[:-1], tour[1:]])

            improvement = (old_cost1 - cost1) / (old_cost1 + 1e-10) + (old_cost2 - cost2) / (old_cost2 + 1e-10)

            if improvement > best_improvement:
                best_improvement = improvement
                best_insertion = candidate_tour

    if best_insertion is not None:
        tour = best_insertion

    return tour

