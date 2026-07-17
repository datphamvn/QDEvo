# Algorithm: NSGA2
# Problem: bi_tsp
# Type: best_runtime
# Score: [0.5647545500913346, -0.05301779508590698]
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
    candidates = []
    for sol, obj in archive:
        total_cost = obj[0] + obj[1]
        diversity = abs(obj[0] - obj[1])
        score = (diversity ** 1.5) / (total_cost ** 0.3 + 1e-6)
        candidates.append((sol, score))

    candidates.sort(key=lambda x: -x[1])
    top_k = max(1, len(candidates) // 4)
    selected = random.choice(candidates[:top_k])[0]

    neighbor = selected.copy()
    N = len(neighbor)

    if random.random() < 0.4:  # Dynamic segment swapping
        segment_length = random.randint(2, max(3, N // 5))
        start1 = random.randint(0, N - segment_length)
        segment1 = neighbor[start1:start1+segment_length]

        start2 = random.randint(0, N - segment_length)
        while abs(start2 - start1) < segment_length:
            start2 = random.randint(0, N - segment_length)
        segment2 = neighbor[start2:start2+segment_length]

        neighbor = np.concatenate([
            neighbor[:start1],
            segment2,
            neighbor[start1+segment_length:start2],
            segment1,
            neighbor[start2+segment_length:]
        ])
    else:  # Multi-objective edge exchange
        edge_scores = []
        for i in range(N):
            u = neighbor[i]
            v = neighbor[(i+1) % N]
            cost1 = distance_matrix_1[u, v]
            cost2 = distance_matrix_2[u, v]
            score = 0.5 * cost1 + 0.5 * cost2
            edge_scores.append((score, i))

        edge_scores.sort(reverse=True)
        edge1 = edge_scores[0][1]
        edge2 = edge_scores[1][1]

        u1, v1 = neighbor[edge1], neighbor[(edge1+1) % N]
        u2, v2 = neighbor[edge2], neighbor[(edge2+1) % N]

        if random.random() < 0.5:
            neighbor = np.concatenate([
                neighbor[:edge1+1],
                [v2],
                neighbor[edge2+1:],
                [u1]
            ])
        else:
            neighbor = np.concatenate([
                neighbor[:edge1+1],
                [u2],
                neighbor[edge2+1:],
                [v1]
            ])

    return neighbor

