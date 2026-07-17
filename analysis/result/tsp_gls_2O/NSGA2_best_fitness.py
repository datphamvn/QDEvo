# Algorithm: NSGA2
# Problem: tsp_gls_2O
# Type: best_fitness
# Score: [-7.6709927252056085, -1.2168764503585408]
# ---------------------------------------

def update_edge_distance(edge_distance: np.ndarray, local_opt_tour: np.ndarray, edge_n_used: np.ndarray) -> np.ndarray:
    """
    Design a novel algorithm to update the distance matrix.

    Args:
    edge_distance: A matrix of the distance.
    local_opt_tour: An array of the local optimal tour of IDs.
    edge_n_used: A matrix of the number of each edge used during permutation.

    Return:
    updated_edge_distance: A matrix of the updated distance.
    """
    updated_edge_distance = edge_distance.copy()
    n = len(local_opt_tour)

    for i in range(n):
        u = local_opt_tour[i]
        v = local_opt_tour[(i + 1) % n]
        if edge_n_used[u, v] == 0:
            edge_n_used[u, v] = 1

        prob = 1.0 / edge_n_used[u, v]
        if np.random.rand() < prob:
            penalty = 1.0 + np.log(2 + edge_n_used[u, v])
            updated_edge_distance[u, v] *= penalty
            updated_edge_distance[v, u] *= penalty

    for i in range(n):
        for j in range(i + 1, n):
            if edge_n_used[i, j] == 0:
                continue
            if (i in local_opt_tour) and (j in local_opt_tour):
                pos_i = np.where(local_opt_tour == i)[0][0]
                pos_j = np.where(local_opt_tour == j)[0][0]
                if (abs(pos_i - pos_j) == 1) or (abs(pos_i - pos_j) == n - 1):
                    continue

            reward = 1.0 - np.log(1 + edge_n_used[i, j]) / (1 + edge_n_used[i, j])
            updated_edge_distance[i, j] *= reward
            updated_edge_distance[j, i] *= reward

    return updated_edge_distance

