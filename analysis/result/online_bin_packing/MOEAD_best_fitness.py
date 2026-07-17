# Algorithm: MOEAD
# Problem: online_bin_packing
# Type: best_fitness
# Score: [-2091.8, -0.06828961372375489]
# ---------------------------------------

def priority(item: float, bins: np.ndarray) -> np.ndarray:
    """Returns priority with which we want to add item to each bin.
    Args:
        item: Size of item to be added to the bin.
        bins: Array of capacities for each bin.
    Return:
        Array of same size as bins with priority score of each bin.
    """
    diff = bins - item
    squared_diff = diff ** 2
    priority_scores = 1 / (1 + squared_diff)
    return priority_scores

