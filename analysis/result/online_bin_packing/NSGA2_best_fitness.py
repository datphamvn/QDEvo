# Algorithm: NSGA2
# Problem: online_bin_packing
# Type: best_fitness
# Score: [-2065.8, -0.0857271671295166]
# ---------------------------------------

def priority(item: float, bins: np.ndarray) -> np.ndarray:
    """Returns priority with which we want to add item to each bin.
    Args:
        item: Size of item to be added to the bin.
        bins: Array of capacities for each bin.
    Return:
        Array of same size as bins with priority score of each bin.
    """
    remaining = bins - item
    ratios = remaining / item
    return 1 / (np.abs(ratios - np.round(ratios)) + 1e-10)

