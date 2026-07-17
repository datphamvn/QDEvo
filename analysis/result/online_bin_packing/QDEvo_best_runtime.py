# Algorithm: QDEvo
# Problem: online_bin_packing
# Type: best_runtime
# Score: [-5000.0, -0.041206979751586915]
# ---------------------------------------

def priority(item: float, bins: np.ndarray) -> np.ndarray:
    """Returns priority with which we want to add item to each bin.
    Args:
        item: Size of item to be added to the bin.
        bins: Array of capacities for each bin.
    Return:
        Array of same size as bins with priority score of each bin.
    """
    return bins - item

