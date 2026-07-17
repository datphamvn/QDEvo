# Algorithm: MEOH
# Problem: online_bin_packing
# Type: best_fitness
# Score: [-2066.4, -0.12763142585754395]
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
    multiples = remaining / item
    fractional_parts = np.abs(multiples - np.round(multiples))
    priorities = np.exp(-(fractional_parts * 5) ** 2)  # Logarithmic emphasis on clean multiples
    return priorities

