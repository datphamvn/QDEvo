# Algorithm: QDEvo
# Problem: online_bin_packing
# Type: best_fitness
# Score: [-2045.6, -0.24405436515808104]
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

    # Calculate the priority score using a simplified piecewise function
    priority_score = np.where(diff < 0, 0, np.where(diff == 0, 1, np.log(1 + diff / item)))

    # Normalize the priority scores to ensure they sum to 1
    normalized_priority = priority_score / np.sum(priority_score)

    # Incorporate controlled randomness using softmax function
    exp_priority = np.exp(normalized_priority)
    softmax_priority = exp_priority / np.sum(exp_priority)

    # Adjust the priority score based on the bin's current capacity
    adjusted_priority = softmax_priority * (1 - bins / np.sum(bins))

    # Normalize the adjusted priority scores to ensure they sum to 1
    final_priority = adjusted_priority / np.sum(adjusted_priority)

    return final_priority

