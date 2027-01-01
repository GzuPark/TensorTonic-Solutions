import numpy as np

def information_gain(y: list, split_mask: list) -> float:
    """
    Returns the information gain as a float.
    """
    mask = np.asarray(split_mask, dtype=bool)
    left_size = np.count_nonzero(mask)

    if left_size == 0 or left_size == len(y):
        return 0.0

    try:
        labels = np.asarray(y, dtype=np.int64)
    except OverflowError:
        labels = np.asarray(y, dtype=object)

    parent = entropy(labels)
    left = entropy(labels[mask])
    right = entropy(labels[~mask])
    weighted = (left_size * left + (len(y) - left_size) * right) / len(y)

    return max(0.0, float(parent - weighted))

def entropy(labels: np.ndarray) -> float:
    _, counts = np.unique(labels, return_counts=True)
    probabilities = counts / labels.size

    return float(-np.sum(probabilities * np.log2(probabilities)))
