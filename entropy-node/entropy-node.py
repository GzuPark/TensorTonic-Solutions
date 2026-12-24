import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    n = len(y)

    if n < 2:
        return 0.0

    try:
        labels = np.fromiter(y, dtype=np.int64, count=n)
    except OverflowError:
        labels = np.asarray(y, dtype=object)

    low = int(labels.min())
    high = int(labels.max())

    if low == high:
        return 0.0

    if high - low < n and labels.dtype != object:
        if low != 0:
            labels -= low

        counts = np.bincount(labels)
        counts = counts[counts > 0]
    else:
        _, counts = np.unique(labels, return_counts=True)

    probabilities = counts / n
    terms = np.log2(probabilities)
    terms *= probabilities

    return float(-terms.sum())
