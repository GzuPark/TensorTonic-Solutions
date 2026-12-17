from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    counts = Counter(x)
    max_count = max(counts.values())
    mode = min(value for value, count in counts.items() if count == max_count)

    return {
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "mode": float(mode),
    }
