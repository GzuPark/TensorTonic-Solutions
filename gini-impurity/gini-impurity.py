import numpy as np

def gini_impurity(y_left: list, y_right: list) -> float:
    """
    Returns the impurity as a float.
    """
    total = len(y_left) + len(y_right)

    if total == 0:
        return 0.0

    weighted = 0.0

    for labels in (y_left, y_right):
        size = len(labels)

        if size == 0:
            continue

        counts = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1

        probabilities = np.fromiter(counts.values(), dtype=np.float64) / size
        impurity = 1.0 - np.sum(probabilities**2)
        weighted += size * impurity

    return float(weighted / total)
