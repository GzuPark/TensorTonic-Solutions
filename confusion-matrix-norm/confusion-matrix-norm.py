import numpy as np

def confusion_matrix_norm(y_true: list, y_pred: list, num_classes: int | None = None, normalize: str = "none") -> np.ndarray:
    """
    Returns the confusion matrix as a NumPy array.
    """
    n = len(y_true)

    if n == 0:
        size = num_classes or 0
        return np.zeros((size, size), dtype=int if normalize == "none" else float)

    indices = np.fromiter(y_true, dtype=np.intp, count=n)
    predicted = np.fromiter(y_pred, dtype=np.intp, count=n)

    if num_classes is None:
        num_classes = int(max(indices.max(), predicted.max())) + 1

    indices *= num_classes
    indices += predicted
    counts = np.bincount(indices, minlength=num_classes**2)
    matrix = counts.reshape(num_classes, num_classes)

    if normalize == "none":
        return matrix
    if normalize == "all":
        return matrix / n

    axis = 1 if normalize == "true" else 0
    totals = matrix.sum(axis=axis, keepdims=True)

    return matrix / np.maximum(totals, 1)
