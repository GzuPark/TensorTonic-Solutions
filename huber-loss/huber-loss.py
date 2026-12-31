import numpy as np

def huber_loss(y_true: list, y_pred: list, delta: float = 1.0) -> float:
    """
    Returns the loss as a float.
    """
    n = len(y_true)
    targets = iter(y_true)
    predictions = iter(y_pred)
    block_size = 4096
    total = 0.0

    for start in range(0, n, block_size):
        count = min(block_size, n - start)
        error = np.fromiter(targets, dtype=np.float64, count=count)
        error -= np.fromiter(predictions, dtype=np.float64, count=count)
        np.abs(error, out=error)

        scale = np.minimum(error, delta)
        error -= 0.5 * scale
        error *= scale
        total += error.sum()

    return float(total / n)
