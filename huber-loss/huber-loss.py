import numpy as np

def huber_loss(y_true: list, y_pred: list, delta: float = 1.0) -> float:
    """
    Returns the loss as a float.
    """
    targets = np.asarray(y_true, dtype=np.float64)
    predictions = np.asarray(y_pred, dtype=np.float64)
    error = np.abs(targets - predictions)

    quadratic = np.minimum(error, delta)
    linear = error - quadratic

    return float(np.mean(0.5 * quadratic * quadratic + delta * linear))
