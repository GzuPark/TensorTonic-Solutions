import numpy as np

def ridge_regression(X: list, y: list, lam: float) -> list:
    """
    Returns the ridge-regression weight vector.
    """
    features = np.asarray(X, dtype=float)
    targets = np.asarray(y, dtype=float)

    if lam == 0:
        return np.linalg.lstsq(features, targets, rcond=None)[0].tolist()

    samples, columns = features.shape
    dual = samples < columns
    design = features.T if dual else features
    gram = design.T @ design
    gram.flat[:: gram.shape[0] + 1] += lam

    rhs = targets if dual else features.T @ targets
    weights = np.linalg.solve(gram, rhs)
    if dual:
        weights = features.T @ weights

    return weights.tolist()
