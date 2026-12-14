import numpy as np

def recalibrate_after_downsampling(p: list, negative_keep_rate: float) -> np.ndarray:
    """
    Returns the corrected probabilities for a model trained after keeping only a fraction of the negatives.
    """
    scores = np.asarray(p, dtype=float)

    if negative_keep_rate == 1.0:
        return scores.copy()

    denominator = (1.0 - scores) + negative_keep_rate * scores

    return scores * (negative_keep_rate / denominator)
