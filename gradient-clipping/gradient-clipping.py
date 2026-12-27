import numpy as np

def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as g.
    """
    gradients = np.asarray(g, dtype=float)
    peak = float(np.max(np.abs(gradients)))

    if peak == 0:
        return gradients

    scaled = gradients / peak
    scaled_norm = float(np.linalg.norm(scaled))

    if peak * scaled_norm > max_norm:
        return scaled * (max_norm / scaled_norm)

    return gradients
