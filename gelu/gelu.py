import math
import numpy as np

def gelu(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    values = np.array(x, dtype=float)
    scaled = values / math.sqrt(2)
    erf = np.array([math.erf(z) for z in scaled.flat]).reshape(values.shape)

    return values / 2 * (1 + erf)
