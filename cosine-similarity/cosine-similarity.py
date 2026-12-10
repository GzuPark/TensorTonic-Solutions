import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    a_vec = np.asarray(a, dtype=float)
    b_vec = np.asarray(b, dtype=float)
    a_norm = np.linalg.norm(a_vec)
    b_norm = np.linalg.norm(b_vec)
    if a_norm == 0 or b_norm == 0:
        return 0.0

    return float(np.dot(a_vec, b_vec) / (a_norm * b_norm))
