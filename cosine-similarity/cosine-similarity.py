import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    a_vec = np.asarray(a, dtype=float)
    b_vec = np.asarray(b, dtype=float)
    a_norm = float(np.linalg.norm(a_vec))
    b_norm = float(np.linalg.norm(b_vec))
    denominator = a_norm * b_norm

    if not np.isfinite(denominator) or min(a_norm, b_norm) < np.sqrt(np.finfo(float).tiny):
        a_scale = np.max(np.abs(a_vec))
        b_scale = np.max(np.abs(b_vec))
        if a_scale == 0 or b_scale == 0:
            return 0.0

        a_vec = a_vec / a_scale
        b_vec = b_vec / b_scale
        denominator = np.linalg.norm(a_vec) * np.linalg.norm(b_vec)

    similarity = np.dot(a_vec, b_vec) / denominator
    return float(np.clip(similarity, -1.0, 1.0))
