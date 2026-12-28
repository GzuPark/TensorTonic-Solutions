import numpy as np

def q_learning_update(Q: list, s: int, a: int, r: float, s_next: int, alpha: float, gamma: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as Q.
    """
    updated = np.array(Q, dtype=float)
    best_next = np.max(updated[s_next])
    target = r + gamma * best_next

    updated[s, a] = (1 - alpha) * updated[s, a] + alpha * target

    return updated
