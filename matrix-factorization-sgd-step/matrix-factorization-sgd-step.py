import numpy as np

def matrix_factorization_sgd_step(U: list, V: list, r: float, lr: float, reg: float) -> list:
    """
    Returns the updated user and item vectors in a two-item list.
    """
    user = np.asarray(U, dtype=float)
    item = np.asarray(V, dtype=float)
    error = r - np.dot(user, item)

    new_user = user + lr * (error * item - reg * user)
    new_item = item + lr * (error * user - reg * item)

    return [new_user.tolist(), new_item.tolist()]