import numpy as np

def matrix_inverse(A: list) -> np.ndarray | None:
    """
    Returns the inverse as a NumPy array, or None.
    """
    matrix = np.asarray(A, dtype=float)
    n = matrix.shape[0]
    augmented = np.concatenate((matrix, np.eye(n)), axis=1)

    for col in range(n):
        pivot_row = col + np.argmax(np.abs(augmented[col:, col]))
        pivot = augmented[pivot_row, col]

        if abs(pivot) < 1e-12:
            return None

        if pivot_row != col:
            augmented[[col, pivot_row]] = augmented[[pivot_row, col]]

        augmented[col] /= pivot

        for row in range(n):
            if row != col:
                augmented[row] -= augmented[row, col] * augmented[col]

    return augmented[:, n:]





