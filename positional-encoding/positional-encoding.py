import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    positions = np.arange(seq_len, dtype=float)[:, None]
    exponents = np.arange(0, d_model, 2, dtype=float) / d_model
    divisors = np.power(base, exponents)

    encoding = np.empty((seq_len, d_model), dtype=float, order="F")
    even = encoding[:, 0::2]
    odd = encoding[:, 1::2]

    np.divide(positions, divisors, out=even)
    np.cos(even[:, : odd.shape[1]], out=odd)
    np.sin(even, out=even)

    return encoding
