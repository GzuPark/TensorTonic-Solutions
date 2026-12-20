import numpy as np

def conv2d(x: list, W: list, b: list) -> np.ndarray:
    """
    Returns the convolved batch as a floating-point NumPy array.
    """
    inputs = np.asarray(x, dtype=float)
    weights = np.asarray(W, dtype=float)
    batch_size, _, height, width = inputs.shape
    out_channels, _, kernel_height, kernel_width = weights.shape
    out_height = height - kernel_height + 1
    out_width = width - kernel_width + 1
    output = np.zeros((batch_size, out_channels, out_height, out_width), dtype=float)

    for n in range(batch_size):
        for c in range(out_channels):
            for i in range(out_height):
                for j in range(out_width):
                    patch = inputs[n, :, i : i + kernel_height, j : j + kernel_width]
                    output[n, c, i, j] = np.sum(patch * weights[c]) + b[c]

    return output