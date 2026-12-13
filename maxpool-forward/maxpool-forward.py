def maxpool_forward(X: list, pool_size: int, stride: int) -> list:
    """
    Returns the maximum value from every pooling window.
    """
    h = len(X)
    w = len(X[0])
    h_out = (h - pool_size) // stride + 1
    w_out = (w - pool_size) // stride + 1
    result = []

    for i in range(h_out):
        top = i * stride
        row = []

        for j in range(w_out):
            left = j * stride
            row.append(
                max(max(r[left : left + pool_size]) for r in X[top : top + pool_size])
            )

        result.append(row)

    return result