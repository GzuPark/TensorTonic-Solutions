def linear_interpolation(values: list) -> list:
    """
    Returns a copy with every missing value interpolated.
    """
    result = values.copy()
    left = 0

    for right in range(1, len(values)):
        if values[right] is None:
            continue

        if right - left > 1:
            step = (values[right] - values[left]) / (right - left)
            for i in range(left + 1, right):
                result[i] = values[left] + (i - left) * step

        left = right

    return result
