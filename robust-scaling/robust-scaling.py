from statistics import median

def robust_scaling(values: list) -> list:
    """
    Returns values centered by the median and scaled by the interquartile range.
    """
    if len(values) == 1:
        return [0.0]

    ordered = sorted(values)
    half = len(ordered) // 2
    center = median(ordered)
    iqr = median(ordered[-half:]) - median(ordered[:half])
    scale = iqr if iqr != 0 else 1

    return [(value - center) / scale for value in values]
