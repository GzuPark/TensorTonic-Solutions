import numpy as np

def morphological_op(image: list, kernel: list, operation: str) -> list:
    """
    Returns the eroded or dilated binary image.
    """
    height = len(image)
    width = len(image[0])
    pad_y = len(kernel) // 2
    pad_x = len(kernel[0]) // 2
    pixels = np.frombuffer(b"".join(map(bytes, image)), dtype=np.uint8).reshape(
        height, width
    )
    padded = np.zeros((height + 2 * pad_y, width + 2 * pad_x), dtype=np.uint8)
    padded[pad_y : pad_y + height, pad_x : pad_x + width] = pixels

    erode = operation == "erode"
    combine = np.bitwise_and if erode else np.bitwise_or

    if all(map(all, kernel)):
        result = padded
        # Each pass merges two spans that together cover span + step pixels.
        for axis, remaining in enumerate((2 * pad_y, 2 * pad_x)):
            span = 1
            while remaining:
                step = min(span, remaining)
                if axis == 0:
                    result = combine(result[:-step], result[step:])
                else:
                    result = combine(result[:, :-step], result[:, step:])

                span += step
                remaining -= step

        return result.tolist()

    result = np.full((height, width), erode, dtype=np.uint8)
    for row, values in enumerate(kernel):
        for col, active in enumerate(values):
            if active:
                view = padded[row : row + height, col : col + width]
                combine(result, view, out=result)

    return result.tolist()
