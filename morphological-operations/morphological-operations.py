import numpy as np

def morphological_op(image: list, kernel: list, operation: str) -> list:
    """
    Returns the eroded or dilated binary image.
    """
    pixels = np.asarray(image, dtype=bool)
    mask = np.asarray(kernel, dtype=bool)
    height = pixels.shape[0]
    width = pixels.shape[1]
    pad_y = mask.shape[0] // 2
    pad_x = mask.shape[1] // 2
    padded = np.pad(pixels, ((pad_y, pad_y), (pad_x, pad_x)))

    erode = operation == "erode"
    result = np.full(pixels.shape, erode, dtype=bool)
    combine = np.logical_and if erode else np.logical_or

    for row, col in np.argwhere(mask):
        view = padded[row : row + height, col : col + width]
        combine(result, view, out=result)

    return result.astype(int).tolist()
