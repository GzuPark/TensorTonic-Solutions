import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    transform = np.asarray(T, dtype=float)
    coords = np.asarray(points, dtype=float)

    homogeneous = np.ones((*coords.shape[:-1], 4))
    homogeneous[..., :3] = coords

    return (homogeneous @ transform.T)[..., :3]
