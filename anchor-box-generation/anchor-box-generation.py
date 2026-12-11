from math import sqrt

def generate_anchors(feature_size: int, image_size: float, scales: list[float], aspect_ratios: list[float]) -> list[list[float]]:
    """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """
    stride = image_size / feature_size
    anchors = []

    for i in range(feature_size):
        cy = (i + 0.5) * stride

        for j in range(feature_size):
            cx = (j + 0.5) * stride

            for scale in scales:
                for ratio in aspect_ratios:
                    half_w = scale * sqrt(ratio) / 2
                    half_h = scale / sqrt(ratio) / 2
                    anchors.append([cx - half_w, cy - half_h, cx + half_w, cy + half_h])

    return anchors
