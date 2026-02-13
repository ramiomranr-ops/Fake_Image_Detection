import numpy as np
import cv2


def create_inconsistency_heatmap(scores, coords, img_shape):
    heatmap = np.zeros(img_shape[:2], dtype=np.float32)

    for (x1, y1, x2, y2), score in zip(coords, scores):
        heatmap[y1:y2, x1:x2] = score

    heatmap_norm = heatmap / (heatmap.max() + 1e-8)
    heatmap_color = cv2.applyColorMap((heatmap_norm * 255).astype(np.uint8),
                                      cv2.COLORMAP_JET)

    return heatmap_color
