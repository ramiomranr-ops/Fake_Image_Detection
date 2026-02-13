# utils/heatmap_v2.py

import numpy as np
import cv2
from scipy.ndimage import gaussian_filter


def normalize_map(h):
    h = h - np.min(h)
    h = h / (np.max(h) + 1e-12)
    return h


def upscale_heatmap(heatmap_small, image_shape):
    H, W = image_shape[:2]
    return cv2.resize(heatmap_small, (W, H), interpolation=cv2.INTER_LINEAR)


def apply_smoothing(h, sigma=13):
    return gaussian_filter(h, sigma=sigma)


def power_scale(h, p=2.5):
    return np.power(h, p)


def generate_binary_mask(h, threshold=0.55):
    return ((h > threshold).astype(np.uint8) * 255)


def apply_colormap(h):
    h8 = (h * 255).astype(np.uint8)
    cm = cv2.applyColorMap(h8, cv2.COLORMAP_JET)
    return cv2.cvtColor(cm, cv2.COLOR_BGR2RGB)


def create_heatmap_v2(anomaly_scores, grid_size, image_shape):
    gh, gw = grid_size
    heatmap_small = anomaly_scores.reshape(gh, gw)

    heatmap_small = normalize_map(heatmap_small)
    heatmap_large = upscale_heatmap(heatmap_small, image_shape)
    heatmap_large = apply_smoothing(heatmap_large, sigma=13)
    heatmap_large = normalize_map(power_scale(heatmap_large, 2.5))

    mask = generate_binary_mask(heatmap_large, threshold=0.55)
    colored = apply_colormap(heatmap_large)

    return heatmap_large, mask, colored
