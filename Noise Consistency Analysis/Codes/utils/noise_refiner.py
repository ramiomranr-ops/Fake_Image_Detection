# utils/noise_refiner.py
"""
Noise refinement utilities for Noise Consistency Analysis.

Provides several methods to obtain a residual/noise map from a grayscale image:
- gaussian_subtract
- wavelet_residual
- nl_means_residual
- bm3d_residual (optional if bm3d is installed)

Public API:
- refine_residual(img_gray, method="gaussian_subtract", **kwargs)
- gaussian_subtract(img_gray, ksize=5, sigma=0)
- wavelet_residual(img_gray, wavelet='db1', level=2, mode='soft')
- nl_means_residual(img_gray, patch_size=7, patch_distance=11, h=None, fast_mode=True)
- bm3d_residual(img_gray, sigma_psd=5/255.0)  # needs optional package
- normalize_residual(residual)  # utility
"""

import numpy as np
import cv2

# optional imports
try:
    import pywt
    _HAS_PYWT = True
except Exception:
    _HAS_PYWT = False

try:
    from skimage.restoration import denoise_nl_means, estimate_sigma
    _HAS_SKIMAGE = True
except Exception:
    _HAS_SKIMAGE = False

try:
    # many users install bm3d via "pip install bm3d"
    from bm3d import bm3d
    _HAS_BM3D = True
except Exception:
    _HAS_BM3D = False


# -------------------------
# Helpers
# -------------------------
def _to_float32(img):
    """Ensure image is float32"""
    if img.dtype == np.float32:
        return img
    if img.dtype == np.float64:
        return img.astype(np.float32)
    # assume uint8 or others -> convert to float32, range 0..255
    return img.astype(np.float32)


def normalize_residual(residual):
    """
    Normalize residual to float32 in range 0..1 (preserving sign centered at 0).
    Useful for visualization or consistent downstream processing.
    Returns float32 array where values typically in [-1,1] scaled to [-1,1] or [0,1] if desired.
    We'll scale to zero-mean and divide by ptp for display.
    """
    r = residual.astype(np.float32)
    mn = r.min()
    mx = r.max()
    rng = np.ptp(r) + 1e-12
    r_norm = (r - mn) / rng  # 0..1
    return r_norm.astype(np.float32)


# -------------------------
# Method 1: Gaussian subtract (fast, robust baseline)
# -------------------------
def gaussian_subtract(img_gray, blur_ksize=5, sigma=0):
    """
    residual = img - gaussian_blur(img)
    - img_gray: 2D np array (uint8/float)
    - blur_ksize: odd integer (e.g., 5, 7, 9)
    - sigma: if 0, OpenCV computes from ksize
    Returns float32 residual (can be negative)
    """
    img = _to_float32(img_gray)
    if blur_ksize % 2 == 0:
        blur_ksize += 1
    blurred = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), sigmaX=sigma, sigmaY=sigma)
    residual = img - blurred
    return residual.astype(np.float32)


# -------------------------
# Method 2: Wavelet denoising residual
# -------------------------
def wavelet_residual(img_gray, wavelet='db1', level=2, mode='soft', sigma_est=None):
    """
    Use pywt to denoise then residual = img - denoised.
    Requires pywt installed.
    Parameters:
      - wavelet: type string
      - level: decomposition level (1..)
      - mode: 'soft' or 'hard' thresholding
      - sigma_est: estimated noise std; if None we will estimate from HH subband median
    Returns float32 residual.
    """
    if not _HAS_PYWT:
        raise RuntimeError("pywt not available. Install with `pip install PyWavelets`")

    img = _to_float32(img_gray)
    # normalize to 0..1 for wavelet to be stable
    img01 = img / 255.0 if img.max() > 1.0 else img.copy()

    coeffs = pywt.wavedec2(img01, wavelet=wavelet, level=level)
    # estimate sigma from highest frequency subband (detail coeffs)
    if sigma_est is None:
        # use median absolute deviation on first detail coeff
        cH, cV, cD = coeffs[-1]
        sigma_est = np.median(np.abs(cD)) / 0.6745 + 1e-12

    # universal threshold
    uthresh = sigma_est * np.sqrt(2 * np.log(img01.size))

    # apply thresholding to detail coefficients
    new_coeffs = [coeffs[0]]
    for detail in coeffs[1:]:
        cH, cV, cD = detail
        if mode == 'soft':
            cH_t = pywt.threshold(cH, value=uthresh, mode='soft')
            cV_t = pywt.threshold(cV, value=uthresh, mode='soft')
            cD_t = pywt.threshold(cD, value=uthresh, mode='soft')
        else:
            cH_t = pywt.threshold(cH, value=uthresh, mode='hard')
            cV_t = pywt.threshold(cV, value=uthresh, mode='hard')
            cD_t = pywt.threshold(cD, value=uthresh, mode='hard')
        new_coeffs.append((cH_t, cV_t, cD_t))

    denoised = pywt.waverec2(new_coeffs, wavelet=wavelet)
    # crop/pad to original
    denoised = denoised[:img01.shape[0], :img01.shape[1]]
    denoised = denoised * (255.0 if img.max() > 1.0 else 1.0)
    residual = img - denoised
    return residual.astype(np.float32)


# -------------------------
# Method 3: Non-Local Means residual (skimage)
# -------------------------
def nl_means_residual(img_gray, patch_size=7, patch_distance=11, h=None, multichannel=False, fast_mode=True):
    """
    Use scikit-image denoise_nl_means then residual = img - denoised
    Requires scikit-image.
    Parameters:
      - patch_size: odd int
      - patch_distance: search radius
      - h: filter strength; if None estimate with skimage.estimate_sigma
    """
    if not _HAS_SKIMAGE:
        raise RuntimeError("scikit-image not available. Install with `pip install scikit-image`")

    img = _to_float32(img_gray)
    # scale to 0..1 as skimage expects floats in that range
    img01 = img / 255.0 if img.max() > 1.0 else img.copy()

    if h is None:
        sigma_est = estimate_sigma(img01, channel_axis=None if not multichannel else -1)
        h = 0.8 * sigma_est

    denoised = denoise_nl_means(img01,
                                patch_size=patch_size,
                                patch_distance=patch_distance,
                                h=h,
                                fast_mode=fast_mode,
                                channel_axis=None if not multichannel else -1)
    denoised = denoised * (255.0 if img.max() > 1.0 else 1.0)
    residual = img - denoised
    return residual.astype(np.float32)


# -------------------------
# Method 4: BM3D residual (optional)
# -------------------------
def bm3d_residual(img_gray, sigma_psd=5.0/255.0):
    """
    Apply BM3D denoising then residual = img - denoised.
    Requires `bm3d` library (pip install bm3d).
    sigma_psd is noise std in [0..1] scale if image scaled to 0..1.
    """
    if not _HAS_BM3D:
        raise RuntimeError("BM3D not available. Install with `pip install bm3d`")

    img = _to_float32(img_gray)
    img01 = img / 255.0 if img.max() > 1.0 else img.copy()
    den = bm3d(img01, sigma_psd)
    den = den * (255.0 if img.max() > 1.0 else 1.0)
    residual = img - den
    return residual.astype(np.float32)


# -------------------------
# Unified API
# -------------------------
def refine_residual(img_gray, method="gaussian_subtract", **kwargs):
    """
    Unified entry point.
    method: "gaussian_subtract", "wavelet", "nl_means", "bm3d"
    kwargs: passed to specific method
    Returns float32 residual.
    """
    method = method.lower()
    if method == "gaussian_subtract" or method == "gaussian":
        return gaussian_subtract(img_gray, **kwargs)
    if method == "wavelet" or method == "wavelet_residual":
        return wavelet_residual(img_gray, **kwargs)
    if method in ("nl", "nl_means", "nlmeans"):
        return nl_means_residual(img_gray, **kwargs)
    if method == "bm3d":
        return bm3d_residual(img_gray, **kwargs)
    raise ValueError(f"Unknown method: {method}")