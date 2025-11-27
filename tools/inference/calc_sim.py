import numpy as np
import cv2

# ---------- DeltaE2000 (self-contained) ----------
def deltaE2000(lab1, lab2):
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2

    avg_L = (L1 + L2) / 2.0
    C1 = np.sqrt(a1**2 + b1**2)
    C2 = np.sqrt(a2**2 + b2**2)
    avg_C = (C1 + C2) / 2.0

    G = 0.5 * (1 - np.sqrt((avg_C**7) / (avg_C**7 + 25**7)))

    a1p = (1 + G) * a1
    a2p = (1 + G) * a2

    C1p = np.sqrt(a1p**2 + b1**2)
    C2p = np.sqrt(a2p**2 + b2**2)
    avg_Cp = (C1p + C2p) / 2.0

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360

    deltahp = h2p - h1p
    if deltahp > 180:
        deltahp -= 360
    elif deltahp < -180:
        deltahp += 360

    deltaHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(deltahp / 2))

    deltaLp = L2 - L1
    deltaCp = C2p - C1p

    avg_hp = (h1p + h2p) / 2.0
    if abs(h1p - h2p) > 180:
        avg_hp += 180
    avg_hp %= 360

    T = (
        1
        - 0.17 * np.cos(np.radians(avg_hp - 30))
        + 0.24 * np.cos(np.radians(2 * avg_hp))
        + 0.32 * np.cos(np.radians(3 * avg_hp + 6))
        - 0.20 * np.cos(np.radians(4 * avg_hp - 63))
    )

    SL = 1 + (0.015 * (avg_L - 50)**2) / np.sqrt(20 + (avg_L - 50)**2)
    SC = 1 + 0.045 * avg_Cp
    SH = 1 + 0.015 * avg_Cp * T

    delta_theta = 30 * np.exp(-((avg_hp - 275) / 25)**2)
    RC = 2 * np.sqrt((avg_Cp**7) / (avg_Cp**7 + 25**7))
    RT = -RC * np.sin(np.radians(2 * delta_theta))

    deltaE = np.sqrt(
        (deltaLp / SL)**2
        + (deltaCp / SC)**2
        + (deltaHp / SH)**2
        + RT * (deltaCp / SC) * (deltaHp / SH)
    )

    return float(deltaE)


# ---------- Utilities for RGBA average ----------
def _ensure_rgba_uint8(img):
    """Normalize input to uint8 RGBA numpy array HxWx4."""
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError("Input must be HxWx3 (RGB) or HxWx4 (RGBA).")
    if arr.dtype == np.float32 or arr.dtype == np.float64:
        # assume 0..1
        arr = np.clip(arr, 0.0, 1.0) * 255.0
        arr = arr.astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    if arr.shape[2] == 3:
        # add fully-opaque alpha
        alpha = np.full((arr.shape[0], arr.shape[1], 1), 255, dtype=np.uint8)
        arr = np.concatenate([arr, alpha], axis=2)
    return arr


def average_rgb_from_rgba(img_rgba):
    """
    Compute alpha-weighted average color from an RGBA image.
    - img_rgba: HxWx4 (RGB + A) uint8 or float (0..1)
    Returns:
      avg_rgb (float64 array shape (3,)) in RGB order (0..255),
      coverage_fraction (float in [0,1]) fraction of pixels with alpha>0.
    """
    img = _ensure_rgba_uint8(img_rgba)
    rgb = img[..., :3].astype(np.float64)
    alpha = img[..., 3].astype(np.float64) / 255.0  # normalized alpha 0..1

    alpha_sum = alpha.sum()
    num_pixels = alpha.size

    if alpha_sum > 0:
        weighted = (rgb * alpha[..., None]).sum(axis=(0, 1))
        avg_rgb = weighted / alpha_sum
        coverage_fraction = (alpha > 0).sum() / num_pixels
    else:
        avg_rgb = rgb.mean(axis=(0, 1))
        coverage_fraction = 0.0

    return avg_rgb, coverage_fraction


# ---------- Convert RGB avg to LAB (OpenCV expects BGR uint8) ----------
def rgb_to_lab(avg_rgb):
    """
    avg_rgb: array-like (3,) in RGB order, 0..255 floats
    returns: LAB as float array (L,a,b)
    """
    avg_rgb = np.asarray(avg_rgb, dtype=np.float32).reshape(3)
    bgr = np.clip(avg_rgb[::-1], 0, 255).astype(np.uint8).reshape(1, 1, 3)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float64)
    return lab


# ---------- Main function ----------
def rgba_image_average_color_similarity(img1, img2, return_details=False):
    """
    Calculate the color similarity (DeltaE2000) between two RGBA images using average color,
    taking alpha transparency into account.
    """
    avg_rgb1, coverage1 = average_rgb_from_rgba(img1)
    avg_rgb2, coverage2 = average_rgb_from_rgba(img2)

    lab1 = rgb_to_lab(avg_rgb1)
    lab2 = rgb_to_lab(avg_rgb2)

    delta_e = deltaE2000(lab1, lab2)

    if return_details:
        return float(delta_e), {
            'avg_rgb1': avg_rgb1,
            'avg_rgb2': avg_rgb2,
            'coverage1': coverage1,
            'coverage2': coverage2,
        }
    else:
        return float(delta_e)
# ---------- Optional helper: make debug swatch ----------
def make_debug_swatches(avg_rgb1, avg_rgb2, size=80):
    """
    Return a HxWx3 uint8 image showing the two swatches side-by-side (RGB).
    avg_rgb args should be in RGB order 0..255.
    """
    sw1 = np.zeros((size, size, 3), dtype=np.uint8)
    sw1[:] = np.clip(avg_rgb1, 0, 255).astype(np.uint8)
    sw2 = np.zeros((size, size, 3), dtype=np.uint8)
    sw2[:] = np.clip(avg_rgb2, 0, 255).astype(np.uint8)
    return np.hstack([sw1, sw2])

    # swatch = make_debug_swatches(info['avg_rgb1'], info['avg_rgb2'])
    # If you want to show swatch in Jupyter:
    # import matplotlib.pyplot as plt
    # plt.imshow(swatch[..., ::-1])  # swatch is RGB; plt wants RGB so no change, but if you ended up with BGR reorder
    # plt.axis('off'); plt.show()