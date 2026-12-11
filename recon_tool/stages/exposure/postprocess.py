"""
Optional per-sequence clean-up after exposure correction (off by default).

We used these on a few restored sequences where the corrected frames were still noisy or too bright:
  * denoise      : non-local means; afterwards each frame's mean L*, a*, b* is restored, so brightness
                   and colour balance do not change (e.g. dim_1 Wiener: h=5, h_color=10)
  * tone_match   : one darken-only lightness curve per sequence that maps the sequence's L* histogram
                   onto the reference video, plus a partial a*/b* colour match (e.g. dim_blur_2)
  * scale        : exposure multiplied by K in linear light (K=0.65 -> 35 % less light)
Every setting is the same for all frames of a sequence, so the frames stay consistent for 3DGS.
Works on uint8 BGR images (OpenCV).
"""
import cv2
import numpy as np


def denoise(bgr, h, h_color):
    if h <= 0 and h_color <= 0:
        return bgr
    out = cv2.fastNlMeansDenoisingColored(bgr, None, h, h_color, 7, 21)
    a = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    b += a.reshape(-1, 3).mean(0) - b.reshape(-1, 3).mean(0)        # keep brightness / colour balance
    return cv2.cvtColor(np.clip(b, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def lab_stats(frames):
    """Average L* histogram and a*, b* mean / std of a sequence."""
    hist = np.zeros(256)
    ab = []
    for f in frames:
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
        hist += np.bincount(lab[..., 0].ravel(), minlength=256) / lab[..., 0].size
        ab.append(lab[..., 1:].reshape(-1, 2)[::7].astype(np.float64))
    ab = np.concatenate(ab)
    return hist / len(frames), ab.mean(0), ab.std(0)


def darken_only_lut(hist_src, hist_ref):
    """Histogram-matching curve, limited to darkening (noisy shadows are never lifted) and smoothed."""
    x = np.arange(256, dtype=np.float64)
    lut = np.minimum(np.interp(np.cumsum(hist_src), np.cumsum(hist_ref), x), x)
    k = np.exp(-0.5 * (np.arange(-12, 13) / 5.0) ** 2)
    lut = np.convolve(np.pad(lut, 12, mode="edge"), k / k.sum(), mode="valid")
    lut = np.maximum.accumulate(np.minimum(lut, x))
    return np.clip(np.round(lut), 0, 255).astype(np.uint8)


def tone_match(frames, reference, colour_strength=0.6):
    """Apply one tone curve + colour shift (computed from the whole sequence) to every frame."""
    hs, ms, ss = lab_stats(frames)
    hr, mr, sr = lab_stats(reference)
    lut = darken_only_lut(hs, hr)
    out = []
    for f in frames:
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
        lab[..., 0] = lut[lab[..., 0]]
        ab = lab[..., 1:].astype(np.float64)
        target = (ab - ms) * (sr / ss) + mr
        lab[..., 1:] = np.clip(ab + colour_strength * (target - ab), 0, 255).astype(np.uint8)
        out.append(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))
    return out


def scale_exposure(bgr, k):
    if k == 1.0:
        return bgr
    x = bgr.astype(np.float64) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4) * k
    lin = np.clip(lin, 0, 1)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.round(255 * srgb).astype(np.uint8)
