"""Noise-adaptive separable bilateral denoising for video frames (notebooks/step14-15).

Per frame:
  1. measure the noise (Immerkaer, per colour channel, grey levels 0-255);
  2. optional gate: a frame whose noise is at or below its sequence's threshold
     max(ABS_MIN, median + K_MAD * 1.4826 * MAD) is passed through untouched (keeps texture);
  3. strength follows the measured noise (TIERS):
        noise <= 7   gentle pass: sigma_s = 1, sigma_r = 3 * noise, sigma_r2 = 0.75 * sigma_r
        noise <= 20  one pass of the separable filter with its tuned parameters
        noise >  20  four tuned passes (cascade)
The tuned separable parameters (params/fast_bilateral_params.json) are for noise 15 / 25 / 50;
the nearest level is used.
"""
import json
from pathlib import Path

import numpy as np

from . import fast_bilateral as fb

PARAMS = Path(__file__).resolve().parent.parent / "params" / "fast_bilateral_params.json"

ABS_MIN = 1.0           # never denoise a frame below this noise level
K_MAD = 2.0             # gate: median + K_MAD * robust std of the sequence's noise levels
SR_FACTOR = 3.0         # gentle tier: sigma_r = SR_FACTOR * noise
SIGMA_S = 1.0           # gentle tier: small spatial window
TIERS = [(7, "gentle", 1), (20, "tuned", 1), (1e9, "tuned", 4)]   # (noise up to, mode, passes)

_TUNED = None


def tuned_params():
    global _TUNED
    if _TUNED is None:
        _TUNED = json.loads(PARAMS.read_text())["color"]
    return _TUNED


def noise_of(img, estimate_noise):
    """Per-channel noise sigma (the same units as synthetic Gaussian noise)."""
    return float(estimate_noise(np.asarray(img, dtype=np.float64)))


def gate_threshold(levels, abs_min=ABS_MIN, k_mad=K_MAD):
    v = np.asarray(levels, dtype=float)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826
    return max(abs_min, med + k_mad * mad)


def tier_for(sn):
    return next((mode, passes) for top, mode, passes in TIERS if sn <= top)


def separable(img, sigma_s, sigma_r, sigma_r2, passes=1):
    out = np.asarray(img, dtype=np.float32)
    for _ in range(passes):
        out = np.clip(fb.bilateral_separable(out, sigma_s, sigma_r, sigma_r2=sigma_r2), 0, 255)
    return out


def tuned_for(sn):
    """(sigma_s, sigma_r, sigma_r2) tuned for the nearest of noise 15 / 25 / 50."""
    p = tuned_params()
    level = min(p, key=lambda l: abs(int(l) - sn))
    return tuple(p[level]["separable"]), int(level)


def denoise_adaptive(img, sn):
    """Returns (denoised image, description of what was done)."""
    mode, passes = tier_for(sn)
    if mode == "gentle":
        r = SR_FACTOR * max(sn, 0.5)
        return separable(img, SIGMA_S, r, 0.75 * r), f"gentle (s={SIGMA_S}, r={r:.1f})"
    (s, r, r2), level = tuned_for(sn)
    return separable(img, s, r, r2, passes), f"tuned@{level} x{passes}"
