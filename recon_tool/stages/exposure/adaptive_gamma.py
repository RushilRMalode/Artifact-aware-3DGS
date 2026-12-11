"""
Traditional branch: improved adaptive gamma correction (exposure_adaptive_gamma.ipynb).

For a frame with brightness mu_i and contrast s_i (see exposure_utils.frame_stats) the new luminance is

    Y' = soft_shoulder( c * Y ** a ),   a = clip((s* / s_i) ** 0.5, 0.7, 1.4),   c = mu* / mu_i ** a

so the frame lands exactly on the sequence target brightness mu* and moves halfway toward the target
contrast s*. R, G, B are scaled together (colour kept), highlights roll off smoothly, and pixels that
were already blown out are left alone.
"""
import numpy as np

from .exposure_utils import (
    BRIGHTNESS_ITERS, EPS, apply_luma, frame_stats, luminance, refine_gain, soft_shoulder,
)


CONTRAST_STRENGTH = 0.5     # 0 = don't touch contrast, 1 = match contrast fully
A_MIN, A_MAX = 0.7, 1.4     # safety clamp on the contrast exponent a


def adaptive_gamma_improved(img_rgb, mu_star, s_star, iters=BRIGHTNESS_ITERS):
    """
    Returns (corrected image, {"a": exponent, "c": gain}).
    c starts at the closed-form value and is refined so the output really lands on mu* (iters=1: closed form only).
    """
    Y = np.clip(luminance(img_rgb), EPS, 1.0)
    mu_i, s_i = frame_stats(Y)
    a = float(np.clip((s_star / s_i) ** CONTRAST_STRENGTH, A_MIN, A_MAX))
    Ya = Y ** a
    out, c = refine_gain(
        lambda g: apply_luma(img_rgb, Y, soft_shoulder(g * Ya)), float(mu_star / mu_i ** a), mu_star, iters
    )
    return out, {"a": a, "c": c}
