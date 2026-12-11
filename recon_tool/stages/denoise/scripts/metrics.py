"""Step 1 — measuring quality with PSNR.

MSE  = average of (clean - result)^2 over all pixels   (0 = perfect)
PSNR = 10 * log10(255^2 / MSE), in decibels             (higher = better)
PSNR is just MSE on a log scale, which makes numbers easier to compare:
+1 dB is a visible improvement, ~30 dB already looks fairly clean.
"""
import numpy as np


def psnr(clean, result):
    result = np.clip(result, 0, 255)              # a real image can't go below 0 or above 255
    mse = np.mean((clean - result) ** 2)
    return 10 * np.log10(255.0**2 / mse)


# Step 6 — SSIM (structural similarity).
# PSNR only looks at the average squared error per pixel. SSIM compares small
# windows of the two images on three things: mean brightness, contrast, and
# STRUCTURE (correlation of the patterns). 1.0 = identical. It reacts strongly
# to blurred edges and lost texture, so it is closer to what a person notices.
from skimage.metrics import structural_similarity


def ssim(clean, result):
    result = np.clip(result, 0, 255)
    channel_axis = 2 if clean.ndim == 3 else None          # colour: compute per channel, then average
    return structural_similarity(clean, result, data_range=255, channel_axis=channel_axis)
