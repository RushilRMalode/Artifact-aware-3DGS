"""
Shared helpers for the exposure-correction stage.

Images are float32 RGB arrays in [0, 1]. Brightness is measured on the luminance channel Y (YCrCb)
as the geometric mean  mu = exp(mean(log Y)),  contrast as  s = std(log Y).
These are the exact definitions used in exposure_adaptive_gamma.ipynb and zero_dce.ipynb.
"""
from pathlib import Path

import cv2
import numpy as np


FLOOR = 0.02                    # dark pixels are clamped to this before taking logs
EPS = 1e-4
KNEE = 0.85                     # above this, brightened values roll off smoothly instead of clipping
HL_START, HL_END = 0.90, 0.98   # pixels this bright are already blown out: keep them as they are
FIXED_MU = 0.46                 # "fixed" target: mid-grey brightness

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def list_images(folder):
    folder = Path(folder)
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )


def load_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def save_rgb(path, img, quality=95):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img8 = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix.lower() in (".jpg", ".jpeg") else []
    cv2.imwrite(str(path), cv2.cvtColor(img8, cv2.COLOR_RGB2BGR), params)


def luminance(img_rgb):
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)[..., 0]


def frame_stats(Y):
    """(brightness mu, contrast s) of a luminance image, computed on log Y."""
    logY = np.log(np.clip(Y, FLOOR, 1.0))
    return float(np.exp(logY.mean())), float(logY.std())


def soft_shoulder(x):
    """Identity below KNEE, smooth roll-off to 1 above it (avoids hard clipping)."""
    y = x.copy()
    m = x > KNEE
    y[m] = KNEE + (1 - KNEE) * np.tanh((x[m] - KNEE) / (1 - KNEE))
    return y


def smoothstep(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def apply_luma(img_rgb, Y, Y_new):
    """Scale R, G, B together by Y_new / Y, so hue and saturation are kept."""
    Y_new = Y_new + (Y - Y_new) * smoothstep(Y, HL_START, HL_END)   # keep blown-out pixels
    out = img_rgb * (Y_new / Y)[..., None]
    out = out / np.maximum(out.max(axis=2, keepdims=True), 1.0)     # no channel above 1
    return np.clip(out, 0, 1)


BRIGHTNESS_ITERS = 4    # gain refinements per frame (1 = single gain, as in the notebooks)
MAX_REFINE = 4.0        # refinement may raise the gain at most this much above the first estimate
TOL = 0.01              # stop when |log(mu_out / mu*)| is below this (1 %)


def refine_gain(render, g0, mu_star, iters=BRIGHTNESS_ITERS):
    """
    Closed-loop brightness: render(g) -> image; adjust g until the output brightness equals mu*.

    One gain undershoots on very dark frames: pixels below FLOOR make the measured brightness too high,
    and the soft shoulder compresses the highlights. Each step measures the output and scales g by
    mu* / mu_out (bounded by MAX_REFINE), so every frame of the sequence ends at the same brightness.
    """
    g = g0
    out = render(g)
    for _ in range(iters - 1):
        mu_out, _ = frame_stats(luminance(out))
        if abs(np.log(mu_out / mu_star)) < TOL:
            break
        g = float(np.clip(g * mu_star / mu_out, g0 / MAX_REFINE, g0 * MAX_REFINE))
        out = render(g)
    return out, g


def match_brightness(img_rgb, mu_star, iters=BRIGHTNESS_ITERS):
    """Gain on luminance so the geometric-mean brightness becomes mu_star (refined in closed loop)."""
    Y = np.clip(luminance(img_rgb), EPS, 1.0)
    mu_i, _ = frame_stats(Y)
    out, _ = refine_gain(
        lambda g: apply_luma(img_rgb, Y, soft_shoulder(Y * g)), mu_star / mu_i, mu_star, iters
    )
    return out


def sequence_targets(frames, target="median", reference=None, fixed_mu=FIXED_MU):
    """
    Shared target (mu*, s*) for a whole sequence, so every frame ends at the same brightness.

    median    : median brightness / contrast of the sequence itself
    fixed     : fixed mid-grey brightness, contrast from the sequence median
    reference : median brightness / contrast of a reference (normal-light) image folder
    """
    st = np.array([frame_stats(luminance(f)) for f in frames])
    if target == "median":
        return float(np.median(st[:, 0])), float(np.median(st[:, 1]))
    if target == "fixed":
        return float(fixed_mu), float(np.median(st[:, 1]))
    if target == "reference":
        if reference is None:
            raise ValueError("target='reference' needs reference images")
        rs = np.array([frame_stats(luminance(f)) for f in reference])
        return float(np.median(rs[:, 0])), float(np.median(rs[:, 1]))
    raise ValueError(f"Unknown target: {target}")


def consistency(frames):
    """Brightness flicker of a sequence: std of log brightness (lower = steadier for 3DGS)."""
    mus = np.array([frame_stats(luminance(f))[0] for f in frames])
    return float(np.std(np.log(mus)))
