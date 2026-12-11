r"""Step 9 — improvements on the plain bilateral filter.

9b  Pre-smoothed range weight ("joint" / "cross" bilateral)
    The plain filter asks "how different is the neighbour?" using the NOISY
    pixel values. At high noise that difference is mostly noise, so the range
    weight can't see edges anymore. Fix: measure the difference on a lightly
    blurred copy (the "guide"), where the noise is weaker but big edges remain:

        w = spatial(dy, dx) * exp(-(G(neighbour) - G(centre))^2 / (2 sigma_r^2))
        output = sum(w * I(neighbour)) / sum(w)       <- still averages the ORIGINAL image

    G = Gaussian blur of I with a small sigma_g. Same offset loop as step 4/5.

9c  Non-local means (Buades, Coll, Morel 2005)
    Compare PATCHES instead of single pixels. Two pixels count as similar if the
    small squares around them (e.g. 7x7) look alike. A single pixel difference is
    swamped by noise; an average over 49 pixel differences is not. And the
    neighbours are searched in a bigger window (e.g. 15x15) with no distance
    weight: anything that looks alike helps, near or far ("non-local").

        d(p, q) = mean over the patch of (I(p + k) - I(q + k))^2
        w(p, q) = exp(-max(d - 2 sigma^2, 0) / h^2)

    The "- 2 sigma^2" removes what pure noise alone contributes to d (two noisy
    pixels differ by 2 sigma^2 on average even if the clean values are equal).
    h = h_factor * sigma sets how strict the similarity is.
    Vectorised the same way as step 4: loop over search OFFSETS, and for each
    offset get every pixel's patch distance at once with a box filter.

9d  Phone-noise extras
    (1) bilateral_sigma_map: sigma_r can be different at every pixel. Real
        sensor noise depends on brightness, so sigma_r should follow it.
    (2) ycbcr_bilateral: split colour into brightness (Y) and colour (Cb, Cr).
        Filter Y gently (keeps detail) and Cb/Cr strongly with edges taken from
        Y: our eyes see detail mostly in brightness, and colour blotches are
        the ugliest part of phone noise.
"""
import cv2
import numpy as np


def _blur(img, sigma):
    """Gaussian blur (OpenCV, for speed; same maths as step 2)."""
    if sigma <= 0:
        return img
    return cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)


# ------------------------------------------------------------------ 9b
def joint_bilateral(img, guide, sigma_s, sigma_r, radius=None):
    """Bilateral filter of img whose range weight is computed on `guide` instead.

    img and guide: (H, W) or (H, W, 3), same size. With guide = img this is
    exactly bilateral_filter_fast / bilateral_filter_color.
    """
    if radius is None:
        radius = int(np.ceil(2 * sigma_s))
    color = img.ndim == 3
    img3 = img if color else img[:, :, None]                # treat grey as 1 channel
    g3 = guide if guide.ndim == 3 else guide[:, :, None]
    r = radius
    pad = ((r, r), (r, r), (0, 0))
    P, PG = np.pad(img3, pad, mode="reflect"), np.pad(g3, pad, mode="reflect")
    H, W, C = img3.shape
    num = np.zeros((H, W, C), dtype=img.dtype)
    den = np.zeros((H, W, 1), dtype=img.dtype)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            spatial = float(np.exp(-(dx**2 + dy**2) / (2 * sigma_s**2)))
            neigh = P[r + dy:r + dy + H, r + dx:r + dx + W]
            gneigh = PG[r + dy:r + dy + H, r + dx:r + dx + W]
            d2 = np.mean((gneigh - g3) ** 2, axis=2, keepdims=True)     # difference on the GUIDE
            w = spatial * np.exp(-d2 / (2 * sigma_r**2))
            num += w * neigh                                            # average of the ORIGINAL
            den += w
    out = num / den
    return out if color else out[:, :, 0]


def presmoothed_bilateral(img, sigma_s, sigma_r, sigma_g):
    """9b: joint bilateral with a Gaussian-blurred copy of the image as the guide."""
    return joint_bilateral(img, _blur(img, sigma_g), sigma_s, sigma_r)


# ------------------------------------------------------------------ 9c
def nlm(img, sigma, h_factor=0.4, patch=7, search=15):
    """Non-local means. sigma = noise level (0-255), like the bilateral params it is set per level."""
    pr, sr = patch // 2, search // 2
    color = img.ndim == 3
    img3 = img if color else img[:, :, None]
    H, W, C = img3.shape
    P = np.pad(img3, ((sr, sr), (sr, sr), (0, 0)), mode="reflect")
    h2 = (h_factor * sigma) ** 2
    num = np.zeros((H, W, C))
    den = np.zeros((H, W, 1))
    wmax = np.zeros((H, W, 1))                       # largest weight seen, used for the centre pixel
    for dy in range(-sr, sr + 1):
        for dx in range(-sr, sr + 1):
            if dy == 0 and dx == 0:
                continue                             # the centre is added at the end
            neigh = P[sr + dy:sr + dy + H, sr + dx:sr + dx + W]
            diff2 = np.mean((neigh - img3) ** 2, axis=2)                 # per-pixel squared difference
            d = cv2.boxFilter(diff2, -1, (patch, patch), normalize=True,
                              borderType=cv2.BORDER_REFLECT_101)[:, :, None]   # mean over the patch
            w = np.exp(-np.maximum(d - 2 * sigma**2, 0) / h2)
            num += w * neigh
            den += w
            np.maximum(wmax, w, out=wmax)
    # the centre pixel compared with itself always gives d = 0 (weight 1), which would
    # over-trust the noisy centre; the usual fix is to give it the best neighbour's weight
    num += wmax * img3
    den += wmax
    out = num / den
    return out if color else out[:, :, 0]


# ------------------------------------------------------------------ 9d (1)
def bilateral_sigma_map(img, sigma_s, sigma_r_map, radius=None):
    """Grey bilateral where every pixel has its own sigma_r (sigma_r_map has shape (H, W))."""
    if radius is None:
        radius = int(np.ceil(2 * sigma_s))
    r = radius
    P = np.pad(img, r, mode="reflect")
    H, W = img.shape
    two_sr2 = 2 * np.asarray(sigma_r_map, dtype=img.dtype) ** 2
    num = np.zeros((H, W), dtype=img.dtype)
    den = np.zeros((H, W), dtype=img.dtype)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            spatial = float(np.exp(-(dx**2 + dy**2) / (2 * sigma_s**2)))
            neigh = P[r + dy:r + dy + H, r + dx:r + dx + W]
            w = spatial * np.exp(-(neigh - img) ** 2 / two_sr2)       # sigma_r of the CENTRE pixel
            num += w * neigh
            den += w
    return num / den


def poisson_gaussian_sigma(level, a, b):
    """Noise std at brightness `level` (0-255) for the model  variance = a * level + b^2."""
    return np.sqrt(a * np.clip(level, 0, 255) + b**2)


# ------------------------------------------------------------------ 9d (2)
_YCC = np.array([[0.299, 0.587, 0.114],          # Y  = brightness
                 [-0.168736, -0.331264, 0.5],    # Cb = blue minus brightness
                 [0.5, -0.418688, -0.081312]])   # Cr = red minus brightness
_YCC_INV = np.linalg.inv(_YCC)


def rgb_to_ycbcr(img):
    """BT.601, 0-255 in and out (Cb/Cr centred on 128 = grey)."""
    ycc = img @ _YCC.T
    ycc[..., 1:] += 128
    return ycc


def ycbcr_to_rgb(ycc):
    ycc = ycc.copy()
    ycc[..., 1:] -= 128
    return ycc @ _YCC_INV.T


def ycbcr_bilateral(img, ss_y, sr_y, ss_c, sr_c):
    """9d (2): filter brightness gently, colour strongly, with colour edges taken from the cleaned brightness."""
    ycc = rgb_to_ycbcr(img)
    Y = joint_bilateral(ycc[..., 0], ycc[..., 0], ss_y, sr_y)                 # = plain bilateral on Y
    C = joint_bilateral(ycc[..., 1:], Y, ss_c, sr_c)                          # Cb, Cr guided by clean Y
    return ycbcr_to_rgb(np.dstack([Y, C]))
