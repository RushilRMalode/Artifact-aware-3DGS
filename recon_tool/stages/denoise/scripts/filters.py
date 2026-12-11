r"""Denoising filters, added one step at a time.

Step 1 — mean (box) filter
--------------------------

Each output pixel = the average of the pixels in a small square around it.
Noise is random (+ on some pixels, - on others), so averaging k*k pixels
cancels much of it out. The price: edges and fine detail get averaged too,
so the image becomes blurry.

Step 2 — Gaussian filter
------------------------
Same idea, but a WEIGHTED average: close neighbours count more than far ones.
The weight of a neighbour at offset (dy, dx) from the centre is a 2D bell curve

    w(dy, dx) = exp( -(dx^2 + dy^2) / (2 * sigma_s^2) )

sigma_s (in pixels) sets how wide the bell is: small sigma_s = only the
nearest pixels matter, large sigma_s = a wide, strong blur.
This weight depends only on DISTANCE. It becomes the "spatial" half of the
bilateral filter in step 3.

Step 3 — bilateral filter
-------------------------
Keep the Gaussian distance weight, and multiply it by a second weight that
asks "how SIMILAR is this neighbour's value to the centre pixel?":

    w = exp(-(dx^2 + dy^2) / (2 sigma_s^2))  *  exp(-(I(neighbour) - I(centre))^2 / (2 sigma_r^2))
        \_______ spatial weight ________/      \______________ range weight _______________/

    output = sum(w * neighbour) / sum(w)

sigma_r (in grey levels, 0-255) decides how different a neighbour may be and
still count. A neighbour across an edge differs by a lot more than sigma_r,
so its weight is ~0 and it is left out of the average: the edge survives.

Step 4: the same bilateral filter, vectorised with NumPy.

The slow version loops over PIXELS (~150,000) and, for each, over its window.
Here we swap the loops: we loop over the window OFFSETS (dy, dx) instead
(only (2r+1)^2 of them, e.g. 25 or 49), and for each offset we handle ALL
pixels at once. Shifting the whole padded image by (dy, dx) puts every
pixel's neighbour at that offset right on top of the pixel itself, so the
maths for that neighbour becomes one array operation over the image.

The result is identical to bilateral_filter (up to float rounding).

round_window=True skips the corners of the square window (offsets further
than `radius` from the centre). OpenCV uses this round window, so with it
our output should match cv2.bilateralFilter almost exactly.

Step 5: colour images.

A colour image is three grayscale images stacked: R, G and B, shape (H, W, 3).
Filtering each channel separately lets each channel pick its OWN weights, so at
an edge one channel may smooth across it while another keeps it sharp, which
creates coloured fringes. Instead, bilateral_filter_color computes ONE weight
per neighbour from the colour difference over all three channels, and applies
that same weight to R, G and B:

    range weight = exp(-d2 / (2 sigma_r^2)),   d2 = mean over channels of (neighbour - centre)^2

Using the MEAN (not the sum) over the channels keeps sigma_r in the same units
as for grayscale: if R = G = B, d2 is exactly the grayscale squared difference.

"""
import numpy as np


def mean_filter(img, k=3):
    """Average over a k x k window (k odd: 3, 5, 7, ...)."""
    r = k // 2                                    # how many pixels the window reaches on each side
    padded = np.pad(img, r, mode="reflect")       # mirror the border so edge pixels have neighbours
    H, W = img.shape
    out = np.zeros((H, W))
    for y in range(H):
        for x in range(W):
            window = padded[y:y + k, x:x + k]     # the k x k neighbourhood of pixel (y, x)
            out[y, x] = window.mean()
    return out


def gaussian_kernel(sigma_s, radius=None):
    """The table of weights for every offset in the window, normalised to sum to 1.

    radius: how far the window reaches. Default 2*sigma_s (rounded up): further
    out the weights are tiny (< 14% of the centre weight) and can be ignored.
    """
    if radius is None:
        radius = int(np.ceil(2 * sigma_s))
    dy, dx = np.mgrid[-radius:radius + 1, -radius:radius + 1]   # offset of every window position
    w = np.exp(-(dx**2 + dy**2) / (2 * sigma_s**2))              # bell curve of the distance
    return w / w.sum()                                           # sum to 1 -> a proper average


def gaussian_filter(img, sigma_s, radius=None):
    """Weighted average of each pixel's neighbourhood using the Gaussian kernel."""
    kernel = gaussian_kernel(sigma_s, radius)
    k = kernel.shape[0]                           # window size (2*radius + 1)
    r = k // 2
    padded = np.pad(img, r, mode="reflect")
    H, W = img.shape
    out = np.zeros((H, W))
    for y in range(H):
        for x in range(W):
            window = padded[y:y + k, x:x + k]
            out[y, x] = np.sum(kernel * window)   # multiply each neighbour by its weight, add up
    return out


def bilateral_filter(img, sigma_s, sigma_r, radius=None):
    """Bilateral filter, one pixel at a time (slow but reads like the formula).

    sigma_s: spatial width in pixels (as in gaussian_filter).
    sigma_r: range width in grey levels (0-255 scale, same units as img).
    """
    if radius is None:
        radius = int(np.ceil(2 * sigma_s))
    k = 2 * radius + 1
    dy, dx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    spatial = np.exp(-(dx**2 + dy**2) / (2 * sigma_s**2))   # same for every pixel -> compute once

    padded = np.pad(img, radius, mode="reflect")
    H, W = img.shape
    out = np.zeros((H, W))
    for y in range(H):
        for x in range(W):
            window = padded[y:y + k, x:x + k]
            centre = img[y, x]
            rng = np.exp(-(window - centre) ** 2 / (2 * sigma_r**2))  # NEW: similarity to the centre
            w = spatial * rng                                         # combined weight per neighbour
            out[y, x] = np.sum(w * window) / np.sum(w)                # normalise here: the weights
                                                                      # differ for every pixel now
    return out


def bilateral_filter_fast(img, sigma_s, sigma_r, radius=None, round_window=False):

    if radius is None:
        radius = int(np.ceil(2 * sigma_s))
    padded = np.pad(img, radius, mode="reflect")
    H, W = img.shape
    num = np.zeros((H, W), dtype=img.dtype)   # running sum of  w * neighbour   (for every pixel)
    den = np.zeros((H, W), dtype=img.dtype)   # running sum of  w               (for every pixel)
                                              # (dtype=img.dtype: a float32 input is computed in float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if round_window and dx**2 + dy**2 > radius**2:
                continue                                             # corner of the square: skip
            spatial = float(np.exp(-(dx**2 + dy**2) / (2 * sigma_s**2)))   # one number for this offset (plain float keeps float32 images in float32)
            neigh = padded[radius + dy:radius + dy + H, radius + dx:radius + dx + W]  # every pixel's
                                                                                       # neighbour at (dy, dx)
            w = spatial * np.exp(-(neigh - img) ** 2 / (2 * sigma_r**2))  # weights, whole image at once
            num += w * neigh
            den += w
    return num / den


def bilateral_filter_color(img, sigma_s, sigma_r, radius=None, round_window=False):
    # Same offset loop as bilateral_filter_fast; img has shape (H, W, 3).
    if radius is None:
        radius = int(np.ceil(2 * sigma_s))
    padded = np.pad(img, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")  # pad rows and
                                                                                         # cols, not channels
    H, W, C = img.shape
    num = np.zeros((H, W, C), dtype=img.dtype)   # running sum of  w * neighbour, per channel
    den = np.zeros((H, W, 1), dtype=img.dtype)   # running sum of  w  (one weight per pixel, shared by all channels)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if round_window and dx**2 + dy**2 > radius**2:
                continue
            spatial = float(np.exp(-(dx**2 + dy**2) / (2 * sigma_s**2)))
            neigh = padded[radius + dy:radius + dy + H, radius + dx:radius + dx + W]      # (H, W, 3)
            d2 = np.mean((neigh - img) ** 2, axis=2, keepdims=True)  # colour difference -> (H, W, 1)
            w = spatial * np.exp(-d2 / (2 * sigma_r**2))             # one weight per pixel
            num += w * neigh                                         # same weight for R, G and B
            den += w
    return num / den
