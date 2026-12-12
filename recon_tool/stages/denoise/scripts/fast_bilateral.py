r"""Step 13 — making the bilateral filter faster (CPU only).

Reference: filters.bilateral_filter_fast / bilateral_filter_color (step 4/5):
loop over the (2r+1)^2 window offsets, whole image per offset, float64,
square window. Same maths as the formula, same parameters everywhere below,
so every method here can be dropped in with the tuned (sigma_s, sigma_r).

EXACT (same output as the reference, up to float rounding):

  numpy_opt   Same offset loop, four NumPy-level savings:
              - float32 instead of float64 (half the memory traffic)
              - in-place maths (`out=`): no new full-size array per operation
              - symmetry: the weight between pixels p and p+o equals the weight
                between p+o and p (offset -o), so exp() is computed for HALF the
                offsets and each result is added to both pixels
              - optional round window (OpenCV's choice): skip the square's corners

  numba       Compiled per-pixel loop (the step-3 loop, but compiled to machine
              code and spread over all CPU cores with prange). One pass over the
              image, no temporary arrays at all.
  numba_lut   Same, but exp() replaced by a lookup table indexed by the squared
              difference (OpenCV's trick). Error < 1e-3 grey levels.

APPROXIMATE (small PSNR change, large speed-up; worth re-tuning sigma_r):

  separable   Bilateral along rows, then along columns of the result
              (Pham & van Vliet 2005). 2(2r+1) offsets instead of (2r+1)^2:
              14 instead of 49 at sigma_s = 1.5, 18 instead of 81 at sigma_s = 2.
              The bilateral is not truly separable, so diagonal edges/texture
              come out a little differently. Runs on the numba kernel.

  sparse      Only every other window offset (checkerboard): ~half the work of
              numba_lut. Slightly less noise averaged away.

  piecewise   Piecewise-linear bilateral (Durand & Dorsey 2002). Pick K
              intensity levels i_k. For each level the range weight
              w_k(q) = g_r(I(q) - i_k) no longer depends on the centre pixel, so
                  J_k = G_s * (w_k I) / G_s * (w_k)
              is just two ordinary Gaussian blurs (OpenCV, very fast). The output
              at p interpolates J_k linearly between the two levels around I(p).
              Cost = 2K blurs, independent of the window size. K is set by
              `step` (level spacing as a fraction of sigma_r): smaller = more
              accurate, slower. Colour: the range weight uses the luminance
              (mean of R, G, B) instead of the mean squared colour difference,
              so it is a further approximation for colour images.
              Measured: pays off only for large windows (sigma_s >> 2); at the
              tuned sigma_s of 1.5-2 the numba versions are faster.
"""
import math

import cv2
import numpy as np

try:
    from numba import njit, prange
    HAVE_NUMBA = True
except ImportError:          # everything except the numba methods still works
    HAVE_NUMBA = False


def _radius(sigma_s, radius):
    return int(np.ceil(2 * sigma_s)) if radius is None else int(radius)


def _offsets(radius, sigma_s, round_window, shape="square"):
    """Window offsets (dy, dx) and their spatial weights. shape: square | row | col."""
    r = radius
    if shape == "row":
        pts = [(0, dx) for dx in range(-r, r + 1)]
    elif shape == "col":
        pts = [(dy, 0) for dy in range(-r, r + 1)]
    elif shape == "checker":     # every other offset (dy + dx even), like a chessboard's white squares
        pts = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)
               if (dy + dx) % 2 == 0 and not (round_window and dy * dy + dx * dx > r * r)]
    else:
        pts = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)
               if not (round_window and dy * dy + dx * dx > r * r)]
    dys = np.array([p[0] for p in pts], dtype=np.int64)
    dxs = np.array([p[1] for p in pts], dtype=np.int64)
    sp = np.exp(-(dys**2 + dxs**2) / (2 * sigma_s**2))
    return dys, dxs, sp


# ===================================================================== numpy_opt
def bilateral_numpy_opt(img, sigma_s, sigma_r, radius=None, round_window=False, dtype=np.float32):
    """Exact bilateral (grey or colour), float32 + in-place + symmetric offsets."""
    r = _radius(sigma_s, radius)
    color = img.ndim == 3
    x = np.asarray(img, dtype=dtype)
    # channel-first planes (C, H, W): each channel is one contiguous block, so the
    # sum over channels is C whole-plane additions instead of a slow strided reduction
    x3 = np.ascontiguousarray(np.moveaxis(x, 2, 0)) if color else x[None]
    C, H, W = x3.shape
    P = np.pad(x3, ((0, 0), (r, r), (r, r)), mode="reflect")
    Hp, Wp = H + 2 * r, W + 2 * r
    num = P.copy()                                  # offset (0, 0): weight 1 for every pixel
    den = np.ones((Hp, Wp), dtype=dtype)
    k = dtype(-1.0 / (2 * sigma_r**2 * C))          # mean over channels folded into the constant
    dbuf = np.empty((Hp, Wp), dtype=dtype)
    wbuf = np.empty((Hp, Wp), dtype=dtype)
    tbuf = np.empty((Hp, Wp), dtype=dtype)

    for dy in range(0, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx <= 0:
                continue                            # (0,0) done; (0,-dx) is the mirror of (0,dx)
            if round_window and dy * dy + dx * dx > r * r:
                continue
            sp = dtype(math.exp(-(dy * dy + dx * dx) / (2 * sigma_s**2)))
            # pairs (u, u+o) with both inside the padded image
            h, w = Hp - dy, Wp - abs(dx)
            a0, b0 = max(0, -dx), max(0, dx)        # first column of u and of u + o
            ua = (slice(0, h), slice(a0, a0 + w))   # pixel u
            ub = (slice(dy, dy + h), slice(b0, b0 + w))   # pixel u + o
            wt, d, t = wbuf[:h, :w], dbuf[:h, :w], tbuf[:h, :w]
            for c in range(C):                      # wt = sum_c (I_c(u+o) - I_c(u))^2
                np.subtract(P[c][ub], P[c][ua], out=d if c else wt)
                if c:
                    np.square(d, out=d); wt += d
                else:
                    np.square(wt, out=wt)
            np.multiply(wt, k, out=wt)
            np.exp(wt, out=wt)
            np.multiply(wt, sp, out=wt)
            den[ua] += wt
            den[ub] += wt
            for c in range(C):
                np.multiply(P[c][ub], wt, out=t); num[c][ua] += t      # u sees u+o
                np.multiply(P[c][ua], wt, out=t); num[c][ub] += t      # u+o sees u
    out = num[:, r:r + H, r:r + W] / den[r:r + H, r:r + W]
    return np.moveaxis(out, 0, 2) if color else out[0]


# ===================================================================== numba
if HAVE_NUMBA:
    @njit(parallel=True, fastmath=True, cache=True)
    def _bilateral_kernel(P, R, r, dys, dxs, sp, k, lut, lut_scale):
        """P: padded image to average, R: padded range reference (same shape), both (Hp, Wp, C).

        lut is empty -> exact exp(); else weight = lut[int(d2 * lut_scale)].
        """
        Hp, Wp, C = P.shape
        H, W = Hp - 2 * r, Wp - 2 * r
        out = np.empty((H, W, C), dtype=P.dtype)
        n_off = dys.shape[0]
        use_lut = lut.shape[0] > 0
        n_lut = lut.shape[0]
        for y in prange(H):
            acc = np.empty(C, dtype=np.float64)
            for x in range(W):
                cy, cx = y + r, x + r
                for c in range(C):
                    acc[c] = 0.0
                den = 0.0
                for i in range(n_off):
                    ny, nx = cy + dys[i], cx + dxs[i]
                    d2 = 0.0
                    for c in range(C):
                        t = R[ny, nx, c] - R[cy, cx, c]
                        d2 += t * t
                    if use_lut:
                        j = int(d2 * lut_scale)
                        wr = lut[j] if j < n_lut else 0.0
                    else:
                        wr = math.exp(d2 * k)
                    wgt = sp[i] * wr
                    den += wgt
                    for c in range(C):
                        acc[c] += wgt * P[ny, nx, c]
                for c in range(C):
                    out[y, x, c] = acc[c] / den
        return out


def _run_kernel(img, guide, sigma_s, sigma_r, radius, round_window, shape, use_lut, dtype):
    if not HAVE_NUMBA:
        raise ImportError("numba is not installed: pip install numba")
    r = _radius(sigma_s, radius)
    color = img.ndim == 3
    x3 = np.asarray(img, dtype=dtype)
    x3 = x3 if color else x3[:, :, None]
    g3 = x3 if guide is None else (np.asarray(guide, dtype=dtype) if color else np.asarray(guide, dtype=dtype)[:, :, None])
    C = x3.shape[2]
    pad = ((r, r), (r, r), (0, 0))
    P = np.pad(x3, pad, mode="reflect")
    R = P if guide is None else np.pad(g3, pad, mode="reflect")
    dys, dxs, sp = _offsets(r, sigma_s, round_window, shape)
    k = -1.0 / (2 * sigma_r**2 * C)
    if use_lut:
        # d2 (sum over channels) from 0 up to where the weight is < 1e-8, in steps of 1/scale
        d2_max = -math.log(1e-8) / -k
        n = 1 << 16
        scale = (n - 1) / d2_max
        lut = np.exp(k * (np.arange(n) + 0.5) / scale)        # mid-point of each bin
    else:
        lut, scale = np.zeros(0), 0.0
    out = _bilateral_kernel(P, R, r, dys, dxs, sp.astype(np.float64), k, lut, scale)
    return out if color else out[:, :, 0]


def bilateral_numba(img, sigma_s, sigma_r, radius=None, round_window=False, lut=False, dtype=np.float32):
    """Exact bilateral, compiled + multi-core. lut=True: exp() from a lookup table."""
    return _run_kernel(img, None, sigma_s, sigma_r, radius, round_window, "square", lut, dtype)


# ===================================================================== separable
def bilateral_separable(img, sigma_s, sigma_r, radius=None, sigma_r2=None, lut=True, dtype=np.float32):
    """Approximate: 1D bilateral along rows, then along columns of that result.

    sigma_r2: range sigma for the second pass (default = sigma_r). The first pass
    has already removed some noise, so a smaller value can do better; tune it.
    """
    rows = _run_kernel(img, None, sigma_s, sigma_r, radius, False, "row", lut, dtype)
    return _run_kernel(rows, None, sigma_s, sigma_r if sigma_r2 is None else sigma_r2,
                       radius, False, "col", lut, dtype)


# ===================================================================== sparse
def bilateral_sparse(img, sigma_s, sigma_r, radius=None, round_window=False, lut=True, dtype=np.float32):
    """Approximate: only every other window offset (a checkerboard), so about half the work.

    Neighbours left out are close to ones kept, so the average barely changes in
    smooth areas; slightly less noise is averaged away. Runs on the numba kernel.
    """
    return _run_kernel(img, None, sigma_s, sigma_r, radius, round_window, "checker", lut, dtype)


# ===================================================================== piecewise
def bilateral_piecewise(img, sigma_s, sigma_r, radius=None, step=1.0, dtype=np.float32):
    """Approximate: piecewise-linear bilateral (Durand & Dorsey 2002).

    step: spacing of the intensity levels as a multiple of sigma_r
          (0.5 = accurate, 1 = default, 2 = fast and rough).
    """
    r = _radius(sigma_s, radius)
    ksize = (2 * r + 1, 2 * r + 1)                   # same truncated window as the reference
    color = img.ndim == 3
    x = np.asarray(img, dtype=dtype)
    y = x.mean(axis=2) if color else x               # range guide
    lo, hi = float(y.min()), float(y.max())
    n = max(2, int(math.ceil((hi - lo) / (step * sigma_r))) + 1)
    levels = np.linspace(lo, hi, n)
    k = -1.0 / (2 * sigma_r**2)
    blur = lambda a: cv2.GaussianBlur(a, ksize, sigma_s, borderType=cv2.BORDER_REFLECT_101)

    # position of every pixel between the levels: index i0 and fraction f
    pos = (y - lo) / (levels[1] - levels[0]) if hi > lo else np.zeros_like(y)
    i0 = np.clip(np.floor(pos).astype(np.int64), 0, n - 2)
    f = (pos - i0).astype(dtype)
    x3 = x if color else x[:, :, None]
    C = x3.shape[2]
    out = np.empty_like(x3)
    stack = np.empty(x3.shape[:2] + (C + 1,), dtype=dtype)   # [w*I (C channels), w]: ONE blur per level
    prev = None
    for j, lev in enumerate(levels):
        wk = np.exp(dtype(k) * (y - dtype(lev)) ** 2)
        np.multiply(x3, wk[:, :, None], out=stack[:, :, :C])
        stack[:, :, C] = wk
        s = blur(stack)
        Jk = s[:, :, :C] / np.maximum(s[:, :, C:], 1e-12)
        # pixels whose interval is [j-1, j] take (1 - f) * J_{j-1} + f * J_j
        if prev is not None:
            m = i0 == j - 1
            fm = f[m][:, None]
            out[m] = (1 - fm) * prev[m] + fm * Jk[m]
        prev = Jk
    return out if color else out[:, :, 0]


# ===================================================================== dispatch
METHODS = {
    "numpy_opt": bilateral_numpy_opt,
    "numba": bilateral_numba,
    "numba_lut": lambda img, s, r, **kw: bilateral_numba(img, s, r, lut=True, **kw),
    "separable": bilateral_separable,
    "sparse": bilateral_sparse,
    "piecewise": bilateral_piecewise,
}


def bilateral(img, sigma_s, sigma_r, method="numba_lut", **kw):
    """Drop-in bilateral: same (sigma_s, sigma_r) as the reference, pick the implementation."""
    if method == "reference":
        from filters import bilateral_filter_color, bilateral_filter_fast
        return bilateral_filter_color(img, sigma_s, sigma_r, **kw) if img.ndim == 3 else \
            bilateral_filter_fast(img, sigma_s, sigma_r, **kw)
    return METHODS[method](img, sigma_s, sigma_r, **kw)


def warmup():
    """Compile the numba kernels once (otherwise the first call includes ~1-5 s of compiling)."""
    if HAVE_NUMBA:
        z = np.random.rand(16, 16).astype(np.float32) * 255
        bilateral_numba(z, 1.5, 30); bilateral_numba(z, 1.5, 30, lut=True)
        bilateral_numba(np.dstack([z] * 3), 1.5, 30); bilateral_numba(np.dstack([z] * 3), 1.5, 30, lut=True)
