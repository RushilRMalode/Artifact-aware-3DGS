"""Step 7 — final script for the conventional (bilateral) denoiser.

Everything we built and checked in the testbench (steps 1-6), in one command-line
tool. It reuses the modules in scripts/ unchanged.

Two commands:

  1) Reproduce the step-6 evaluation (tune on Set12/McMaster, test on BSD68/Kodak24):

       python bilateral_denoise.py evaluate            # full run, ~8-10 min
       python bilateral_denoise.py evaluate --quick    # 4 images per set, ~3 min (smoke test)

     Writes outputs/final_results.csv, outputs/final_summary.png and
     params/best_params.json (the tuned parameters).

  2) Denoise any image, e.g. a phone photo:

       python bilateral_denoise.py denoise photo.png                   # estimate noise, pick params
       python bilateral_denoise.py denoise photo.png --noise 25        # you give the noise level
       python bilateral_denoise.py denoise photo.png --sigma-s 1.5 --sigma-r 50   # explicit params
       python bilateral_denoise.py denoise grained.png --clean original.png   # + comparison report
       python bilateral_denoise.py denoise grained.png --clean original.png --resize 1008 0 --precision 32   # faster
       python bilateral_denoise.py denoise photo.png --passes 2         # cascade: filter the output again

     Parameters come from params/best_params.json (written by `evaluate` or by the
     step-6 testbench); without that file the rule of thumb found in step 6 is used.
     The result goes to outputs/testrunResults/<name>_denoised.<ext>; running the same
     image again gives <name>_denoised (2).<ext>, (3), ... so nothing is overwritten.
     Every run is appended to outputs/reports/<name>_report.txt. With --clean the entry
     also has PSNR/SSIM of the noisy input, a Gaussian blur and the bilateral result
     against your clean image, plus a figure outputs/reports/<name>_compare (n).png.

  3) Measure the noise level of an image:

       python bilateral_denoise.py noise photo.png                     # estimate from the image alone
       python bilateral_denoise.py noise grained.png --clean original.png   # + the true level
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from data import load_dataset                                    # noqa: E402
from filters import bilateral_filter_color, bilateral_filter_fast  # noqa: E402
from metrics import psnr, ssim                                   # noqa: E402
from noise import add_gaussian_noise                             # noqa: E402

OUT = ROOT / "outputs"
PARAMS = ROOT / "params"      # tuned parameters (committed; outputs/ is git-ignored)
RUNS = OUT / "testrunResults"     # denoised images from the `denoise` command
REPORTS = OUT / "reports"         # one <name>_report.txt per image (runs appended) + comparison figures
NOISE_LEVELS = [15, 25, 50]
HUGE = 1e6  # sigma_r = HUGE turns the bilateral filter into a plain Gaussian (verified in step 3)

# Search grids, same as the step-6 testbench.
GRIDS = {
    "gray":  {"ss": [0.75, 1, 1.5, 2, 3], "sr": [20, 30, 40, 50, 70, 100, 150, 200, 300], "g": [0.5, 0.75, 1, 1.25, 1.5, 2, 2.5]},
    "color": {"ss": [1, 1.5, 2],          "sr": [10, 15, 20, 30, 50, 70, 100, 150],      "g": [0.5, 0.75, 1, 1.5, 2]},
}
DATA = {"gray": ("set12", "bsd68"), "color": ("mcmaster", "kodak24")}   # (tune, test)


def bilateral(img, sigma_s, sigma_r):
    """Pick the grayscale or colour version from the image shape."""
    if img.ndim == 3:
        return bilateral_filter_color(img, sigma_s, sigma_r)
    return bilateral_filter_fast(img, sigma_s, sigma_r)


def gaussian(img, sigma_s):
    return bilateral(img, sigma_s, HUGE)


# ---------------------------------------------------------------- evaluate
def make_noisy(images, sn):
    return [add_gaussian_noise(img, sn, seed=1000 + i) for i, (_, img) in enumerate(images)]


def mean_psnr(images, noisy, fn, **p):
    return float(np.mean([psnr(c, fn(n, **p)) for (_, c), n in zip(images, noisy)]))


def tune(kind, images, log):
    """Grid search on the tuning set; returns {noise: {"bilateral": [s, r], "gaussian": s}}."""
    g = GRIDS[kind]
    best = {}
    for sn in NOISE_LEVELS:
        noisy = make_noisy(images, sn)
        scores = {(s, r): mean_psnr(images, noisy, bilateral, sigma_s=s, sigma_r=r) for s in g["ss"] for r in g["sr"]}
        b = max(scores, key=scores.get)
        gs = {s: mean_psnr(images, noisy, gaussian, sigma_s=s) for s in g["g"]}
        gb = max(gs, key=gs.get)
        best[sn] = {"bilateral": list(b), "gaussian": gb}
        log(f"  [{kind}] noise {sn}: bilateral s={b[0]}, r={b[1]} ({scores[b]:.2f} dB) | Gaussian s={gb} ({gs[gb]:.2f} dB)")
    return best


def evaluate(quick):
    t0 = time.time()
    log = lambda msg: print(f"{msg}   [{time.time() - t0:.0f} s]", flush=True)
    limit = 4 if quick else None
    OUT.mkdir(exist_ok=True)

    params, rows = {}, []
    for kind, (tune_set, test_set) in DATA.items():
        tune_imgs = load_dataset(tune_set, limit=limit if quick else (8 if kind == "color" else None))
        test_imgs = load_dataset(test_set, limit=limit)
        log(f"tuning {kind} on {tune_set} ({len(tune_imgs)} images)")
        params[kind] = tune(kind, tune_imgs, log)

        log(f"testing {kind} on {test_set} ({len(test_imgs)} images)")
        for sn in NOISE_LEVELS:
            noisy = make_noisy(test_imgs, sn)
            (bs, br), gs = params[kind][sn]["bilateral"], params[kind][sn]["gaussian"]
            methods = {"noisy": lambda im: im,
                       f"Gaussian (s={gs})": lambda im: gaussian(im, gs),
                       f"bilateral (s={bs}, r={br})": lambda im: bilateral(im, bs, br)}
            for label, fn in methods.items():
                ps, ss, ts = [], [], []
                for (_, clean), n in zip(test_imgs, noisy):
                    t = time.perf_counter(); out = fn(n); ts.append(time.perf_counter() - t)
                    ps.append(psnr(clean, out)); ss.append(ssim(clean, out))
                rows.append([test_set, sn, label, np.mean(ps), np.mean(ss), np.mean(ts)])

    # ---- save everything
    (PARAMS / "best_params.json").write_text(json.dumps(params, indent=2))
    with open(OUT / "final_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "noise_sigma", "method", "psnr_db", "ssim", "seconds_per_image"])
        w.writerows([[r[0], r[1], r[2], f"{r[3]:.3f}", f"{r[4]:.4f}", f"{r[5]:.4f}"] for r in rows])
    summary_plot(rows)

    print(f"\n{'dataset':8s} {'noise':>5}  {'method':28s} {'PSNR':>6} {'SSIM':>7}")
    for r in rows:
        print(f"{r[0]:8s} {r[1]:>5}  {r[2]:28s} {r[3]:6.2f} {r[4]:7.4f}")
    print(f"\nsaved outputs/final_results.csv, outputs/final_summary.png, params/best_params.json"
          f"  (total {time.time() - t0:.0f} s{', QUICK run: numbers are not final' if quick else ''})")


def summary_plot(rows):
    import matplotlib
    matplotlib.use("Agg")                     # save to file, no window
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(NOISE_LEVELS)); wd = 0.13
    sets = [r for r in dict.fromkeys(r[0] for r in rows)]
    k = 0
    for ds in sets:
        for prefix in ("noisy", "Gaussian", "bilateral"):
            vals = [next(r for r in rows if r[0] == ds and r[1] == sn and r[2].startswith(prefix)) for sn in NOISE_LEVELS]
            for a, col in zip(ax, (3, 4)):
                a.bar(x + (k - 2.5) * wd, [v[col] for v in vals], wd, label=f"{ds} {prefix}")
            k += 1
    for a, yl in zip(ax, ("mean PSNR (dB)", "mean SSIM")):
        a.set_xticks(x, [f"noise {s}" for s in NOISE_LEVELS]); a.set_ylabel(yl); a.grid(alpha=.3, axis="y")
    ax[0].set_ylim(10, 33); ax[1].set_ylim(0, 1); ax[0].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / "final_summary.png", dpi=150)


# ---------------------------------------------------------------- denoise
def estimate_noise(img):
    """Rough noise level (0-255 scale) estimated from the image itself.

    Real photos come without a clean version and without a known sigma, so we
    estimate it (Immerkaer, 1996). The 3x3 kernel below is the difference of two
    Laplacians: it cancels flat areas and smooth gradients, so what is left is
    mostly noise. Averaging its absolute response over the image and scaling
    gives sigma. Edges and fine texture leak in a little, so on detailed photos
    it overestimates somewhat. For colour, each channel is estimated and averaged.
    """
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    chans = [img[:, :, c] for c in range(img.shape[2])] if img.ndim == 3 else [img]
    sigmas = []
    for ch in chans:
        resp = cv2.filter2D(ch, -1, kernel)[1:-1, 1:-1]          # skip the border row/column
        sigmas.append(np.sqrt(np.pi / 2) * np.abs(resp).mean() / 6)
    return float(np.mean(sigmas))


def params_for(kind, noise, passes=1):
    """Pick (sigma_s, sigma_r) for this noise level (and number of cascade passes).

    passes > 1: params/cascade_params.json (testbench step 10), tuned per pass count,
       nearest noise level; without it, the single-pass choice below with sigma_r halved
       (step 10 found the best 2-pass sigma_r is about half the 1-pass one).

    1. params/lut_params.json (testbench step 9a): parameters tuned at ~10 noise levels,
       linearly interpolated in between (np.interp; clamped at the ends).
    2. else params/best_params.json (step 6): the nearest of the tuned levels 15/25/50.
    3. else the step-6 rule of thumb.
    """
    if passes > 1:
        cpath = PARAMS / "cascade_params.json"
        if cpath.exists():
            table = json.loads(cpath.read_text())[kind]
            k = str(min(passes, max(int(p) for p in table)))
            nearest = min(table[k], key=lambda lev: abs(int(lev) - noise))
            s, r = table[k][nearest]
            return s, r, f"tuned for {k} passes at noise {nearest} (params/cascade_params.json)"
        s, r, why = params_for(kind, noise, 1)
        return s, round(r / 2, 1), f"single-pass choice with sigma_r halved for the cascade; run testbench step 10 to tune [{why}]"
    lut_path = PARAMS / "lut_params.json"
    if lut_path.exists():
        t = json.loads(lut_path.read_text())[kind]
        s = round(float(np.interp(noise, t["levels"], t["sigma_s"])), 2)
        r = round(float(np.interp(noise, t["levels"], t["sigma_r"])), 1)
        return s, r, f"LUT, interpolated between tuned levels {t['levels'][0]}-{t['levels'][-1]} (params/lut_params.json)"
    path = PARAMS / "best_params.json"
    if path.exists():
        table = json.loads(path.read_text())[kind]
        nearest = min(table, key=lambda k: abs(int(k) - noise))
        s, r = table[nearest]["bilateral"]
        return s, r, f"tuned params for noise {nearest} (params/best_params.json)"
    factor = 3.0 if kind == "gray" else 2.0
    return 1.5, round(factor * noise, 1), f"rule of thumb: sigma_r = {factor:g} x noise (run `evaluate` to tune)"


def load_image(path):
    """Read any image file as a float64 array on the 0-255 scale (RGB for colour)."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        sys.exit(f"could not read {path}")
    if raw.ndim == 3:
        img = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float64)   # drop alpha, BGR -> RGB
    else:
        img = raw.astype(np.float64)
    if raw.dtype == np.uint16:                # 16-bit image -> scale to 0-255
        img = img / 257.0
    return img


def load_pair(noisy_path, clean_path, method="nearest"):
    """Load the noisy image and its clean original, and check they line up.

    Different sizes with the same shape (e.g. 1008x567 vs 4032x2268, both 16:9) are
    fine: the bigger one is shrunk to the smaller one's size. Different shapes are not,
    because then pixels can't be matched one to one.
    """
    noisy, clean = load_image(noisy_path), load_image(clean_path)
    if noisy.ndim != clean.ndim:              # one colour, one grey: compare in grey
        to_gray = lambda im: cv2.cvtColor(im.astype(np.float32), cv2.COLOR_RGB2GRAY).astype(np.float64) if im.ndim == 3 else im
        noisy, clean = to_gray(noisy), to_gray(clean)
        print("note: one image is colour and one is grey, so both are compared in grey")
    (nh, nw), (ch, cw) = noisy.shape[:2], clean.shape[:2]
    if (nh, nw) != (ch, cw):
        if abs(nw / nh - cw / ch) > 0.01 * (cw / ch):
            sys.exit(f"size mismatch: noisy is {nw}x{nh}, clean is {cw}x{ch}, and the shapes differ "
                     f"(aspect {nw / nh:.3f} vs {cw / ch:.3f}).\n"
                     "The images must show the same view: same crop, any size. Export the grained copy without cropping.")
        if nw * nh < cw * ch:
            clean = resize(clean, (nw, nh), method)
            print(f"note: clean is {cw}x{ch} and noisy is {nw}x{nh}; clean shrunk to {nw}x{nh} ({method}) to match")
        else:
            noisy = resize(noisy, (cw, ch), method)
            print(f"note: noisy is {nw}x{nh} and clean is {cw}x{ch}; noisy shrunk to {cw}x{ch} ({method}) to match")
    return noisy, clean


def true_noise(noisy, clean):
    """With the clean original we can measure the noise exactly: it is just noisy - clean."""
    diff = noisy - clean
    return float(diff.std()), float(diff.mean())   # std = noise level; mean = brightness shift (should be ~0)


def noise_level(path, clean_path):
    """`noise` command: print the estimated noise level (and the true one if a clean image is given)."""
    if clean_path:
        img, clean = load_pair(path, clean_path)
    else:
        img = load_image(path)
    kind = "colour" if img.ndim == 3 else "grey"
    est = estimate_noise(img)
    print(f"{kind} image {img.shape[1]}x{img.shape[0]}")
    print(f"estimated noise level (from the image alone): {est:.1f}  (0-255 scale)")
    if img.ndim == 3:
        per = [estimate_noise(img[:, :, c]) for c in range(3)]
        print(f"  per channel R/G/B: {per[0]:.1f} / {per[1]:.1f} / {per[2]:.1f}")
    if clean_path:
        sd, mean = true_noise(img, clean)
        print(f"true noise level (std of noisy - clean):     {sd:.1f}")
        print(f"brightness shift (mean of noisy - clean):     {mean:+.1f}")
        if abs(mean) > 2:
            print("  warning: the grained copy is brighter/darker overall, so the tool changed more than just adding noise")
        print(f"estimate / true = {est / sd:.2f}  (1.00 = perfect; <1 often means the grain is blotchy, not per-pixel)")


PRECISION = {64: np.float64, 32: np.float32, 16: np.float16}
PRECISION_IN_USE = [np.float64]               # set by denoise(); the report's Gaussian baseline uses it too


def resize(img, size, method):
    """Resize to size=(W, H). A 0 in W or H keeps the aspect ratio.

    nearest: keeps every kept pixel exactly as it was, so the noise level stays the same.
    area   : averages blocks of pixels (the "proper" downscale), but that averages the
             noise away too: shrinking 8x makes noise about 8x weaker.
    """
    h, w = img.shape[:2]
    W, H = size
    if W == 0 and H == 0:
        return img
    if W == 0:
        W = round(w * H / h)
    if H == 0:
        H = round(h * W / w)
    interp = cv2.INTER_NEAREST if method == "nearest" else cv2.INTER_AREA
    return cv2.resize(img, (W, H), interpolation=interp)


def denoise(path, noise, sigma_s, sigma_r, out_path, clean_path=None,
            size=None, resize_method="nearest", precision=64, passes=1):
    if clean_path:
        img, clean = load_pair(path, clean_path, resize_method)
    else:
        img, clean = load_image(path), None
    kind = "color" if img.ndim == 3 else "gray"

    # ---- optional resize (same operation on noisy and clean, so they still line up)
    orig_w, orig_h = img.shape[1], img.shape[0]
    if size:
        img = resize(img, size, resize_method)
        clean = resize(clean, size, resize_method) if clean is not None else None
        print(f"resized {orig_w}x{orig_h} -> {img.shape[1]}x{img.shape[0]} ({resize_method})")
        if abs(img.shape[1] / img.shape[0] - orig_w / orig_h) > 0.01:
            print("  note: the aspect ratio changed, so the image is stretched (use 0 for W or H to keep it)")

    # ---- precision: round the noisy AND the clean image to the same number format,
    #      so the PSNR/SSIM comparison is apples to apples
    dt = PRECISION[precision]
    PRECISION_IN_USE[0] = dt
    img = img.astype(dt)
    if clean is not None:
        clean = clean.astype(dt).astype(np.float64)    # metrics are computed on the rounded values
    if precision == 16:
        print("note: float16 is SLOWER on a CPU (no native float16 maths) and less accurate; float32 is the fast option")

    est = None
    if sigma_s is None or sigma_r is None:
        if noise is None:
            noise = est = estimate_noise(img.astype(np.float64))
            print(f"estimated noise level: {noise:.1f} (0-255 scale)")
        s, r, why = params_for(kind, noise, passes)
        sigma_s = sigma_s if sigma_s is not None else s
        sigma_r = sigma_r if sigma_r is not None else r
        print(f"using sigma_s={sigma_s}, sigma_r={sigma_r:g}  [{why}]")
    else:
        why = "given on the command line"

    t = time.perf_counter()
    out = img
    for _ in range(passes):                   # cascade: each pass filters the previous pass's output
        out = bilateral(out, sigma_s, sigma_r)
    out = np.clip(out, 0, 255).astype(np.float64)
    secs = time.perf_counter() - t
    print(f"{kind} image {img.shape[1]}x{img.shape[0]} denoised in {secs:.2f} s ({passes} pass{'es' if passes > 1 else ''})")

    # ---- save: outputs/testrunResults/<name>_denoised.<ext>, never overwriting an earlier run
    stem, ext = Path(path).stem, Path(path).suffix.lower() or ".png"
    if out_path:
        out_path, run = Path(out_path), 1
    else:
        out_path, run = next_free(RUNS / f"{stem}_denoised{ext}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(out_path, out)
    print("saved", out_path)
    tag = "" if run == 1 else f" ({run})"
    saved_resized = []
    if size:                                  # keep the resized inputs too, so the run can be inspected later
        dims = f"{img.shape[1]}x{img.shape[0]}"
        saved_resized.append(out_path.with_name(f"{stem}_noisy_{dims}{tag}{ext}"))
        save_image(saved_resized[-1], img.astype(np.float64))
        if clean is not None:
            saved_resized.append(out_path.with_name(f"{Path(clean_path).stem}_clean_{dims}{tag}{Path(clean_path).suffix.lower() or '.png'}"))
            save_image(saved_resized[-1], clean)
        for p_ in saved_resized:
            print("saved", p_)

    # ---- report: one file per image in outputs/reports/, each run appended at the end
    header = [f"===== run {run}  |  {time.strftime('%Y-%m-%d %H:%M:%S')} =====",
              f"  noisy image : {path}",
              f"  output      : {out_path}",
              f"  size        : " + (f"{orig_w}x{orig_h} resized to {img.shape[1]}x{img.shape[0]} ({resize_method})" if size
                                     else f"{img.shape[1]}x{img.shape[0]}") + f" ({'colour' if kind == 'color' else 'grey'})",
              f"  passes      : {passes}" + (" (cascade: the filter is applied to its own output)" if passes > 1 else ""),
              f"  precision   : float{precision}" + (" (clean image rounded to the same precision for the comparison)" if clean_path else "")]
    header += [f"  resized copy: {p_}" for p_ in saved_resized]
    if clean_path:
        fig_path = REPORTS / f"{stem}_compare{tag}.png"
        body = report(clean_path, img.astype(np.float64), clean, out, kind, noise, est, sigma_s, sigma_r, why, secs, fig_path, passes)
    else:
        body = ["", f"  estimated noise level : {est:.1f}" if est is not None else f"  noise level given     : {noise:g}" if noise is not None else "",
                f"  parameters            : sigma_s={sigma_s}, sigma_r={sigma_r:g}  [{why}]   ({secs:.1f} s)",
                "  (no --clean image given, so no PSNR/SSIM)"]
    text = "\n".join(header + body)
    print("\n" + text)
    REPORTS.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS / f"{stem}_report.txt"
    with open(report_path, "a") as f:
        f.write(text + "\n\n")
    print(f"\nreport appended to {report_path}" + (f"\nfigure saved to {fig_path}" if clean_path else ""))


def next_free(path):
    """photo_denoised.png -> photo_denoised (2).png -> (3) ... : first name not taken yet, and its run number."""
    run, candidate = 1, path
    while candidate.exists():
        run += 1
        candidate = path.with_name(f"{path.stem} ({run}){path.suffix}")
    return candidate, run


def save_image(path, img):
    img = np.clip(img, 0, 255).round().astype(np.uint8)
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if Path(path).suffix.lower() in (".jpg", ".jpeg") else []
    if not cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img, params):
        sys.exit(f"could not save {path} (unsupported extension? use -o name.png)")


def report(clean_path, noisy, clean, out, kind, noise, est, s, r, why, secs, fig_path, passes=1):
    """Compare noisy, Gaussian blur and bilateral against the clean image; returns the report lines, saves the figure."""
    gs = gaussian_sigma_for(kind, noise if noise is not None else true_noise(noisy, clean)[0])
    blur = np.clip(gaussian(noisy.astype(PRECISION_IN_USE[0]), gs), 0, 255).astype(np.float64)
    sd, mean = true_noise(noisy, clean)
    rows = [("noisy input", noisy), (f"Gaussian blur (s={gs})", blur), (f"bilateral (s={s}, r={r:g})" + (f" x{passes}" if passes > 1 else ""), out)]
    scores = [(name, psnr(clean, im), ssim(clean, im)) for name, im in rows]

    lines = [f"  clean image : {clean_path}",
             f"  figure      : {fig_path}",
             "",
             "Noise",
             f"  true level (std of noisy - clean) : {sd:.1f}",
             f"  brightness shift (mean)           : {mean:+.1f}"
             + ("   <- not ~0: the grain tool also changed brightness, which lowers every PSNR below" if abs(mean) > 2 else ""),
             (f"  estimated from noisy image alone  : {est:.1f}" if est is not None else f"  level used for parameters         : {noise:g}" if noise is not None else ""),
             (f"  -> the estimate is off from the true level (blotchy grain fools the estimator).\n"
              f"     Try again with --noise {sd:.0f} to see the result with the right parameters."
              if est is not None and abs(est - sd) > 0.3 * sd else None),
             "",
             f"Parameters: sigma_s={s}, sigma_r={r:g}  [{why}]   ({secs:.1f} s)",
             "",
             f"  {'method':28s} {'PSNR (dB)':>10} {'SSIM':>8}",
             *[f"  {n:28s} {p:10.2f} {q:8.4f}" for n, p, q in scores],
             "",
             f"  bilateral vs noisy input  : {scores[2][1] - scores[0][1]:+.2f} dB, SSIM {scores[2][2] - scores[0][2]:+.4f}",
             f"  bilateral vs Gaussian blur: {scores[2][1] - scores[1][1]:+.2f} dB, SSIM {scores[2][2] - scores[1][2]:+.4f}"]
    REPORTS.mkdir(parents=True, exist_ok=True)
    compare_figure(clean, noisy, out, scores, fig_path)
    return [l for l in lines if l is not None]


def gaussian_sigma_for(kind, noise):
    """Tuned Gaussian sigma_s for the nearest noise level (only used as a baseline in the report)."""
    path = PARAMS / "best_params.json"
    if path.exists():
        table = json.loads(path.read_text())[kind]
        return table[min(table, key=lambda k: abs(int(k) - noise))]["gaussian"]
    return 1.0


def compare_figure(clean, noisy, out, scores, path):
    """Top row: clean | noisy | bilateral. Bottom row: zoom on the centre, where the difference is visible."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h, w = clean.shape[:2]
    c = min(h, w) // 4                       # zoom window: a quarter of the short side
    zoom = lambda im: im[h // 2 - c // 2: h // 2 + c // 2, w // 2 - c // 2: w // 2 + c // 2]
    titles = ["clean (your original)",
              f"noisy: {scores[0][1]:.2f} dB, SSIM {scores[0][2]:.3f}",
              f"bilateral: {scores[2][1]:.2f} dB, SSIM {scores[2][2]:.3f}"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 10))
    for j, (im, t) in enumerate(zip((clean, noisy, out), titles)):
        for i, view in enumerate((im, zoom(im))):
            ax[i, j].imshow(np.clip(view, 0, 255).astype(np.uint8), cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=255)
            ax[i, j].set_title(t if i == 0 else "centre zoom"); ax[i, j].axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


# ---------------------------------------------------------------- command line
def main():
    ap = argparse.ArgumentParser(description="Bilateral-filter denoising: evaluation and denoising tool.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("evaluate", help="tune on Set12/McMaster, test on BSD68/Kodak24")
    ev.add_argument("--quick", action="store_true", help="4 images per set, for a quicker check")
    dn = sub.add_parser("denoise", help="denoise one image file")
    dn.add_argument("image")
    dn.add_argument("--noise", type=float, help="noise level (0-255); estimated if omitted")
    dn.add_argument("--sigma-s", type=float, help="spatial sigma in pixels (overrides tuned value)")
    dn.add_argument("--sigma-r", type=float, help="range sigma in grey levels (overrides tuned value)")
    dn.add_argument("-o", "--output", help="output file (default: outputs/testrunResults/<name>_denoised.<ext>, numbered, never overwritten)")
    dn.add_argument("--clean", help="the clean original; adds a PSNR/SSIM report and a comparison figure")
    dn.add_argument("--resize", nargs=2, type=int, metavar=("W", "H"),
                    help="resize noisy (and clean) to W x H before denoising, e.g. --resize 500 500; 0 keeps the aspect ratio")
    dn.add_argument("--resize-method", choices=["nearest", "area"], default="nearest",
                    help="nearest (default) keeps the noise level; area averages pixels, which also removes noise")
    dn.add_argument("--precision", type=int, choices=[64, 32, 16], default=64,
                    help="float bits for the filter: 64 (default), 32 (~1.5x faster, same result to 0.001), 16 (slower on CPU)")
    dn.add_argument("--passes", type=int, default=1,
                    help="cascade: apply the bilateral filter this many times, each on the previous output (default 1)")
    nl = sub.add_parser("noise", help="measure the noise level of an image")
    nl.add_argument("image")
    nl.add_argument("--clean", help="the clean original; also gives the true noise level")
    a = ap.parse_args()
    if a.cmd == "evaluate":
        evaluate(a.quick)
    elif a.cmd == "noise":
        noise_level(a.image, a.clean)
    else:
        denoise(a.image, a.noise, a.sigma_s, a.sigma_r, a.output, a.clean, a.resize, a.resize_method, a.precision, a.passes)


if __name__ == "__main__":
    main()
