"""Step 13 — speed vs quality of the fast bilateral implementations (scripts/fast_bilateral.py).

1. Exactness: every exact method against the reference (max difference in grey levels).
2. Quality: the approximations change the filter, so their parameters are re-tuned
   the step-6 way (tune on Set12 / McMaster-8, test on BSD68 / Kodak24, AWGN 15/25/50,
   seeds 1000 + i). The exact methods use the step-6 parameters (outputs/best_params.json).
3. Speed: time per frame on a 1080p and a 4K colour frame (the 3DGS use case).

Run from Denoising/:   python notebooks/step13_fast_bilateral.py [--quick]
Writes results/step13_fast_bilateral_results.csv, results/step13_timing.csv,
       params/fast_bilateral_params.json, results/step13_speed_vs_psnr.png
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import fast_bilateral as fb                                       # noqa: E402
from data import load_dataset                                    # noqa: E402
from metrics import psnr, ssim                                   # noqa: E402
from noise import add_gaussian_noise                             # noqa: E402

OUT = ROOT / "results"
PARAMS = ROOT / "params"
LEVELS = [15, 25, 50]
DATA = {"gray": ("set12", "bsd68"), "color": ("mcmaster", "kodak24")}
SS = {"gray": [0.75, 1, 1.5, 2, 3], "color": [1, 1.5, 2, 3]}
SRF = [0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8]          # sigma_r as a multiple of the noise sigma

# name -> (function, extra fixed kwargs, tuned?)
METHODS = {
    "reference":         (lambda im, s, r: fb.bilateral(im, s, r, "reference"), False),
    "numpy_opt":         (lambda im, s, r: fb.bilateral_numpy_opt(im, s, r), False),
    "numba":             (lambda im, s, r: fb.bilateral_numba(im, s, r), False),
    "numba_lut":         (lambda im, s, r: fb.bilateral_numba(im, s, r, lut=True), False),
    "numba_lut round":   (lambda im, s, r: fb.bilateral_numba(im, s, r, lut=True, round_window=True), True),
    "sparse":            (lambda im, s, r: fb.bilateral_sparse(im, s, r), True),
    "separable":         (None, True),                   # has a third parameter, tuned below
    "piecewise (step 1)": (lambda im, s, r: fb.bilateral_piecewise(im, s, r, step=1.0), True),
}


def noisy_set(images, sn):
    return [add_gaussian_noise(img, sn, seed=1000 + i) for i, (_, img) in enumerate(images)]


def mean_psnr(clean, noisy, fn):
    return float(np.mean([psnr(c, fn(n)) for c, n in zip(clean, noisy)]))


def tune(name, kind, clean, noisy, sn):
    if name == "separable":
        best = (-1, None)
        for s in SS[kind]:
            for f in SRF:
                for f2 in (0.5, 0.75, 1.0):
                    r, r2 = f * sn, f * f2 * sn
                    p = mean_psnr(clean, noisy, lambda im: fb.bilateral_separable(im, s, r, sigma_r2=r2))
                    if p > best[0]:
                        best = (p, [s, r, r2])
        return best
    fn = METHODS[name][0]
    best = (-1, None)
    for s in SS[kind]:
        for f in SRF:
            p = mean_psnr(clean, noisy, lambda im: fn(im, s, f * sn))
            if p > best[0]:
                best = (p, [s, f * sn])
    return best


def apply(name, im, prm):
    if name == "separable":
        return fb.bilateral_separable(im, prm[0], prm[1], sigma_r2=prm[2])
    return METHODS[name][0](im, *prm)


def timing(params, log):
    """Time every method on noisy 1080p / 4K colour frames, with its sigma-25 colour parameters."""
    rows = []
    src = load_dataset("kodak24")[22][1]
    for label, (W, H) in {"1080p": (1920, 1080), "4K": (3840, 2160)}.items():
        img = add_gaussian_noise(cv2.resize(src, (W, H), interpolation=cv2.INTER_CUBIC), 25, 0)
        for name in METHODS:
            prm = params["color"]["25"][name]
            reps = 1 if name in ("reference",) else 3
            ts = []
            for _ in range(reps):
                t = time.perf_counter(); apply(name, img, prm); ts.append(time.perf_counter() - t)
            rows.append([label, name, min(ts)])
        f32 = img.astype(np.float32)
        s, r = params["color"]["25"]["reference"]
        ts = []
        for _ in range(5):
            t = time.perf_counter(); cv2.bilateralFilter(f32, 2 * int(np.ceil(2 * s)) + 1, r, s); ts.append(time.perf_counter() - t)
        rows.append([label, "OpenCV (reference only)", min(ts)])
        for rr in rows[-len(METHODS) - 1:]:
            log(f"   {label:5s} {rr[1]:24s} {rr[2] * 1000:8.0f} ms")
    return rows


def plot(results, times):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t1080 = {n: t for lab, n, t in times if lab == "1080p"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, ds in zip(axes, ("bsd68", "kodak24")):
        for i, name in enumerate(METHODS):
            ps = [r[3] for r in results if r[0] == ds and r[2] == name]
            if not ps:
                continue
            ax.scatter(t1080[name] * 1000, np.mean(ps), s=60, color=f"C{i}", label=name, zorder=3)
        ax.set_xscale("log"); ax.set_xlabel("ms per 1080p colour frame (log)")
        ax.set_ylabel("mean PSNR over noise 15/25/50 (dB)"); ax.set_title(ds); ax.grid(alpha=.3, which="both")
    axes[0].legend(fontsize=8)
    fig.suptitle("Step 13: bilateral speed vs quality (up-left is better)")
    fig.tight_layout(); fig.savefig(OUT / "step13_speed_vs_psnr.png", dpi=120)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    quick = ap.parse_args().quick
    t0 = time.time()
    log = lambda m: print(f"{m}   [{time.time() - t0:.0f} s]", flush=True)
    fb.warmup()
    base = json.loads((PARAMS / "best_params.json").read_text())

    # ---- 1. exactness
    img = load_dataset("kodak24", limit=1)[0][1]
    n = add_gaussian_noise(img, 25, 0)
    ref = fb.bilateral(n, 1.5, 50, "reference")
    for name in ("numpy_opt", "numba", "numba_lut"):
        log(f"exactness {name:10s} max |diff| vs reference = {np.abs(METHODS[name][0](n, 1.5, 50) - ref).max():.5f} grey levels")

    # ---- 2. tune + test
    params, results = {}, []
    for kind, (tune_set, test_set) in DATA.items():
        tune_imgs = load_dataset(tune_set, limit=3 if quick else (8 if kind == "color" else None))
        test_imgs = load_dataset(test_set, limit=4 if quick else None)
        params[kind] = {}
        for sn in LEVELS:
            tn = noisy_set(tune_imgs, sn); tc = [c for _, c in tune_imgs]
            params[kind][str(sn)] = {}
            for name, (_, tuned) in METHODS.items():
                if tuned:
                    p, prm = tune(name, kind, tc, tn, sn)
                    log(f"[{kind}] sigma {sn} {name:20s} tuned {[round(v, 2) for v in prm]} ({p:.2f} dB on {tune_set})")
                else:
                    prm = list(base[kind][str(sn)]["bilateral"])
                params[kind][str(sn)][name] = prm
            xn = noisy_set(test_imgs, sn)
            for name in METHODS:
                prm = params[kind][str(sn)][name]
                outs = [apply(name, im, prm) for im in xn]
                ps = np.mean([psnr(c, o) for (_, c), o in zip(test_imgs, outs)])
                ss = np.mean([ssim(c, o) for (_, c), o in zip(test_imgs, outs)])
                results.append([test_set, sn, name, ps, ss, prm])
                log(f"   {test_set:8s} {sn:2d} {name:20s} PSNR {ps:6.2f}  SSIM {ss:.4f}")

    # ---- 3. speed
    times = timing(params, log)

    sfx = "_QUICK" if quick else ""
    (PARAMS / f"fast_bilateral_params{sfx}.json").write_text(json.dumps(params, indent=2))
    with open(OUT / f"step13_fast_bilateral_results{sfx}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "noise_sigma", "method", "psnr_db", "ssim", "params"])
        w.writerows([[r[0], r[1], r[2], f"{r[3]:.3f}", f"{r[4]:.4f}", json.dumps([round(v, 3) for v in r[5]])] for r in results])
    with open(OUT / f"step13_timing{sfx}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "method", "seconds"])
        w.writerows([[a, b, f"{c:.4f}"] for a, b, c in times])
    if not quick:
        plot(results, times)
    log("done")


if __name__ == "__main__":
    main()
