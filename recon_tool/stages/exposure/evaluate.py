"""
Compare the exposure stage against a normal-light reference ("golden") video of the same scene.

The reference is a separate recording, so frames are not pixel-aligned. Two kinds of comparison:
 1. Alignment-free (whole sequence vs whole reference video)
    - bright_err   : mean |log mu_frame - log mu_reference|         (0 = exactly the reference brightness)
    - contrast_err : |mean std L* - std L*_reference|               (lower = closer contrast)
    - tone_dist    : Wasserstein-1 distance of the average L* histograms (lower = closer tones)
    - colour_err   : distance of mean a*, b* to the reference       (lower = closer colour cast)
    - flicker      : std of log brightness across frames            (lower = steadier for 3DGS)
 2. Matched views: frames are matched to the most similar reference frame with SIFT on a contrast-equalised
    copy of the stage INPUT (so no method is favoured), aligned by a homography, and PSNR / SSIM are
    computed on the overlap. The same alignment is used for the input and the corrected frame.

Usage:
    python -m recon_tool.stages.exposure.evaluate --name <experiment> --reference <normal-light frames>
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .exposure_utils import list_images
from .pipeline import STAGE_DIRS, resolve_input_stage


MIN_INLIERS = 25
ROOT = Path(__file__).resolve().parents[3]

sift = cv2.SIFT_create(4000)
flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))


def load(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def geo_mu(img):
    y = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)[..., 0]
    return float(np.exp(np.log(np.clip(y, 0.02, 1)).mean()))


def seq_stats(imgs):
    hist = np.zeros(101)
    ab, mus, con = [], [], []
    for im in imgs:
        lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)
        hist += np.histogram(lab[..., 0], bins=101, range=(0, 101))[0] / lab[..., 0].size
        ab.append([lab[..., 1].mean(), lab[..., 2].mean()])
        mus.append(geo_mu(im))
        con.append(lab[..., 0].std())
    return hist / len(imgs), np.mean(ab, 0), np.array(mus), float(np.mean(con))


def eq_gray(img):
    g = (cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) * 255).astype(np.uint8)
    return cv2.createCLAHE(3.0, (8, 8)).apply(cv2.equalizeHist(g))


def align(img, ref_feats):
    kp, des = sift.detectAndCompute(eq_gray(img), None)
    if des is None or len(kp) < 10:
        return None
    best = None
    for j, (rkp, rdes) in enumerate(ref_feats):
        if rdes is None or len(rkp) < 10:
            continue
        pairs = (p for p in flann.knnMatch(des, rdes, k=2) if len(p) == 2)
        m = [a for a, b in pairs if a.distance < 0.7 * b.distance]
        if len(m) < MIN_INLIERS:
            continue
        H, mask = cv2.findHomography(
            np.float32([kp[a.queryIdx].pt for a in m]),
            np.float32([rkp[a.trainIdx].pt for a in m]),
            cv2.RANSAC, 5.0,
        )
        if H is not None and mask.sum() >= MIN_INLIERS and (best is None or mask.sum() > best[2]):
            best = (j, H, int(mask.sum()))
    return best


def scores(img, ref, H):
    h, w = ref.shape[:2]
    warped = cv2.warpPerspective(img, H, (w, h))
    valid = cv2.warpPerspective(np.ones(img.shape[:2], np.float32), H, (w, h)) > 0.99
    valid = cv2.erode(valid.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    if valid.mean() < 0.2:
        return None
    mse = float(np.mean((warped[valid] - ref[valid]) ** 2))
    _, smap = structural_similarity(warped, ref, channel_axis=2, data_range=1.0, full=True)
    return 10 * np.log10(1 / max(mse, 1e-12)), float(smap.mean(2)[valid].mean())


def evaluate_branch(run_dir, branch, reference, ref_feats, ref_stats, *, input_stage="auto", every=4):
    output = run_dir / branch / "03_exposure" / "images"
    if input_stage == "auto":                       # the stage the exposure run actually read
        info = output.parent / "metrics.json"
        if info.is_file():
            input_stage = json.loads(info.read_text(encoding="utf-8"))["input_stage"]
        else:
            input_stage = resolve_input_stage(run_dir, branch, "auto")
    source = run_dir / branch / STAGE_DIRS[input_stage] / "images"
    names = [p.relative_to(output) for p in list_images(output)]
    seqs = {"input": [load(source / n) for n in names], "exposure": [load(output / n) for n in names]}
    rhist, rab, rmus, rcon = ref_stats
    mu_ref = float(np.median(rmus))

    result = {"branch": branch, "n_frames": len(names)}
    for key, imgs in seqs.items():
        h, ab, mus, con = seq_stats(imgs)
        result[key] = {
            "bright_err": float(np.mean(np.abs(np.log(mus) - np.log(mu_ref)))),
            "contrast_err": float(abs(con - rcon)),
            "tone_dist": float(np.abs(np.cumsum(h) - np.cumsum(rhist)).sum()),
            "colour_err": float(np.linalg.norm(ab - rab)),
            "flicker": float(np.std(np.log(mus))),
            "psnr": [], "ssim": [],
        }
    for i in range(0, len(names), every):
        a = align(seqs["input"][i], ref_feats)
        if a is None:
            continue
        sc = {k: scores(seqs[k][i], reference[a[0]], a[1]) for k in seqs}
        if any(v is None for v in sc.values()):
            continue
        for k, (p, s) in sc.items():
            result[k]["psnr"].append(p)
            result[k]["ssim"].append(s)
    result["n_matched"] = len(result["input"]["psnr"])
    for k in seqs:
        for m in ("psnr", "ssim"):
            v = result[k].pop(m)
            result[k][m] = float(np.mean(v)) if v else None
    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate the exposure stage against a normal-light reference")
    parser.add_argument("--name", required=True, help="experiment name under runs/")
    parser.add_argument("--reference", type=Path, required=True, help="folder of normal-light reference frames")
    parser.add_argument("--branch", choices=["both", "ml", "traditional"], default="both")
    parser.add_argument("--input-stage", choices=["auto", *STAGE_DIRS], default="auto")
    parser.add_argument("--every", type=int, default=4, help="match every n-th frame to the reference")
    args = parser.parse_args()

    run_dir = ROOT / "runs" / args.name
    reference = [load(p) for p in list_images(args.reference)]
    ref_feats = [sift.detectAndCompute(eq_gray(f), None) for f in reference]
    ref_stats = seq_stats(reference)

    branches = ["ml", "traditional"] if args.branch == "both" else [args.branch]
    results = {
        b: evaluate_branch(run_dir, b, reference, ref_feats, ref_stats,
                           input_stage=args.input_stage, every=args.every)
        for b in branches
    }
    (run_dir / "exposure_eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
