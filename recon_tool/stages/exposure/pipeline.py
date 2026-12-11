
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from . import postprocess
from .adaptive_gamma import adaptive_gamma_improved
from .exposure_utils import (
    BRIGHTNESS_ITERS, FIXED_MU, frame_stats, list_images, load_rgb,
    luminance, match_brightness, save_rgb,
)


STAGE_DIRS = {
    "deblur": "01_deblur",
    "denoise": "02_denoise",
}

# ML branch -> our retrained Zero-DCE, traditional branch -> improved adaptive gamma
BRANCHES = {
    "ml": "zero_dce",
    "traditional": "adaptive_gamma",
}


def resolve_input_stage(run_dir, branch, input_stage):
    """'auto' -> 02_denoise if the denoise stage has run for this branch, otherwise 01_deblur."""
    if input_stage != "auto":
        return input_stage
    denoised = run_dir / branch / STAGE_DIRS["denoise"] / "images"
    if denoised.is_dir() and list_images(denoised):
        return "denoise"
    return "deblur"


def sequence_targets_from_stats(stats, target="median", reference=None, fixed_mu=FIXED_MU):
    """Same as exposure_utils.sequence_targets, from precomputed (mu, s) per frame."""
    st = np.asarray(stats, dtype=np.float64)
    if target == "median":
        return float(np.median(st[:, 0])), float(np.median(st[:, 1]))
    if target == "fixed":
        return float(fixed_mu), float(np.median(st[:, 1]))
    if target == "reference":
        if reference is None:
            raise ValueError("target='reference' needs --reference images")
        rs = np.array([frame_stats(luminance(f)) for f in reference])
        return float(np.median(rs[:, 0])), float(np.median(rs[:, 1]))
    raise ValueError(f"Unknown target: {target}")


def flicker(mus):
    """Brightness flicker of a sequence: std of log brightness (same as exposure_utils.consistency)."""
    return float(np.std(np.log(np.asarray(mus, dtype=np.float64))))


def to_bgr8(img_rgb):
    return cv2.cvtColor((np.clip(img_rgb, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)


def to_rgb(bgr8):
    return cv2.cvtColor(bgr8, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def run_branch(
    run_dir,
    branch,
    *,
    input_stage="auto",
    target="auto",
    reference_dir=None,
    fixed_mu=FIXED_MU,
    weights=None,
    post_denoise=(0, 0),
    tone_match=False,
    colour_strength=0.6,
    exposure_scale=1.0,
    brightness_iters=BRIGHTNESS_ITERS,
    limit=0,
    overwrite=False,
):
    if branch not in BRANCHES:
        raise ValueError(f"Invalid branch: {branch}")
    if input_stage != "auto" and input_stage not in STAGE_DIRS:
        raise ValueError(f"Invalid input stage: {input_stage}")
    if exposure_scale <= 0:
        raise ValueError("exposure_scale must be positive")
    if brightness_iters < 1:
        raise ValueError("brightness_iters must be >= 1")

    run_dir = Path(run_dir).resolve()
    input_stage = resolve_input_stage(run_dir, branch, input_stage)
    source = run_dir / branch / STAGE_DIRS[input_stage] / "images"
    output = run_dir / branch / "03_exposure"
    images_out = output / "images"

    if not source.is_dir():
        raise FileNotFoundError(
            f"Input images missing: {source}\n"
            f"Run the earlier stages first (deblur writes {branch}/01_deblur/images)."
        )

    images = list_images(source)
    if limit > 0:
        images = images[:limit]
    if not images:
        raise RuntimeError(f"No images to correct in {source}")

    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"{output} already contains data. "
                "Use --overwrite to rerun this branch."
            )
        shutil.rmtree(output)
    images_out.mkdir(parents=True, exist_ok=True)

    # Shared target brightness mu* (and contrast s*) for the whole sequence.
    reference = None
    if reference_dir is not None:
        reference_paths = list_images(reference_dir)
        if not reference_paths:
            raise RuntimeError(f"No reference images in {reference_dir}")
        reference = [load_rgb(p) for p in reference_paths]
    if target == "auto":
        target = "reference" if reference is not None else "median"
    if tone_match and reference is None:
        raise ValueError("tone_match needs --reference")

    # Pass 1: per-frame brightness / contrast only, so long videos never sit in memory at once.
    stats_in = [frame_stats(luminance(load_rgb(p))) for p in images]
    mu_star, s_star = sequence_targets_from_stats(stats_in, target, reference, fixed_mu)

    method = BRANCHES[branch]
    print(
        f"\nExposure branch: {branch} ({method})\n"
        f"Source: {source}\n"
        f"Images: {len(images)} | target={target} "
        f"mu*={mu_star:.3f} s*={s_star:.3f}",
        flush=True,
    )

    if method == "zero_dce":
        from .zero_dce import enhance, load_model     # torch only needed for the ML branch
        net = load_model(weights)
        print(f"Zero-DCE on {next(net.parameters()).device}", flush=True)

        def correct(img):
            return match_brightness(enhance(net, img), mu_star, brightness_iters), {}
    else:
        def correct(img):
            return adaptive_gamma_improved(img, mu_star, s_star, brightness_iters)

    # Optional clean-up, identical for every frame of the sequence.
    post = {
        "denoise": list(post_denoise),
        "tone_match": tone_match,
        "colour_strength": colour_strength if tone_match else None,
        "exposure_scale": exposure_scale,
    }
    use_post = any(post_denoise) or tone_match or exposure_scale != 1.0

    def finish(bgr):
        if exposure_scale != 1.0:
            bgr = postprocess.scale_exposure(bgr, exposure_scale)
        return to_rgb(bgr)

    # Pass 2: correct each frame. Tone matching needs the whole corrected sequence,
    # so only then are the (uint8) frames kept until the end.
    pending = []
    rows = []
    mus_out = []

    def write(path, after, p):
        relative = path.relative_to(source)
        save_rgb(images_out / relative, after)
        mu_out, s_out = frame_stats(luminance(after))
        mus_out.append(mu_out)
        mu_in, s_in = stats_in[len(rows)]
        row = {
            "image": relative.as_posix(),
            "method": method,
            "brightness_in": mu_in,
            "brightness_out": mu_out,
            "contrast_in": s_in,
            "contrast_out": s_out,
            "brightness_error": abs(np.log(mu_out) - np.log(mu_star)),
        }
        row.update({f"gamma_{k}": v for k, v in p.items()})
        rows.append(row)

    for i, path in enumerate(images, 1):
        after, p = correct(load_rgb(path))
        if use_post:
            bgr = to_bgr8(after)
            if any(post_denoise):
                bgr = postprocess.denoise(bgr, *post_denoise)
            if tone_match:
                pending.append((path, bgr, p))
                continue
            after = finish(bgr)
        write(path, after, p)
        if i % 25 == 0 or i == len(images):
            print(f"  {i}/{len(images)}", flush=True)

    if pending:
        matched = postprocess.tone_match(
            [b for _, b, _ in pending], [to_bgr8(r) for r in reference], colour_strength
        )
        for (path, _, p), bgr in zip(pending, matched):
            write(path, finish(bgr), p)

    csv_path = output / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    result = {
        "branch": branch,
        "method": method,
        "input_stage": input_stage,
        "image_count": len(rows),
        "target": target,
        "reference": str(reference_dir) if reference_dir else None,
        "mu_star": mu_star,
        "s_star": s_star,
        "brightness_iters": brightness_iters,
        "flicker_in": flicker([s[0] for s in stats_in]),
        "flicker_out": flicker(mus_out),
        "mean_brightness_in": float(np.mean([r["brightness_in"] for r in rows])),
        "mean_brightness_out": float(np.mean([r["brightness_out"] for r in rows])),
        "mean_brightness_error": float(np.mean([r["brightness_error"] for r in rows])),
        "postprocess": post,
        "output": str(images_out),
        "metrics": str(csv_path),
    }

    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(
        f"{branch}: {len(rows)} images | brightness "
        f"{result['mean_brightness_in']:.3f} -> {result['mean_brightness_out']:.3f} "
        f"(target {mu_star:.3f}) | flicker "
        f"{result['flicker_in']:.3f} -> {result['flicker_out']:.3f}",
        flush=True,
    )
    return result


def run(
    run_dir,
    *,
    branch="both",
    input_stage="auto",
    target="auto",
    reference_dir=None,
    fixed_mu=FIXED_MU,
    weights=None,
    post_denoise=(0, 0),
    tone_match=False,
    colour_strength=0.6,
    exposure_scale=1.0,
    brightness_iters=BRIGHTNESS_ITERS,
    limit=0,
    overwrite=False,
):
    """
    Exposure correction of the ML and traditional branches.

    Input : runs/<name>/<branch>/02_denoise/images, or 01_deblur/images if the denoise stage
            has not been run (input_stage="auto"; force one with "denoise" / "deblur")
    Output: runs/<name>/<branch>/03_exposure/images  (same filenames and sizes, read by the COLMAP stage)

    Branches:
        ml          : Zero-DCE retrained by us (v3) + brightness matched to mu*
        traditional : improved adaptive gamma correction
        both        : both branches

    Targets (mu* = shared brightness of the sequence):
        auto      : reference if reference_dir is given, else median
        median    : median brightness of the sequence
        fixed     : fixed mid-grey brightness (fixed_mu)
        reference : median brightness of a normal-light reference video (reference_dir)
    """
    if branch not in {"both", "ml", "traditional"}:
        raise ValueError(f"Invalid branch: {branch}")

    branches = ["ml", "traditional"] if branch == "both" else [branch]

    summary = {}
    for current in branches:
        summary[current] = run_branch(
            run_dir,
            current,
            input_stage=input_stage,
            target=target,
            reference_dir=reference_dir,
            fixed_mu=fixed_mu,
            weights=weights,
            post_denoise=post_denoise,
            tone_match=tone_match,
            colour_strength=colour_strength,
            exposure_scale=exposure_scale,
            brightness_iters=brightness_iters,
            limit=limit,
            overwrite=overwrite,
        )

    summary_path = Path(run_dir).resolve() / "exposure_summary.json"
    previous = {}
    if summary_path.is_file():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
    previous.update(summary)
    summary_path.write_text(json.dumps(previous, indent=2), encoding="utf-8")

    return summary
