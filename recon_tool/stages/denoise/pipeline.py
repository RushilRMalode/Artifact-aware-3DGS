
"""Run contributor denoisers on both reconstruction branches."""

import csv
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np


EXTENSIONS = {".jpg", ".jpeg", ".png"}

BRANCHES = {
    "dncnn": "ml",
    "bilateral": "traditional",
}


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Cannot read: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_rgb(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)

    image = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    options = (
        [cv2.IMWRITE_JPEG_QUALITY, 95]
        if path.suffix.lower() in {".jpg", ".jpeg"}
        else []
    )

    if not cv2.imwrite(str(path), bgr, options):
        raise RuntimeError(f"Cannot save: {path}")


def dncnn_tiled(model, image, tile=384, overlap=32):
    """Run the original DnCNN on overlapping patches."""
    from .scripts.dncnn import dncnn_denoise

    height, width = image.shape[:2]
    output = np.empty_like(image, dtype=np.float32)

    for y in range(0, height, tile):
        for x in range(0, width, tile):
            y2 = min(y + tile, height)
            x2 = min(x + tile, width)

            py1 = max(0, y - overlap)
            px1 = max(0, x - overlap)
            py2 = min(height, y2 + overlap)
            px2 = min(width, x2 + overlap)

            patch = image[py1:py2, px1:px2]
            restored = dncnn_denoise(model, patch)

            output[y:y2, x:x2] = restored[
                y - py1:y2 - py1,
                x - px1:x2 - px1
            ]

    return output


def run_branch(
    run_dir,
    method,
    *,
    limit,
    overwrite,
    noise,
    sigma_s,
    sigma_r,
    passes,
    precision,
    tile,
    overlap,
    device,
    bilateral_mode="adaptive",
    gate=False,
):
    branch = BRANCHES[method]

    input_dir = run_dir / branch / "01_deblur" / "images"
    stage_dir = run_dir / branch / "02_denoise"
    output_dir = stage_dir / "images"

    if not input_dir.is_dir():
        raise FileNotFoundError(input_dir)

    images = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    if limit:
        images = images[:limit]

    if not images:
        raise RuntimeError(f"No input images: {input_dir}")

    if stage_dir.exists() and any(stage_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Existing output: {stage_dir}. Use --overwrite."
        )

    # Load the contributor implementation once per branch.
    if method == "dncnn":
        import torch
        from .scripts.dncnn import load_model

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use --device cpu")

        target = None if device == "auto" else torch.device(device)

        model = load_model("dncnn_color_blind", device=target)
        model_device = str(next(model.parameters()).device)

    else:
        from .bilateral_denoise import estimate_noise, params_for
        from .scripts.filters import bilateral_filter_color

        model_device = "cpu"

        if bilateral_mode != "direct":
            from .scripts import adaptive
            from .scripts import fast_bilateral

            fast_bilateral.warmup()

        # Sequence noise gate: frames at or below the threshold are copied unchanged.
        gate_thr = None
        if gate:
            levels = [
                estimate_noise(read_rgb(p).astype(np.float64)) for p in images
            ]
            gate_thr = adaptive.gate_threshold(levels) if bilateral_mode != "direct" \
                else max(1.0, float(np.median(levels)) + 2 * 1.4826 * float(
                    np.median(np.abs(np.array(levels) - np.median(levels)))))
            print(f"noise gate threshold: {gate_thr:.2f}", flush=True)

    if stage_dir.exists() and overwrite:
        shutil.rmtree(stage_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for index, path in enumerate(images, 1):
        image = read_rgb(path)
        start = time.perf_counter()

        chosen_s = None
        chosen_r = None
        chosen_r2 = None
        reason = None
        estimated = None
        level = None

        if method == "dncnn":
            result = dncnn_tiled(
                model, image, tile=tile, overlap=overlap
            )

        else:
            estimated = estimate_noise(image.astype(np.float64))
            level = float(noise) if noise is not None else estimated

            chosen_s, chosen_r, reason = params_for(
                "color", level, passes
            )
            chosen_r2 = None

            chosen_s = (
                float(sigma_s)
                if sigma_s is not None
                else float(chosen_s)
            )
            chosen_r = (
                float(sigma_r)
                if sigma_r is not None
                else max(float(chosen_r), 1.0)
            )

            if chosen_s <= 0 or chosen_r <= 0:
                raise ValueError("Both sigma values must be positive")

            result = image.astype(
                np.float32 if precision == 32 else np.float64
            )

            if gate_thr is not None and estimated <= gate_thr:
                reason = f"gated: noise {estimated:.2f} <= {gate_thr:.2f}, unchanged"
                chosen_s = chosen_r = None

            elif bilateral_mode == "adaptive" and sigma_s is None and sigma_r is None:
                result, reason = adaptive.denoise_adaptive(result, level)
                chosen_s = chosen_r = None

            elif bilateral_mode in ("separable", "adaptive"):
                (ts, tr, tr2), tl = adaptive.tuned_for(level)
                chosen_s = float(sigma_s) if sigma_s is not None else ts
                chosen_r = float(sigma_r) if sigma_r is not None else tr
                chosen_r2 = chosen_r * (tr2 / tr)
                result = adaptive.separable(result, chosen_s, chosen_r, chosen_r2, passes)
                reason = f"separable, tuned at noise {tl} (params/fast_bilateral_params.json)"

            else:
                for _ in range(passes):
                    result = bilateral_filter_color(
                        result, chosen_s, chosen_r
                    )

        elapsed = time.perf_counter() - start
        relative = path.relative_to(input_dir)

        save_rgb(output_dir / relative, result)

        rows.append({
            "image": relative.as_posix(),
            "method": method,
            "width": image.shape[1],
            "height": image.shape[0],
            "seconds": round(elapsed, 3),
            "estimated_noise": estimated,
            "noise_level_used": level,
            "sigma_s": chosen_s,
            "sigma_r": chosen_r,
            "sigma_r2": chosen_r2 if method == "bilateral" else None,
            "bilateral_mode": bilateral_mode if method == "bilateral" else None,
            "passes": passes if method == "bilateral" else 1,
            "parameter_source": reason,
            "device": model_device,
        })

        print(
            f"{method}: {index}/{len(images)} "
            f"{relative} ({elapsed:.2f}s)",
            flush=True,
        )

    csv_path = stage_dir / "metrics.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "method": method,
        "branch": branch,
        "image_count": len(rows),
        "mean_seconds_per_image": round(
            sum(row["seconds"] for row in rows) / len(rows), 3
        ),
        "output": str(output_dir),
        "metrics": str(csv_path),
    }

    (stage_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    return summary


def run(
    run_dir,
    *,
    method="both",
    limit=0,
    overwrite=False,
    noise=None,
    sigma_s=None,
    sigma_r=None,
    passes=1,
    precision=32,
    tile=384,
    overlap=32,
    device="auto",
    bilateral_mode="adaptive",
    gate=False,
):
    if bilateral_mode not in {"adaptive", "separable", "direct"}:
        raise ValueError("bilateral_mode must be adaptive, separable or direct")

    if method not in {"both", "dncnn", "bilateral"}:
        raise ValueError("Invalid method")

    if passes < 1 or limit < 0 or tile < 1 or overlap < 20:
        raise ValueError(
            "Require passes >= 1, limit >= 0, "
            "tile >= 1 and overlap >= 20"
        )

    if precision not in {32, 64}:
        raise ValueError("precision must be 32 or 64")

    if noise is not None and noise < 0:
        raise ValueError("noise must be nonnegative")

    if sigma_s is not None and sigma_s <= 0:
        raise ValueError("sigma_s must be positive")

    if sigma_r is not None and sigma_r <= 0:
        raise ValueError("sigma_r must be positive")

    run_dir = Path(run_dir).resolve()

    methods = (
        ["dncnn", "bilateral"]
        if method == "both"
        else [method]
    )

    results = {}

    for name in methods:
        results[name] = run_branch(
            run_dir,
            name,
            limit=limit,
            overwrite=overwrite,
            noise=noise,
            sigma_s=sigma_s,
            sigma_r=sigma_r,
            passes=passes,
            precision=precision,
            tile=tile,
            overlap=overlap,
            device=device,
            bilateral_mode=bilateral_mode,
            gate=gate,
        )

    return results
