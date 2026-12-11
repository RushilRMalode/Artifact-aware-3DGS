
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


EXTENSIONS = {".jpg", ".jpeg", ".png"}

BRANCHES = {
    "mprnet": ("ml", "Ketchup_mprnet"),
    "wiener": ("traditional", "Ketchup_wiener"),
}


def laplacian_variance(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return float(cv2.Laplacian(image, cv2.CV_64F).var())


def run(
    input_dir,
    run_dir,
    *,
    method="both",
    passes=3,
    sharp_percentile=50,
    balance=0.15,
    min_length=3,
    max_length=17,
    tile=384,
    overlap=32,
    limit=0,
    backend_script,
    weights=None,
):
    """
    Run the original MPRNet/Wiener implementation.

    Methods:
        both   : MPRNet and Wiener
        mprnet : MPRNet only
        wiener : Wiener only

    Select the best of the completed passes for each image.
    """

    input_dir = Path(input_dir).resolve()
    run_dir = Path(run_dir).resolve()
    backend_script = Path(backend_script).resolve()

    if method not in {"both", "mprnet", "wiener"}:
        raise ValueError(f"Unknown deblurring method: {method}")
    if passes < 1:
        raise ValueError("passes must be >= 1")
    if not 0 <= sharp_percentile <= 100:
        raise ValueError("sharp_percentile must be in [0, 100]")
    if not input_dir.is_dir():
        raise FileNotFoundError(input_dir)
    if not backend_script.is_file():
        raise FileNotFoundError(backend_script)

    images = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )
    if limit > 0:
        images = images[:limit]
    if not images:
        raise RuntimeError("No images to deblur")

    raw_dir = run_dir / "_deblur_intermediate"
    raw_dir.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        str(backend_script),
        "--input", str(input_dir),
        "--output", str(raw_dir),
        "--method", method,
        "--passes", str(passes),
        "--sharp-percentile", str(sharp_percentile),
        "--balance", str(balance),
        "--min-length", str(min_length),
        "--max-length", str(max_length),
        "--tile", str(tile),
        "--overlap", str(overlap),
        "--limit", str(limit),
    ]

    if method in {"both", "mprnet"}:
        if weights is None or not Path(weights).is_file():
            raise FileNotFoundError(
                "MPRNet weights are missing"
            )
        command.extend(["--weights", str(Path(weights).resolve())])

    print("\nRunning original deblurring implementation...")
    subprocess.run(command, check=True)

    methods = (
        ["mprnet", "wiener"]
        if method == "both" else [method]
    )

    summary = {}

    for current_method in methods:
        branch, legacy_name = BRANCHES[current_method]

        output = run_dir / branch / "01_deblur"
        images_out = output / "images"
        images_out.mkdir(parents=True, exist_ok=True)

        rows = []

        for original_path in images:
            relative = original_path.relative_to(input_dir)
            original_lap = laplacian_variance(original_path)

            candidates = []
            row = {
                "image": relative.as_posix(),
                "method": current_method,
                "original_laplacian": original_lap,
            }

            for pass_num in range(1, passes + 1):
                restored_path = (
                    raw_dir / legacy_name /
                    f"pass_{pass_num:02d}" /
                    "images" / relative
                )

                if not restored_path.is_file():
                    raise FileNotFoundError(restored_path)

                score = laplacian_variance(restored_path)
                row[f"pass_{pass_num:02d}_laplacian"] = score

                candidates.append(
                    (score, pass_num, restored_path)
                )

            best_lap, best_pass, best_path = max(
                candidates,
                key=lambda item: (item[0], -item[1])
            )

            destination = images_out / relative
            destination.parent.mkdir(
                parents=True, exist_ok=True
            )
            shutil.copy2(best_path, destination)

            gain = best_lap - original_lap

            row.update({
                "best_pass": best_pass,
                "best_laplacian": best_lap,
                "laplacian_gain": gain,
                "laplacian_gain_pct": (
                    100 * gain / original_lap
                    if original_lap > 0 else float("nan")
                ),
            })
            rows.append(row)

        csv_path = output / "metrics.csv"
        fields = list(rows[0])

        with csv_path.open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=fields
            )
            writer.writeheader()
            writer.writerows(rows)

        gains = np.array(
            [r["laplacian_gain"] for r in rows]
        )
        percent_gains = np.array(
            [r["laplacian_gain_pct"] for r in rows]
        )

        summary[current_method] = {
            "image_count": len(rows),
            "mean_laplacian_gain": float(gains.mean()),
            "mean_laplacian_gain_pct": (
                float(np.nanmean(percent_gains))
                if np.isfinite(percent_gains).any()
                else None
            ),
            "output": str(images_out),
            "metrics": str(csv_path),
        }

        print(
            f"{current_method}: {len(rows)} images | "
            f"mean Laplacian gain = {gains.mean():+.2f}"
        )

    summary_path = run_dir / "deblur_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    return summary
