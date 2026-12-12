
import csv
import json
from pathlib import Path

VIDEOS = [
    "Ketchup_Blur",
    "Ketchup_Dim",
    "Ketchup_Dim_Blur",
    "Teddy_blur",
    "Teddy_Dim",
    "Teddy_Dim_Blur",
]
BRANCHES = ["ml", "traditional"]
METRICS = ["psnr", "ssim", "lpips", "mae", "mse", "fps"]

root = Path("runs")
out = Path("results")
rows = []
missing = []

for video in VIDEOS:
    raw = len(list((root / video / "00_frames" / "images").glob("*.jpg")))

    for branch in BRANCHES:
        base = root / video / branch
        cm_path = base / "04_colmap" / "metrics.json"
        gs_path = base / "05_3dgs" / "results-7000.json"

        if not cm_path.exists() or not gs_path.exists():
            missing.append(f"{video}/{branch}")
            continue

        cm = json.loads(cm_path.read_text(encoding="utf-8"))
        gs = json.loads(gs_path.read_text(encoding="utf-8"))
        metrics = gs.get("metrics", gs)

        registered = cm["registered_images"]

        row = {
            "video": video,
            "branch": branch,
            "extracted_frames": raw,
            "registered_frames": registered,
            "registration_percent": cm["registration_percent"],
            "sparse_points": cm["sparse_points"],
            "iterations": 7000,
        }
        for key in METRICS:
            row[key] = metrics.get(key)

        rows.append(row)

if missing:
    raise SystemExit(
        "Missing completed results: " + ", ".join(missing)
    )

out.mkdir(exist_ok=True)

# Machine-readable comparison
fields = list(rows[0])
with (out / "3dgs_7000_comparison.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

(out / "3dgs_7000_metrics.json").write_text(
    json.dumps(rows, indent=2), encoding="utf-8"
)

# GitHub-readable summary
lines = [
    "# ML vs Traditional: 3DGS Results",
    "",
    "Six videos, two preprocessing branches, 7,000 gsplat iterations each.",
    "",
    "| Video | Branch | Extracted | Registered | PSNR | SSIM | LPIPS | MAE | MSE | FPS |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]

def fmt(value):
    return f"{value:.4f}" if isinstance(value, (int, float)) else "N/A"

for row in rows:
    values = [
        row["video"], row["branch"],
        str(row["extracted_frames"]),
        str(row["registered_frames"]),
        *(fmt(row[k]) for k in METRICS),
    ]
    lines.append("| " + " | ".join(values) + " |")

lines += [
    "",
    "## Evaluation notes",
    "",
    "- PSNR/SSIM: higher is better.",
    "- LPIPS/MAE/MSE: lower is better.",
    "- FPS: higher is better.",
    "- Metrics come from NerfBaselines' internal evaluation split.",
    "- ML and traditional branches may register different images.",
    "- Reference images are branch-specific processed frames.",
    "- These metrics are preliminary, not a common clean-reference benchmark.",
    "- Separately captured normal videos are not included in this evaluation.",
]

(out / "README.md").write_text(
    "\n".join(lines) + "\n", encoding="utf-8"
)

print(f"Exported {len(rows)} experiment results:")
print(out / "3dgs_7000_comparison.csv")
print(out / "3dgs_7000_metrics.json")
print(out / "README.md")
