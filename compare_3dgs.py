
import json
import csv
from pathlib import Path

videos = [
    "Ketchup_Blur",
    "Ketchup_Dim",
    "Ketchup_Dim_Blur",
    "Teddy_blur",
    "Teddy_Dim",
    "Teddy_Dim_Blur",
]

metrics = ["psnr", "ssim", "lpips", "mae", "mse", "fps"]
rows = []

for video in videos:
    for branch in ["ml", "traditional"]:
        path = Path("runs") / video / branch / "05_3dgs" / "results-7000.json"

        row = {"video": video, "branch": branch}

        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            scores = data.get("metrics", data)
            for key in metrics:
                row[key] = scores.get(key, "")
        else:
            print(f"Missing: {path}")
            for key in metrics:
                row[key] = ""

        rows.append(row)

print(f"{'Video':22} {'Branch':12} " +
      " ".join(f"{m.upper():>9}" for m in metrics))
print("-" * 95)

for r in rows:
    values = " ".join(
        f"{r[m]:9.4f}" if isinstance(r[m], (int, float))
        else f"{'N/A':>9}"
        for m in metrics
    )
    print(f"{r['video']:22} {r['branch']:12} {values}")

output = "3dgs_comparison_7000.csv"

with open(output, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["video", "branch"] + metrics)
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved: {output}")
