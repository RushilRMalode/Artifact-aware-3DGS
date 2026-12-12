
from pathlib import Path
from io import BytesIO
import tarfile
import cv2
import numpy as np
from PIL import Image, ImageDraw

VIDEOS = [
    "Ketchup_Blur", "Ketchup_Dim", "Ketchup_Dim_Blur",
    "Teddy_blur", "Teddy_Dim", "Teddy_Dim_Blur"
]

OUT = Path("visuals")
OUT.mkdir(exist_ok=True)

W, H = 320, 180
LABEL_H = 28
FPS = 12

def load_predictions(video, branch):
    archive = (
        Path("runs") / video / branch /
        "05_3dgs" / "predictions-7000.tar.gz"
    )

    if not archive.exists():
        print("Missing:", archive)
        return []

    images = []
    with tarfile.open(archive, "r:gz") as tar:
        members = [
            m for m in tar.getmembers()
            if m.isfile()
            and "/color/" in "/" + m.name
            and m.name.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        members.sort(key=lambda m: m.name)

        for member in members:
            data = tar.extractfile(member).read()
            img = Image.open(BytesIO(data)).convert("RGB")
            img.thumbnail((W, H))

            tile = Image.new("RGB", (W, H), (0, 0, 0))
            tile.paste(
                img,
                ((W - img.width) // 2, (H - img.height) // 2)
            )
            images.append(np.asarray(tile).copy())

    return images

panels = []

for video in VIDEOS:
    for branch in ("ml", "traditional"):
        frames = load_predictions(video, branch)
        panels.append((f"{video} | {branch}", frames))
        print(video, branch, len(frames), "views")

MAX_VIEWS = max((len(f) for _, f in panels), default=0)

if MAX_VIEWS == 0:
    raise SystemExit("No rendered prediction images found.")

def make_grid(index):
    grid = Image.new(
        "RGB", (4 * W, 3 * (H + LABEL_H)), (20, 20, 20)
    )
    draw = ImageDraw.Draw(grid)

    for i, (name, frames) in enumerate(panels):
        col = i % 4
        row = i // 4
        x = col * W
        y = row * (H + LABEL_H)

        if frames:
            frame = Image.fromarray(frames[index % len(frames)])
            grid.paste(frame, (x, y))

        draw.text(
            (x + 8, y + H + 5),
            name,
            fill="white"
        )

    return np.asarray(grid)

# Save a static comparison image
first = make_grid(0)
Image.fromarray(first).save(OUT / "3dgs_comparison.png")

# Save a video cycling through evaluated camera views
path = str(OUT / "3dgs_comparison.mp4")
writer = cv2.VideoWriter(
    path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    FPS,
    (4 * W, 3 * (H + LABEL_H))
)

if not writer.isOpened():
    raise RuntimeError("Could not initialize MP4 writer")

for i in range(MAX_VIEWS):
    frame = make_grid(i)
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # Hold each view for 0.75 seconds
    for _ in range(9):
        writer.write(frame_bgr)

writer.release()

print("Saved:", OUT / "3dgs_comparison.png")
print("Saved:", OUT / "3dgs_comparison.mp4")
