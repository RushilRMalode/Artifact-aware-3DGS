"""Step 6 — benchmark datasets.

To trust a result we need it on MANY images, and we must not pick the
parameters on the same images we report (that would flatter the method).
So every dataset has a role:

  tuning (choose sigma_s, sigma_r)      testing (report results)
  set12     12 grayscale images         bsd68     68 grayscale images
  mcmaster  18 colour images            kodak24   24 colour images

The images are downloaded once into ../data/<name>/ and loaded as float
arrays with values 0-255: grayscale (H, W), colour (H, W, 3) in RGB order.
"""
from pathlib import Path
import urllib.request

import cv2
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_RAW = "https://raw.githubusercontent.com/cszn"

DATASETS = {
    "set12":    {"color": False, "files": [f"{_RAW}/DnCNN/master/testsets/Set12/{i:02d}.png" for i in range(1, 13)]},
    "bsd68":    {"color": False, "files": [f"{_RAW}/DnCNN/master/testsets/BSD68/test{i:03d}.png" for i in range(1, 69)]},
    "mcmaster": {"color": True,  "files": [f"{_RAW}/FFDNet/master/testsets/McMaster/{i}.tif" for i in range(1, 19)]},
    "kodak24":  {"color": True,  "files": [f"{_RAW}/FFDNet/master/testsets/Kodak24/kodim{i:02d}.png" for i in range(1, 25)]},
}


def load_dataset(name, limit=None):
    """Return a list of (filename, image). Downloads missing files first."""
    info = DATASETS[name]
    folder = DATA_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    images = []
    for url in info["files"][:limit]:
        path = folder / url.rsplit("/", 1)[-1]
        if not path.exists():
            print("downloading", path.name)
            urllib.request.urlretrieve(url, path)
        if info["color"]:
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)[:, :, ::-1]   # OpenCV gives BGR -> flip to RGB
        else:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        images.append((path.name, img.astype(np.float64)))
    return images
