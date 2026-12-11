"""Step 8 — DnCNN, the learned denoiser (inference only, pretrained weights).

Paper: Zhang et al., "Beyond a Gaussian Denoiser: Residual Learning of Deep CNN
for Image Denoising", IEEE TIP 2017. Weights: the authors' PyTorch toolbox KAIR
(github.com/cszn/KAIR, release v1.0). No training happens here.

The network (see the reading guide doc):
    layer 1        : conv 3x3, 64 filters, ReLU
    layers 2..D-1  : conv 3x3, 64 filters, (BatchNorm), ReLU
    layer D        : conv 3x3 -> 1 channel (grey) or 3 (colour) = the predicted NOISE
    output         : noisy - predicted noise          ("residual learning")
D = 17 for the per-noise-level models, 20 for the blind ones.

BatchNorm is missing in the code below on purpose: in the released weights the
authors folded each BatchNorm (a fixed scale and shift at test time) into the
conv before it, so the saved model is just conv + ReLU. Same maths, fewer steps.

Units: DnCNN was trained on images scaled to [0, 1], so we divide our 0-255
images by 255 going in and multiply by 255 coming out.
"""
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
URL = "https://github.com/cszn/KAIR/releases/download/v1.0/{}.pth"

# name -> (channels, depth). "15/25/50": trained on one noise level each (DnCNN-S).
# "blind": trained on random noise 0-55, works without knowing sigma (DnCNN-B / CDnCNN-B).
MODELS = {
    "dncnn_15":          (1, 17),
    "dncnn_25":          (1, 17),
    "dncnn_50":          (1, 17),
    "dncnn_gray_blind":  (1, 20),
    "dncnn_color_blind": (3, 20),
}


class DnCNN(nn.Module):
    def __init__(self, channels=1, depth=17, features=64):
        super().__init__()
        layers = [nn.Conv2d(channels, features, 3, padding=1), nn.ReLU(inplace=True)]      # layer 1
        for _ in range(depth - 2):                                                           # layers 2..D-1
            layers += [nn.Conv2d(features, features, 3, padding=1), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(features, channels, 3, padding=1)]                              # layer D
        self.model = nn.Sequential(*layers)      # attribute name "model" matches the saved weights

    def forward(self, y):
        noise = self.model(y)                    # the network predicts the noise...
        return y - noise                         # ...and we subtract it


def pick_device():
    """Apple-silicon GPU if available, else CUDA, else CPU (CPU is fine for inference)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def download(name):
    """Fetch the weight file once into models/; later calls reuse it."""
    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / f"{name}.pth"
    if not path.exists():
        print(f"downloading {name}.pth ...")
        urllib.request.urlretrieve(URL.format(name), path)
    return path


def load_model(name, device=None):
    channels, depth = MODELS[name]
    net = DnCNN(channels, depth)
    net.load_state_dict(
        torch.load(download(name), map_location="cpu", weights_only=True)
    )    
    net.eval()                                   # inference mode
    for p in net.parameters():
        p.requires_grad = False                  # no training: no gradients needed
    return net.to(device or pick_device())


def count_params(net):
    return sum(p.numel() for p in net.parameters())


@torch.no_grad()
def dncnn_denoise(net, noisy, return_noise=False):
    """noisy: numpy image, 0-255, shape (H, W) or (H, W, 3). Returns the denoised image, 0-255."""
    device = next(net.parameters()).device
    x = torch.from_numpy(np.asarray(noisy, dtype=np.float32) / 255.0)
    x = x[None, None] if x.ndim == 2 else x.permute(2, 0, 1)[None]     # -> (1, C, H, W)
    out = net(x.to(device)).cpu()[0]
    out = out[0] if out.shape[0] == 1 else out.permute(1, 2, 0)          # -> (H, W) or (H, W, 3)
    out = out.numpy().astype(np.float64) * 255.0
    if return_noise:
        return out, np.asarray(noisy, dtype=np.float64) - out           # predicted noise, 0-255 units
    return out
