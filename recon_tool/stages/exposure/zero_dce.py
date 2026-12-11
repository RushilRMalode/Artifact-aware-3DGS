"""
ML branch: Zero-DCE retrained by us (v3), see notebooks/zero_dce.ipynb for training.

DCE-Net (7 conv layers, 32 channels, 79,416 parameters) predicts per-pixel curve parameters A, and the
light-enhancement curve  LE(x) = x + a * x * (1 - x)  is applied 8 times (Guo et al., CVPR 2020).

Our changes to the original method (trained from scratch on SICE Part 2, 183 training scenes):
  * curves act on luminance only and R, G, B are scaled together -> no washed-out / shifted colours
  * contrast-preservation loss                                    -> no hazy, flat output
  * the brightness gain to mu* is applied inside training         -> network learns the final look
  * multi-exposure consistency loss (two exposures of a scene)    -> same output for every exposure
  * mixed precision (FP16 convolutions, FP32 curves and losses)
At inference the output is rescaled to the shared sequence target mu*, like the adaptive gamma branch.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


N_ITER = 8                  # curve iterations
INFER_MAX_SIDE = 1600       # larger frames: curves are predicted at this size and upsampled
DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "model" / "zero_dce_v3.pth"   # shipped with the repo


def luma_t(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


class DCENet(nn.Module):
    def __init__(self, nf=32, n_iter=N_ITER):
        super().__init__()
        self.n_iter = n_iter
        self.e_conv1 = nn.Conv2d(3, nf, 3, 1, 1)
        self.e_conv2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.e_conv3 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.e_conv4 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.e_conv5 = nn.Conv2d(nf * 2, nf, 3, 1, 1)
        self.e_conv6 = nn.Conv2d(nf * 2, nf, 3, 1, 1)
        self.e_conv7 = nn.Conv2d(nf * 2, 3 * n_iter, 3, 1, 1)

    def curve_maps(self, x):
        """Per-pixel curve parameters A: (B, 3*n_iter, H, W) in [-1, 1]."""
        x1 = F.relu(self.e_conv1(x))
        x2 = F.relu(self.e_conv2(x1))
        x3 = F.relu(self.e_conv3(x2))
        x4 = F.relu(self.e_conv4(x3))
        x5 = F.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = F.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        return torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))

    @staticmethod
    def apply_curves_luma(x, A):
        """Curves on luminance Y only; R, G, B multiplied by the same factor Y'/Y (hue kept)."""
        B, C, H, W = A.shape
        a = A.view(B, C // 3, 3, H, W).mean(2)          # one curve per iteration
        Y = luma_t(x).clamp_min(1e-4)
        Yn = Y
        for i in range(a.shape[1]):
            Yn = Yn + a[:, i:i + 1] * (Yn * Yn - Yn)
        out = x * (Yn / Y)
        return out / out.amax(1, keepdim=True).clamp_min(1.0)

    def forward(self, x):
        A = self.curve_maps(x)
        return self.apply_curves_luma(x, A), A


def load_model(weights=None, device=None):
    weights = Path(weights) if weights else DEFAULT_WEIGHTS
    if not weights.is_file():
        raise FileNotFoundError(
            f"Zero-DCE weights are missing: {weights}\n"
            f"They ship with the repo at {DEFAULT_WEIGHTS}"
        )
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = DCENet().to(device)
    try:
        state = torch.load(weights, map_location=device, weights_only=True)
    except TypeError:                                   # torch < 1.13 has no weights_only
        state = torch.load(weights, map_location=device)
    net.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
    net.eval()
    return net


@torch.no_grad()
def enhance(net, img_rgb, max_side=INFER_MAX_SIDE):
    """Zero-DCE on one float RGB image in [0, 1]; returns the enhanced image (same size)."""
    device = next(net.parameters()).device
    x = torch.from_numpy(np.ascontiguousarray(img_rgb)).permute(2, 0, 1)[None].float().to(device)
    H, W = x.shape[2:]
    if max(H, W) > max_side:
        s = max_side / max(H, W)
        small = F.interpolate(x, size=(round(H * s), round(W * s)), mode="area")
        A = F.interpolate(net.curve_maps(small), size=(H, W), mode="bilinear", align_corners=False)
    else:
        A = net.curve_maps(x)
    y = net.apply_curves_luma(x, A)
    return y[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
