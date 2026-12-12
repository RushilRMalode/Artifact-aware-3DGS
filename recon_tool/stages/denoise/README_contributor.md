# Denoising stage (sensor noise) — contributor notes

Classical branch: **bilateral filter** (direct 2D, and a fast **separable** version with noise-adaptive
strength). ML branch: **DnCNN** (pretrained blind colour model, CDnCNN-B).

## Layout

    denoise/
    ├── pipeline.py            # stage entry point run(): 01_deblur -> 02_denoise for both branches
    ├── bilateral_denoise.py   # standalone CLI: evaluate / denoise / noise (tuning + single images)
    ├── scripts/
    │   ├── fast_bilateral.py  # fast bilateral variants: numpy_opt, numba (+LUT), sparse, separable, piecewise
    │   ├── adaptive.py        # noise-adaptive separable denoiser + sequence noise gate (used by pipeline.py)
    │   ├── filters.py         # mean / Gaussian / direct bilateral (grey + colour)
    │   ├── dncnn.py           # DnCNN model, weight download, inference
    │   ├── improved.py, noise.py, metrics.py, data.py
    ├── params/                # tuned parameters (committed)
    │   ├── best_params.json            # direct bilateral, tuned at noise 15/25/50 (Set12 / McMaster)
    │   ├── cascade_params.json         # direct bilateral, re-tuned per number of passes
    │   ├── lut_params.json             # direct bilateral, ~10 noise levels, interpolated
    │   └── fast_bilateral_params.json  # every fast variant, incl. separable (sigma_s, sigma_r, sigma_r2)
    ├── notebooks/             # analysis (run from this folder)
    │   ├── step13_fast_bilateral.ipynb / .py      # speed vs quality of the fast variants, re-tuning
    │   ├── step14_dataset_denoise.ipynb           # noise statistics of real frames, gated adaptive denoising
    │   ├── step15_noisy_deblurred_denoise.ipynb   # deblurred frames + synthetic noise -> separable, vs clean
    │   └── step16_dncnn_noisy_deblurred_denoise.ipynb  # the same with DnCNN
    └── results/               # tables and figures used in the report

## Pipeline usage (from the repository root)

    python -m recon_tool denoise --name <run>                                   # both branches, adaptive separable
    python -m recon_tool denoise --name <run> --method bilateral --gate         # skip frames that are already clean
    python -m recon_tool denoise --name <run> --method bilateral --bilateral-mode separable --passes 4   # cascade
    python -m recon_tool denoise --name <run> --method bilateral --bilateral-mode direct             # original 2D filter
    python -m recon_tool denoise --name <run> --method dncnn --device cpu

| Option | Default | Meaning |
|---|---|---|
| `--bilateral-mode` | `adaptive` | `adaptive`: separable filter whose strength follows the measured noise (<=7 gentle pass, <=20 one tuned pass, >20 four passes); `separable`: tuned separable filter, `--passes` times; `direct`: original 2D bilateral |
| `--gate` | off | per sequence, frames with noise <= max(1, median + 2 x robust std) are left unchanged |
| `--noise` | estimated | noise level used to pick parameters (Immerkaer estimate per frame otherwise) |
| `--sigma-s`, `--sigma-r` | tuned | explicit parameters (separable: sigma_r2 keeps the tuned ratio) |
| `--passes` | 1 | passes for `separable` / `direct` |

`02_denoise/metrics.csv` records, per frame, the estimated noise, the mode and the parameters used.

## Methods and results

- **Separable bilateral**: a 1D bilateral along rows, then along columns (second pass with its own, smaller
  sigma_r2). Cost 2(2r+1) instead of (2r+1)^2 per pixel. On a 1080p colour frame: 65 ms vs 2.30 s for the direct
  filter (35x), and +0.1 / +0.5 / +0.8 dB over it on Kodak24 at noise 15 / 25 / 50 after re-tuning
  (`results/step13_*`).
- **Tuning protocol**: grid search on Set12 (grey) / McMaster (colour), test on BSD68 / Kodak24, AWGN 15/25/50.
- **Real frames**: the phone leaves very little noise (0.2-1.1 grey levels after deblurring), so benchmark-tuned
  parameters over-smooth; hence the noise-adaptive strength and the gate.
- **Deblurred frames + noise sigma 5** (470 frames, `results/denoise_*`): PSNR 34.8 -> 42.2 dB (separable,
  ~25 ms/frame CPU) and 43.7 dB (DnCNN, ~0.2 s/frame on Apple MPS); SSIM 0.73 -> 0.91 / 0.90.

## Setup

    pip install -r recon_tool/stages/denoise/requirements.txt

DnCNN weights download automatically on first use. The notebooks expect the dataset folder set in their
first cell (`DATASET`).
