# Artifact-Aware Image Preprocessing for Smartphone 3D Gaussian Splatting

**Team Gaussian Blobs** (ECE 253, UC San Diego): Rushil R. Malode, Himanshu Borkar, Anshuli Chikhale

Casual smartphone video suffers from **motion blur**, **sensor noise** and **exposure variation**, which hurt both
camera-pose estimation (COLMAP) and 3D Gaussian Splatting (3DGS). This repository contains a preprocessing
pipeline that corrects each artifact with one **classical** and one **learning-based** method, chains them into two
cascades, and compares the resulting 3DGS reconstructions.

| Artifact | Classical branch | Learning-based branch | Stage owner |
|---|---|---|---|
| Motion blur | Gated Wiener deconvolution (cepstral PSF) | MPRNet (pretrained, GoPro) | Rushil |
| Sensor noise | Separable / adaptive bilateral filter | DnCNN (pretrained, blind colour) | Himanshu |
| Exposure variation | Improved adaptive gamma | Zero-DCE, retrained by us | Anshuli |

```
video -> extract -> deblur -> denoise -> exposure -> COLMAP -> 3DGS (gsplat) -> evaluation
                    \______ traditional branch (Wiener, bilateral, adaptive gamma) ______/
                    \______ ML branch          (MPRNet, DnCNN, Zero-DCE)          ______/
```

- **Report:** [`report/report.pdf`](report/report.pdf)
- **Dataset:** [Google Drive](https://drive.google.com/drive/folders/1C3A2-z-Kemk8g0yB5dt3fDuNRf1wRnsH): two
  objects (ketchup bottle, teddy bear), each recorded in four conditions (normal, blur, dim, dim + blur),
  812 frames at 16 fps, 576 x 1024.

## Repository structure

```
recon_tool/                 pipeline (python -m recon_tool <stage> ...)
  __main__.py               command-line interface, one sub-command per stage
  stages/
    frames.py               1. extract frames from a video (FFmpeg)
    deblur/                 2. motion blur: Wiener + MPRNet          (README in folder)
    denoise/                3. sensor noise: bilateral + DnCNN       (README, notebooks, results)
    exposure/               4. exposure: adaptive gamma + Zero-DCE   (README, notebooks, results, weights)
    colmap.py               5. camera poses + sparse points (COLMAP)
    gsplat.py               6. 3D Gaussian Splatting (NerfBaselines / gsplat)
compare_3dgs.py             collect the 3DGS metrics of all runs into one table
export_3dgs_results.py      export results (CSV / JSON)
results/                    final 3DGS comparison (ML vs traditional)
report/                     ICASSP-format report (LaTeX source + PDF)
```

Every stage reads the previous stage's folder and writes its own, per branch:

```
runs/<name>/00_frames/images
runs/<name>/{ml,traditional}/01_deblur/images -> 02_denoise/images -> 03_exposure/images -> 04_colmap -> 05_3dgs
```
File names and image sizes are kept, so any stage can be re-run or skipped and every intermediate result can be
inspected. Each stage also writes a `metrics.csv` / `metrics.json`.

## Setup

Python 3.10+ with a CUDA GPU recommended (CPU works for everything except practical 3DGS training).

```bash
pip install torch torchvision          # CUDA build from pytorch.org for GPU
pip install -r recon_tool/stages/denoise/requirements.txt
pip install -r recon_tool/stages/exposure/requirements.txt
pip install tqdm
```

Model weights:

| Model | Where | How |
|---|---|---|
| MPRNet (deblurring) | `weights/mprnet/model_deblurring.pth` | download `model_deblurring.pth` from the [MPRNet repository](https://github.com/swz30/MPRNet) (Deblurring, pretrained models) |
| DnCNN (denoising) | `recon_tool/stages/denoise/models/` | downloaded automatically on first run |
| Zero-DCE, ours | `recon_tool/stages/exposure/model/zero_dce_v3.pth` | included in the repository |

COLMAP and 3DGS: the `colmap` and `gsplat` stages call COLMAP and
[NerfBaselines](https://github.com/nerfbaselines/nerfbaselines) with the gsplat backend. On Windows they run inside
WSL (see `recon_tool/stages/colmap.py` and `gsplat.py` for the expected environment).

## Usage

Run from the repository root. `--name` is the experiment name (folder under `runs/`).

```bash
python -m recon_tool extract  --name ketchup_dim --video path/to/video.mp4 --fps 16
python -m recon_tool deblur   --name ketchup_dim                 # MPRNet + Wiener
python -m recon_tool denoise  --name ketchup_dim                 # DnCNN + bilateral
python -m recon_tool exposure --name ketchup_dim --reference path/to/normal_light_frames
python -m recon_tool colmap   --name ketchup_dim
python -m recon_tool gsplat   --name ketchup_dim --steps 7000
python compare_3dgs.py                                           # table of all runs
```

Each stage runs both branches by default (`--branch ml` or `--branch traditional`, where available, for one).
`python -m recon_tool <stage> -h` lists every option. Stage details and settings are in each stage's README.

## Results

3DGS reconstruction quality (7,000 gsplat iterations; full table in [`results/README.md`](results/README.md)):

| Branch | PSNR (dB) | SSIM | LPIPS | MAE | MSE |
|---|---|---|---|---|---|
| ML (MPRNet, DnCNN, Zero-DCE) | **21.83** | 0.740 | **0.312** | **0.050** | **0.010** |
| Traditional (Wiener, bilateral, gamma) | 20.37 | **0.741** | 0.317 | 0.052 | 0.014 |

Mean over six recordings. The ML branch has the higher PSNR on all six, with the largest gain on the hardest case
(ketchup, dim + blur: +4.0 dB).

Per artifact:
- **Motion blur:** MPRNet raises sharpness (variance of the Laplacian) 2.5-6x more than Wiener filtering.
- **Sensor noise:** DnCNN beats the tuned bilateral filter by 2.1-3.8 dB on BSD68/Kodak24; the separable bilateral
  filter is 35x faster than the direct one at equal or better quality.
- **Exposure:** our retrained Zero-DCE reaches the normal-light brightness most accurately and with the least
  flicker, 5-6x more accurately than the pretrained Zero-DCE on our dim recordings.

## Team contributions

| Member | Work |
|---|---|
| Rushil R. Malode | Motion blur (Wiener, MPRNet), pipeline tool, COLMAP and 3DGS |
| Himanshu Borkar | Sensor noise (bilateral, fast bilateral, DnCNN), noise analysis |
| Anshuli Chikhale | Exposure (adaptive gamma, Zero-DCE retraining), evaluation |

## References

- B. Kerbl et al., "3D Gaussian Splatting for Real-Time Radiance Field Rendering," ACM TOG, 2023.
- S. W. Zamir et al., "Multi-Stage Progressive Image Restoration" (MPRNet), CVPR 2021.
- K. Zhang et al., "Beyond a Gaussian Denoiser" (DnCNN), IEEE TIP, 2017.
- C. Guo et al., "Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement" (Zero-DCE), CVPR 2020.
- C. Tomasi and R. Manduchi, "Bilateral Filtering for Gray and Color Images," ICCV 1998.
