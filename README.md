# Artifact-Aware Image Preprocessing for Smartphone 3D Gaussian Splatting

**Team Gaussian Blobs** (ECE 253, UC San Diego): Rushil R. Malode, Himanshu Borkar, Anshuli Chikhale

Casual smartphone video suffers from **motion blur**, **sensor noise**, and **exposure variation**, which can impair camera-pose estimation (COLMAP) and 3D Gaussian Splatting (3DGS). This repository compares classical and learning-based artifact correction, followed by independent reconstruction and evaluation of each branch.

| Artifact | Traditional branch | Learning-based branch | Stage owner |
|---|---|---|---|
| Motion blur | Gated Wiener deconvolution (cepstral PSF) | MPRNet (pretrained, GoPro) | Rushil |
| Sensor noise | Separable / adaptive bilateral filter | DnCNN (pretrained, blind colour) | Himanshu |
| Exposure variation | Improved adaptive gamma | Zero-DCE, retrained by us | Anshuli |

```text
video -> frame extraction -> deblur -> denoise -> exposure -> COLMAP -> 3DGS (gsplat) -> evaluation
                            |          |           |
                 traditional: Wiener -> bilateral -> adaptive gamma
                 ML:          MPRNet -> DnCNN     -> Zero-DCE
```

- **Report:** [`report/report.pdf`](report/report.pdf)
- **Dataset:** [Google Drive](https://drive.google.com/drive/folders/1C3A2-z-Kemk8g0yB5dt3fDuNRf1wRnsH), containing ketchup-bottle and teddy-bear recordings in normal, blur, dim, and dim + blur conditions. The original capture set is described as 812 frames at 16 fps, 576 × 1024 resolution. For the completed experiments below, frames were sampled at **4 fps** from the **six degraded recordings**, giving **292 extracted frames** in total. Separate normal captures were retained as potential external references.

## Repository structure

```text
recon_tool/                 pipeline (`python -m recon_tool <stage> ...`)
  __main__.py               command-line interface
  stages/
    frames.py               1. extract frames using FFmpeg
    deblur/                 2. Wiener / MPRNet
    denoise/                3. bilateral / DnCNN
    exposure/               4. adaptive gamma / Zero-DCE
    colmap.py               5. camera poses and sparse point clouds
    gsplat.py               6. 3D Gaussian Splatting using NerfBaselines
compare_3dgs.py             collect 3DGS metrics across experiments
export_3dgs_results.py      export CSV, JSON, and Markdown result tables
make_3dgs_visuals.py         create a comparison montage of saved evaluation views
view_3dgs.bat                launch one saved model in the browser from Windows CMD
results/                    completed 7,000-step reconstruction results
report/                     ICASSP-format report (LaTeX and PDF)
```

Generated images, checkpoints, raw videos, and other large artifacts are kept locally and are **not committed to Git**.

Each experiment has independently processed branches:

```text
runs/<video>/00_frames/images/
runs/<video>/ml/01_deblur/images -> 02_denoise/images -> 03_exposure/images -> 04_colmap -> 05_3dgs
runs/<video>/traditional/01_deblur/images -> 02_denoise/images -> 03_exposure/images -> 04_colmap -> 05_3dgs
```

## Setup

Python 3.10+ and an NVIDIA CUDA GPU are recommended. Most image processing runs in Windows Python; COLMAP and 3DGS are executed under WSL in the tested setup.

```bash
pip install torch torchvision   # install an appropriate CUDA build for your GPU
pip install -r recon_tool/stages/denoise/requirements.txt
pip install -r recon_tool/stages/exposure/requirements.txt
pip install tqdm
```

| Model | Weights | Source |
|---|---|---|
| MPRNet | `weights/mprnet/model_deblurring.pth` | [MPRNet pretrained deblurring weights](https://github.com/swz30/MPRNet) |
| DnCNN | `recon_tool/stages/denoise/models/` | Downloaded automatically on first run |
| Zero-DCE (retrained) | `recon_tool/stages/exposure/model/zero_dce_v3.pth` | Included in the repository |

COLMAP and 3DGS use [NerfBaselines](https://github.com/nerfbaselines/nerfbaselines) with the `gsplat` Python backend. See `recon_tool/stages/colmap.py` and `recon_tool/stages/gsplat.py` for environment-specific details. The WSL configuration used CUDA, GCC 12, and gsplat's `simple_trainer.py` in `~/gsplat_source/examples`.

## Run the pipeline

From the repository root (replace paths and experiment names as needed):

```bash
python -m recon_tool extract  --name Ketchup_Blur --video path/to/video.mp4 --fps 4
python -m recon_tool deblur   --name Ketchup_Blur
python -m recon_tool denoise  --name Ketchup_Blur
python -m recon_tool exposure --name Ketchup_Blur --reference path/to/normal_light_frames
python -m recon_tool colmap   --name Ketchup_Blur
python -m recon_tool gsplat   --name Ketchup_Blur --steps 7000
python export_3dgs_results.py
```

Each stage runs both branches by default. Use `--branch ml` or `--branch traditional` where applicable to select one. Run `python -m recon_tool <stage> -h` for options. Existing 3DGS training outputs are replaced only when explicitly requested with `--overwrite`.

## Completed experiments

Six degraded videos were processed in two branches each: **12 COLMAP reconstructions and 12 trained 3DGS models**, with **7,000 training iterations per model**.

| Video | Extracted frames | COLMAP registered (ML) | COLMAP registered (traditional) |
|---|---:|---:|---:|
| Ketchup_Blur | 40 | 22 | 23 |
| Ketchup_Dim | 44 | 18 | 18 |
| Ketchup_Dim_Blur | 36 | 6 | 5 |
| Teddy_blur | 46 | 21 | 20 |
| Teddy_Dim | 71 | 43 | 43 |
| Teddy_Dim_Blur | 55 | 36 | 36 |
| **Total** | **292** | **146** | **145** |

The registration counts are branch-specific; the 146 ML views and 145 traditional views are **not a shared set of camera poses**. The most difficult case was `Ketchup_Dim_Blur`, with only 6/36 and 5/36 frames registered.

## 3DGS reconstruction metrics

Means across the six video conditions, based on the saved NerfBaselines results:

| Branch | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | MAE ↓ | MSE ↓ |
|---|---:|---:|---:|---:|---:|
| ML (MPRNet + DnCNN + Zero-DCE) | **21.83** | 0.740 | **0.312** | **0.050** | **0.010** |
| Traditional (Wiener + bilateral + gamma) | 20.37 | **0.741** | 0.317 | 0.052 | 0.014 |

Per-video PSNR comparison (higher is better):

| Video | ML PSNR (dB) | Traditional PSNR (dB) | ML minus traditional (dB) |
|---|---:|---:|---:|
| Ketchup_Blur | 23.64 | 22.33 | +1.31 |
| Ketchup_Dim | 23.37 | 22.55 | +0.82 |
| Ketchup_Dim_Blur | 21.68 | 17.71 | +3.97 |
| Teddy_blur | 21.79 | 20.42 | +1.37 |
| Teddy_Dim | 19.87 | 18.74 | +1.13 |
| Teddy_Dim_Blur | 20.64 | 20.45 | +0.19 |

Full metrics and per-branch registration details: [`results/README.md`](results/README.md), [`results/3dgs_7000_comparison.csv`](results/3dgs_7000_comparison.csv), and [`results/3dgs_7000_metrics.json`](results/3dgs_7000_metrics.json). The exported FPS field is unavailable in these saved results; it should not be interpreted as a measured frame rate.

### Evaluation limitations

- PSNR, SSIM, LPIPS, MAE, and MSE come from **NerfBaselines' internal held-out split** of the registered, branch-specific processed images.
- The two branches can register different subsets and reconstruct different camera poses. Their evaluation frames are **not guaranteed to be matched viewpoints**; numerical differences are therefore preliminary, not controlled clean-reference quality estimates.
- Separately recorded **normal-condition videos were not used as the target images** in this 3DGS evaluation.
- With only 5–6 registered cameras, `Ketchup_Dim_Blur` has limited 3D coverage. Its test split contains only **one image per branch**, so its scores are especially unstable.
- A 360° virtual camera orbit is possible, but does not imply accurate reconstruction of unobserved sides of an object.

## Inspect the 3DGS models interactively

The trained checkpoints can be opened with the [NerfBaselines browser viewer](https://nerfbaselines.github.io/docs/viewer.html). This is preferable to automatically interpolating camera paths when the COLMAP poses cover only a small part of the object. **The checkpoint directories must be available locally; they are not stored on GitHub.**

Open a WSL terminal in the repository root and run:

```bash
source ~/nerf_env/bin/activate
export PYTHONPATH="$HOME/gsplat_source/examples:${PYTHONPATH:-}"
export CC=/usr/bin/gcc-12 CXX=/usr/bin/g++-12 CUDAHOSTCXX=/usr/bin/g++-12
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2

nerfbaselines viewer \
  --checkpoint runs/Ketchup_Blur/ml/05_3dgs/checkpoint-7000 \
  --data runs/Ketchup_Blur/ml/04_colmap \
  --backend python --port 6006
```

Open **http://localhost:6006** in a Windows browser. Inspect the reconstruction using orbit or free-camera navigation. Stop the viewer using `Ctrl+C`, then change the video name and/or branch in the two paths to inspect the next model. Available video names:

```text
Ketchup_Blur       Ketchup_Dim       Ketchup_Dim_Blur
Teddy_blur         Teddy_Dim         Teddy_Dim_Blur
```

Each supports `ml` and `traditional`, giving 12 viewer configurations. The viewer supports saving a user-defined camera trajectory for rendering, but simply interpolating registered poses is **not** the same as a 360° object-centered orbit.

To compare saved evaluation renderings without launching the viewer, inspect the `predictions-7000.tar.gz` archive under each local `05_3dgs` directory. The archive contains only the evaluation views (1–6 in these experiments), not the complete range of novel viewpoints.

### Windows CMD: inspect one model at a time

From the repository root on Windows, use `view_3dgs.bat` to start the viewer for any saved experiment:

```cmd
view_3dgs.bat Ketchup_Blur ml
```

Open `http://localhost:6006` after the server starts. Use the interactive camera controls to inspect the scene; press `Ctrl+C` in CMD before switching models. For example:

```cmd
view_3dgs.bat Ketchup_Blur traditional
view_3dgs.bat Teddy_Dim ml
view_3dgs.bat Teddy_Dim traditional
```

The six accepted video names are listed above, and each has `ml` and `traditional` branches. The viewer requires the local checkpoints and the WSL environment described under Setup; it does not download models from GitHub.

### Export a quick comparison of saved evaluation images

```cmd
python make_3dgs_visuals.py
start "" "visuals\3dgs_comparison.mp4"
```

This creates a multi-panel comparison using the **held-out evaluation images already rendered by NerfBaselines**, without running 3DGS again. The individual models have only 1–6 such images in the current experiment. The resulting montage cycles through existing evaluation images; **it is not a 360° orbit or a matched-camera comparison**. For free 3D exploration, use the interactive viewer above.

The `visuals/` directory, generated videos, frame archives, and full trained checkpoints should remain local and should not be committed to Git. The metric CSV/JSON files under `results/` are the reproducible numerical summaries.

## Per-artifact findings

- **Motion blur:** MPRNet raises sharpness (variance of the Laplacian) 2.5–6× more than Wiener filtering in the reported experiments.
- **Sensor noise:** DnCNN beats the tuned bilateral filter by 2.1–3.8 dB on BSD68/Kodak24; the separable bilateral filter is 35× faster than the direct implementation at equal or better quality.
- **Exposure:** The retrained Zero-DCE reaches normal-light brightness with less flicker and is 5–6× more accurate on the reported dim recordings than the pretrained Zero-DCE baseline.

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
