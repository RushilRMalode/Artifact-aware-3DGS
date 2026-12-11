# Denoising (ECE-253) — built step by step

Workflow: algorithms live in `scripts/`, all testing and analysis happens in a
Jupyter testbench in `testbench/`. A final script comes only at the end, once
the algorithms are settled.

## Layout

    Denoising/
    ├── bilateral_denoise.py   # final CLI: evaluate / denoise / noise
    ├── scripts/               # algorithms: noise, filters, metrics, data, dncnn, improved
    ├── testbench/             # Jupyter testbench (all analysis happens here)
    ├── data/                  # datasets (auto-downloaded, git-ignored) + 2 sample images
    ├── models/                # DnCNN weights (auto-downloaded, git-ignored)
    └── outputs/               # tuned params (*.json), result tables (*.csv), figures

## Setup

    python3 -m venv venv && source venv/bin/activate
    pip install -r requirements.txt

    cd testbench
    jupyter notebook step01_mean_filter.ipynb

## Roadmap (one step at a time; we move on only when the current step makes sense)

1. **Noise + mean filter + PSNR**  (done)
2. **Gaussian filter** (closer neighbours count more: the "spatial" weight)  (done)
3. **Bilateral filter**, slow and readable version (adds the "range" weight)  (done)
4. **Make it fast**, and check it against OpenCV  (done)
5. **Colour images**  (done)
6. **Proper evaluation**: tune on Set12 / McMaster, test on BSD68 / Kodak24, PSNR + SSIM, figures  (done)
7. **Final script**: `bilateral_denoise.py`  (done)
8. **DnCNN, pretrained (inference only)**: `scripts/dncnn.py`, testbench step 8, weights in `models/`  (done)

## Final script (step 7)

Run from this folder:

    python bilateral_denoise.py evaluate            # reproduce step 6: tune + test, ~8-10 min
    python bilateral_denoise.py evaluate --quick    # 4 images per set, quick check
    python bilateral_denoise.py denoise photo.jpg                 # estimate noise, pick tuned params
    python bilateral_denoise.py denoise photo.jpg --noise 25      # give the noise level yourself
    python bilateral_denoise.py denoise photo.jpg --sigma-s 1.5 --sigma-r 50   # explicit params
    python bilateral_denoise.py denoise grained.png --clean original.png   # + PSNR/SSIM report and comparison figure
    python bilateral_denoise.py denoise grained.png --clean original.png --resize 1008 0 --precision 32  # faster
    python bilateral_denoise.py noise photo.jpg                            # estimate the noise level
    python bilateral_denoise.py noise grained.png --clean original.png     # + the true noise level

`evaluate` writes outputs/final_results.csv, outputs/final_summary.png and
outputs/best_params.json (the step-6 testbench writes the same file); `denoise` uses it when it exists,
snapping to the nearest tuned noise level (15/25/50). Interpolating between levels (a LUT) is a later improvement.
`denoise` saves to outputs/testrunResults/<name>_denoised.<ext> (repeat runs get (2), (3), ..., nothing is overwritten)
and appends each run to outputs/reports/<name>_report.txt; with --clean it adds PSNR/SSIM and outputs/reports/<name>_compare.png.
Phone-size images (12 MP) take about a minute. To speed up: `--resize W H` (0 keeps the aspect ratio;
the resized noisy/clean copies are saved too; default `--resize-method nearest` keeps the noise level, `area`
averages it away) and `--precision 32` (~1.5x faster, same result to 0.001 grey levels; 16 is slower on a CPU).
The clean image is rounded to the same precision so the comparison stays apples to apples.
