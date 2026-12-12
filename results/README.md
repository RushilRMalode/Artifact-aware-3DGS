# ML vs Traditional: 3DGS Results

Six videos, two preprocessing branches, 7,000 gsplat iterations each.

| Video | Branch | Extracted | Registered | PSNR | SSIM | LPIPS | MAE | MSE | FPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ketchup_Blur | ml | 40 | 22 | 23.6353 | 0.7881 | 0.2079 | 0.0396 | 0.0043 | N/A |
| Ketchup_Blur | traditional | 40 | 23 | 22.3278 | 0.7757 | 0.2093 | 0.0416 | 0.0062 | N/A |
| Ketchup_Dim | ml | 44 | 18 | 23.3661 | 0.7732 | 0.3556 | 0.0545 | 0.0105 | N/A |
| Ketchup_Dim | traditional | 44 | 18 | 22.5450 | 0.7640 | 0.3607 | 0.0593 | 0.0138 | N/A |
| Ketchup_Dim_Blur | ml | 36 | 6 | 21.6781 | 0.6995 | 0.2865 | 0.0406 | 0.0068 | N/A |
| Ketchup_Dim_Blur | traditional | 36 | 5 | 17.7118 | 0.7736 | 0.2937 | 0.0439 | 0.0169 | N/A |
| Teddy_blur | ml | 46 | 21 | 21.7860 | 0.7587 | 0.3101 | 0.0511 | 0.0130 | N/A |
| Teddy_blur | traditional | 46 | 20 | 20.4187 | 0.7558 | 0.3081 | 0.0471 | 0.0095 | N/A |
| Teddy_Dim | ml | 71 | 43 | 19.8684 | 0.6947 | 0.3695 | 0.0591 | 0.0142 | N/A |
| Teddy_Dim | traditional | 71 | 43 | 18.7402 | 0.6698 | 0.3864 | 0.0624 | 0.0192 | N/A |
| Teddy_Dim_Blur | ml | 55 | 36 | 20.6409 | 0.7230 | 0.3393 | 0.0528 | 0.0136 | N/A |
| Teddy_Dim_Blur | traditional | 55 | 36 | 20.4474 | 0.7072 | 0.3432 | 0.0551 | 0.0165 | N/A |

## Evaluation notes

- PSNR/SSIM: higher is better.
- LPIPS/MAE/MSE: lower is better.
- FPS: higher is better.
- Metrics come from NerfBaselines' internal evaluation split.
- ML and traditional branches may register different images.
- Reference images are branch-specific processed frames.
- These metrics are preliminary, not a common clean-reference benchmark.
- Separately captured normal videos are not included in this evaluation.
