
import argparse
import json
from pathlib import Path

from .stages.frames import run as extract_frames
from .stages.deblur import run as deblur_frames
from .stages.denoise import run as run_denoise
from .stages.exposure import run as correct_exposure
from .stages.colmap import run as run_colmap
from .stages.gsplat import run as run_gsplat


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
MPRNET_ROOT = ROOT / "recon_tool" / "stages" / "deblur"

DEBLUR_SCRIPT = MPRNET_ROOT / "benchmark_realblur_j_wiener.py"
MPRNET_WEIGHTS = ROOT / "weights" / "mprnet" / "model_deblurring.pth"
ZERO_DCE_WEIGHTS = (
    ROOT / "recon_tool" / "stages" / "exposure" / "model" / "zero_dce_v3.pth"
)


def main():
    parser = argparse.ArgumentParser(
        description="Artifact-aware 3DGS reconstruction pipeline"
    )

    sub = parser.add_subparsers(
        dest="command",
        required=True
    )

    # -----------------------------------------------------
    # Stage 1: FFmpeg extraction
    # -----------------------------------------------------

    extract = sub.add_parser("extract")
    extract.add_argument("--video", type=Path, required=True)
    extract.add_argument("--name", required=True)
    extract.add_argument("--fps", type=float, default=2.0)
    extract.add_argument("--quality", type=int, default=2)
    extract.add_argument("--overwrite", action="store_true")

    # -----------------------------------------------------
    # Stage 2: Deblurring
    # -----------------------------------------------------

    deblur = sub.add_parser("deblur")
    deblur.add_argument("--name", required=True)
    deblur.add_argument(
        "--method",
        choices=["both", "mprnet", "wiener"],
        default="both"
    )
    deblur.add_argument("--passes", type=int, default=3)
    deblur.add_argument("--sharp-percentile", type=float, default=50)
    deblur.add_argument("--balance", type=float, default=0.15)
    deblur.add_argument("--min-length", type=int, default=3)
    deblur.add_argument("--max-length", type=int, default=17)
    deblur.add_argument("--tile", type=int, default=384)
    deblur.add_argument("--overlap", type=int, default=32)
    deblur.add_argument("--limit", type=int, default=0)
    deblur.add_argument(
        "--backend-script",
        type=Path,
        default=DEBLUR_SCRIPT
    )
    deblur.add_argument(
        "--weights",
        type=Path,
        default=MPRNET_WEIGHTS
    )

    # -----------------------------------------------------
    # Stage 3: Denoising
    # -----------------------------------------------------

    denoise = sub.add_parser("denoise")
    denoise.add_argument("--name", required=True)
    denoise.add_argument(
        "--method",
        choices=["both", "dncnn", "bilateral"],
        default="both"
    )
    denoise.add_argument("--limit", type=int, default=0)
    denoise.add_argument("--overwrite", action="store_true")

    # Bilateral filtering parameters
    denoise.add_argument("--noise", type=float, default=None)
    denoise.add_argument("--sigma-s", type=float, default=None)
    denoise.add_argument("--sigma-r", type=float, default=None)
    denoise.add_argument("--passes", type=int, default=1)
    denoise.add_argument(
        "--bilateral-mode",
        choices=["adaptive", "separable", "direct"],
        default="adaptive",
        help="adaptive: separable filter, strength follows the measured noise; "
             "separable: tuned separable filter; direct: original 2D bilateral"
    )
    denoise.add_argument(
        "--gate", action="store_true",
        help="copy frames whose noise is at/below the sequence threshold unchanged"
    )
    denoise.add_argument(
        "--precision",
        type=int,
        choices=[32, 64],
        default=32
    )

    # DnCNN parameters
    denoise.add_argument("--tile", type=int, default=384)
    denoise.add_argument("--overlap", type=int, default=32)
    denoise.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto"
    )

    # -----------------------------------------------------
    # Stage 4: Exposure correction
    # -----------------------------------------------------

    exposure = sub.add_parser("exposure")
    exposure.add_argument("--name", required=True)
    exposure.add_argument(
        "--branch",
        choices=["both", "ml", "traditional"],
        default="both"
    )
    exposure.add_argument(
        "--input-stage",
        choices=["auto", "denoise", "deblur"],
        default="auto"
    )
    exposure.add_argument(
        "--target",
        choices=["auto", "median", "fixed", "reference"],
        default="auto"
    )
    exposure.add_argument("--reference", type=Path, default=None)
    exposure.add_argument("--fixed-mu", type=float, default=0.46)
    exposure.add_argument(
        "--weights",
        type=Path,
        default=ZERO_DCE_WEIGHTS
    )

    # Optional post-processing (off by default)
    exposure.add_argument(
        "--post-denoise",
        type=int,
        nargs=2,
        default=[0, 0],
        metavar=("H", "H_COLOR")
    )
    exposure.add_argument("--tone-match", action="store_true")
    exposure.add_argument("--colour-strength", type=float, default=0.6)
    exposure.add_argument("--exposure-scale", type=float, default=1.0)
    exposure.add_argument("--brightness-iters", type=int, default=4)
    exposure.add_argument("--limit", type=int, default=0)
    exposure.add_argument("--overwrite", action="store_true")

    # -----------------------------------------------------
    # Stage 5: COLMAP reconstruction
    # -----------------------------------------------------

    colmap = sub.add_parser("colmap")
    colmap.add_argument("--name", required=True)
    colmap.add_argument(
        "--branch",
        choices=["both", "ml", "traditional"],
        default="both"
    )
    colmap.add_argument(
        "--input-stage",
        choices=["deblur", "denoise", "exposure"],
        default="exposure"
    )
    colmap.add_argument(
        "--matcher",
        choices=["exhaustive", "sequential"],
        default="exhaustive"
    )
    colmap.add_argument("--use-gpu", action="store_true")
    colmap.add_argument("--overwrite", action="store_true")

    # -----------------------------------------------------
    # Stage 6: 3D Gaussian Splatting
    # -----------------------------------------------------

    gsplat = sub.add_parser("gsplat")
    gsplat.add_argument("--name", required=True)
    gsplat.add_argument(
        "--branch",
        choices=["both", "ml", "traditional"],
        default="both"
    )
    gsplat.add_argument("--steps", type=int, default=30000)
    gsplat.add_argument("--overwrite", action="store_true")
    gsplat.add_argument("--dry-run", action="store_true")

    # -----------------------------------------------------
    # Execute selected stage
    # -----------------------------------------------------

    args = parser.parse_args()
    run_dir = ROOT / "runs" / args.name

    if args.command == "extract":

        result = extract_frames(
            video_path=args.video,
            output_dir=run_dir / "00_frames" / "images",
            fps=args.fps,
            quality=args.quality,
            overwrite=args.overwrite
        )

    elif args.command == "deblur":

        result = deblur_frames(
            input_dir=run_dir / "00_frames" / "images",
            run_dir=run_dir,
            method=args.method,
            passes=args.passes,
            sharp_percentile=args.sharp_percentile,
            balance=args.balance,
            min_length=args.min_length,
            max_length=args.max_length,
            tile=args.tile,
            overlap=args.overlap,
            limit=args.limit,
            backend_script=args.backend_script,
            weights=args.weights
        )

    elif args.command == "denoise":

        result = run_denoise(
            run_dir=run_dir,
            method=args.method,
            limit=args.limit,
            overwrite=args.overwrite,
            noise=args.noise,
            sigma_s=args.sigma_s,
            sigma_r=args.sigma_r,
            passes=args.passes,
            precision=args.precision,
            tile=args.tile,
            overlap=args.overlap,
            device=args.device,
            bilateral_mode=args.bilateral_mode,
            gate=args.gate
        )

    elif args.command == "exposure":

        result = correct_exposure(
            run_dir=run_dir,
            branch=args.branch,
            input_stage=args.input_stage,
            target=args.target,
            reference_dir=args.reference,
            fixed_mu=args.fixed_mu,
            weights=args.weights,
            post_denoise=tuple(args.post_denoise),
            tone_match=args.tone_match,
            colour_strength=args.colour_strength,
            exposure_scale=args.exposure_scale,
            brightness_iters=args.brightness_iters,
            limit=args.limit,
            overwrite=args.overwrite
        )

    elif args.command == "colmap":

        result = run_colmap(
            run_dir=run_dir,
            branch=args.branch,
            input_stage=args.input_stage,
            matcher=args.matcher,
            use_gpu=args.use_gpu,
            overwrite=args.overwrite
        )

    elif args.command == "gsplat":

        result = run_gsplat(
            run_dir=run_dir,
            branch=args.branch,
            steps=args.steps,
            overwrite=args.overwrite,
            dry_run=args.dry_run
        )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
