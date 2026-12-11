
import argparse
import json
from pathlib import Path

from .stages.frames import run as extract_frames
from .stages.deblur import run as deblur_frames
from .stages.colmap import run as run_colmap
from .stages.gsplat import run as run_gsplat


ROOT = Path(__file__).resolve().parent.parent
MPRNET_ROOT = ROOT / "recon_tool" / "backends" / "mprnet"

DEBLUR_SCRIPT = (
    MPRNET_ROOT / "benchmark_realblur_j_wiener.py"
)
MPRNET_WEIGHTS = (
    ROOT / "weights" / "mprnet" / "model_deblurring.pth"
)


def main():
    parser = argparse.ArgumentParser(
        description="Artifact-aware 3DGS reconstruction pipeline"
    )
    sub = parser.add_subparsers(
        dest="command", required=True
    )

    # Stage 1: FFmpeg
    extract = sub.add_parser("extract")
    extract.add_argument("--video", type=Path, required=True)
    extract.add_argument("--name", required=True)
    extract.add_argument("--fps", type=float, default=2.0)
    extract.add_argument("--quality", type=int, default=2)
    extract.add_argument("--overwrite", action="store_true")

    # Stage 2: Deblurring
    deblur = sub.add_parser("deblur")
    deblur.add_argument("--name", required=True)
    deblur.add_argument(
        "--method",
        choices=["both", "mprnet", "wiener"],
        default="both",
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
        default=DEBLUR_SCRIPT,
    )
    deblur.add_argument(
        "--weights",
        type=Path,
        default=MPRNET_WEIGHTS,
    )

    # Stage 4: COLMAP
    colmap = sub.add_parser("colmap")
    colmap.add_argument("--name", required=True)
    colmap.add_argument(
        "--branch",
        choices=["both", "ml", "traditional"],
        default="both",
    )
    colmap.add_argument(
        "--input-stage",
        choices=["deblur", "exposure"],
        default="exposure",
    )
    colmap.add_argument(
        "--matcher",
        choices=["exhaustive", "sequential"],
        default="exhaustive",
    )
    colmap.add_argument("--use-gpu", action="store_true")
    colmap.add_argument("--overwrite", action="store_true")

    # Stage 5: 3D Gaussian Splatting
    gsplat = sub.add_parser("gsplat")
    gsplat.add_argument("--name", required=True)
    gsplat.add_argument(
        "--branch",
        choices=["both", "ml", "traditional"],
        default="both",
    )
    gsplat.add_argument("--steps", type=int, default=30000)
    gsplat.add_argument("--overwrite", action="store_true")
    gsplat.add_argument("--dry-run", action="store_true")

    # Execute stage
    args = parser.parse_args()
    run_dir = ROOT / "runs" / args.name

    if args.command == "extract":
        result = extract_frames(
            video_path=args.video,
            output_dir=run_dir / "00_frames" / "images",
            fps=args.fps,
            quality=args.quality,
            overwrite=args.overwrite,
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
            weights=args.weights,
        )

    elif args.command == "colmap":
        result = run_colmap(
            run_dir=run_dir,
            branch=args.branch,
            input_stage=args.input_stage,
            matcher=args.matcher,
            use_gpu=args.use_gpu,
            overwrite=args.overwrite,
        )

    elif args.command == "gsplat":
        result = run_gsplat(
            run_dir=run_dir,
            branch=args.branch,
            steps=args.steps,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
