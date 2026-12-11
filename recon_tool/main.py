
import argparse
import json
from pathlib import Path

from .stages.frames import run as extract_frames
from .stages.deblur import run as deblur_frames


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

BACKENDS_ROOT = ROOT / "recon_tool" / "backends"

MPRNET_ROOT = BACKENDS_ROOT / "mprnet"

DEBLUR_SCRIPT = (
    MPRNET_ROOT / "benchmark_realblur_j_wiener.py"
)

MPRNET_WEIGHTS = (
    ROOT / "weights" / "mprnet" / "model_deblurring.pth"
)


# ---------------------------------------------------------
# CLI
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Image restoration and 3DGS pipeline"
    )

    sub = parser.add_subparsers(
        dest="command",
        required=True
    )

    # -----------------------------------------------------
    # Stage 1: Video frame extraction
    # -----------------------------------------------------

    extract = sub.add_parser(
        "extract",
        help="Extract frames from a video using FFmpeg"
    )

    extract.add_argument(
        "--video",
        type=Path,
        required=True
    )

    extract.add_argument(
        "--name",
        type=str,
        required=True
    )

    extract.add_argument(
        "--fps",
        type=float,
        default=2.0
    )

    extract.add_argument(
        "--quality",
        type=int,
        default=2
    )

    extract.add_argument(
        "--overwrite",
        action="store_true"
    )

    # -----------------------------------------------------
    # Stage 2: Deblurring
    # -----------------------------------------------------

    deblur = sub.add_parser(
        "deblur",
        help="Run MPRNet and/or Wiener deblurring"
    )

    deblur.add_argument(
        "--name",
        type=str,
        required=True
    )

    deblur.add_argument(
        "--method",
        choices=["both", "mprnet", "wiener"],
        default="both"
    )

    deblur.add_argument(
        "--passes",
        type=int,
        default=3
    )

    deblur.add_argument(
        "--sharp-percentile",
        type=float,
        default=50.0
    )

    # Wiener-specific parameters

    deblur.add_argument(
        "--balance",
        type=float,
        default=0.15
    )

    deblur.add_argument(
        "--min-length",
        type=int,
        default=3
    )

    deblur.add_argument(
        "--max-length",
        type=int,
        default=17
    )

    # MPRNet-specific parameters

    deblur.add_argument(
        "--tile",
        type=int,
        default=384
    )

    deblur.add_argument(
        "--overlap",
        type=int,
        default=32
    )

    # General parameters

    deblur.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum images to process; 0 means all"
    )

    deblur.add_argument(
        "--backend-script",
        type=Path,
        default=DEBLUR_SCRIPT,
        help="Path to deblurring backend implementation"
    )

    deblur.add_argument(
        "--weights",
        type=Path,
        default=MPRNET_WEIGHTS,
        help="Path to pretrained MPRNet weights"
    )

    # -----------------------------------------------------
    # Execute selected command
    # -----------------------------------------------------

    args = parser.parse_args()

    if args.command == "extract":

        output_dir = (
            ROOT
            / "runs"
            / args.name
            / "00_frames"
            / "images"
        )

        result = extract_frames(
            video_path=args.video,
            output_dir=output_dir,
            fps=args.fps,
            quality=args.quality,
            overwrite=args.overwrite
        )

    elif args.command == "deblur":

        run_dir = ROOT / "runs" / args.name

        input_dir = (
            run_dir
            / "00_frames"
            / "images"
        )

        result = deblur_frames(
            input_dir=input_dir,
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

    else:
        parser.error(
            f"Unsupported command: {args.command}"
        )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
