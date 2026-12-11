
import argparse
import json
from pathlib import Path

from .stages.frames import run as extract_frames
from .stages.deblur import run as deblur_frames


ROOT = Path(__file__).resolve().parent.parent

MPRNET_ROOT = Path(
    r"C:\Users\Legion\Desktop\ECE285\MPRNet\Deblurring"
)


def main():
    parser = argparse.ArgumentParser(
        description="Image restoration and 3DGS pipeline"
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
        default="both"
    )
    deblur.add_argument("--passes", type=int, default=3)
    deblur.add_argument(
        "--sharp-percentile", type=float, default=50
    )
    deblur.add_argument("--balance", type=float, default=0.15)
    deblur.add_argument("--min-length", type=int, default=3)
    deblur.add_argument("--max-length", type=int, default=17)
    deblur.add_argument("--tile", type=int, default=384)
    deblur.add_argument("--overlap", type=int, default=32)
    deblur.add_argument("--limit", type=int, default=0)

    deblur.add_argument(
        "--backend-script",
        type=Path,
        default=(
            MPRNET_ROOT / "benchmark_realblur_j_wiener.py"
        ),
    )
    deblur.add_argument(
        "--weights",
        type=Path,
        default=(
            MPRNET_ROOT /
            "pretrained_models/model_deblurring.pth"
        ),
    )

    args = parser.parse_args()

    if args.command == "extract":
        output = (
            ROOT / "runs" / args.name /
            "00_frames" / "images"
        )

        result = extract_frames(
            video_path=args.video,
            output_dir=output,
            fps=args.fps,
            quality=args.quality,
            overwrite=args.overwrite,
        )

    elif args.command == "deblur":
        run_dir = ROOT / "runs" / args.name

        result = deblur_frames(
            input_dir=(
                run_dir / "00_frames" / "images"
            ),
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

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
