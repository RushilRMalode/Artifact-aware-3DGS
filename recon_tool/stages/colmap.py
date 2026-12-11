
import json
import shutil
import struct
import subprocess
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

STAGE_DIRS = {
    "deblur": "01_deblur",
    "denoise": "02_denoise",
    "exposure": "03_exposure",
}

def wsl_path(path):
    """Convert a Windows path to a WSL path."""
    result = subprocess.run(
        [
            "wsl.exe", "--exec",
            "wslpath", "-a", "-u", str(Path(path).resolve())
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def colmap_help(command):
    result = subprocess.run(
        ["wsl.exe", "--exec", "colmap", command, "-h"],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout + result.stderr


def gpu_option(command):
    """Support different COLMAP versions."""
    help_text = colmap_help(command)

    if command == "feature_extractor":
        candidates = [
            "--FeatureExtraction.use_gpu",
            "--SiftExtraction.use_gpu",
        ]
    else:
        candidates = [
            "--FeatureMatching.use_gpu",
            "--SiftMatching.use_gpu",
        ]

    for option in candidates:
        if option in help_text:
            return option

    raise RuntimeError(
        f"Cannot find GPU setting for COLMAP {command}"
    )


def execute(command, *args):
    print(f"\nCOLMAP: {command}", flush=True)
    subprocess.run(
        ["wsl.exe", "--exec", "colmap", command, *map(str, args)],
        check=True,
    )


def binary_count(path):
    """Read the entity count in a COLMAP binary model file."""
    with Path(path).open("rb") as f:
        return struct.unpack("<Q", f.read(8))[0]


def run_branch(
    run_dir,
    branch,
    *,
    input_stage="exposure",
    matcher="exhaustive",
    use_gpu=False,
    overwrite=False,
):
    if branch not in {"ml", "traditional"}:
        raise ValueError(f"Invalid branch: {branch}")

    if input_stage not in STAGE_DIRS:
        raise ValueError(f"Invalid input stage: {input_stage}")

    if matcher not in {"exhaustive", "sequential"}:
        raise ValueError(f"Invalid matcher: {matcher}")

    run_dir = Path(run_dir).resolve()

    source = (
        run_dir / branch /
        STAGE_DIRS[input_stage] / "images"
    )
    output = run_dir / branch / "04_colmap"

    if not source.is_dir():
        raise FileNotFoundError(
            f"Input images missing: {source}"
        )

    originals = sorted(
        p for p in source.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if len(originals) < 3:
        raise RuntimeError(
            f"COLMAP needs more overlapping views: {source}"
        )

    if output.exists():
        if not overwrite:
            raise FileExistsError(
                f"{output} already exists. "
                "Use --overwrite to rerun this branch."
            )
        shutil.rmtree(output)

    images_dir = output / "images"
    sparse_dir = output / "sparse"
    database = output / "database.db"

    images_dir.mkdir(parents=True)
    sparse_dir.mkdir(parents=True)

    for image in originals:
        relative = image.relative_to(source)
        destination = images_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, destination)

    image_wsl = wsl_path(images_dir)
    db_wsl = wsl_path(database)
    sparse_wsl = wsl_path(sparse_dir)

    print(
        f"\nBranch: {branch}\n"
        f"Source: {source}\n"
        f"Input images: {len(originals)}",
        flush=True,
    )

    # 1. Extract features. Frames come from one video,
    #    so their camera intrinsics are shared.
    execute(
        "feature_extractor",
        "--database_path", db_wsl,
        "--image_path", image_wsl,
        "--ImageReader.camera_model", "SIMPLE_RADIAL",
        "--ImageReader.single_camera", "1",
        gpu_option("feature_extractor"),
        "1" if use_gpu else "0",
    )

    # 2. Match images.
    matcher_command = (
        "exhaustive_matcher"
        if matcher == "exhaustive"
        else "sequential_matcher"
    )

    execute(
        matcher_command,
        "--database_path", db_wsl,
        gpu_option(matcher_command),
        "1" if use_gpu else "0",
    )

    # 3. Reconstruct cameras and sparse 3D points.
    execute(
        "mapper",
        "--database_path", db_wsl,
        "--image_path", image_wsl,
        "--output_path", sparse_wsl,
    )

    # COLMAP can generate multiple disconnected models.
    # Select the model containing the most cameras.
    models = [
        path for path in sparse_dir.iterdir()
        if path.is_dir()
        and (path / "cameras.bin").is_file()
        and (path / "images.bin").is_file()
        and (path / "points3D.bin").is_file()
    ]

    if not models:
        raise RuntimeError(
            f"COLMAP generated no sparse reconstruction for {branch}. "
            "Check image overlap, parallax and matching logs."
        )

    best = max(
        models,
        key=lambda path: binary_count(path / "images.bin")
    )

    registered = binary_count(best / "images.bin")
    points = binary_count(best / "points3D.bin")

    if registered < 3:
        raise RuntimeError(
            f"Only {registered} images registered in {branch}."
        )

    # Standardize the best model to sparse/0 for 3DGS.
    target = sparse_dir / "0"

    if best != target:
        if target.exists():
            target.rename(sparse_dir / "_original_0")
        shutil.copytree(best, target)

    result = {
        "branch": branch,
        "input_stage": input_stage,
        "input_images": len(originals),
        "registered_images": registered,
        "registration_percent": round(
            100 * registered / len(originals), 2
        ),
        "sparse_points": points,
        "matcher": matcher,
        "images": str(images_dir),
        "sparse_model": str(target),
        "database": str(database),
    }

    (output / "metrics.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print(
        f"\n{branch}: {registered}/{len(originals)} "
        f"images registered, {points} sparse points",
        flush=True,
    )

    return result


def run(
    run_dir,
    *,
    branch="both",
    input_stage="exposure",
    matcher="exhaustive",
    use_gpu=False,
    overwrite=False,
):
    branches = (
        ["ml", "traditional"]
        if branch == "both" else [branch]
    )

    results = {}

    for current_branch in branches:
        results[current_branch] = run_branch(
            run_dir,
            current_branch,
            input_stage=input_stage,
            matcher=matcher,
            use_gpu=use_gpu,
            overwrite=overwrite,
        )

    return results
