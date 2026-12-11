import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path


REQUIRED_MODEL_FILES = (
    "cameras.bin",
    "images.bin",
    "points3D.bin",
)


def linux_path(path):
    """Convert local paths to paths accessible in WSL."""
    path = Path(path).resolve()

    if os.name != "nt":
        return str(path)

    result = subprocess.run(
        ["wsl.exe", "--exec", "wslpath", "-a", "-u", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def run_branch(
    run_dir,
    branch,
    *,
    steps=30000,
    overwrite=False,
    dry_run=False,
):
    if branch not in ("ml", "traditional"):
        raise ValueError("Invalid branch")

    if steps < 1:
        raise ValueError("steps must be positive")

    run_dir = Path(run_dir).resolve()

    dataset = run_dir / branch / "04_colmap"
    sparse = dataset / "sparse" / "0"
    images = dataset / "images"
    output = run_dir / branch / "05_3dgs"

    if not images.is_dir():
        raise FileNotFoundError(images)

    for filename in REQUIRED_MODEL_FILES:
        if not (sparse / filename).is_file():
            raise FileNotFoundError(sparse / filename)

    # Record the reconstruction used for training.
    colmap_metrics = dataset / "metrics.json"
    registration = {}

    if colmap_metrics.is_file():
        registration = json.loads(
            colmap_metrics.read_text(encoding="utf-8")
        )

    # The explicit loader avoids format ambiguity.
    metadata = {
        "loader": "colmap",
        "id": "artifact-aware-3dgs",
        "scene": f"{run_dir.name}-{branch}",
    }

    # Training through the installed gsplat backend.
    command = [
        "nerfbaselines",
        "train",
        "--method", "gsplat",
        "--backend", "python",
        "--data", linux_path(dataset),
        "--output", linux_path(output),
        "--logger", "tensorboard",
        "--set", f"max_steps={steps}",
    ]

    # Environment previously configured for your WSL GPU.
    script = "\n".join([
        "set -eo pipefail",
        'source "$HOME/nerf_env/bin/activate"',
        'export PYTHONPATH="$HOME/gsplat_source/examples:${PYTHONPATH:-}"',
        'export CUDA_HOME=/usr/local/cuda-12.1',
        'export PATH="$CUDA_HOME/bin:$PATH"',
        'export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"',
        'export CC=/usr/bin/gcc-12',
        'export CXX=/usr/bin/g++-12',
        'export CUDAHOSTCXX=/usr/bin/g++-12',
        'export TORCH_CUDA_ARCH_LIST=8.6',
        'export MAX_JOBS=2',
        shlex.join(command),
    ])

    launcher = (
        ["wsl.exe", "--exec", "bash", "-lc", script]
        if os.name == "nt"
        else ["bash", "-lc", script]
    )

    print(f"\n3DGS branch: {branch}", flush=True)
    print(f"COLMAP dataset: {dataset}", flush=True)
    print(f"Training output: {output}", flush=True)
    print(f"Iterations: {steps}", flush=True)

    if dry_run:
        print("\nWSL training script:\n" + script)
        return {
            "branch": branch,
            "status": "dry_run",
            "output": str(output),
        }

    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"{output} already contains data. "
                "Use --overwrite to replace it."
            )
        shutil.rmtree(output)

    output.mkdir(parents=True, exist_ok=True)

    (dataset / "nb-info.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    configuration = {
        "stage": "3dgs",
        "branch": branch,
        "method": "gsplat",
        "backend": "python",
        "steps": steps,
        "input_dataset": str(dataset),
        "output": str(output),
        "colmap_registration": registration,
        "status": "started",
    }

    config_file = output / "run_config.json"
    config_file.write_text(
        json.dumps(configuration, indent=2),
        encoding="utf-8",
    )

    try:
        subprocess.run(launcher, check=True)
    except subprocess.CalledProcessError:
        configuration["status"] = "failed"
        config_file.write_text(
            json.dumps(configuration, indent=2),
            encoding="utf-8",
        )
        raise

    checkpoints = sorted(
        str(p)
        for p in output.glob("checkpoint-*")
        if p.is_dir()
    )

    configuration["status"] = "completed"
    configuration["checkpoints"] = checkpoints

    config_file.write_text(
        json.dumps(configuration, indent=2),
        encoding="utf-8",
    )

    print(f"\nCompleted 3DGS: {branch}", flush=True)

    return configuration


def run(
    run_dir,
    *,
    branch="both",
    steps=30000,
    overwrite=False,
    dry_run=False,
):
    if branch not in ("both", "ml", "traditional"):
        raise ValueError("Invalid branch")

    branches = (
        ["ml", "traditional"]
        if branch == "both"
        else [branch]
    )

    results = {}

    for current in branches:
        results[current] = run_branch(
            run_dir,
            current,
            steps=steps,
            overwrite=overwrite,
            dry_run=dry_run,
        )

    return results
