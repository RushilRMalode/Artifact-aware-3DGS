
from pathlib import Path
import shutil
import subprocess


def run(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    fps: float = 2.0,
    quality: int = 2,
    overwrite: bool = False,
) -> dict:
    """
    Extract video frames using FFmpeg.

    Parameters
    ----------
    video_path : path to input video
    output_dir : directory where frames are saved
    fps        : frames extracted per second
    quality    : JPEG quality, 2 (high) to 31 (low)
    overwrite  : whether to replace existing frames
    """

    video_path = Path(video_path).resolve()
    output_dir = Path(output_dir).resolve()

    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg is not installed or not on PATH"
        )

    if fps <= 0:
        raise ValueError("fps must be positive")

    if not 2 <= quality <= 31:
        raise ValueError("quality must be between 2 and 31")

    output_dir.mkdir(parents=True, exist_ok=True)

    existing = list(output_dir.glob("frame_*.jpg"))

    if existing and not overwrite:
        raise FileExistsError(
            f"{len(existing)} frames already exist in "
            f"{output_dir}. Set overwrite=True to replace."
        )

    if overwrite:
        for p in existing:
            p.unlink()

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(video_path),
        "-vf", f"fps={fps:g}",
        "-q:v", str(quality),
        "-start_number", "0",
        str(output_dir / "frame_%05d.jpg"),
    ]

    subprocess.run(command, check=True)

    count = len(list(output_dir.glob("frame_*.jpg")))

    if count == 0:
        raise RuntimeError("FFmpeg extracted no frames")

    return {
        "stage": "frames",
        "input": str(video_path),
        "output": str(output_dir),
        "fps": fps,
        "quality": quality,
        "frame_count": count,
    }
