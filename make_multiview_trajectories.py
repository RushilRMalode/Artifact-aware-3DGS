
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from nerfbaselines.datasets import load_dataset

VIDEOS = [
    "Ketchup_Blur", "Ketchup_Dim", "Ketchup_Dim_Blur",
    "Teddy_blur", "Teddy_Dim", "Teddy_Dim_Blur",
]

N_FRAMES = 120
FPS = 24
MAX_RESOLUTION = 512

out = Path("visuals/trajectories")
out.mkdir(parents=True, exist_ok=True)

for video in VIDEOS:
    for branch in ("ml", "traditional"):
        base = Path("runs") / video / branch / "04_colmap"
        cameras = {}

        # Include all registered poses, both train and test.
        for split in ("train", "test"):
            ds = load_dataset(
                str(base),
                split=split,
                features=frozenset({"color"}),
                supported_camera_models=frozenset({"pinhole"}),
            )
            cam = ds["cameras"]

            for i, image_path in enumerate(ds["image_paths"]):
                cameras[Path(image_path).name] = (
                    np.asarray(cam.poses[i]),
                    np.asarray(cam.intrinsics[i]),
                    np.asarray(cam.image_sizes[i]),
                )

        items = sorted(cameras.items())
        if len(items) < 2:
            print("SKIPPING:", video, branch)
            continue

        poses = np.stack([item[1][0] for item in items])
        intrinsics = np.stack([item[1][1] for item in items])
        original_size = items[0][1][2]

        # Preserve aspect ratio, limit rendering resolution.
        scale = min(1.0, MAX_RESOLUTION / max(original_size))
        width, height = [
            max(2, int(round(v * scale / 2) * 2))
            for v in original_size
        ]

        # Interpolate translations and rotations.
        keys = np.arange(len(poses))
        times = np.linspace(0, len(poses) - 1, N_FRAMES)

        rotations = Slerp(
            keys, Rotation.from_matrix(poses[:, :3, :3])
        )
        new_rotations = rotations(times).as_matrix()

        positions = np.stack([
            np.interp(times, keys, poses[:, axis, 3])
            for axis in range(3)
        ], axis=1)

        frames = []
        for i, t in enumerate(times):
            pose = np.column_stack((
                new_rotations[i],
                positions[i]
            ))

            intrinsic = np.array([
                np.interp(t, keys, intrinsics[:, j])
                for j in range(4)
            ])

            # Scale fx, fy, cx, cy to output resolution.
            intrinsic[[0, 2]] *= width / original_size[0]
            intrinsic[[1, 3]] *= height / original_size[1]

            frames.append({
                "pose": pose.tolist(),
                "intrinsics": intrinsic.tolist(),
            })

        trajectory = {
            "camera_model": "pinhole",
            "image_size": [width, height],
            "fps": FPS,
            "frames": frames,
            "source": None,
        }

        dest = out / f"{video}_{branch}.json"
        dest.write_text(json.dumps(trajectory), encoding="utf-8")
        print(f"{video:20} {branch:12} "
              f"{len(items)} cameras -> {N_FRAMES} views")
