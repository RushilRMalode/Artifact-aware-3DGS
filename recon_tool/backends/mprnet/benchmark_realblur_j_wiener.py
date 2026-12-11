
import argparse
import csv
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from MPRNet import MPRNet


PROJECT = Path(r"C:\Users\Legion\Desktop\ECE285\ECE_253")
DEFAULT_INPUT = PROJECT / "datasets" / "baseline" / "images"
DEFAULT_OUTPUT = PROJECT / "datasets"
DEFAULT_WEIGHTS = (
    Path(__file__).resolve().parent
    / "pretrained_models"
    / "model_deblurring.pth"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ==========================================================
# IMAGE UTILITIES
# ==========================================================

def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise RuntimeError(f"Cannot read image: {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_rgb(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)

    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    options = (
        [cv2.IMWRITE_JPEG_QUALITY, 95]
        if path.suffix.lower() in {".jpg", ".jpeg"}
        else []
    )

    if not cv2.imwrite(str(path), bgr, options):
        raise RuntimeError(f"Cannot save image: {path}")


def get_images(root):
    return sorted(
        p for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    )


# ==========================================================
# LAPLACIAN VARIANCE
# ==========================================================

def laplacian_variance(image):
    gray = cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    )

    laplacian = cv2.Laplacian(
        gray, cv2.CV_64F
    )

    return float(laplacian.var())


def calculate_threshold(image_paths, percentile):
    scores = []

    for path in tqdm(
        image_paths,
        desc="Computing Laplacian variance"
    ):
        image = read_rgb(path)
        scores.append(laplacian_variance(image))

    threshold = float(
        np.percentile(scores, percentile)
    )

    return scores, threshold


# ==========================================================
# MOTION BLUR ESTIMATION
# ==========================================================

def estimate_motion_blur(
    image,
    min_length=3,
    max_length=17
):
    gray = cv2.cvtColor(
        image, cv2.COLOR_RGB2GRAY
    ).astype(np.float32)

    h, w = gray.shape

    scale = min(
        1.0, 512.0 / max(h, w)
    )

    if scale < 1:
        gray = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA
        )

    h, w = gray.shape

    gray -= gray.mean()

    window = np.outer(
        np.hanning(h),
        np.hanning(w)
    ).astype(np.float32)

    spectrum = np.fft.fft2(
        gray * window
    )

    cepstrum = np.fft.fftshift(
        np.fft.ifft2(
            np.log(
                np.abs(spectrum) + 1e-6
            )
        ).real
    )

    cepstrum = cv2.GaussianBlur(
        np.abs(cepstrum).astype(np.float32),
        (3, 3),
        0
    )

    cy, cx = h // 2, w // 2

    yy, xx = np.indices((h, w))

    distance = np.hypot(
        xx - cx,
        yy - cy
    )

    valid = (
        (distance >= min_length * scale)
        &
        (distance <= max_length * scale)
    )

    if not valid.any():
        return min_length, 0.0

    scores = np.where(
        valid, cepstrum, -np.inf
    )

    y, x = np.unravel_index(
        np.argmax(scores),
        scores.shape
    )

    length = np.hypot(
        x - cx, y - cy
    ) / scale

    angle = np.degrees(
        np.arctan2(y - cy, x - cx)
    ) % 180

    length = int(
        np.clip(
            round(length),
            min_length,
            max_length
        )
    )

    return length, float(angle)


# ==========================================================
# WIENER FILTERING
# ==========================================================

def motion_psf(length, angle):
    length = max(3, int(length))

    size = 2 * length + 1

    psf = np.zeros(
        (size, size),
        dtype=np.float32
    )

    center = size // 2
    theta = np.deg2rad(angle)

    dx = (
        (length - 1)
        * np.cos(theta) / 2
    )

    dy = (
        (length - 1)
        * np.sin(theta) / 2
    )

    p1 = (
        int(round(center - dx)),
        int(round(center - dy))
    )

    p2 = (
        int(round(center + dx)),
        int(round(center + dy))
    )

    cv2.line(
        psf, p1, p2, 1.0, 1
    )

    psf /= max(
        float(psf.sum()), 1e-8
    )

    return psf


def wiener_deblur(
    image,
    length,
    angle,
    balance=0.15
):
    h, w = image.shape[:2]

    pad = max(32, 2 * length)

    padded = cv2.copyMakeBorder(
        image,
        pad, pad,
        pad, pad,
        cv2.BORDER_REFLECT_101
    )

    ph, pw = padded.shape[:2]

    psf = motion_psf(
        length, angle
    )

    kh, kw = psf.shape

    kernel = np.zeros(
        (ph, pw),
        dtype=np.float32
    )

    kernel[:kh, :kw] = psf

    kernel = np.roll(
        kernel, -(kh // 2), axis=0
    )

    kernel = np.roll(
        kernel, -(kw // 2), axis=1
    )

    H = np.fft.fft2(kernel)

    W = np.conj(H) / (
        np.abs(H) ** 2 + balance
    )

    output = np.empty_like(padded)

    for channel in range(3):
        source = (
            padded[:, :, channel]
            .astype(np.float32)
            / 255.0
        )

        result = np.fft.ifft2(
            np.fft.fft2(source) * W
        ).real

        output[:, :, channel] = np.clip(
            result * 255.0,
            0, 255
        ).astype(np.uint8)

    return output[
        pad:pad+h,
        pad:pad+w
    ]


# ==========================================================
# MPRNET
# ==========================================================

def load_mprnet(weights, device):
    model = MPRNet()

    checkpoint = torch.load(
        str(weights),
        map_location="cpu",
        weights_only=False
    )

    state = checkpoint.get(
        "state_dict", checkpoint
    )

    state = {
        key.removeprefix("module."): value
        for key, value in state.items()
    }

    model.load_state_dict(
        state, strict=True
    )

    return model.to(device).eval()


def mprnet_patch(model, image, device):
    h, w = image.shape[:2]

    tensor = torch.from_numpy(
        np.ascontiguousarray(image)
    ).permute(2, 0, 1)

    tensor = (
        tensor.unsqueeze(0)
        .to(
            device=device,
            dtype=torch.float32
        )
        / 255.0
    )

    pad_h = (-h) % 8
    pad_w = (-w) % 8

    if pad_h or pad_w:
        tensor = F.pad(
            tensor,
            (0, pad_w, 0, pad_h),
            mode="replicate"
        )

    with torch.inference_mode():
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(device.type == "cuda")
        ):
            prediction = model(tensor)

        if isinstance(
            prediction, (list, tuple)
        ):
            prediction = prediction[0]

        prediction = (
            prediction[:, :, :h, :w]
            .float()
            .clamp(0, 1)
        )

    return (
        prediction[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy()
        .__mul__(255)
        .round()
        .astype(np.uint8)
    )


def mprnet_deblur(
    model,
    image,
    device,
    tile=384,
    overlap=32
):
    h, w = image.shape[:2]

    output = np.empty_like(image)

    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y2 = min(y + tile, h)
            x2 = min(x + tile, w)

            py1 = max(0, y - overlap)
            px1 = max(0, x - overlap)

            py2 = min(
                h, y2 + overlap
            )

            px2 = min(
                w, x2 + overlap
            )

            patch = image[
                py1:py2, px1:px2
            ]

            restored = mprnet_patch(
                model, patch, device
            )

            output[y:y2, x:x2] = restored[
                y-py1:y2-py1,
                x-px1:x2-px1
            ]

    return output


# ==========================================================
# ADAPTIVE MULTI-PASS DEBLURRING
# ==========================================================

def process_method(
    method,
    images,
    input_root,
    output_root,
    model,
    device,
    args,
    records
):
    current_paths = images

    method_folder = (
        "Ketchup_wiener"
        if method == "wiener"
        else "Ketchup_mprnet"
    )

    for pass_num in range(
        1, args.passes + 1
    ):
        print(
            f"\n{method.upper()} "
            f"PASS {pass_num}/{args.passes}"
        )

        # Recompute variance on previous-pass outputs.
        scores, threshold = calculate_threshold(
            current_paths,
            args.sharp_percentile
        )

        print(
            f"Adaptive threshold: "
            f"{threshold:.4f}"
        )

        destination_root = (
            output_root
            / method_folder
            / f"pass_{pass_num:02d}"
            / "images"
        )

        next_paths = []
        applied_count = 0

        for original, current_path, score in tqdm(
            zip(images, current_paths, scores),
            total=len(images),
            desc=f"{method} pass {pass_num}"
        ):
            relative = original.relative_to(
                input_root
            )

            destination = (
                destination_root / relative
            )

            destination.parent.mkdir(
                parents=True, exist_ok=True
            )

            row = records[
                relative.as_posix()
            ]

            prefix = (
                f"{method}_pass{pass_num}"
            )

            applied = score < threshold

            row[
                f"{prefix}_laplacian_before"
            ] = round(score, 5)

            row[
                f"{prefix}_threshold"
            ] = round(threshold, 5)

            row[
                f"{prefix}_applied"
            ] = applied

            start = time.perf_counter()

            if applied:
                current = read_rgb(
                    current_path
                )

                if method == "wiener":
                    length, angle = (
                        estimate_motion_blur(
                            current,
                            args.min_length,
                            args.max_length
                        )
                    )

                    restored = wiener_deblur(
                        current,
                        length,
                        angle,
                        args.balance
                    )

                    row[
                        f"{prefix}_length"
                    ] = length

                    row[
                        f"{prefix}_angle"
                    ] = round(angle, 3)

                else:
                    restored = mprnet_deblur(
                        model,
                        current,
                        device,
                        args.tile,
                        args.overlap
                    )

                    if device.type == "cuda":
                        torch.cuda.synchronize()

                save_rgb(
                    destination, restored
                )

                after = laplacian_variance(
                    restored
                )

                applied_count += 1

            else:
                # Copy without JPEG recompression.
                shutil.copy2(
                    current_path,
                    destination
                )

                after = score

                if method == "wiener":
                    row[
                        f"{prefix}_length"
                    ] = 0

                    row[
                        f"{prefix}_angle"
                    ] = 0.0

            row[
                f"{prefix}_laplacian_after"
            ] = round(after, 5)

            row[
                f"{prefix}_seconds"
            ] = round(
                time.perf_counter() - start,
                3
            )

            next_paths.append(destination)

        print(
            f"Pass {pass_num}: "
            f"deblurred {applied_count}/"
            f"{len(images)} images"
        )

        current_paths = next_paths

    # Final result alias
    for original, last_path in zip(
        images, current_paths
    ):
        relative = original.relative_to(
            input_root
        )

        final_path = (
            output_root
            / method_folder
            / "images"
            / relative
        )

        final_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copy2(
            last_path,
            final_path
        )


# ==========================================================
# MAIN
# ==========================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT
    )

    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS
    )

    parser.add_argument(
        "--method",
        choices=["both", "wiener", "mprnet"],
        default="both"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0
    )

    parser.add_argument(
        "--passes",
        type=int,
        default=3
    )

    parser.add_argument(
        "--sharp-percentile",
        type=float,
        default=50
    )

    parser.add_argument(
        "--balance",
        type=float,
        default=0.15
    )

    parser.add_argument(
        "--min-length",
        type=int,
        default=3
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=17
    )

    parser.add_argument(
        "--tile",
        type=int,
        default=384
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=32
    )

    args = parser.parse_args()

    if args.passes < 1:
        parser.error(
            "--passes must be >= 1"
        )

    if not 0 <= args.sharp_percentile <= 100:
        parser.error(
            "--sharp-percentile must be 0-100"
        )

    if args.balance <= 0:
        parser.error(
            "--balance must be positive"
        )

    if not 3 <= args.min_length <= args.max_length:
        parser.error(
            "Invalid blur length range"
        )

    if args.tile < 1 or args.overlap < 0:
        parser.error(
            "Invalid tile settings"
        )

    if not args.input.is_dir():
        raise FileNotFoundError(
            args.input
        )

    images = get_images(
        args.input
    )

    if args.limit > 0:
        images = images[
            :args.limit
        ]

    if not images:
        raise RuntimeError(
            "No images found"
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = None

    if args.method in ("both", "mprnet"):
        if not args.weights.is_file():
            raise FileNotFoundError(
                args.weights
            )

        model = load_mprnet(
            args.weights, device
        )

    records = {
        p.relative_to(
            args.input
        ).as_posix(): {
            "image": p.relative_to(
                args.input
            ).as_posix()
        }
        for p in images
    }

    methods = (
        ["wiener", "mprnet"]
        if args.method == "both"
        else [args.method]
    )

    for method in methods:
        process_method(
            method,
            images,
            args.input,
            args.output,
            model,
            device,
            args,
            records
        )

    csv_path = (
        args.output
        / "Ketchup_deblurring_metrics.csv"
    )

    csv_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fields = list(dict.fromkeys(
        key
        for row in records.values()
        for key in row
    ))

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(
            records.values()
        )

    print(
        f"\nFinished: {args.output}"
    )

    print(
        f"Metrics: {csv_path}"
    )


if __name__ == "__main__":
    main()
