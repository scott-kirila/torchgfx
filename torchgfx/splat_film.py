"""Render an MP4 from real COLMAP fitting checkpoints, with a matched-camera photo wipe."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .colmap import PinholeCamera, View, registered_images
from .device import default_device
from .fit_splats import render
from .splat import GaussianCloud, SplatPipeline


def _flight(keys, t, device):
    # Catmull-Rom interpolates the camera centers and axes at every marked pose;
    # orthonormalize the axes in PinholeCamera's look-at construction.
    eye = np.array([v.camera.eye.tolist() for v in keys])
    distance = np.linalg.norm(np.diff(eye, axis=0), axis=1)
    knots = np.r_[0, np.cumsum(np.maximum(distance, 1e-5))]
    pos = knots[-1] * (0.5 - 0.5 * math.cos(math.pi * t))
    i = min(len(keys) - 2, max(0, np.searchsorted(knots, pos, side="right") - 1))
    u = (pos - knots[i]) / (knots[i + 1] - knots[i])

    def sample(values):
        a, b, c, d = values[max(0, i - 1)], values[i], values[i + 1], values[min(len(keys) - 1, i + 2)]
        return 0.5 * (
            2 * b + (-a + c) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (-a + 3 * b - 3 * c + d) * u**3
        )

    rotation = sample([v.orientation for v in keys])
    intrinsics = (1 - u) * keys[i].camera.intrinsics + u * keys[i + 1].camera.intrinsics
    return PinholeCamera(
        sample(eye),
        rotation[:, 2],
        -rotation[:, 1],
        intrinsics,
        device,
        keys[i].camera.near,
        keys[i].camera.far,
    )


def _caption(im, left, right, font):
    # A shallow dark strip gives text consistent contrast without hiding the scene.
    out = im.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    draw.rectangle((0, h - 44, w, h), fill=(19, 25, 28))
    draw.text((20, h - 23), left, anchor="lm", font=font, fill=(246, 246, 237))
    draw.text((w - 20, h - 23), right, anchor="rm", font=font, fill=(225, 213, 170))
    return out


@torch.no_grad()
def make_film(root, checkpoints, path, device, shot_names=None):
    run = json.loads((checkpoints / "run.json").read_text())
    model = root / "sparse" / "0"
    records = registered_images(model if model.exists() else root / "sparse")
    centers = np.stack([r[1] for r in records])
    extent = np.quantile(np.linalg.norm(centers - np.median(centers, axis=0), axis=1), 0.9)
    views = {}
    for name, eye, rot, size, k, _ in records:
        camera = PinholeCamera(eye, rot[:, 2], -rot[:, 1], k, device, extent * 0.001, extent * 1000)
        views[name] = View(root / "images" / name, camera, rot, size)
    if shot_names is None:
        shot_names = run.get("shots")
    if shot_names is None:
        stop = run["heldout"][len(run["heldout"]) // 2]
        names = list(views)
        end = names.index(stop)
        start = 0 if end else len(names) - 1
        shot_names = [names[i] for i in np.linspace(start, end, min(7, abs(end - start) + 1), dtype=int)]
    if len(shot_names) < 2 or shot_names[-1] not in run["heldout"]:
        raise ValueError("The flight needs at least two cameras and must end at a held-out photograph")
    keys = [views[n] for n in shot_names]
    photo = keys[-1].image(1280)
    width, height = photo.size
    height -= height % 2
    photo = photo.resize((width, height))
    font = ImageFont.load_default(size=22)
    pipe = SplatPipeline(depth_test=False, tile_size=16 if device.type == "mps" else 8)

    def frame(cloud, camera):
        if device.type == "mps":
            fb = render(pipe, cloud, camera, width, height)
            return Image.fromarray(fb.to_uint8().numpy()[..., :3])
        # Bound temporary per-tile autograd-renderer buffers on the portable backend.
        image = Image.new("RGB", (width, height))
        for y in range(0, height, 128):
            for x in range(0, width, 128):
                w, h = min(128, width - x), min(128, height - y)
                crop = camera.crop(width, height, x, y, w, h)
                fb = render(pipe, cloud, crop, w, h)
                image.paste(Image.fromarray(fb.to_uint8().numpy()[..., :3]), (x, y))
        return image

    path.parent.mkdir(parents=True, exist_ok=True)
    fps = 24
    with NamedTemporaryFile(suffix=".mp4", dir=path.parent, delete=False) as tmp:
        draft = Path(tmp.name)
    cmd = [
        shutil.which("ffmpeg") or "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(draft),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(image, n=1):
        pixels = image.tobytes()
        for _ in range(n):
            proc.stdin.write(pixels)

    try:
        for step in run["checkpoints"]:
            cloud = GaussianCloud.load_ply(checkpoints / f"step_{step:06d}.ply", device=device)
            shot = frame(cloud, keys[0].camera)
            write(
                _caption(
                    shot,
                    "TorchGFX   /   Gaussian fitting",
                    f"Step {step:,}   ·   {len(cloud):,} splats",
                    font,
                ),
                max(1, round(132 / len(run["checkpoints"]))),
            )
        for i in range(8 * fps):
            camera = _flight(keys, i / (8 * fps - 1), device)
            shot = frame(cloud, camera)
            write(
                _caption(
                    shot,
                    "Fitted scene   /   Camera flight",
                    "Tanks and Temples · Train" if root.name == "train" else root.name,
                    font,
                )
            )
        # Re-render at the exact reserved camera rather than relying on the spline endpoint.
        prediction = frame(cloud, keys[-1].camera)
        mse = np.mean(
            ((np.asarray(prediction, dtype=np.float32) - np.asarray(photo, dtype=np.float32)) / 255) ** 2
        )
        psnr = -10 * math.log10(max(float(mse), 1e-12))
        for i in range(4 * fps):
            t = min(i / (2 * fps - 1), 1.0)
            boundary = int(width * (1 - 0.5 * (0.5 - 0.5 * math.cos(math.pi * t))))
            image = prediction.copy()
            if boundary < width:
                image.paste(photo.crop((boundary, 0, width, height)), (boundary, 0))
                ImageDraw.Draw(image).line((boundary, 0, boundary, height), fill="white", width=2)
            write(
                _caption(
                    image, "Fitted splats", f"Held-out photo  {keys[-1].path.name}   ·   {psnr:.1f} dB", font
                )
            )
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg could not encode the training film")
        draft.replace(path)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        draft.unlink(missing_ok=True)
    print(f"Saved {path}  ({keys[-1].path.name}, full-frame sRGB PSNR {psnr:.2f} dB)", flush=True)
    metadata = {
        "shots": shot_names,
        "comparison": shot_names[-1],
        "psnr_db": psnr,
        "metric": "Full-frame 8-bit sRGB PSNR before video encoding",
        "width": width,
        "height": height,
        "frames_per_second": fps,
        "checkpoint_steps": run["checkpoints"],
    }
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return psnr


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shots", nargs="+")
    parser.add_argument("--device")
    args = parser.parse_args()
    run = json.loads((args.checkpoints / "run.json").read_text())
    make_film(Path(run["source"]), args.checkpoints, args.output, default_device(args.device), args.shots)
