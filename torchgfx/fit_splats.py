"""Fit Gaussian splats to a masked object capture or an undistorted COLMAP scene."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .device import default_device
from .math3d import Camera
from .resources import Framebuffer
from .splat import GaussianCloud, GaussianTrainer, SplatPipeline

BUNDLED_CAPTURE = Path(__file__).parent / "data" / "linemod_duck" / "capture.json"
BACKGROUND = (0.13, 0.15, 0.17)


@dataclass
class Photo:
    name: str
    camera: Camera
    rgb: torch.Tensor  # sRGB composited onto BACKGROUND
    alpha: torch.Tensor


@dataclass
class Capture:
    name: str
    train: list[Photo]
    heldout: list[Photo]

    @property
    def train_count(self):
        return len(self.train)


def load_capture(manifest: Path, device: torch.device, fit_size: int = 112) -> Capture:
    """Keep evaluation photos at native resolution. Training photos retain their aspect."""
    spec = json.loads(manifest.read_text())
    train, heldout = [], []
    seen = set()
    for frame in spec["frames"]:
        path = (manifest.parent / frame["file"]).resolve()
        split = frame["split"]
        if split not in ("train", "heldout") or path in seen:
            raise ValueError(f"Invalid split or duplicate photograph: {path.name}")
        seen.add(path)
        with Image.open(path) as source:
            if "A" not in source.getbands():
                raise ValueError(f"{path.name} needs a foreground alpha mask")
            photo = source.convert("RGBA")
        if split == "train":
            photo.thumbnail((fit_size, fit_size), Image.Resampling.LANCZOS)
        rgba = torch.from_numpy(np.array(photo)).to(device=device, dtype=torch.float32) / 255
        alpha = rgba[..., 3:4]
        rgb = rgba[..., :3] * alpha + rgba.new_tensor(BACKGROUND) * (1 - alpha)
        camera = Camera.create(
            eye=tuple(frame["eye"]), target=tuple(frame.get("target", (0., 0., 0.))),
            up=tuple(frame.get("up", (0., 1., 0.))), fov_deg=frame["fov_y_deg"],
            aspect=photo.width / photo.height, device=device,
        )
        (train if split == "train" else heldout).append(Photo(path.name, camera, rgb, alpha))
    if len(train) < 2 or not heldout:
        raise ValueError("The capture needs at least two training photographs and a held-out photograph")
    return Capture(spec["name"], train, heldout)


@torch.no_grad()
def initialize_cloud(photos: list[Photo], count: int) -> GaussianCloud:
    """Seed splats on the visual hull of the training silhouettes in the unit box."""
    grid_size = 48
    axis = torch.linspace(-1, 1, grid_size)
    xyz = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)
    points = F.pad(xyz, (0, 1), value=1.)
    votes = torch.zeros(len(xyz), dtype=torch.int32)
    for photo in photos:
        clip = points @ photo.camera.vp.detach().cpu().T
        ndc = clip[:, :3] / clip[:, 3:4].clamp_min(1e-6)
        mask = photo.alpha[..., 0].cpu()
        h, w = mask.shape
        x = ((1 + ndc[:, 0]) * (w / 2)).floor().long()
        y = ((1 - ndc[:, 1]) * (h / 2)).floor().long()
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (ndc[:, 2] >= 0) & (ndc[:, 2] <= 1)
        votes += valid & (mask[y.clamp(0, h - 1), x.clamp(0, w - 1)] > .5)

    inside = (votes >= math.ceil(.90 * len(photos))).reshape((grid_size,) * 3)
    # A point belongs to the shell when at least one neighbor lies outside.
    outside = F.pad((~inside).float()[None, None], (1,) * 6, value=1.)
    shell = inside & (F.max_pool3d(outside, 3, stride=1)[0, 0] > 0)
    surface = xyz[shell.flatten()]
    if not len(surface):
        raise ValueError("Training masks have no common volume. Check camera poses and the [-1, 1] object bounds.")
    generator = torch.Generator().manual_seed(7)
    perm = torch.randperm(len(surface), generator=generator)
    means = surface[perm.repeat(math.ceil(count / len(surface)))[:count]]
    means += (torch.rand(means.shape, generator=generator) - .5) * (2 / grid_size)
    cloud = GaussianCloud.random_cloud(
        num_points=count, scale_mean=1.5 / math.sqrt(count), opacity=.55,
        sh_degree=1, trainable=True, seed=7, device=photos[0].rgb.device,
    )
    cloud.means3d.copy_(means)
    return cloud


def render(pipe: SplatPipeline, cloud: GaussianCloud, camera: Camera, w: int, h: int) -> Framebuffer:
    clear = Framebuffer.create(w, h, clear_color=(*BACKGROUND, 0.), device=cloud.device)
    return pipe(clear, cloud, camera)


def fit(cloud: GaussianCloud, photos: list[Photo], steps: int) -> None:
    trainer = GaussianTrainer(cloud, lr_means=.006, lr_scales=.014, lr_colors=.030, lr_opacities=.035, lr_quats=.008)
    pipe = SplatPipeline(depth_test=False)
    rates = [group["lr"] for group in trainer.optimizer.param_groups]
    order = list(range(len(photos)))
    sampler = random.Random(19)
    for step in range(steps):
        index = step % len(order)
        if index == 0:
            sampler.shuffle(order)
        photo = photos[order[index]]
        h, w = photo.rgb.shape[:2]
        for group, rate in zip(trainer.optimizer.param_groups, rates):
            group["lr"] = rate * (.18 + .82 * .5 * (1 + math.cos(math.pi * step / steps)))
        trainer.zero_grad()
        image = render(pipe, cloud, photo.camera, w, h).color
        loss_rgb = ((image[..., :3] - photo.rgb).abs() * (1 + 2 * photo.alpha)).mean()
        loss = loss_rgb + .28 * F.l1_loss(image[..., 3:4], photo.alpha)
        loss.backward()
        trainer.step()
        if step == 0 or (step + 1) % 60 == 0 or step + 1 == steps:
            print(f"  Step {step+1:>3}/{steps}   Training loss {loss.item():.4f}", flush=True)


@torch.no_grad()
def compare(pipe: SplatPipeline, cloud: GaussianCloud, photo: Photo) -> tuple[Framebuffer, float]:
    """Measure sRGB PSNR on the held-out object's mask, at the photo's native size."""
    h, w = photo.rgb.shape[:2]
    fb = render(pipe, cloud, photo.camera, w, h)
    mask = photo.alpha[..., 0] >= .5
    if not mask.any():
        raise ValueError(f"Held-out photograph {photo.name} has an empty foreground mask")
    mse = (fb.color[..., :3].clamp(0, 1) - photo.rgb).square()[mask].mean().item()
    return fb, -10 * math.log10(max(mse, 1e-12))


def export_ply(cloud: GaussianCloud, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".ply", delete=False) as f:
        tmp = Path(f.name)
    try:
        cloud.save_ply(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--capture", type=Path, default=BUNDLED_CAPTURE, help="Path to a capture.json")
    source.add_argument("--colmap", type=Path, help="Undistorted scene containing images/ and sparse/0/")
    parser.add_argument("--width", type=int, default=576, help="COLMAP training image width")
    parser.add_argument("--clip", type=Path, help="Write a COLMAP training and fly-around MP4")
    parser.add_argument("--shots", nargs="+", help="Ordered registered camera filenames for the flight; end on a held-out view")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--splats", type=int)
    parser.add_argument("--no-viewer", action="store_true", help="Fit, evaluate, and export without opening SDL")
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 1800 if args.colmap else 480
    if args.output is None:
        args.output = Path("outputs") / (f"{args.colmap.name}.ply" if args.colmap else "fitted_duck.ply")
    if args.steps < 1 or (args.splats is not None and args.splats < 1) or args.width < 16:
        parser.error("--steps and --splats must be positive and --width must be at least 16")
    if args.output.suffix.lower() != ".ply":
        parser.error("--output must end in .ply")
    if args.clip and args.clip.suffix.lower() != ".mp4":
        parser.error("--clip must end in .mp4")
    if args.shots and not args.clip:
        parser.error("--shots requires --clip")
    device = default_device(args.device)
    if args.colmap:
        from .fit_colmap import fit_scene
        fit_scene(args.colmap, args.output, args.steps, args.width, args.splats, device, args.clip, args.shots, show_viewer=not args.no_viewer)
        return
    if args.clip or args.shots:
        parser.error("--clip and --shots require --colmap")
    capture = load_capture(args.capture, device)
    print(f"{capture.name} · {len(capture.train)} training photos · {len(capture.heldout)} held out · {device}", flush=True)
    cloud = initialize_cloud(capture.train, args.splats or 900)
    initial = GaussianCloud.concat([cloud])
    fit(cloud, capture.train, args.steps)
    output = args.output.resolve()
    export_ply(cloud, output)
    print(f"Exported {cloud.num_points:,} Gaussians to {output}", flush=True)
    # Display and score the actual portable artifact, including its color coefficients.
    saved = GaussianCloud.load_ply(output, device=device)
    pipe = SplatPipeline(depth_test=False)
    baselines = [compare(pipe, initial, p) for p in capture.heldout]
    comparisons = [compare(pipe, saved, p) for p in capture.heldout]
    for photo, (_, before), (_, after) in zip(capture.heldout, baselines, comparisons):
        print(f"  Held out {photo.name}   foreground PSNR {before:.1f} → {after:.1f} dB", flush=True)
    if not args.no_viewer:
        from .splat_viewer import open_viewer
        open_viewer(capture, saved, pipe, comparisons, baselines, output)


if __name__ == "__main__":
    main()
