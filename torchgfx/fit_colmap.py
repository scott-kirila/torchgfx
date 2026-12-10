"""Optimize a full-scene Gaussian cloud from an undistorted binary COLMAP capture."""

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
import torch.nn.functional as F

from .colmap import distant_cloud, load_scene, seed_cloud
from .fit_splats import BACKGROUND, Photo, compare, export_ply, render
from .splat import GaussianCloud, GaussianTrainer, SplatPipeline


def fit_scene(root, output, steps, width, max_points, device, clip, shot_names=None, show_viewer=False):
    train, heldout, xyz, colors, extent = load_scene(root, width, device, max_points)
    train_names = [v.path.relative_to(root / "images").as_posix() for v in train]
    heldout_names = [v.path.relative_to(root / "images").as_posix() for v in heldout]
    if shot_names and (
        len(shot_names) < 2
        or shot_names[-1] not in heldout_names
        or not set(shot_names).issubset(train_names + heldout_names)
    ):
        raise ValueError("Use registered camera names and end the flight on a held-out camera")
    print(
        f"{root.name}: {len(train)} training views, {len(heldout)} held out, {len(xyz):,} seed points on {device}",
        flush=True,
    )
    torch.manual_seed(17)
    cloud = seed_cloud(xyz, colors, extent, device)
    background = distant_cloud(train, extent, device, min(8192, max(64, len(xyz) // 16)))
    cloud = GaussianCloud.concat([cloud, background], trainable=True)
    trainer = GaussianTrainer(
        cloud, lr_means=0.0005 * extent, lr_colors=0.009, lr_opacities=0.04, lr_scales=0.012, lr_quats=0.002
    )
    rates = [g["lr"] for g in trainer.optimizer.param_groups]
    pipe = SplatPipeline(tile_size=8, depth_test=False)
    checkpoints = output.parent / (output.stem + "_checkpoints")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        checkpoints.mkdir()
    except FileExistsError:
        checkpoints = Path(mkdtemp(prefix=checkpoints.name + "_", dir=output.parent))
    print(f"Saving training checkpoints to {checkpoints}", flush=True)
    milestones = sorted(
        {
            0,
            steps,
            *(
                max(1, round(steps * f))
                for f in (
                    0.002,
                    0.005,
                    0.01,
                    0.017,
                    0.027,
                    0.04,
                    0.06,
                    0.09,
                    0.13,
                    0.18,
                    0.24,
                    0.32,
                    0.42,
                    0.54,
                    0.68,
                    0.84,
                )
            ),
        }
    )

    def checkpoint(step):
        export_ply(cloud, checkpoints / f"step_{step:06d}.ply")

    checkpoint(0)
    order = list(range(len(train)))
    rng = random.Random(17)
    start = time.monotonic()
    for i in range(steps):
        if i % len(train) == 0:
            rng.shuffle(order)
        view = train[order[i % len(train)]]
        target = view.rgb.to(device=device, dtype=torch.float32) / 255
        # Coarse-to-fine fitting fills holes before the full-resolution detail pass.
        if i < steps * 0.18:
            target = F.avg_pool2d(target.permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0)
        h, w = target.shape[:2]
        for group, lr in zip(trainer.optimizer.param_groups, rates):
            group["lr"] = lr * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * i / steps)))
        trainer.zero_grad()
        if device.type == "mps":
            from .splat_fit_metal import render_rgb

            pred = render_rgb(cloud, view.camera, w, h, BACKGROUND)
        else:
            patch_w, patch_h = min(w, 128), min(h, 128)
            x, y = rng.randrange(w - patch_w + 1), rng.randrange(h - patch_h + 1)
            camera = view.camera.crop(w, h, x, y, patch_w, patch_h)
            target = target[y : y + patch_h, x : x + patch_w]
            pred = render(pipe, cloud, camera, patch_w, patch_h).color[..., :3]
        loss = F.l1_loss(pred, target)
        loss.backward()
        trainer.step()
        step = i + 1
        if step % 250 == 0 and 0.10 * steps <= step <= 0.78 * steps:
            # Split the most under-resolved splats with sustained screen-space gradients.
            scores = trainer.average_grad_norms()
            threshold = max(0.00012, float(torch.quantile(scores, 0.91).item()))
            trainer.densify_and_prune(grad_threshold=threshold, max_scale=extent * 0.003, min_opacity=0.015)
        if step in milestones:
            checkpoint(step)
        if step == 1 or step % 100 == 0 or step == steps:
            print(
                f"Step {step}/{steps}   L1 {loss.item():.4f}   {len(cloud):,} splats   {time.monotonic() - start:.1f}s",
                flush=True,
            )
    export_ply(cloud, output)
    run = {
        "shots": shot_names,
        "source": str(root.resolve()),
        "output": str(output.resolve()),
        "width": width,
        "steps": steps,
        "initial_points": len(xyz),
        "background_points": len(background),
        "final_points": len(cloud),
        "checkpoints": milestones,
        "train": train_names,
        "heldout": heldout_names,
    }
    (checkpoints / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    if clip:
        from .splat_film import make_film

        make_film(root, checkpoints, clip, device, shot_names)
    if show_viewer:
        inspect_scene(root, checkpoints, output, train, heldout, device)
    return checkpoints


@dataclass
class SceneComparison:
    name: str
    train_count: int
    heldout: list[Photo]


@torch.no_grad()
def inspect_scene(root, checkpoints, output, train, heldout, device):
    from .splat_viewer import open_viewer

    initial = GaussianCloud.load_ply(checkpoints / "step_000000.ply", device=device)
    fitted = GaussianCloud.load_ply(output, device=device)
    pipe = SplatPipeline(depth_test=False)
    photos, baselines, comparisons = [], [], []
    for view in heldout:
        rgb = torch.tensor(np.asarray(view.image(480)), device=device).float() / 255
        photo = Photo(view.path.name, view.camera, rgb, torch.ones_like(rgb[..., :1]))
        photos.append(photo)
        baselines.append(compare(pipe, initial, photo))
        comparisons.append(compare(pipe, fitted, photo))
    capture = SceneComparison(root.name, len(train), photos)
    open_viewer(capture, fitted, pipe, comparisons, baselines, output, "Full-frame PSNR")
