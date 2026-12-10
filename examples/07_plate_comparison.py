"""Fit the same two-triangle plate in Mitsuba and TorchGFX, then relight each GLB."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from plate_asset import assets, material
from plate_render import Raster, Tracer, choose_variant, mi

import torchgfx as gfx

# Declare splits before fitting. Each test shot has a new camera and light.
TRAIN = [
    (y, p, a, e)
    for (y, p), (a, e) in zip(
        [(0, 0), (-14, 7), (13, -5)] * 4,
        [
            (9, 36),
            (69, 62),
            (127, 39),
            (186, 48),
            (245, 35),
            (309, 57),
            (42, 77),
            (96, 28),
            (161, 65),
            (217, 31),
            (273, 53),
            (337, 43),
        ],
    )
]
TEST = [
    (-9, 3, 24, 47),
    (6, 9, 84, 42),
    (18, 4, 142, 55),
    (-19, -3, 202, 37),
    (11, -8, 257, 66),
    (-4, -7, 318, 35),
    (32, 8, 52, 56),
    (-37, 3, 229, 48),
]
NAMES = ("bake", "mitsuba", "torchgfx")


def display_rgb(hdr):
    x = hdr.clamp_min(0)
    return gfx.linear_to_srgb(x / (1 + x)).clamp(0, 1)


def fit(name, args, low, bake, refs, masks, raster, tracer, output):
    device = raster.device if name == "torchgfx" else torch.device("cpu")
    params = [torch.nn.Parameter(x.to(device).clone()) for x in bake]
    optim = torch.optim.Adam(params, lr=0.008)
    mesh = low.to(device)
    history = []
    snapshots = {}
    order = []
    rng = np.random.default_rng(713)
    for step in range(args.steps):
        if step % len(TRAIN) == 0:
            order = list(rng.permutation(len(TRAIN)))
        i = order[step % len(TRAIN)]
        optim.param_groups[0]["lr"] = 0.008 * (
            0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        )
        optim.zero_grad()
        a, n, r, m = params
        maps = [
            a.clamp(0.004, 0.99),
            F.normalize(n * 2 - 1, dim=-1) * 0.5 + 0.5,
            r.clamp(0.09, 0.95),
            m.clamp(0.005, 0.995),
        ]
        target = refs[i]
        mask = masks[i]
        if name == "mitsuba":
            loss = tracer.backward(maps, TRAIN[i], target, mask, args.fit_spp, step + 100)
        else:
            gbuf = raster.render(mesh, material(maps), TRAIN[i], args.width)
            delta = torch.log1p(gbuf.color[..., :3].clamp_min(0)) - target.to(device)
            loss = (delta.square() * mask.to(device)).sum() / (3 * mask.sum().item())
            loss.backward()
            loss = loss.item()
        if not math.isfinite(loss) or not all(torch.isfinite(x.grad).all() for x in params):
            raise ValueError(f"{name} produced a non-finite update at step {step + 1}")
        optim.step()
        with torch.no_grad():
            a.clamp_(0.004, 0.99)
            n.copy_(F.normalize(n * 2 - 1, dim=-1) * 0.5 + 0.5)
            r.clamp_(0.09, 0.95)
            m.clamp_(0.005, 0.995)
        history.append(loss)
        if step + 1 in {1, 8, 24, args.steps // 4, args.steps // 2, args.steps}:
            with torch.no_grad():
                preview = raster.render(
                    low.to(raster.device),
                    material([p.detach().to(raster.device) for p in params]),
                    TRAIN[0],
                    480,
                )
                rgb = torch.where(preview.depth[..., None] < 1, preview.color[..., :3], 0.19)
                snapshots[step + 1] = display_rgb(rgb).mul(255).round().byte().cpu().numpy()
        if (step + 1) % 48 == 0:
            print(f"{name} {step + 1}/{args.steps}  log-RGB MSE {loss:.5f}", flush=True)
    gfx.write_glb(output, [(low, None, material([p.detach().cpu() for p in params]))])
    return history, snapshots


def timed_forward(raster, mesh, mat, width):
    with torch.no_grad():
        for _ in range(3):
            raster.render(mesh, mat, TEST[0], width)
        gfx.synchronize(raster.device)
        samples = []
        for _ in range(9):
            start = time.perf_counter()
            raster.render(mesh, mat, TEST[0], width)
            gfx.synchronize(raster.device)
            samples.append(1000 * (time.perf_counter() - start))
    return float(np.median(samples))


def main(args):
    from plate_show import film, viewer

    folder = args.output
    folder.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    dev = gfx.default_device(args.device)
    raster = Raster(dev)
    if args.view:
        viewer(folder, raster)
        return
    choose_variant()
    high, low, details, bake = assets(args.texture)
    detailed = Tracer(high, details, args.width, True)
    low_gpu = low.to(dev)
    initial = material([m.to(dev) for m in bake])
    print(
        f"{high.num_faces:,} reference triangles → {low.num_faces}; {mi.variant()} and {dev}", flush=True
    )
    gfx.write_glb(folder / "bake.glb", [(low, None, material(bake))])
    with torch.no_grad():
        refs = [
            torch.log1p(detailed.reference(shot, args.reference_spp, i)) for i, shot in enumerate(TRAIN)
        ]
        masks = [
            (raster.render(low_gpu, initial, shot, args.width).depth.cpu() < 1).float()[..., None]
            for shot in TRAIN
        ]
    history = {}
    snapshots = {}
    tracer = Tracer(low, bake, args.width)
    for name in NAMES[1:]:
        history[name], snapshots[name] = fit(
            name, args, low, bake, refs, masks, raster, tracer, folder / (name + ".glb")
        )
    # Evaluate the quantized assets as delivered, through the deployment renderer.
    loaded = {n: gfx.load_glb(folder / (n + ".glb"), device=dev)[0] for n in NAMES}
    scores = {n: [] for n in NAMES}
    native_scores = {n: [] for n in NAMES}
    native = {}
    for n, (mesh, _, mat) in loaded.items():
        orm = mat.orm_map.data.cpu().permute(1, 2, 0)
        maps = [
            mat.albedo_map.data.cpu().permute(1, 2, 0),
            mat.normal_map.data.cpu().permute(1, 2, 0),
            orm[..., 1:2],
            orm[..., 2:3],
        ]
        native[n] = Tracer(low, maps, args.width)
    with torch.no_grad():
        for i, shot in enumerate(TEST):
            ref = display_rgb(detailed.reference(shot, args.reference_spp, 1000 + i)).to(dev)
            for n, (mesh, _, mat) in loaded.items():
                g = raster.render(mesh, mat, shot, args.width)
                mask = g.depth < 1
                err = (display_rgb(g.color[..., :3])[mask] - ref[mask]).square().mean().item()
                scores[n].append(-10 * math.log10(max(err, 1e-12)))
                native_rgb = display_rgb(native[n].reference(shot, args.reference_spp, 2000 + i)).to(dev)
                native_err = (native_rgb[mask] - ref[mask]).square().mean().item()
                native_scores[n].append(-10 * math.log10(max(native_err, 1e-12)))
            print("Test", i + 1, {n: round(scores[n][-1], 2) for n in NAMES}, flush=True)
    times = {n: timed_forward(raster, mesh, mat, args.width) for n, (mesh, _, mat) in loaded.items()}
    times["high_detail"] = timed_forward(
        raster, high.to(dev), material([x.to(dev) for x in details]), args.width
    )
    report = {
        "train": TRAIN,
        "test": TEST,
        "triangles": [high.num_faces, low.num_faces],
        "texture": [args.texture, round(args.texture * 9 / 16)],
        "width": args.width,
        "steps": args.steps,
        "reference_spp": args.reference_spp,
        "fit_spp": args.fit_spp,
        "reference": "Mitsuba PRB, up to 3 vertices",
        "mitsuba": mi.__version__,
        "variant": mi.variant(),
        "torch": torch.__version__,
        "device": str(dev),
        "metric": "PSNR on tone-mapped sRGB inside the two-triangle plate silhouette",
        "mitsuba_psnr": native_scores,
        "mitsuba_mean_psnr": {k: float(np.mean(v)) for k, v in native_scores.items()},
        "psnr": scores,
        "mean_psnr": {k: float(np.mean(v)) for k, v in scores.items()},
        "frame_ms": times,
        "training_loss": history,
    }
    (folder / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["mean_psnr"], times, flush=True)
    film(folder, raster, high, details, loaded, report, snapshots)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("outputs/plate"))
    p.add_argument("--steps", type=int, default=192)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--texture", type=int, default=192)
    p.add_argument("--reference-spp", type=int, default=256)
    p.add_argument("--fit-spp", type=int, default=16)
    p.add_argument("--device")
    p.add_argument("--view", action="store_true")
    args = p.parse_args()
    if min(args.steps, args.reference_spp, args.fit_spp) < 1 or min(args.width, args.texture) < 16:
        p.error("Use positive steps and samples, and dimensions of at least 16")
    main(args)
