"""Encoded comparison and interactive light sweep for the exported assets."""

import math
import subprocess
import time

import numpy as np
import torch
from PIL import Image, ImageDraw
from plate_asset import camera_eye, font
from plate_render import FOV, Tracer

import torchgfx as gfx

INK = (20, 26, 26)
CREAM = (241, 231, 201)
GOLD = (213, 170, 100)
FONT_LABEL = font(17)
FONT_TITLE = font(23, True)
LABELS = {
    "reference": "Path-traced relief",
    "bake": "Conventional bake",
    "mitsuba": "Mitsuba fit",
    "torchgfx": "TorchGFX fit",
}


def pixels(hdr):
    x = hdr.clamp_min(0)
    return (gfx.linear_to_srgb(x / (1 + x)).clamp(0, 1) * 255).round().byte().cpu().numpy()


def pane(canvas, rgb, label, xy):
    im = Image.fromarray(rgb)
    x, y = xy
    canvas.paste(im, (x, y))
    d = ImageDraw.Draw(canvas)
    d.rectangle((x, y + im.height, x + im.width - 1, y + im.height + 29), fill=INK)
    d.text((x + 10, y + im.height + 4), label, font=FONT_LABEL, fill=CREAM)


def wire_panel(mesh, rgb, detail):
    """Draw the actual mesh edges in the shot, magnifying the raised 7 for the dense mesh."""
    height, width = rgb.shape[:2]
    cam = gfx.Camera.create(
        eye=camera_eye(0, 0),
        target=(0, 0, 0),
        up=(0, 1, 0),
        fov_deg=FOV,
        aspect=width / height,
        device="cpu",
    )
    p = mesh.vertices.detach().cpu()
    clip = torch.cat([p, torch.ones_like(p[:, :1])], 1) @ cam.vp.T
    screen = clip[:, :2] / clip[:, 3:4]
    pts = ((screen * torch.tensor([0.5, -0.5]) + 0.5) * torch.tensor([width, height])).numpy()
    box = (192, 123, 220, 139) if detail else (0, 0, width, height)
    image = Image.fromarray(rgb).crop(box).resize((width, height), Image.Resampling.LANCZOS)
    coords = (pts - np.array(box[:2])) * (
        np.array([width, height]) / np.array([box[2] - box[0], box[3] - box[1]])
    )
    vertices = coords[mesh.faces.cpu().numpy()]
    if detail:
        inside = (
            (vertices[:, :, 0] >= 0)
            & (vertices[:, :, 0] <= width)
            & (vertices[:, :, 1] >= 0)
            & (vertices[:, :, 1] <= height)
        ).any(axis=1)
        vertices = vertices[inside]
    draw = ImageDraw.Draw(image)
    for a, b, c in vertices:
        draw.line(
            [tuple(a), tuple(b), tuple(c), tuple(a)], fill=(222, 184, 117), width=1 if detail else 2
        )
    return np.asarray(image)


@torch.no_grad()
def film(folder, raster, high, details, loaded, report, snapshots):
    width = 480
    fps = 24
    ref = Tracer(high, details, width, True)
    dest = folder / "comparison.mp4"
    # Write to a temporary movie so an interrupted run preserves the last complete cut.
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(dir=folder, suffix=".mp4", delete=False) as f:
        draft = Path(f.name)
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "960x652",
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
        ],
        stdin=subprocess.PIPE,
    )

    def board(title):
        im = Image.new("RGB", (960, 652), INK)
        ImageDraw.Draw(im).text((12, 12), title, font=FONT_TITLE, fill=GOLD)
        return im

    def write(im, n=1):
        buf = im.tobytes()
        for _ in range(n):
            proc.stdin.write(buf)

    def frame(shot, spp):
        out = {"reference": pixels(ref.reference(shot, spp, 713))}
        # A uniform surround makes the silhouette visible in both rendering systems.
        for name, (mesh, _, mat) in loaded.items():
            g = raster.render(mesh, mat, shot, width)
            out[name] = pixels(torch.where(g.depth[..., None] < 1, g.color[..., :3], 0.19))
        return out

    pos = [(0, 50), (480, 50), (0, 351), (480, 351)]
    try:
        samples = frame(report["train"][0], 96)
        im = board("Western Pacific 713   /   How much detail survives two triangles?")
        hero = Image.fromarray(samples["reference"]).resize((960, 540), Image.Resampling.LANCZOS)
        im.paste(hero, (0, 49))
        ImageDraw.Draw(im).text(
            (14, 607),
            "Cast relief    165,888 triangles      /      Game asset    2 triangles",
            font=font(22),
            fill=CREAM,
        )
        write(im, 40)
        im = board("Geometry   /   Raised brass lettering to a flat plate")
        pane(im, samples["reference"], "Path-traced relief", pos[0])
        pane(im, samples["bake"], "Baked material", pos[1])
        pane(
            im, wire_panel(high, samples["reference"], True), "Detail of the 7   /   source mesh", pos[2]
        )
        pane(
            im,
            wire_panel(loaded["bake"][0], samples["bake"], False),
            "Entire game mesh   /   2 triangles",
            pos[3],
        )
        write(im, 36)
        for step in snapshots["mitsuba"]:
            im = board(f"Western Pacific 713   /   Fitting step {step} of {report['steps']}")
            for name, xy in zip(LABELS, pos):
                rgb = samples[name] if name in ("bake", "reference") else snapshots[name][step]
                pane(im, rgb, LABELS[name], xy)
            write(im, 12)
        for i in range(144):
            t = i / 143
            shot = (
                10 + 49 * max(0, (t - 0.70) / 0.30) ** 1.5,
                6,
                32 + 216 * t,
                47 + 13 * math.sin(2 * math.pi * t),
            )
            samples = frame(shot, 32)
            im = board("Western Pacific 713   /   New light and camera angles")
            for name, xy in zip(LABELS, pos):
                pane(im, samples[name], LABELS[name], xy)
            write(im)
            if i == 34:
                im.save(folder / "comparison.jpg", quality=94)
        # End on the same withheld light for all four views.
        im = board("Held-out views   /   Mean plate PSNR")
        samples = frame(report["test"][0], 128)
        for name, xy in zip(LABELS, pos):
            score = report["mean_psnr"].get(name)
            label = LABELS[name] + (
                f"    {score:.2f} dB" if score is not None else f"    {high.num_faces:,} triangles"
            )
            pane(im, samples[name], label, xy)
        write(im, 48)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg failed")
        draft.replace(dest)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        draft.unlink(missing_ok=True)


@torch.no_grad()
def viewer(folder, raster):
    names = ["bake", "mitsuba", "torchgfx"]
    loaded = [gfx.load_glb(folder / (n + ".glb"), device=raster.device)[0] for n in names]
    window = gfx.SDL3Window(960, 540, title="Western Pacific 713")
    window.orbit.yaw = 0.0
    window.orbit.pitch = 0.0
    mode = 2

    def key(k):
        nonlocal mode
        if ord("1") <= k <= ord("3"):
            mode = k - ord("1")

    state = None
    try:
        while window.poll_events(key):
            now = (mode, window.orbit.yaw, window.orbit.pitch)
            if now != state or window.resized:
                state = now
                mesh, _, mat = loaded[mode]
                shot = (12, 5, 35 + math.degrees(now[1]), max(6, min(84, 42 + math.degrees(now[2]))))
                g = raster.render(mesh, mat, shot, 768)
                x = torch.where(g.depth[..., None] < 1, g.color[..., :3], 0.19).clamp_min(0)
                rgb = gfx.linear_to_srgb(x / (1 + x)).clamp(0, 1)
                fb = gfx.Framebuffer(torch.cat([rgb, torch.ones_like(rgb[..., :1])], -1), g.depth)
                window.present(
                    fb, LABELS[names[mode]] + " | drag to move light | 1 bake   2 Mitsuba   3 TorchGFX"
                )
            time.sleep(0.012)
    finally:
        window.close()
