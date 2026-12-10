"""Procedural enamel and cast-brass builder's plate. Distances are in scene units."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import torchgfx as gfx


def font(size, bold=False):
    for family in (
        ("Georgia Bold.ttf", "DejaVuSerif-Bold.ttf") if bold else ("Arial.ttf", "DejaVuSans.ttf")
    ):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def design(width=640):
    h = width * 9 // 16
    mask = Image.new("L", (width, h))
    d = ImageDraw.Draw(mask)

    def line_text(text, y, scale):
        d.text((width / 2, y * h), text, anchor="mm", font=font(round(h * scale), True), fill=255)

    d.rounded_rectangle((11, 11, width - 12, h - 12), radius=24, outline=255, width=6)
    d.rounded_rectangle((22, 22, width - 23, h - 23), radius=17, outline=245, width=2)
    line_text("WESTERN PACIFIC", 0.249, 0.110)
    line_text("713", 0.52, 0.39)
    line_text("LOCOMOTIVE WORKS", 0.797, 0.065)
    for x in (0.23, 0.77):
        d.line((width * (x - 0.048), h * 0.515, width * (x + 0.048), h * 0.515), fill=238, width=4)
    relief = np.asarray(mask.filter(ImageFilter.GaussianBlur(1.55)), np.float32) / 255
    y, x = np.mgrid[:h, :width]
    rng = np.random.default_rng(713)
    noise = (
        np.asarray(
            Image.fromarray(rng.integers(0, 256, (24, 42), dtype=np.uint8)).resize(
                (width, h), Image.Resampling.BICUBIC
            ),
            np.float32,
        )
        / 255
    )
    grit = rng.random((h, width))
    # Convex bolt heads with cut screwdriver slots.
    bolts = np.zeros_like(relief)
    for cx in (0.073, 0.927):
        for cy in (0.125, 0.875):
            dx, dy = x - width * cx, y - h * cy
            dome = np.sqrt(np.clip(1 - (dx * dx + dy * dy) / (h * 0.035) ** 2, 0, 1))
            slot = (np.abs(dy - 0.5 * dx) < 1.6) & (np.abs(dx) < h * 0.025)
            bolts = np.maximum(bolts, dome - 0.31 * slot * (dome > 0))
    edge = np.minimum.reduce([x, width - 1 - x, y, h - 1 - y])
    wear = np.clip((noise - 0.63) * 3, 0, 1) * np.exp(-edge / 6)
    metal = np.maximum.reduce([np.clip(relief * 1.6, 0, 1), np.clip(bolts * 3, 0, 1), wear])
    brass = np.array([0.64, 0.34, 0.092]) * (0.73 + 0.37 * noise[..., None])
    enamel = np.array([0.032, 0.102, 0.092]) * (0.66 + 0.49 * noise[..., None])
    albedo = (enamel * (1 - metal[..., None]) + brass * metal[..., None]) * (0.95 + 0.1 * grit[..., None])
    height = 0.027 * relief + 0.047 * bolts + 0.005 * np.clip(edge / 5, 0, 1) + 0.0013 * noise
    rough = 0.59 - 0.24 * metal + 0.10 * (noise - 0.5)
    maps = [albedo, rough[..., None], (0.12 + 0.76 * metal)[..., None]]
    return height.astype("f"), [torch.tensor(a, dtype=torch.float32) for a in maps]


def surface(height, nx, ny):
    # Sample the height field at vertex locations, including the shared outer boundary.
    source = torch.as_tensor(height)[None, None]
    z = F.interpolate(source, (ny, nx), mode="bilinear", align_corners=True)[0, 0]
    u, v = torch.meshgrid(torch.linspace(0, 1, nx), torch.linspace(1, 0, ny), indexing="xy")
    pos = torch.stack([(u - 0.5) * 3.2, (v - 0.5) * 1.8, z], -1)
    i = torch.arange(nx * ny).reshape(ny, nx)[:-1, :-1].flatten()
    faces = torch.cat([torch.stack([i, i + nx, i + 1], 1), torch.stack([i + 1, i + nx, i + nx + 1], 1)])
    mesh = gfx.Mesh(
        pos.reshape(-1, 3),
        faces,
        torch.zeros_like(pos).reshape(-1, 3),
        torch.stack([u, v], -1).reshape(-1, 2),
    )
    return mesh.recompute_normals()


def assets(tex_width):
    height, (albedo, rough, metal) = design()
    high = surface(height, 385, 217)
    low = surface(np.full((2, 2), 0.005, dtype="f"), 2, 2)
    # Orthographic projection onto the flat UV chart gives the conventional normal bake.
    normals = high.normals.reshape(217, 385, 3).permute(2, 0, 1)[None]
    normals = F.interpolate(normals, height.shape, mode="bilinear", align_corners=True)[0].permute(
        1, 2, 0
    )
    face = torch.zeros_like(albedo)
    face[..., 2] = 1
    detailed = (albedo, face * 0.5 + 0.5, rough, metal)
    projected = (albedo, normals * 0.5 + 0.5, rough, metal)
    size = (round(tex_width * 9 / 16), tex_width)
    bake = [
        F.interpolate(t.permute(2, 0, 1)[None], size, mode="area")[0].permute(1, 2, 0) for t in projected
    ]
    bake[1] = F.normalize(bake[1] * 2 - 1, dim=-1) * 0.5 + 0.5
    return high, low, detailed, bake


def material(maps):
    a, n, r, m = maps
    orm = torch.cat([torch.ones_like(r), r, m], dim=-1)
    return gfx.PBRMaterial(
        metallic=1.0,
        roughness=1.0,
        albedo_map=gfx.Texture2D(a),
        normal_map=gfx.Texture2D(n),
        orm_map=gfx.Texture2D(orm),
    )


def direction(azimuth, elevation):
    az, el = map(math.radians, (azimuth, elevation))
    return (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))


def camera_eye(yaw, pitch):
    y, p = map(math.radians, (yaw, pitch))
    return (3.55 * math.sin(y) * math.cos(p), 3.55 * math.sin(p), 3.55 * math.cos(y) * math.cos(p))
