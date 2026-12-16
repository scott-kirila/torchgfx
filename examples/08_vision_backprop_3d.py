"""Showcase 08: 3D Vision Model X-Ray — ResNet-50 vs. ViT-B/16 Reliability Maps & Live Backprop.

Because TorchGFX's PBR renderer and pretrained ImageNet vision models live on the same PyTorch
autograd tape, we can diagnose how different vision architectures behave across an entire 360°
3D viewing hemisphere — and watch `loss.backward()` navigate directly into each model's
strongest viewpoint (`+grad`) and hidden 3D blind spot (`-grad`):

1. **Ground-Truth 360° 3D Viewing-Dome Sweep (Metal MPS fast path):**
   Renders the object from a balanced, brightly lit 3D studio hemisphere (`24 azimuth × 6 elevation`
   = 144 viewpoints) and scores both `ResNet-50 (CNN)` and `ViT-B/16 (Transformer)` to build a
   polar 3D reliability map (emerald = reliable, crimson = blind spot) and 3D dome coverage score.

2. **Live Differentiable Camera Optimization (`+grad` Strength vs. `-grad` Blind-Spot Search):**
   Starting from the exact same neutral viewpoint on the dome, runs `loss.backward()` straight
   from model logits through `PBRPipeline` into spherical camera pose `(azimuth, elevation)` —
   with zero direct pixel edits and fixed 3D geometry/lighting — tracing live trajectories across
   the polar reliability map as the 3D camera orbits into each model's peak and blind spot.

Run with:
    uv run --with torchvision python examples/08_vision_backprop_3d.py --asset camera
    uv run --with torchvision python examples/08_vision_backprop_3d.py --asset boombox
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

import torchgfx as gfx

KHRONOS_BASE = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models"

ASSET_SPECS: dict[str, dict[str, object]] = {
    "camera": {
        "filename": "AntiqueCamera.glb",
        "url": f"{KHRONOS_BASE}/AntiqueCamera/glTF-Binary/AntiqueCamera.glb",
        "prim_indices": [0],
        "start_az_deg": -55.0,
        "start_el_deg": 30.0,
        "cam_dist": 2.45,
        "display_name": "Antique Camera (Khronos CC0)",
        "accepted_classes": ("Polaroid camera", "reflex camera"),
        "group_label": "camera",
    },
    "boombox": {
        "filename": "BoomBox.glb",
        "url": f"{KHRONOS_BASE}/BoomBox/glTF-Binary/BoomBox.glb",
        "prim_indices": None,
        "start_az_deg": 12.0,
        "start_el_deg": 24.0,
        "cam_dist": 2.55,
        "display_name": "BoomBox (Khronos CC0)",
        "accepted_classes": ("CD player", "cassette player", "tape player", "radio"),
        "group_label": "player/radio",
    },
    "shoe": {
        "filename": "MaterialsVariantsShoe.glb",
        "url": f"{KHRONOS_BASE}/MaterialsVariantsShoe/glTF-Binary/MaterialsVariantsShoe.glb",
        "prim_indices": None,
        "start_az_deg": 15.0,
        "start_el_deg": 28.0,
        "cam_dist": 2.45,
        "display_name": "Running Shoe (Khronos CC0)",
        "accepted_classes": ("running shoe",),
        "group_label": "running shoe",
    },
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
EL_MIN_DEG = 6.0
EL_MAX_DEG = 66.0


def ensure_asset(asset_key: str, asset_dir: Path) -> Path:
    spec = ASSET_SPECS[asset_key]
    asset_dir.mkdir(parents=True, exist_ok=True)
    path = asset_dir / str(spec["filename"])
    if not path.exists():
        url = str(spec["url"])
        print(f"[TorchGFX] Downloading CC0 asset {asset_key} from {url} ...", flush=True)
        urllib.request.urlretrieve(url, path)
    return path


def normalize_instances(
    instances: list[tuple[gfx.Mesh, Tensor, gfx.PBRMaterial]],
    device: torch.device,
    target_extent: float = 1.32,
) -> tuple[list[tuple[gfx.Mesh, Tensor, gfx.PBRMaterial]], float]:
    all_pts = [
        gfx.transform_points(m.vertices, xf if xf is not None else torch.eye(4, device=device))
        for m, xf, _ in instances
    ]
    cat = torch.cat(all_pts, dim=0)
    mn = cat.min(dim=0).values
    mx = cat.max(dim=0).values
    center = 0.5 * (mn + mx)
    extent = (mx - mn).max().clamp(min=1e-5)
    scale_f = target_extent / float(extent.item())
    shift = torch.tensor(
        [
            -float(center[0].item()) * scale_f,
            -float(mn[1].item()) * scale_f,
            -float(center[2].item()) * scale_f,
        ],
        device=device,
    )
    norm_xf = gfx.translate(shift, device=device) @ gfx.scale((scale_f, scale_f, scale_f), device=device)
    out = [
        (m, norm_xf @ (xf if xf is not None else torch.eye(4, device=device)), mat)
        for m, xf, mat in instances
    ]
    return out, float((mx[1] - mn[1]).item()) * scale_f


def make_balanced_360_studio_env(device: torch.device) -> gfx.EnvironmentIBL:
    """Evenly lit 360-degree studio dome (overhead + 3 balanced softboxes) so every viewing angle is clearly lit."""
    h, w = 64, 128
    v = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h
    u = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w
    theta = v * math.pi
    phi = (u - 0.5) * 2.0 * math.pi
    ct = torch.cos(theta).unsqueeze(1).expand(h, w)
    st = torch.sin(theta).unsqueeze(1).expand(h, w)
    cp = torch.cos(phi).unsqueeze(0).expand(h, w)
    sp = torch.sin(phi).unsqueeze(0).expand(h, w)

    # Smooth light-grey studio cyclorama dome + overhead + balanced 3-point softboxes
    base = 0.55 + 0.25 * ct.clamp(min=0.0) + 0.15 * (-ct).clamp(min=0.0)
    top_box = torch.exp(-((ct - 0.96) ** 2) / 0.14) * 0.90
    ring_a = torch.exp(-((ct - 0.50) ** 2 + (st * cp - 0.80) ** 2 + (st * sp - 0.25) ** 2) / 0.24) * 0.65
    ring_b = torch.exp(-((ct - 0.50) ** 2 + (st * cp + 0.55) ** 2 + (st * sp - 0.65) ** 2) / 0.24) * 0.55
    ring_c = torch.exp(-((ct - 0.50) ** 2 + (st * cp + 0.25) ** 2 + (st * sp + 0.80) ** 2) / 0.24) * 0.55
    lum = ((base + top_box + ring_a + ring_b + ring_c) * 0.42).clamp(0.18, 2.2)
    env_map = torch.stack([lum * 1.01, lum, lum * 0.99], dim=0).contiguous()
    return gfx.EnvironmentIBL(env_map, sun_dir=(0.30, 0.90, 0.32))


def _spherical_dir(az: Tensor, el: Tensor) -> Tensor:
    ce = torch.cos(el)
    return torch.stack([ce * torch.sin(az), torch.sin(el), ce * torch.cos(az)], dim=-1)


def aces_tonemap_diff(hdr_rgb: Tensor, exposure: float = 1.0, gamma: float = 2.2) -> Tensor:
    x = (hdr_rgb * exposure).clamp(min=0.0)
    mapped = ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14).clamp(min=1e-6)).clamp(0.0, 1.0)
    return mapped.clamp(min=1e-6).pow(1.0 / gamma)


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"]
        if bold
        else ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"]
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _rgb_u8_to_fb(rgb_u8: np.ndarray, dummy_depth: Tensor) -> gfx.Framebuffer:
    rgb_f = torch.from_numpy(np.array(rgb_u8, copy=True)).to(torch.float32) / 255.0
    h, w = rgb_f.shape[0], rgb_f.shape[1]
    rgba_f = torch.cat([rgb_f, torch.ones((h, w, 1), dtype=torch.float32)], dim=-1)
    return gfx.Framebuffer(color=rgba_f, depth=dummy_depth)


def _confidence_colormap(p: np.ndarray) -> np.ndarray:
    """Map `[0, 1]` confidence to perceptual crimson -> amber -> emerald RGB `[0, 255]`."""
    p = np.clip(p, 0.0, 1.0)
    # 4-stop refined diagnostic palette (dark crimson -> terracotta -> warm amber -> rich emerald)
    stops_x = np.array([0.00, 0.20, 0.50, 0.80, 1.00], dtype=np.float32)
    stops_c = np.array(
        [
            [148.0, 28.0, 42.0],    # 0.00: deep blind-spot crimson
            [218.0, 74.0, 62.0],    # 0.20: failure red-coral
            [232.0, 178.0, 64.0],   # 0.50: uncertain amber
            [58.0, 186.0, 122.0],   # 0.80: reliable green
            [26.0, 214.0, 134.0],   # 1.00: peak emerald
        ],
        dtype=np.float32,
    )
    out = np.empty(p.shape + (3,), dtype=np.float32)
    for ch in range(3):
        out[..., ch] = np.interp(p, stops_x, stops_c[:, ch])
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


@dataclass
class StepSnap:
    az_deg: float
    el_deg: float
    top1_label: str
    top1_prob: float
    acc_prob: float
    is_correct: bool


@dataclass
class ModelDiagnostic:
    name: str
    subtitle: str
    grid_prob: np.ndarray      # (n_el, n_az) float32 in [0, 1]
    coverage_pct: float
    mean_prob_pct: float
    max_traj: list[StepSnap]
    min_traj: list[StepSnap]
    max_frames: list[np.ndarray]
    min_frames: list[np.ndarray]


def render_polar_heatmap_rgba(
    grid_prob: np.ndarray,
    el_vals_deg: np.ndarray,
    size: int = 336,
    bg_rgb: tuple[int, int, int] = (20, 23, 30),
) -> tuple[Image.Image, float, float, float]:
    """Render a silky-smooth anti-aliased 360° polar viewing-hemisphere confidence heatmap.

    Polar mapping:
      - Center (r = 0)  = overhead view (el = EL_MAX_DEG)
      - Rim    (r = R)  = eye-level view (el = EL_MIN_DEG)
      - Bottom (6 o'clock) = Front (az = 0°), Right (3 o'clock) = +90°, Top = Back (180°), Left = -90°
    """
    cx = cy = size * 0.5
    radius = size * 0.405
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    rr = np.sqrt(dx * dx + dy * dy)
    r_norm = rr / radius

    # Azimuth: +sin(az) -> +x (right), +cos(az) -> +y (bottom / front at 6 o'clock)
    az_deg = np.degrees(np.arctan2(dx, dy))  # [-180, 180]
    el_deg = EL_MAX_DEG - r_norm * (EL_MAX_DEG - EL_MIN_DEG)

    # Smooth bilinear interpolation over periodic azimuth & clamped elevation
    n_el, n_az = grid_prob.shape
    az_u = ((az_deg + 180.0) % 360.0) / 360.0 * n_az
    ia0 = np.floor(az_u).astype(np.int32) % n_az
    ia1 = (ia0 + 1) % n_az
    fa = az_u - np.floor(az_u)

    el_u = np.clip((el_deg - el_vals_deg[0]) / max(el_vals_deg[-1] - el_vals_deg[0], 1e-5), 0.0, 1.0) * (n_el - 1)
    ie0 = np.clip(np.floor(el_u).astype(np.int32), 0, n_el - 2)
    ie1 = ie0 + 1
    fe = el_u - ie0

    v00 = grid_prob[ie0, ia0]
    v01 = grid_prob[ie0, ia1]
    v10 = grid_prob[ie1, ia0]
    v11 = grid_prob[ie1, ia1]
    val = (1.0 - fe) * ((1.0 - fa) * v00 + fa * v01) + fe * ((1.0 - fa) * v10 + fa * v11)

    rgb = _confidence_colormap(val).astype(np.float32)

    # Crisp subtle contour lines at p = 0.25, 0.50, 0.75
    inside = rr <= radius + 0.5
    for lvl in (0.25, 0.50, 0.75):
        band = np.abs(val - lvl) < 0.011
        rgb[band & inside] = rgb[band & inside] * 0.72 + 255.0 * 0.14

    # Anti-aliased circular mask onto card background
    alpha = np.clip((radius - rr) * 1.15 + 0.5, 0.0, 1.0)[..., None]
    bg = np.array(bg_rgb, dtype=np.float32)[None, None, :]
    comp = rgb * alpha + bg * (1.0 - alpha)
    img = Image.fromarray(np.clip(comp + 0.5, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(img)

    # Elevation rings & crosshairs
    f_lbl = _load_font(13, bold=True)
    f_ring = _load_font(11, bold=True)
    for ring_el in (15.0, 35.0, 55.0):
        rr_i = radius * (EL_MAX_DEG - ring_el) / (EL_MAX_DEG - EL_MIN_DEG)
        dr.ellipse([cx - rr_i, cy - rr_i, cx + rr_i, cy + rr_i], outline=(48, 56, 70), width=1)
        dr.text((cx + 4, cy - rr_i + 1), f"{int(ring_el)}°", fill=(230, 236, 246), font=f_ring)

    dr.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=(112, 124, 144), width=2)
    # Subtle cardinal ticks
    for deg in (0, 90, 180, -90):
        a = math.radians(deg)
        x0, y0 = cx + (radius - 5) * math.sin(a), cy + (radius - 5) * math.cos(a)
        x1, y1 = cx + (radius + 4) * math.sin(a), cy + (radius + 4) * math.cos(a)
        dr.line([(x0, y0), (x1, y1)], fill=(140, 152, 172), width=2)

    # Center dot = Top-down pole
    dr.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=(230, 236, 246))

    # Cardinal labels outside the rim
    dr.text((cx - 28, cy + radius + 6), "Front 0°", fill=(224, 232, 244), font=f_lbl)
    dr.text((cx - 30, cy - radius - 22), "Back 180°", fill=(186, 196, 214), font=f_lbl)
    dr.text((cx + radius + 5, cy - 7), "+90°", fill=(186, 196, 214), font=f_lbl)
    dr.text((cx - radius - 34, cy - 7), "-90°", fill=(186, 196, 214), font=f_lbl)
    return img, cx, cy, radius


def _polar_xy(az_deg: float, el_deg: float, cx: float, cy: float, radius: float) -> tuple[float, float]:
    r = radius * max(0.0, min(1.0, (EL_MAX_DEG - el_deg) / (EL_MAX_DEG - EL_MIN_DEG)))
    a = math.radians(az_deg)
    return cx + r * math.sin(a), cy + r * math.cos(a)


def _draw_trajectory(
    dr: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    line_col: tuple[int, int, int],
    dot_col: tuple[int, int, int],
) -> None:
    if not pts:
        return
    if len(pts) >= 2:
        # Dark halo underneath so trajectory pops crisply on both bright green and bright red backgrounds
        dr.line(pts, fill=(14, 16, 22), width=6, joint="curve")
        dr.line(pts, fill=line_col, width=3, joint="curve")
        # Arrowhead at end
        x0, y0 = pts[-2]
        x1, y1 = pts[-1]
        vx, vy = x1 - x0, y1 - y0
        norm = math.hypot(vx, vy)
        if norm > 2.0:
            ux, uy = vx / norm, vy / norm
            px, py = -uy, ux
            tip = (x1 + ux * 2.0, y1 + uy * 2.0)
            left = (x1 - ux * 9.0 + px * 5.0, y1 - uy * 9.0 + py * 5.0)
            right = (x1 - ux * 9.0 - px * 5.0, y1 - uy * 9.0 - py * 5.0)
            dr.polygon([tip, left, right], fill=dot_col, outline=(14, 16, 22))
    # Live tip marker
    ex, ey = pts[-1]
    dr.ellipse([ex - 6, ey - 6, ex + 6, ey + 6], fill=dot_col, outline=(14, 16, 22), width=2)


def run_diagnostic(
    asset_key: str,
    steps: int,
    out_dir: Path,
    asset_dir: Path,
    dev: torch.device,
    start_az_override: float | None = None,
    start_el_override: float | None = None,
) -> None:
    spec = ASSET_SPECS[asset_key]
    glb_path = ensure_asset(asset_key, asset_dir)
    raw = gfx.load_glb(glb_path, device=dev)
    if spec["prim_indices"] is not None:
        raw = [raw[i] for i in spec["prim_indices"]]
    insts, obj_h = normalize_instances(raw, dev, target_extent=1.32)

    # Cap >512px textures to 512px (still >2x supersampled for 224/256 renders, ~16x faster autograd)
    def _cap_tex_obj(tex: gfx.Texture2D | None, is_normal: bool = False) -> gfx.Texture2D | None:
        if tex is None or (tex.height <= 512 and tex.width <= 512):
            return tex
        ds = F.interpolate(tex.data.detach().unsqueeze(0), size=(512, 512), mode="area").squeeze(0)
        if is_normal:
            n = ds * 2.0 - 1.0
            n = n / n.norm(dim=0, keepdim=True).clamp(min=1e-6)
            ds = (n * 0.5 + 0.5).clamp(0.0, 1.0)
        return gfx.Texture2D(ds.contiguous(), trainable=False)

    insts = [
        (
            m,
            xf,
            gfx.PBRMaterial(
                albedo=mat.albedo,
                metallic=mat.metallic,
                roughness=mat.roughness,
                emission=mat.emission,
                normal_scale=mat.normal_scale,
                uv_scale=mat.uv_scale,
                albedo_map=_cap_tex_obj(mat.albedo_map),
                normal_map=_cap_tex_obj(mat.normal_map, is_normal=True),
                orm_map=_cap_tex_obj(mat.orm_map),
            ),
        )
        for m, xf, mat in insts
    ]
    casters = [(m, xf) for m, xf, _ in insts]
    floor_inst = (
        gfx.Mesh.plane(width=28.0, depth=28.0, device=dev),
        None,
        gfx.PBRMaterial(albedo=(0.68, 0.68, 0.69), metallic=0.0, roughness=0.76),
    )
    scene_insts: list[tuple[gfx.Mesh, Tensor | None, gfx.PBRMaterial]] = [floor_inst] + insts
    env = make_balanced_360_studio_env(dev)
    pbr = gfx.PBRPipeline(cull="none")
    shadow_pass = gfx.ShadowMapPass(resolution=512, cull="none")

    # Single fixed high-studio key light & shadow map shared identically between dome map & backprop!
    sun_dir = torch.tensor([0.30, 0.90, 0.32], dtype=torch.float32, device=dev)
    sun_dir = sun_dir / sun_dir.norm()
    sun_color = torch.tensor([2.6, 2.55, 2.5], dtype=torch.float32, device=dev)
    with torch.no_grad():
        sl = gfx.DirectionalShadowLight(
            light_dir=sun_dir,
            target=(0.0, obj_h * 0.45, 0.0),
            ortho_extent=1.8,
            distance=5.0,
            near=0.5,
            far=12.0,
            device=dev,
        )
        smap = shadow_pass(sl, mesh_casters=casters)

    cam_dist = float(spec["cam_dist"])
    start_az_deg = float(spec["start_az_deg"] if start_az_override is None else start_az_override)
    start_el_deg = float(spec["start_el_deg"] if start_el_override is None else start_el_override)
    target_pt = torch.tensor([0.0, obj_h * 0.48, 0.0], dtype=torch.float32, device=dev)
    up_vec = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev)

    def render_view(az_rad: Tensor, el_rad: Tensor, size: int = 224) -> Tensor:
        eye = target_pt + cam_dist * _spherical_dir(az_rad, el_rad)
        cam = gfx.Camera(eye=eye, target=target_pt, up=up_vec, fov_y=math.radians(40.0), aspect=1.0, near=0.1, far=24.0)
        gb = pbr.render_scene(size, size, cam, scene_insts, env, shadow_map=smap, sun_dir=sun_dir, sun_color=sun_color)
        return aces_tonemap_diff(gb.color[..., :3], exposure=1.0)

    # Load ResNet-50 (V1) and ViT-B/16 (V1) on CPU AMX (matched cross-entropy softmax calibration + bit-exact MPS split)
    w_res = tv_models.ResNet50_Weights.IMAGENET1K_V1
    w_vit = tv_models.ViT_B_16_Weights.IMAGENET1K_V1
    labels: list[str] = list(w_res.meta["categories"])
    models_spec: list[tuple[str, str, nn.Module]] = [
        ("ResNet-50", "CNN (25.6M, ImageNet-1K V1)", tv_models.resnet50(weights=w_res).eval()),
        ("ViT-B/16", "Transformer (86.6M, ImageNet-1K V1)", tv_models.vit_b_16(weights=w_vit).eval()),
    ]
    for _, _, m in models_spec:
        for p in m.parameters():
            p.requires_grad_(False)

    mean_cpu = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std_cpu = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    accepted_names = list(spec["accepted_classes"])
    accepted_idxs = [labels.index(c) for c in accepted_names]
    acc_set = set(accepted_idxs)
    acc_mask_cpu = torch.zeros(1000, dtype=torch.bool)
    acc_mask_cpu[accepted_idxs] = True

    print(f"\n[TorchGFX] === 3D Vision Model X-Ray: {spec['display_name']} ===", flush=True)
    t0 = time.perf_counter()

    # 1. Sweep full 360° viewing hemisphere (24 azimuths x 6 elevations = 144 viewpoints)
    n_az, n_el = 24, 6
    az_vals_deg = np.linspace(-180.0, 180.0, n_az, endpoint=False)
    el_vals_deg = np.linspace(EL_MIN_DEG, EL_MAX_DEG, n_el)
    sweep_imgs: list[Tensor] = []
    with torch.no_grad():
        for el_d in el_vals_deg:
            el_t = torch.tensor(math.radians(float(el_d)), dtype=torch.float32, device=dev)
            for az_d in az_vals_deg:
                az_t = torch.tensor(math.radians(float(az_d)), dtype=torch.float32, device=dev)
                rgb = render_view(az_t, el_t, size=224)
                sweep_imgs.append(rgb.cpu().permute(2, 0, 1))
    if dev.type == "mps":
        torch.mps.synchronize()
    x_sweep = (torch.stack(sweep_imgs, dim=0) - mean_cpu) / std_cpu
    print(f"  [1/3] Swept {len(sweep_imgs)} 3D dome views on {dev.type} in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Score both architectures & run differentiable +grad / -grad camera trajectories on the EXACT same dome!
    el_mid = math.radians(0.5 * (EL_MIN_DEG + EL_MAX_DEG))
    el_half = math.radians(0.5 * (EL_MAX_DEG - EL_MIN_DEG))
    u0_el = max(-0.95, min(0.95, (math.radians(start_el_deg) - el_mid) / el_half))
    el_offset = math.atanh(u0_el)

    diagnostics: list[ModelDiagnostic] = []
    for m_name, m_sub, model in models_spec:
        tm = time.perf_counter()
        with torch.no_grad():
            probs_all: list[Tensor] = []
            for bi in range(0, x_sweep.shape[0], 36):
                probs_all.append(F.softmax(model(x_sweep[bi : bi + 36]), dim=-1))
            probs_cat = torch.cat(probs_all, dim=0)
            ap_grid = probs_cat[:, accepted_idxs].sum(dim=-1)
            topi_grid = probs_cat.argmax(dim=-1)
            cov_pct = sum(1 for ti in topi_grid.tolist() if ti in acc_set) / float(len(topi_grid)) * 100.0
            mean_p_pct = float(ap_grid.mean().item()) * 100.0
            grid_np = ap_grid.reshape(n_el, n_az).numpy().astype(np.float32)

        def _trace(direction: str) -> tuple[list[StepSnap], list[np.ndarray]]:
            raw_az = nn.Parameter(torch.tensor(math.radians(start_az_deg), dtype=torch.float32, device=dev))
            raw_el = nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=dev))
            opt = torch.optim.Adam([raw_az, raw_el], lr=0.18 if direction == "min" else 0.13, betas=(0.85, 0.99))
            snaps: list[StepSnap] = []
            coords: list[tuple[float, float]] = []
            best_val = -1.0 if direction == "max" else 1e9
            best_step = 0

            for s in range(steps + 1):
                opt.zero_grad(set_to_none=True)
                el_rad = el_mid + el_half * torch.tanh(raw_el + el_offset)
                rgb = render_view(raw_az, el_rad, size=224)

                rgb_leaf = rgb.detach().cpu().requires_grad_(s < steps)
                xn = (rgb_leaf.permute(2, 0, 1).unsqueeze(0) - mean_cpu) / std_cpu
                logits = model(xn)[0]
                probs = F.softmax(logits, dim=-1)
                ap = probs[acc_mask_cpu].sum()
                tv, ti = probs.max(dim=0)

                az_d = ((math.degrees(float(raw_az.detach().item())) + 180.0) % 360.0) - 180.0
                el_d = math.degrees(float(el_rad.detach().item()))
                ap_v = float(ap.item())
                snaps.append(
                    StepSnap(
                        az_deg=az_d,
                        el_deg=el_d,
                        top1_label=labels[int(ti.item())],
                        top1_prob=float(tv.item()),
                        acc_prob=ap_v,
                        is_correct=int(ti.item()) in acc_set,
                    )
                )
                coords.append((az_d, el_d))
                if s > 0 and ((ap_v > best_val) if direction == "max" else (ap_v < best_val)):
                    best_val = ap_v
                    best_step = s

                if s < steps:
                    if direction == "max":
                        loss = -torch.log(ap.clamp(min=1e-6)) - 0.35 * logits[acc_mask_cpu].max()
                    else:
                        loss = F.softplus(logits[acc_mask_cpu].max() - logits[~acc_mask_cpu].max() + 2.5) + 2.5 * ap
                    loss.backward()
                    rgb.backward(rgb_leaf.grad.to(dev))
                    torch.nn.utils.clip_grad_norm_([raw_az, raw_el], 1.8)
                    opt.step()
                if dev.type == "mps":
                    torch.mps.synchronize()

            # Trim at best_step (minimum 12 steps if early convergence looks too abrupt, or exact best_step)
            snaps = snaps[: best_step + 1]
            coords = coords[: best_step + 1]
            hi_frames: list[np.ndarray] = []
            with torch.no_grad():
                for az_d, el_d in coords:
                    r_hi = render_view(
                        torch.tensor(math.radians(az_d), dtype=torch.float32, device=dev),
                        torch.tensor(math.radians(el_d), dtype=torch.float32, device=dev),
                        size=256,
                    )
                    hi_frames.append((r_hi.clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8))
            return snaps, hi_frames

        max_tr, max_fr = _trace("max")
        min_tr, min_fr = _trace("min")
        diagnostics.append(
            ModelDiagnostic(
                name=m_name,
                subtitle=m_sub,
                grid_prob=grid_np,
                coverage_pct=cov_pct,
                mean_prob_pct=mean_p_pct,
                max_traj=max_tr,
                min_traj=min_tr,
                max_frames=max_fr,
                min_frames=min_fr,
            )
        )
        print(
            f"  [2/3] {m_name:9s} ({time.perf_counter() - tm:.1f}s): 3D cov={cov_pct:.1f}% mean={mean_p_pct:.1f}% | "
            f"+grad -> {max_tr[-1].top1_label}({max_tr[-1].top1_prob*100:.0f}%, p={max_tr[-1].acc_prob*100:.1f}%) @({max_tr[-1].az_deg:+.0f}°,{max_tr[-1].el_deg:.0f}°) | "
            f"-grad -> {min_tr[-1].top1_label}({min_tr[-1].top1_prob*100:.0f}%, p={min_tr[-1].acc_prob*100:.1f}%) @({min_tr[-1].az_deg:+.0f}°,{min_tr[-1].el_deg:.0f}°)",
            flush=True,
        )

    # 3. Compose 1280x720 Diagnostic Dashboard PNG + Hook-First MP4
    out_asset = out_dir / asset_key
    out_asset.mkdir(parents=True, exist_ok=True)
    vid_w, vid_h, fps = 1280, 720, 24
    radar_sz = 342
    card_bg = (20, 23, 30)

    # Pre-render both static polar heatmap bases once!
    radar_bases: list[tuple[Image.Image, float, float, float]] = [
        render_polar_heatmap_rgba(d.grid_prob, el_vals_deg, size=radar_sz, bg_rgb=card_bg) for d in diagnostics
    ]

    # Pre-render colorbar image once
    cb_w, cb_h = 180, 12
    cb_grad = _confidence_colormap(np.linspace(0.0, 1.0, cb_w, dtype=np.float32)[None, :].repeat(cb_h, axis=0))
    cb_img = Image.fromarray(cb_grad)

    f_title = _load_font(25, bold=True)
    f_sub = _load_font(14)
    f_card = _load_font(20, bold=True)
    f_csub = _load_font(13)
    f_pill = _load_font(14, bold=True)
    f_mb = _load_font(15, bold=True)
    f_sm = _load_font(13)
    f_smb = _load_font(13, bold=True)
    f_xs = _load_font(12)
    grp_lbl = str(spec["group_label"])

    n_steps_anim = max(
        len(diagnostics[0].max_traj),
        len(diagnostics[0].min_traj),
        len(diagnostics[1].max_traj),
        len(diagnostics[1].min_traj),
    )

    def compose_frame(step_idx: int, badge: str) -> np.ndarray:
        cv = Image.new("RGB", (vid_w, vid_h), (13, 15, 20))
        dr = ImageDraw.Draw(cv)

        # Header
        dr.text((24, 13), f"3D Vision Model X-Ray: ResNet-50 vs. ViT-B/16 — {spec['display_name']}", fill=(242, 246, 252), font=f_title)
        dr.text(
            (24, 44),
            "360° viewing-dome reliability map (green = reliable, red = blind spot) + live PyTorch loss.backward() camera trajectories via TorchGFX",
            fill=(158, 168, 186),
            font=f_sub,
        )
        dr.rounded_rectangle([vid_w - 224, 14, vid_w - 24, 46], radius=6, fill=(30, 35, 46), outline=(72, 82, 100))
        dr.text((vid_w - 208, 22), badge, fill=(238, 242, 248), font=f_mb)

        # Two side-by-side model diagnostic cards
        card_xs = (24, 652)
        card_w, card_y, card_h = 604, 76, 584
        for idx, diag in enumerate(diagnostics):
            cx0 = card_xs[idx]
            dr.rounded_rectangle([cx0, card_y, cx0 + card_w, card_y + card_h], radius=10, fill=card_bg, outline=(46, 54, 68))

            # Card header: Model Name + 3D Dome Coverage Pill
            dr.text((cx0 + 16, card_y + 12), diag.name, fill=(242, 246, 252), font=f_card)
            dr.text((cx0 + 16, card_y + 35), diag.subtitle, fill=(142, 152, 170), font=f_csub)

            cov_txt = f"3D Dome Coverage: {diag.coverage_pct:.0f}%"
            pill_col = (44, 92, 68) if diag.coverage_pct >= 60.0 else (106, 62, 42)
            pill_out = (84, 178, 126) if diag.coverage_pct >= 60.0 else (208, 124, 78)
            dr.rounded_rectangle([cx0 + card_w - 220, card_y + 12, cx0 + card_w - 16, card_y + 43], radius=6, fill=pill_col, outline=pill_out)
            dr.text((cx0 + card_w - 206, card_y + 19), cov_txt, fill=(242, 248, 244), font=f_pill)

            # Left: 360° Polar Reliability Map + Live +grad / -grad Trajectories
            r_base, rcx, rcy, rrad = radar_bases[idx]
            radar_img = r_base.copy()
            rdr = ImageDraw.Draw(radar_img)

            i_max = min(step_idx, len(diag.max_traj) - 1)
            i_min = min(step_idx, len(diag.min_traj) - 1)

            max_pts = [_polar_xy(s.az_deg, s.el_deg, rcx, rcy, rrad) for s in diag.max_traj[: i_max + 1]]
            min_pts = [_polar_xy(s.az_deg, s.el_deg, rcx, rcy, rrad) for s in diag.min_traj[: i_min + 1]]

            _draw_trajectory(rdr, max_pts, (120, 255, 190), (88, 248, 168))
            _draw_trajectory(rdr, min_pts, (255, 155, 145), (255, 92, 88))

            # Start marker clearly on top
            sx, sy = _polar_xy(start_az_deg, start_el_deg, rcx, rcy, rrad)
            rdr.ellipse([sx - 6, sy - 6, sx + 6, sy + 6], fill=(246, 248, 252), outline=(14, 16, 22), width=2)

            rx0, ry0 = cx0 + 16, card_y + 82
            cv.paste(radar_img, (rx0, ry0))

            # Concise polar dome caption directly below map
            cap_y = ry0 + radar_sz + 10
            dr.text((rx0 + 6, cap_y), "360° Viewing Hemisphere", fill=(224, 230, 242), font=f_smb)
            dr.text((rx0 + 6, cap_y + 19), f"Center = top ({int(EL_MAX_DEG)}°)  •  Edge = eye-level ({int(EL_MIN_DEG)}°)", fill=(154, 164, 182), font=f_xs)
            dr.text((rx0 + 6, cap_y + 37), f"Mean dome p({grp_lbl}): {diag.mean_prob_pct:.1f}%", fill=(176, 186, 204), font=f_sm)

            # Right column inside card: Top = +grad Peak 3D View, Bottom = -grad Blind-Spot 3D View
            pv_x = cx0 + 374
            pv_sz = 200
            for row_i, (tag, border_col, tag_bg, snap, fr_u8) in enumerate(
                [
                    ("+grad Strength", (72, 210, 136), (26, 78, 52), diag.max_traj[i_max], diag.max_frames[i_max]),
                    ("-grad Blind Spot", (240, 96, 92), (102, 34, 38), diag.min_traj[i_min], diag.min_frames[i_min]),
                ]
            ):
                pv_y = card_y + 62 + row_i * 258
                im_pv = Image.fromarray(fr_u8).resize((pv_sz, pv_sz), Image.Resampling.LANCZOS)
                cv.paste(im_pv, (pv_x, pv_y))
                dr.rectangle([pv_x, pv_y, pv_x + pv_sz - 1, pv_y + pv_sz - 1], outline=border_col, width=2)

                # Compact floating tag pill in top-left of 3D preview
                dr.rounded_rectangle([pv_x + 6, pv_y + 6, pv_x + 124, pv_y + 27], radius=4, fill=tag_bg)
                dr.text((pv_x + 12, pv_y + 9), tag, fill=(244, 248, 252), font=f_xs)

                # Prediction + mini bar cleanly beneath preview
                ty = pv_y + pv_sz + 5
                pred_col = (104, 228, 152) if snap.is_correct else (252, 114, 108)
                short_lbl = (
                    snap.top1_label.replace("Polaroid camera", "Polaroid")
                    .replace("reflex camera", "SLR cam")
                    .replace("pencil sharpener", "sharpener")
                    .replace("cassette player", "cassette")
                )
                dr.text((pv_x, ty), f"{short_lbl[:12]} ({snap.top1_prob*100:.0f}%)", fill=pred_col, font=f_smb)
                p_txt = f"p={snap.acc_prob*100:.1f}%"
                p_w = dr.textlength(p_txt, font=f_xs)
                dr.text((pv_x + pv_sz - p_w, ty + 1), p_txt, fill=(182, 192, 208), font=f_xs)
                by = ty + 20
                dr.rounded_rectangle([pv_x, by, pv_x + pv_sz, by + 8], radius=4, fill=(38, 44, 56))
                fw = max(3, int(round(pv_sz * min(1.0, max(0.0, snap.acc_prob)))))
                bar_col = (72, 210, 136) if (snap.is_correct and snap.acc_prob >= 0.40) else ((238, 178, 72) if snap.is_correct else (238, 92, 88))
                dr.rounded_rectangle([pv_x, by, pv_x + fw, by + 8], radius=4, fill=bar_col)
                dr.text((pv_x, by + 11), f"az {snap.az_deg:+.0f}°  •  el {snap.el_deg:.0f}°", fill=(148, 158, 176), font=f_xs)

        # Clean global legend footer
        fy = 676
        dr.text((24, fy + 4), "0% Blind", fill=(238, 102, 96), font=f_smb)
        cv.paste(cb_img, (90, fy + 6))
        dr.rectangle([90, fy + 6, 90 + cb_w - 1, fy + 6 + cb_h - 1], outline=(76, 86, 104), width=1)
        dr.text((90 + cb_w + 8, fy + 4), "100% Strong", fill=(96, 224, 152), font=f_smb)

        # Right-side trajectory legend
        lx = 398
        dr.ellipse([lx, fy + 5, lx + 12, fy + 17], fill=(246, 248, 252), outline=(60, 68, 82), width=1)
        dr.text((lx + 18, fy + 4), "Start", fill=(214, 222, 236), font=f_sm)
        dr.line([(lx + 68, fy + 11), (lx + 92, fy + 11)], fill=(88, 248, 168), width=3)
        dr.text((lx + 99, fy + 4), "+grad Strength", fill=(132, 236, 178), font=f_smb)
        dr.line([(lx + 216, fy + 11), (lx + 240, fy + 11)], fill=(255, 96, 92), width=3)
        dr.text((lx + 247, fy + 4), "-grad Blind Spot", fill=(252, 134, 128), font=f_smb)
        dr.text((vid_w - 314, fy + 4), "Fixed 3D mesh & studio lights • 0 pixel edits", fill=(154, 164, 182), font=f_sm)
        return np.asarray(cv, dtype=np.uint8)

    final_u8 = compose_frame(n_steps_anim - 1, "3D Diagnostic Result")
    png_path = out_asset / "diagnostic_map.png"
    Image.fromarray(final_u8).save(png_path)
    print(f"  [3/3] Saved static 3D X-Ray PNG -> {png_path}", flush=True)

    dummy_d = torch.ones((vid_h, vid_w), dtype=torch.float32)
    mp4_path = out_asset / "diagnostic_map.mp4"
    with gfx.VideoRecorder(mp4_path, vid_w, vid_h, fps=fps) as rec:
        hook_fb = _rgb_u8_to_fb(final_u8, dummy_d)
        for _ in range(int(fps * 1.8)):
            rec.write_frame(hook_fb)
        f0_fb = _rgb_u8_to_fb(compose_frame(0, "Step 0 (Start Pose)"), dummy_d)
        for _ in range(int(fps * 0.8)):
            rec.write_frame(f0_fb)
        rep = max(2, int(round((fps * 6.0) / max(n_steps_anim, 1))))
        for s in range(n_steps_anim):
            fb = _rgb_u8_to_fb(compose_frame(s, f"Backprop Step {s:2d} / {n_steps_anim - 1}"), dummy_d)
            for _ in range(rep):
                rec.write_frame(fb)
        for _ in range(int(fps * 2.5)):
            rec.write_frame(hook_fb)
    print(f"  [3/3] Saved hook-first 3D X-Ray MP4 -> {mp4_path} (total {time.perf_counter() - t0:.1f}s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="3D Vision Model X-Ray: 360° reliability maps + live camera backprop.")
    parser.add_argument("--asset", choices=list(ASSET_SPECS.keys()), default="camera")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--start-az", type=float, default=None)
    parser.add_argument("--start-el", type=float, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/vision_diagnostic"))
    parser.add_argument("--asset-dir", type=Path, default=Path("outputs/vision_backprop_assets"))
    args = parser.parse_args()
    run_diagnostic(args.asset, args.steps, args.out_dir, args.asset_dir, gfx.default_device(), args.start_az, args.start_el)


if __name__ == "__main__":
    main()
