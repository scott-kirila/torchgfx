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


def _load_sans(size: int, weight: str = "regular") -> ImageFont.ImageFont:
    idx_map = {"ultralight": 5, "light": 7, "regular": 0, "medium": 10, "bold": 1}
    hn = Path("/System/Library/Fonts/HelveticaNeue.ttc")
    if hn.exists():
        try:
            return ImageFont.truetype(str(hn), size=size, index=idx_map.get(weight, 0))
        except OSError:
            pass
    for fp in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _load_serif(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ["/System/Library/Fonts/Supplemental/Georgia Bold.ttf", "/System/Library/Fonts/NewYork.ttf"]
        if bold
        else ["/System/Library/Fonts/Supplemental/Georgia.ttf", "/System/Library/Fonts/NewYork.ttf", "/System/Library/Fonts/Times.ttc"]
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                pass
    return _load_sans(size, "medium" if bold else "regular")


def _load_mono(size: int) -> ImageFont.ImageFont:
    for fp in ("/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/SFNSMono.ttf"):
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
    """Map `[0, 1]` confidence to a restrained scientific crimson -> ochre -> teal-emerald ramp."""
    p = np.clip(p, 0.0, 1.0)
    stops_x = np.array([0.00, 0.22, 0.50, 0.78, 1.00], dtype=np.float32)
    stops_c = np.array(
        [
            [128.0, 28.0, 40.0],    # 0.00: deep crimson blind spot
            [196.0, 74.0, 62.0],    # 0.22: muted terracotta
            [210.0, 162.0, 70.0],   # 0.50: warm ochre
            [58.0, 166.0, 122.0],   # 0.78: sage-emerald
            [34.0, 194.0, 134.0],   # 1.00: clean emerald peak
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
    light_theme: bool = False,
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

    # Elevation rings & subtle compass ticks
    f_lbl = _load_mono(11)
    f_ring = _load_mono(10)
    ring_col = (44, 44, 42) if light_theme else (38, 38, 38)
    ring_txt = (248, 248, 246) if light_theme else (214, 214, 210)
    rim_col = (56, 56, 54) if light_theme else (82, 82, 80)
    tick_col = (72, 72, 70) if light_theme else (116, 116, 112)
    lbl_hi = (36, 36, 34) if light_theme else (182, 182, 178)
    lbl_lo = (94, 94, 90) if light_theme else (136, 136, 132)
    for ring_el in (15.0, 35.0, 55.0):
        rr_i = radius * (EL_MAX_DEG - ring_el) / (EL_MAX_DEG - EL_MIN_DEG)
        dr.ellipse([cx - rr_i, cy - rr_i, cx + rr_i, cy + rr_i], outline=ring_col, width=1)
        dr.text((cx + 4, cy - rr_i + 1), f"{int(ring_el)}°", fill=ring_txt, font=f_ring)

    dr.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=rim_col, width=1)
    for deg in (0, 90, 180, -90):
        a = math.radians(deg)
        x0, y0 = cx + (radius - 4) * math.sin(a), cy + (radius - 4) * math.cos(a)
        x1, y1 = cx + (radius + 4) * math.sin(a), cy + (radius + 4) * math.cos(a)
        dr.line([(x0, y0), (x1, y1)], fill=tick_col, width=1)

    dr.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(248, 248, 246))

    dr.text((cx - 26, cy + radius + 7), "0° front", fill=lbl_hi, font=f_lbl)
    dr.text((cx - 28, cy - radius - 19), "180° back", fill=lbl_lo, font=f_lbl)
    dr.text((cx + radius + 6, cy - 6), "+90°", fill=lbl_lo, font=f_lbl)
    dr.text((cx - radius - 34, cy - 6), "-90°", fill=lbl_lo, font=f_lbl)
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
    theme: str = "dark",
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

    # 3. Compose 1280x720 plate ("paper" = NeurIPS/CVPR white editorial; "dark" = minimal cinema)
    out_asset = out_dir / asset_key
    out_asset.mkdir(parents=True, exist_ok=True)
    vid_w, vid_h, fps = 1280, 720, 24
    radar_sz = 356
    is_paper = theme == "paper"
    if is_paper:
        bg = (249, 249, 247)
        hairline = (212, 212, 208)
        frame_col = (206, 206, 202)
        ink_hi = (22, 22, 22)
        ink_mid = (86, 86, 84)
        ink_dim = (124, 124, 120)
        pos_txt_col = (12, 122, 74)
        neg_txt_col = (182, 36, 40)
        f_title = _load_serif(22, bold=False)
        f_sub = _load_sans(13, "regular")
        f_model = _load_serif(18, bold=True)
    else:
        bg = (10, 10, 10)
        hairline = (36, 36, 36)
        frame_col = (34, 34, 34)
        ink_hi = (236, 236, 234)
        ink_mid = (146, 146, 142)
        ink_dim = (98, 98, 94)
        pos_txt_col = (108, 216, 158)
        neg_txt_col = (232, 112, 106)
        f_title = _load_sans(21, "regular")
        f_sub = _load_sans(13, "light")
        f_model = _load_sans(18, "medium")

    radar_bases: list[tuple[Image.Image, float, float, float]] = [
        render_polar_heatmap_rgba(d.grid_prob, el_vals_deg, size=radar_sz, bg_rgb=bg, light_theme=is_paper)
        for d in diagnostics
    ]

    cb_w, cb_h = 148, 8
    cb_grad = _confidence_colormap(np.linspace(0.0, 1.0, cb_w, dtype=np.float32)[None, :].repeat(cb_h, axis=0))
    cb_img = Image.fromarray(cb_grad)

    f_mono = _load_mono(13)
    f_mono_sm = _load_mono(12)
    grp_lbl = str(spec["group_label"])

    n_steps_anim = max(
        len(diagnostics[0].max_traj),
        len(diagnostics[0].min_traj),
        len(diagnostics[1].max_traj),
        len(diagnostics[1].min_traj),
    )

    def compose_frame(step_idx: int, status_txt: str) -> np.ndarray:
        cv = Image.new("RGB", (vid_w, vid_h), bg)
        dr = ImageDraw.Draw(cv)

        # Quiet technical header
        title_str = (
            "3D Viewpoint Reliability: ResNet-50 vs. ViT-B/16"
            if is_paper
            else "3D viewpoint reliability: ResNet-50 vs. ViT-B/16"
        )
        dr.text((24, 20), title_str, fill=ink_hi, font=f_title)
        dr.text(
            (24, 49),
            f"{spec['display_name']} · 360° viewing hemisphere + live loss.backward() camera paths via TorchGFX",
            fill=ink_mid,
            font=f_sub,
        )
        dr.text((vid_w - 24 - dr.textlength(status_txt, font=f_mono), 26), status_txt, fill=ink_mid, font=f_mono)
        dr.line([(24, 78), (vid_w - 24, 78)], fill=hairline, width=1)
        dr.line([(vid_w // 2, 92), (vid_w // 2, 658)], fill=hairline, width=1)

        half_xs = (24, 662)
        half_w = 594
        sub_letters = ("(a)", "(b)")
        for idx, diag in enumerate(diagnostics):
            hx = half_xs[idx]
            hy = 94

            m_heading = f"{sub_letters[idx]} {diag.name}" if is_paper else diag.name
            dr.text((hx, hy), m_heading, fill=ink_hi, font=f_model)
            dr.text((hx, hy + 25), diag.subtitle, fill=ink_dim, font=f_mono_sm)
            cov_txt = f"coverage {diag.coverage_pct:.0f}%   mean {diag.mean_prob_pct:.1f}%"
            dr.text((hx + half_w - dr.textlength(cov_txt, font=f_mono_sm), hy + 6), cov_txt, fill=ink_mid, font=f_mono_sm)

            # Left: 360° Polar Reliability Dome + Live +grad / -grad Trajectories
            r_base, rcx, rcy, rrad = radar_bases[idx]
            radar_img = r_base.copy()
            rdr = ImageDraw.Draw(radar_img)

            i_max = min(step_idx, len(diag.max_traj) - 1)
            i_min = min(step_idx, len(diag.min_traj) - 1)

            max_pts = [_polar_xy(s.az_deg, s.el_deg, rcx, rcy, rrad) for s in diag.max_traj[: i_max + 1]]
            min_pts = [_polar_xy(s.az_deg, s.el_deg, rcx, rcy, rrad) for s in diag.min_traj[: i_min + 1]]

            _draw_trajectory(rdr, max_pts, (124, 232, 178), (88, 224, 158))
            _draw_trajectory(rdr, min_pts, (238, 134, 124), (232, 96, 90))

            sx, sy = _polar_xy(start_az_deg, start_el_deg, rcx, rcy, rrad)
            rdr.ellipse([sx - 5, sy - 5, sx + 5, sy + 5], fill=(248, 248, 246), outline=(16, 16, 16), width=2)

            rx0, ry0 = hx - 4, hy + 72
            cv.paste(radar_img, (rx0, ry0))

            cap_y = ry0 + radar_sz + 18
            dr.text((hx, cap_y), "360° viewing hemisphere", fill=ink_mid, font=f_mono_sm)
            dr.text((hx, cap_y + 18), f"center top ({int(EL_MAX_DEG)}°) · edge eye-level ({int(EL_MIN_DEG)}°)", fill=ink_dim, font=f_mono_sm)

            # Right: Two clean 208x208 camera plates + Tufte 5px confidence bar & fixed-position percentage
            pv_x = hx + half_w - 212
            pv_sz = 208
            track_col = (224, 224, 220) if is_paper else (34, 34, 34)
            bar_pos_col = (26, 148, 96) if is_paper else (74, 198, 138)
            bar_mid_col = (198, 142, 42) if is_paper else (218, 168, 68)
            bar_neg_col = (188, 52, 54) if is_paper else (222, 92, 88)
            for row_i, (prefix, accent_col, snap, fr_u8) in enumerate(
                [
                    ("+grad", pos_txt_col, diag.max_traj[i_max], diag.max_frames[i_max]),
                    ("-grad", neg_txt_col, diag.min_traj[i_min], diag.min_frames[i_min]),
                ]
            ):
                pv_y = hy + 48 + row_i * 262
                im_pv = Image.fromarray(fr_u8).resize((pv_sz, pv_sz), Image.Resampling.LANCZOS)
                cv.paste(im_pv, (pv_x, pv_y))
                dr.rectangle([pv_x, pv_y, pv_x + pv_sz - 1, pv_y + pv_sz - 1], outline=frame_col, width=1)

                # Crisp 4px sharp-cornered editorial confidence meter directly under the plate
                by = pv_y + pv_sz + 6
                dr.rectangle([pv_x, by, pv_x + pv_sz - 1, by + 4], fill=track_col)
                fw = max(2, int(round(pv_sz * min(1.0, max(0.0, snap.acc_prob)))))
                bcol = (
                    bar_pos_col
                    if (snap.is_correct and snap.acc_prob >= 0.40)
                    else (bar_mid_col if snap.is_correct else bar_neg_col)
                )
                dr.rectangle([pv_x, by, pv_x + fw - 1, by + 4], fill=bcol)

                # Row 1: prefix + top-1 label left, pinned right-aligned true-class % (never jumps horizontally!)
                ty = by + 9
                short_lbl = (
                    snap.top1_label.replace("Polaroid camera", "Polaroid")
                    .replace("reflex camera", "SLR cam")
                    .replace("pencil sharpener", "sharpener")
                    .replace("cassette player", "cassette")
                )
                lbl_col = pos_txt_col if snap.is_correct else neg_txt_col
                dr.text((pv_x, ty), f"{prefix} {short_lbl[:10]}", fill=lbl_col, font=f_mono)
                pct_txt = f"{snap.acc_prob*100:4.1f}%"
                dr.text((pv_x + pv_sz - dr.textlength(pct_txt, font=f_mono), ty), pct_txt, fill=ink_hi, font=f_mono)
                # Row 2: top-1 % and camera angle cleanly below
                dr.text((pv_x, ty + 18), f"top-1 {snap.top1_prob*100:2.0f}% · {snap.az_deg:+.0f}°/{snap.el_deg:.0f}°", fill=ink_dim, font=f_mono_sm)

        # Quiet bottom hairline technical legend
        dr.line([(24, 672), (vid_w - 24, 672)], fill=hairline, width=1)
        fy = 686
        dr.text((24, fy), "0%", fill=ink_dim, font=f_mono_sm)
        cv.paste(cb_img, (48, fy + 4))
        if is_paper:
            dr.rectangle([48, fy + 4, 48 + cb_w - 1, fy + 4 + cb_h - 1], outline=(160, 160, 156), width=1)
        dr.text((48 + cb_w + 8, fy), "100%", fill=ink_dim, font=f_mono_sm)

        lx = 266
        start_fill = (250, 250, 248) if is_paper else (242, 242, 240)
        start_out = (24, 24, 24) if is_paper else (242, 242, 240)
        dr.ellipse([lx, fy + 3, lx + 8, fy + 11], fill=start_fill, outline=start_out, width=1)
        dr.text((lx + 14, fy), "start", fill=ink_mid, font=f_mono_sm)
        dr.line([(lx + 72, fy + 7), (lx + 92, fy + 7)], fill=pos_txt_col, width=2)
        dr.text((lx + 98, fy), "+grad peak", fill=ink_mid, font=f_mono_sm)
        dr.line([(lx + 194, fy + 7), (lx + 214, fy + 7)], fill=neg_txt_col, width=2)
        dr.text((lx + 220, fy), "-grad blind spot", fill=ink_mid, font=f_mono_sm)

        rt = "fixed 3D mesh & lights · 0 pixel edits · torchgfx"
        dr.text((vid_w - 24 - dr.textlength(rt, font=f_mono_sm), fy), rt, fill=ink_dim, font=f_mono_sm)
        return np.asarray(cv, dtype=np.uint8)

    final_u8 = compose_frame(n_steps_anim - 1, f"step {n_steps_anim - 1:02d} / {n_steps_anim - 1:02d}")
    png_path = out_asset / "diagnostic_map.png"
    Image.fromarray(final_u8).save(png_path)
    print(f"  [3/3] Saved minimal cinema 3D X-Ray PNG -> {png_path}", flush=True)

    dummy_d = torch.ones((vid_h, vid_w), dtype=torch.float32)
    mp4_path = out_asset / "diagnostic_map.mp4"
    with gfx.VideoRecorder(mp4_path, vid_w, vid_h, fps=fps) as rec:
        hook_fb = _rgb_u8_to_fb(final_u8, dummy_d)
        for _ in range(int(fps * 1.8)):
            rec.write_frame(hook_fb)
        f0_fb = _rgb_u8_to_fb(compose_frame(0, f"step 00 / {n_steps_anim - 1:02d}"), dummy_d)
        for _ in range(int(fps * 0.8)):
            rec.write_frame(f0_fb)
        rep = max(2, int(round((fps * 6.0) / max(n_steps_anim, 1))))
        for s in range(n_steps_anim):
            fb = _rgb_u8_to_fb(compose_frame(s, f"step {s:02d} / {n_steps_anim - 1:02d}"), dummy_d)
            for _ in range(rep):
                rec.write_frame(fb)
        for _ in range(int(fps * 2.5)):
            rec.write_frame(hook_fb)
    print(f"  [3/3] Saved minimal cinema 3D X-Ray MP4 -> {mp4_path} (total {time.perf_counter() - t0:.1f}s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="3D Vision Model X-Ray: 360° reliability maps + live camera backprop.")
    parser.add_argument("--asset", choices=list(ASSET_SPECS.keys()), default="camera")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--start-az", type=float, default=None)
    parser.add_argument("--start-el", type=float, default=None)
    parser.add_argument("--theme", choices=["dark", "paper"], default="paper")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/vision_diagnostic"))
    parser.add_argument("--asset-dir", type=Path, default=Path("outputs/vision_backprop_assets"))
    args = parser.parse_args()
    run_diagnostic(
        args.asset,
        args.steps,
        args.out_dir,
        args.asset_dir,
        gfx.default_device(),
        args.start_az,
        args.start_el,
        theme=args.theme,
    )


if __name__ == "__main__":
    main()
