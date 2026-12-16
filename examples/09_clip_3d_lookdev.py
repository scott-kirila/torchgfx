"""Showcase 09: Text-to-3D Studio Lookdev via CLIP Gradients (+ Live 360° 3D Turntable).

A purely constructive differentiable-rendering demo: starting from the exact same frozen
neutral-gray 3D clay sculpture (`DamagedHelmet.glb`, Khronos CC0), `loss.backward()` flows from
frozen OpenAI CLIP (`ViT-B-32`) text-image similarity straight through TorchGFX's `PBRPipeline`
into a physical 24-parameter 3D studio rig:

- **Sculpture PBR shader:** `albedo` RGB, `metallic`, `roughness` (preserving original normal & AO maps)
- **Shadow-casting 3D Key Light:** spherical direction `(az, el)`, RGB color, intensity (moving floor shadow!)
- **2× Orbiting 3D Rim `PointLight`s:** 3D orbit angle, height, RGB color, intensity
- **Differentiable 3D Studio IBL Dome:** zenith & horizon studio tint + HDR reflection softboxes

Zero direct pixel edits — every frame is pure 3D PBR shading. After optimizing 3 physically
contrasting looks (polished gold conductor, dark brushed chrome with neon rim lights, rough
matte terracotta clay), the camera smoothly orbits 360° around all 4 scenes simultaneously on
Metal MPS to prove the lighting, reflections, and shadows live in genuine 3D space.

Run with:
    uv run --with open-clip-torch python examples/09_clip_3d_lookdev.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import time
import urllib.request

import numpy as np
import open_clip
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

import torchgfx as gfx

HELMET_URL = (
    "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/"
    "DamagedHelmet/glTF-Binary/DamagedHelmet.glb"
)

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

LOOK_SPECS: list[dict[str, object]] = [
    {
        "title": "Antique Gold",
        "short_prompt": '"polished antique gold artifact under warm spotlight"',
        "prompts": [
            "a dramatic studio 3D render of a gleaming polished metallic gold helmet on a dark gallery background with warm golden specular reflections",
            "shiny metallic solid gold sculpture under warm dramatic spotlight in a dark studio",
            "mirror polished antique gold chrome metal surface with bright specular highlights",
        ],
        "accent": (244, 198, 92),
    },
    {
        "title": "Cyberpunk Neon",
        "short_prompt": '"dark chrome with electric cyan & magenta rim lights"',
        "prompts": [
            "a dramatic dark cyberpunk sci-fi studio render with vivid electric cyan and hot magenta neon rim lights reflecting off dark glossy metal",
            "neon cyan and hot pink magenta rim lighting on dark black metallic armor in a dark studio",
            "synthwave dark chrome metal with intense blue cyan and magenta neon reflections",
        ],
        "accent": (118, 232, 255),
    },
    {
        "title": "Sunset Terracotta",
        "short_prompt": '"rough matte terracotta clay in warm desert sunset"',
        "prompts": [
            "a non-metallic dry rough unglazed terracotta orange ceramic clay sculpture bathed in low golden hour desert sunset light",
            "matte powdery earthen terracotta clay pottery with zero metallic shine under warm orange sunset",
            "rough matte unglazed red-orange ceramic clay sculpture with soft warm sunset light",
        ],
        "accent": (244, 146, 98),
    },
]

NEG_PROMPTS = [
    "a plain neutral flat gray matte clay 3D model under boring white light",
    "monochrome dull gray untextured plastic object",
]


def ensure_helmet(asset_dir: Path) -> Path:
    asset_dir.mkdir(parents=True, exist_ok=True)
    path = asset_dir / "DamagedHelmet.glb"
    if not path.exists():
        print(f"[TorchGFX] Downloading DamagedHelmet.glb from {HELMET_URL} ...", flush=True)
        urllib.request.urlretrieve(HELMET_URL, path)
    return path


def normalize_mesh_instance(
    mesh: gfx.Mesh, xf: Tensor | None, device: torch.device, target_extent: float = 1.28
) -> tuple[Tensor, float]:
    m = xf if xf is not None else torch.eye(4, device=device)
    pts = gfx.transform_points(mesh.vertices, m)
    mn = pts.min(dim=0).values
    mx = pts.max(dim=0).values
    center = 0.5 * (mn + mx)
    extent = (mx - mn).max().clamp(min=1e-5)
    s = target_extent / float(extent.item())
    shift = torch.tensor(
        [
            -float(center[0].item()) * s,
            -float(mn[1].item()) * s + 0.04,
            -float(center[2].item()) * s,
        ],
        device=device,
    )
    norm_xf = gfx.translate(shift, device=device) @ gfx.scale((s, s, s), device=device)
    return norm_xf @ m, float((mx[1] - mn[1]).item()) * s + 0.04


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


class DifferentiableStudioLookdevRig(nn.Module):
    """Pure physical 3D studio rig (24 scalar knobs): PBR shader + key light + 2 orbiting rim lights + IBL dome."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.raw_albedo = nn.Parameter(torch.tensor([0.15, 0.15, 0.15], device=device))
        self.raw_metallic = nn.Parameter(torch.tensor(-1.55, device=device))   # ~0.17 baseline -> responsive to + or - grad
        self.raw_roughness = nn.Parameter(torch.tensor(0.55, device=device))   # ~0.61 baseline

        # Shadow-casting key light (front-right elevated, neutral white)
        self.raw_sun_az = nn.Parameter(torch.tensor(math.radians(34.0), device=device))
        self.raw_sun_el = nn.Parameter(torch.tensor(0.30, device=device))
        self.raw_sun_rgb = nn.Parameter(torch.tensor([1.4, 1.4, 1.4], device=device))
        self.raw_sun_int = nn.Parameter(torch.tensor(0.0, device=device))

        # 2 orbiting 3D rim/accent PointLights (start very dim neutral)
        self.raw_rim1_az = nn.Parameter(torch.tensor(math.radians(-105.0), device=device))
        self.raw_rim1_y = nn.Parameter(torch.tensor(0.0, device=device))
        self.raw_rim1_rgb = nn.Parameter(torch.tensor([0.3, 0.3, 0.3], device=device))
        self.raw_rim1_int = nn.Parameter(torch.tensor(-2.4, device=device))

        self.raw_rim2_az = nn.Parameter(torch.tensor(math.radians(105.0), device=device))
        self.raw_rim2_y = nn.Parameter(torch.tensor(0.0, device=device))
        self.raw_rim2_rgb = nn.Parameter(torch.tensor([0.3, 0.3, 0.3], device=device))
        self.raw_rim2_int = nn.Parameter(torch.tensor(-2.4, device=device))

        # High-contrast dark studio environment dome + sharp HDR softbox strips so metallic gold/chrome truly gleams!
        self.raw_sky_top = nn.Parameter(torch.tensor([-1.5, -1.5, -1.45], device=device))
        self.raw_sky_bot = nn.Parameter(torch.tensor([-1.7, -1.7, -1.65], device=device))
        self.raw_env_gain = nn.Parameter(torch.tensor(-0.35, device=device))

        h, w = 64, 128
        v = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h
        u = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w
        th = v * math.pi
        ph = (u - 0.5) * 2.0 * math.pi
        ct = torch.cos(th).unsqueeze(1).expand(h, w)
        st = torch.sin(th).unsqueeze(1).expand(h, w)
        cp = torch.cos(ph).unsqueeze(0).expand(h, w)
        sp = torch.sin(ph).unsqueeze(0).expand(h, w)
        up_w = ((ct + 1.0) * 0.5).clamp(0.0, 1.0)
        box_key = torch.exp(-((ct - 0.68) ** 2 + (st * cp - 0.52) ** 2 + (st * sp - 0.48) ** 2) / 0.055) * 3.8
        box_r1 = torch.exp(-((ct - 0.36) ** 2 + (st * cp + 0.85) ** 2 + (st * sp - 0.30) ** 2) / 0.060) * 3.2
        box_r2 = torch.exp(-((ct - 0.38) ** 2 + (st * cp - 0.20) ** 2 + (st * sp + 0.86) ** 2) / 0.060) * 3.2
        self.register_buffer("_up_w", up_w.unsqueeze(0))
        self.register_buffer("_box_key", box_key.unsqueeze(0))
        self.register_buffer("_box_r1", box_r1.unsqueeze(0))
        self.register_buffer("_box_r2", box_r2.unsqueeze(0))

    def build_scene_params(
        self,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, list[gfx.PointLight], gfx.EnvironmentIBL, dict[str, object]]:
        albedo = 0.04 + 0.92 * torch.sigmoid(self.raw_albedo)
        metallic = 0.98 * torch.sigmoid(self.raw_metallic)
        roughness = 0.07 + 0.86 * torch.sigmoid(self.raw_roughness)

        sun_el = math.radians(10.0) + math.radians(64.0) * torch.sigmoid(self.raw_sun_el)
        sun_dir = _spherical_dir(self.raw_sun_az, sun_el)
        sun_rgb = 0.05 + 0.95 * torch.sigmoid(self.raw_sun_rgb)
        sun_int = 0.35 + 4.80 * torch.sigmoid(self.raw_sun_int)
        sun_color = sun_rgb * sun_int

        rim1_y = 0.25 + 1.45 * torch.sigmoid(self.raw_rim1_y)
        rim1_pos = torch.stack([2.10 * torch.sin(self.raw_rim1_az), rim1_y, 2.10 * torch.cos(self.raw_rim1_az)])
        rim1_rgb = 0.03 + 0.97 * torch.sigmoid(self.raw_rim1_rgb)
        rim1_int = 14.0 * torch.sigmoid(self.raw_rim1_int)

        rim2_y = 0.25 + 1.45 * torch.sigmoid(self.raw_rim2_y)
        rim2_pos = torch.stack([2.10 * torch.sin(self.raw_rim2_az), rim2_y, 2.10 * torch.cos(self.raw_rim2_az)])
        rim2_rgb = 0.03 + 0.97 * torch.sigmoid(self.raw_rim2_rgb)
        rim2_int = 14.0 * torch.sigmoid(self.raw_rim2_int)

        point_lights = [
            gfx.PointLight(position=rim1_pos, color=rim1_rgb, intensity=rim1_int, range=8.0),
            gfx.PointLight(position=rim2_pos, color=rim2_rgb, intensity=rim2_int, range=8.0),
        ]

        sky_top = 0.015 + 0.55 * torch.sigmoid(self.raw_sky_top)
        sky_bot = 0.015 + 0.45 * torch.sigmoid(self.raw_sky_bot)
        env_gain = 0.20 + 0.85 * torch.sigmoid(self.raw_env_gain)
        grad_dome = sky_top.view(3, 1, 1) * self._up_w + sky_bot.view(3, 1, 1) * (1.0 - self._up_w)
        r1_w = (rim1_int / 14.0).clamp(0.08, 1.0)
        r2_w = (rim2_int / 14.0).clamp(0.08, 1.0)
        boxes = (
            sun_rgb.view(3, 1, 1) * self._box_key * 0.65
            + rim1_rgb.view(3, 1, 1) * self._box_r1 * (0.15 + 0.75 * r1_w)
            + rim2_rgb.view(3, 1, 1) * self._box_r2 * (0.15 + 0.75 * r2_w)
        )
        env_map = ((grad_dome + boxes) * env_gain).clamp(0.01, 4.5)
        env = gfx.EnvironmentIBL(env_map.contiguous(), sun_dir=sun_dir.detach())

        meta: dict[str, object] = {
            "metallic": float(metallic.detach().item()),
            "roughness": float(roughness.detach().item()),
            "albedo": [round(float(albedo[i].detach().item()), 3) for i in range(3)],
            "sun_rgb": [round(float(sun_rgb[i].detach().item()), 3) for i in range(3)],
            "rim1_rgb": [round(float(rim1_rgb[i].detach().item()), 3) for i in range(3)],
            "rim2_rgb": [round(float(rim2_rgb[i].detach().item()), 3) for i in range(3)],
            "rim1_int": float(rim1_int.detach().item()),
            "rim2_int": float(rim2_int.detach().item()),
            "sun_az_deg": float(math.degrees(self.raw_sun_az.detach().item()) % 360.0),
        }
        return albedo, metallic, roughness, sun_dir, sun_color, point_lights, env, meta


def render_lookdev(
    rig: DifferentiableStudioLookdevRig,
    cam: gfx.Camera,
    mesh: gfx.Mesh,
    xf: Tensor,
    normal_map: gfx.Texture2D | None,
    ao_map: Tensor | None,
    floor_inst: tuple[gfx.Mesh, Tensor | None, gfx.PBRMaterial],
    obj_h: float,
    pbr: gfx.PBRPipeline,
    shadow_pass: gfx.ShadowMapPass,
    size: int = 224,
) -> tuple[Tensor, dict[str, object]]:
    albedo, metallic, roughness, sun_dir, sun_color, point_lights, env, meta = rig.build_scene_params()
    if ao_map is not None:
        h_a, w_a = ao_map.shape[1], ao_map.shape[2]
        orm_dyn = torch.cat([ao_map, roughness.expand(1, h_a, w_a), metallic.expand(1, h_a, w_a)], dim=0)
        mat = gfx.PBRMaterial(
            albedo=albedo,
            metallic=1.0,
            roughness=1.0,
            normal_scale=1.0,
            normal_map=normal_map,
            orm_map=gfx.Texture2D(orm_dyn, trainable=False),
        )
    else:
        mat = gfx.PBRMaterial(
            albedo=albedo,
            metallic=metallic,
            roughness=roughness,
            normal_scale=1.0,
            normal_map=normal_map,
        )

    with torch.no_grad():
        sl = gfx.DirectionalShadowLight(
            light_dir=sun_dir.detach(),
            target=(0.0, obj_h * 0.48, 0.0),
            ortho_extent=1.8,
            distance=5.0,
            near=0.5,
            far=12.0,
            device=sun_dir.device,
        )
        smap = shadow_pass(sl, mesh_casters=[(mesh, xf)])

    gb = pbr.render_scene(
        size,
        size,
        cam,
        [floor_inst, (mesh, xf, mat)],
        env,
        shadow_map=smap,
        sun_dir=sun_dir,
        sun_color=sun_color,
        point_lights=point_lights,
    )
    return aces_tonemap_diff(gb.color[..., :3], exposure=1.0), meta


@dataclass
class LookResult:
    title: str
    short_prompt: str
    accent: tuple[int, int, int]
    opt_frames: list[np.ndarray]
    opt_metas: list[dict[str, object]]
    opt_sims: list[float]
    orbit_frames: list[np.ndarray]


def run_lookdev(steps: int, out_dir: Path, asset_dir: Path, dev: torch.device) -> None:
    t0 = time.perf_counter()
    glb_path = ensure_helmet(asset_dir)
    raw = gfx.load_glb(glb_path, device=dev)
    mesh, xf_raw, mat0 = raw[0]
    xf, obj_h = normalize_mesh_instance(mesh, xf_raw, dev, target_extent=1.28)

    def _cap_t(t: Tensor | None, is_normal: bool = False) -> Tensor | None:
        if t is None or (t.shape[1] <= 512 and t.shape[2] <= 512):
            return t
        ds = F.interpolate(t.detach().unsqueeze(0), size=(512, 512), mode="area").squeeze(0)
        if is_normal:
            n = ds * 2.0 - 1.0
            n = n / n.norm(dim=0, keepdim=True).clamp(min=1e-6)
            ds = (n * 0.5 + 0.5).clamp(0.0, 1.0)
        return ds.contiguous()

    nrm_t = _cap_t(mat0.normal_map.data, is_normal=True) if mat0.normal_map is not None else None
    normal_map = gfx.Texture2D(nrm_t, trainable=False) if nrm_t is not None else None
    ao_map = _cap_t(mat0.orm_map.data[0:1]) if mat0.orm_map is not None else None

    floor_inst = (
        gfx.Mesh.plane(width=28.0, depth=28.0, device=dev),
        None,
        gfx.PBRMaterial(albedo=(0.20, 0.21, 0.23), metallic=0.06, roughness=0.34),
    )
    pbr = gfx.PBRPipeline(cull="none")
    shadow_pass = gfx.ShadowMapPass(resolution=512, cull="none")

    target_pt = torch.tensor([0.0, obj_h * 0.48, 0.0], dtype=torch.float32, device=dev)
    up_vec = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev)
    cam_dist = 2.52
    hero_az_deg, hero_el_deg = -22.0, 7.0

    def make_cam(az_deg: float, el_deg: float = hero_el_deg) -> gfx.Camera:
        d = _spherical_dir(
            torch.tensor(math.radians(az_deg), device=dev),
            torch.tensor(math.radians(el_deg), device=dev),
        )
        return gfx.Camera(eye=target_pt + cam_dist * d, target=target_pt, up=up_vec, fov_y=math.radians(38.0), aspect=1.0, near=0.1, far=24.0)

    hero_cam = make_cam(hero_az_deg, hero_el_deg)
    train_cams = [make_cam(-28.0, 7.0), make_cam(0.0, 9.0), make_cam(28.0, 7.0)]

    clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", quick_gelu=True)
    clip_model.eval()
    for p in clip_model.parameters():
        p.requires_grad_(False)
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    clip_mean = torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    clip_std = torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1)

    with torch.no_grad():
        neg_toks = tokenizer(NEG_PROMPTS)
        e_neg = F.normalize(clip_model.encode_text(neg_toks), dim=-1).mean(dim=0)
        e_neg = F.normalize(e_neg, dim=-1)

    def clip_sim_cpu(rgb_224: Tensor, e_pos: Tensor) -> float:
        with torch.no_grad():
            x = (rgb_224.detach().cpu().permute(2, 0, 1).unsqueeze(0) - clip_mean) / clip_std
            f_img = F.normalize(clip_model.encode_image(x), dim=-1)[0]
            return float((f_img * e_pos).sum().item())

    # Silky 360° turntable (108 frames = 4.5s @ 24fps)
    n_orbit = 108
    orbit_azs = [hero_az_deg + 360.0 * (k / n_orbit) for k in range(n_orbit)]
    render_sz = 300
    base_rig = DifferentiableStudioLookdevRig(dev)
    with torch.no_grad():
        base_hero_t, base_meta = render_lookdev(base_rig, hero_cam, mesh, xf, normal_map, ao_map, floor_inst, obj_h, pbr, shadow_pass, size=render_sz)
        base_hero_u8 = (base_hero_t.clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        base_orbit: list[np.ndarray] = []
        for oaz in orbit_azs:
            rt, _ = render_lookdev(base_rig, make_cam(oaz, hero_el_deg), mesh, xf, normal_map, ao_map, floor_inst, obj_h, pbr, shadow_pass, size=render_sz)
            base_orbit.append((rt.clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8))

    print("\n[TorchGFX] === Showcase 09: Text-to-3D Studio Lookdev via CLIP Gradients (1+3 Strip) ===", flush=True)
    results: list[LookResult] = []
    sample_stride = max(1, steps // 34)

    for spec in LOOK_SPECS:
        t_look = time.perf_counter()
        title = str(spec["title"])
        short_p = str(spec["short_prompt"])
        prompts = list(spec["prompts"])
        accent = tuple(spec["accent"])  # type: ignore[arg-type]

        with torch.no_grad():
            pos_toks = tokenizer(prompts)
            e_pos = F.normalize(clip_model.encode_text(pos_toks), dim=-1).mean(dim=0)
            e_pos = F.normalize(e_pos, dim=-1)

        rig = DifferentiableStudioLookdevRig(dev)
        opt = torch.optim.Adam(
            [
                {"params": [rig.raw_metallic, rig.raw_roughness, rig.raw_albedo], "lr": 0.16},
                {
                    "params": [
                        rig.raw_sun_az,
                        rig.raw_sun_el,
                        rig.raw_sun_rgb,
                        rig.raw_sun_int,
                        rig.raw_rim1_az,
                        rig.raw_rim1_y,
                        rig.raw_rim1_rgb,
                        rig.raw_rim1_int,
                        rig.raw_rim2_az,
                        rig.raw_rim2_y,
                        rig.raw_rim2_rgb,
                        rig.raw_rim2_int,
                        rig.raw_sky_top,
                        rig.raw_sky_bot,
                        rig.raw_env_gain,
                    ],
                    "lr": 0.11,
                },
            ]
        )
        saved_states: list[dict[str, Tensor]] = []
        saved_metas: list[dict[str, object]] = []
        saved_sims: list[float] = []
        best_sim = -1e9
        best_state = {k: v.detach().cpu().clone() for k, v in rig.state_dict().items()}

        for s in range(steps + 1):
            opt.zero_grad(set_to_none=True)
            cam_s = train_cams[s % len(train_cams)] if (0 < s < steps) else hero_cam
            rgb, meta = render_lookdev(rig, cam_s, mesh, xf, normal_map, ao_map, floor_inst, obj_h, pbr, shadow_pass, size=224)

            rgb_leaf = rgb.detach().cpu().requires_grad_(s < steps)
            xn = (rgb_leaf.permute(2, 0, 1).unsqueeze(0) - clip_mean) / clip_std
            f_img = F.normalize(clip_model.encode_image(xn), dim=-1)[0]
            sim_pos = (f_img * e_pos).sum()
            sim_neg = (f_img * e_neg).sum()

            sim_val = float(sim_pos.item())
            if s % sample_stride == 0 or s == steps:
                saved_states.append({k: v.detach().cpu().clone() for k, v in rig.state_dict().items()})
                saved_metas.append(meta)
                if cam_s is hero_cam:
                    saved_sims.append(sim_val)
                else:
                    with torch.no_grad():
                        rh, _ = render_lookdev(rig, hero_cam, mesh, xf, normal_map, ao_map, floor_inst, obj_h, pbr, shadow_pass, size=224)
                    saved_sims.append(clip_sim_cpu(rh, e_pos))
            if s > 5 and sim_val > best_sim:
                best_sim = sim_val
                best_state = {k: v.detach().cpu().clone() for k, v in rig.state_dict().items()}

            if s < steps:
                mean_lum = rgb_leaf.mean()
                exp_reg = 1.5 * F.relu(0.08 - mean_lum).pow(2) + 1.5 * F.relu(mean_lum - 0.68).pow(2)
                # Mild physical prior: rough unglazed surfaces (>0.82) shouldn't drift to high metallic without cause
                m_now = torch.sigmoid(rig.raw_metallic)
                r_now = 0.07 + 0.86 * torch.sigmoid(rig.raw_roughness)
                dielectric_reg = 0.025 * (F.relu(r_now - 0.78) * m_now).cpu()
                loss = -sim_pos + 0.30 * sim_neg + exp_reg
                loss.backward()
                # Also add tiny physical prior grad on raw_metallic directly when roughness > 0.78
                if float(r_now.detach().item()) > 0.78:
                    (0.03 * F.relu(r_now - 0.78) * m_now).backward()
                rgb.backward(rgb_leaf.grad.to(dev))
                torch.nn.utils.clip_grad_norm_(rig.parameters(), 2.0)
                opt.step()
            if dev.type == "mps":
                torch.mps.synchronize()

        rig.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        with torch.no_grad():
            rh_best, best_meta = render_lookdev(rig, hero_cam, mesh, xf, normal_map, ao_map, floor_inst, obj_h, pbr, shadow_pass, size=224)
            best_hero_sim = clip_sim_cpu(rh_best, e_pos)
            saved_states[-1] = best_state
            saved_metas[-1] = best_meta
            saved_sims[-1] = best_hero_sim

            opt_frames: list[np.ndarray] = []
            for st in saved_states:
                rig.load_state_dict({k: v.to(dev) for k, v in st.items()})
                r_hi, _ = render_lookdev(rig, hero_cam, mesh, xf, normal_map, ao_map, floor_inst, obj_h, pbr, shadow_pass, size=render_sz)
                opt_frames.append((r_hi.clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8))

            rig.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
            orbit_frames: list[np.ndarray] = []
            for oaz in orbit_azs:
                r_orb, _ = render_lookdev(rig, make_cam(oaz, hero_el_deg), mesh, xf, normal_map, ao_map, floor_inst, obj_h, pbr, shadow_pass, size=render_sz)
                orbit_frames.append((r_orb.clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8))

        results.append(
            LookResult(
                title=title,
                short_prompt=short_p,
                accent=accent,
                opt_frames=opt_frames,
                opt_metas=saved_metas,
                opt_sims=saved_sims,
                orbit_frames=orbit_frames,
            )
        )
        print(
            f"  [{title:20s}] ({time.perf_counter() - t_look:.1f}s) CLIP cos: {saved_sims[0]:.3f} -> {best_hero_sim:.3f} | "
            f"m={best_meta['metallic']:.2f} r={best_meta['roughness']:.2f} alb={best_meta['albedo']} "
            f"rim1={best_meta['rim1_int']:.1f} rim2={best_meta['rim2_int']:.1f}",
            flush=True,
        )

    # Compose crisp 1280x720 4-column (1 Neutral + 3 Big CLIP Looks) PNG + Fast-Spin Hook-First MP4!
    out_dir.mkdir(parents=True, exist_ok=True)
    vid_w, vid_h, fps = 1280, 720, 24
    f_title = _load_font(25, bold=True)
    f_sub = _load_font(14)
    f_card = _load_font(18, bold=True)
    f_mb = _load_font(15, bold=True)
    f_sm = _load_font(13)
    f_smb = _load_font(13, bold=True)
    f_xs = _load_font(12)

    def _rgb255(vals: object) -> tuple[int, int, int]:
        arr = list(vals)  # type: ignore[arg-type]
        return (int(round(float(arr[0]) * 255)), int(round(float(arr[1]) * 255)), int(round(float(arr[2]) * 255)))

    def _wrap_2lines(dr: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int) -> list[str]:
        lines: list[str] = []
        cur = ""
        for tok in text.split():
            cand = f"{cur} {tok}".strip()
            if dr.textlength(cand, font=font) <= max_w:
                cur = cand
            else:
                if cur:
                    lines.append(cur)
                cur = tok
        if cur:
            lines.append(cur)
        return lines[:2]

    def compose_dashboard(mode: str, idx: int, badge: str, orbit_deg: float = 0.0) -> np.ndarray:
        cv = Image.new("RGB", (vid_w, vid_h), (13, 15, 20))
        dr = ImageDraw.Draw(cv)

        dr.text((24, 14), "Text-to-3D Studio Lookdev via CLIP Gradients — TorchGFX", fill=(242, 246, 252), font=f_title)
        dr.text(
            (24, 47),
            "Frozen 3D clay mesh: CLIP loss.backward() aims 3D lights, shadows & PBR shaders (0 pixel edits) — then orbits 360° in 3D",
            fill=(162, 172, 190),
            font=f_sub,
        )
        badge_bg = (30, 58, 82) if mode == "orbit" else (30, 35, 46)
        badge_out = (88, 186, 242) if mode == "orbit" else (72, 82, 100)
        dr.rounded_rectangle([vid_w - 258, 14, vid_w - 24, 48], radius=6, fill=badge_bg, outline=badge_out)
        dr.text((vid_w - 242, 22), badge, fill=(240, 246, 252), font=f_mb)

        # 4 equal tall studio columns: 4 * 294 + 3 * 18 + 2 * 25 = 1280
        card_w, card_h, card_y, gap, x_start = 294, 584, 84, 18, 25
        isz = 270

        # Column 0: Neutral Clay Baseline
        cx0 = x_start
        dr.rounded_rectangle([cx0, card_y, cx0 + card_w, card_y + card_h], radius=10, fill=(20, 23, 30), outline=(52, 60, 74))
        base_fr = base_orbit[idx % n_orbit] if mode == "orbit" else base_hero_u8
        cv.paste(Image.fromarray(base_fr).resize((isz, isz), Image.Resampling.LANCZOS), (cx0 + 12, card_y + 12))
        dr.rectangle([cx0 + 12, card_y + 12, cx0 + 12 + isz - 1, card_y + 12 + isz - 1], outline=(76, 84, 100), width=1)

        ty = card_y + 12 + isz + 14
        dr.text((cx0 + 14, ty), "Starting Clay", fill=(238, 242, 248), font=f_card)
        dr.text((cx0 + 14, ty + 25), "Same neutral matte 3D mesh &", fill=(154, 164, 182), font=f_sm)
        dr.text((cx0 + 14, ty + 42), "flat studio light before backprop", fill=(154, 164, 182), font=f_sm)

        sy = ty + 74
        dr.text((cx0 + 14, sy), "Trainable 3D Rig (24 scalars)", fill=(224, 230, 242), font=f_smb)
        for j, ln in enumerate(
            [
                "• PBR shader: albedo, metal, rough",
                "• Shadow key lamp: 3D angle & color",
                "• 2× 3D rim lights: orbit & color",
                "• Studio IBL dome: sky & softboxes",
            ]
        ):
            dr.text((cx0 + 14, sy + 22 + j * 21), ln, fill=(166, 176, 194), font=f_sm)

        fy_c = card_y + card_h - 62
        dr.line([(cx0 + 14, fy_c - 10), (cx0 + card_w - 14, fy_c - 10)], fill=(44, 52, 66), width=1)
        if mode == "orbit":
            dr.text((cx0 + 14, fy_c), f"Live 360° Orbit: {orbit_deg:5.1f}°", fill=(108, 206, 255), font=f_mb)
            dr.text((cx0 + 14, fy_c + 22), "Real 3D reflections & shadows", fill=(156, 176, 196), font=f_sm)
        else:
            dr.text((cx0 + 14, fy_c), "CLIP: OpenAI ViT-B/32", fill=(192, 202, 218), font=f_smb)
            dr.text((cx0 + 14, fy_c + 22), "Direct pixel edits: 0", fill=(104, 224, 154), font=f_smb)

        # Columns 1..3: The 3 CLIP-directed 3D studio looks
        for k, res in enumerate(results):
            cxk = x_start + (k + 1) * (card_w + gap)
            dr.rounded_rectangle([cxk, card_y, cxk + card_w, card_y + card_h], radius=10, fill=(20, 23, 30), outline=(52, 60, 76))

            if mode == "orbit":
                fr = res.orbit_frames[idx % n_orbit]
                mt = res.opt_metas[-1]
                sim_now = res.opt_sims[-1]
            else:
                fi = min(idx, len(res.opt_frames) - 1)
                fr = res.opt_frames[fi]
                mt = res.opt_metas[fi]
                sim_now = res.opt_sims[fi]

            cv.paste(Image.fromarray(fr).resize((isz, isz), Image.Resampling.LANCZOS), (cxk + 12, card_y + 12))
            dr.rectangle([cxk + 12, card_y + 12, cxk + 12 + isz - 1, card_y + 12 + isz - 1], outline=res.accent, width=2)

            tx, tw = cxk + 14, card_w - 28
            dr.text((tx, ty), res.title, fill=res.accent, font=f_card)
            p_lines = _wrap_2lines(dr, res.short_prompt, f_sm, tw)
            for li, ln in enumerate(p_lines):
                dr.text((tx, ty + 25 + li * 17), ln, fill=(158, 168, 186), font=f_sm)

            # Wide legible Metallic & Roughness sliders
            sly = ty + 72
            for s_lbl, s_val, s_col in [
                ("Metallic", float(mt["metallic"]), (124, 194, 255)),
                ("Roughness", float(mt["roughness"]), (246, 198, 102)),
            ]:
                dr.text((tx, sly), s_lbl, fill=(196, 204, 218), font=f_sm)
                v_txt = f"{s_val:.2f}"
                dr.text((tx + tw - dr.textlength(v_txt, font=f_smb), sly), v_txt, fill=(230, 236, 244), font=f_smb)
                by = sly + 19
                dr.rounded_rectangle([tx, by, tx + tw, by + 9], radius=4, fill=(38, 44, 56))
                fw = max(3, int(round(tw * min(1.0, max(0.0, s_val)))))
                dr.rounded_rectangle([tx, by, tx + fw, by + 9], radius=4, fill=s_col)
                sly += 38

            # Learned 3D color swatches cleanly spaced across full card width
            swy = sly + 6
            dr.text((tx, swy), "Learned 3D Colors (Mat / Lights)", fill=(184, 194, 210), font=f_xs)
            swy += 19
            swatches = [
                ("Mat", _rgb255(mt["albedo"])),
                ("Key", _rgb255(mt["sun_rgb"])),
                ("Rim 1", _rgb255(mt["rim1_rgb"])),
                ("Rim 2", _rgb255(mt["rim2_rgb"])),
            ]
            slot_w = tw // 4
            for si, (slbl, scol) in enumerate(swatches):
                sx = tx + si * slot_w
                dr.rounded_rectangle([sx, swy, sx + 48, swy + 20], radius=4, fill=scol, outline=(168, 176, 192))
                dr.text((sx + 2, swy + 23), slbl, fill=(148, 158, 176), font=f_xs)

            # CLIP Text Match cleanly at bottom of card
            dr.line([(tx, fy_c - 10), (tx + tw, fy_c - 10)], fill=(44, 52, 66), width=1)
            sim0 = res.opt_sims[0]
            delta = sim_now - sim0
            dr.text((tx, fy_c), "CLIP Text Match", fill=(168, 178, 196), font=f_sm)
            d_col = (104, 228, 154) if delta >= 0.03 else (228, 232, 240)
            dr.text((tx, fy_c + 20), f"{sim_now:.3f}   ({delta:+.3f})", fill=d_col, font=f_card)

        # Clean global footer explaining moving shadows & mesh provenance
        dr.text(
            (25, 684),
            "DamagedHelmet (Khronos CC0, 15.5k tris)  •  Moving floor shadows = CLIP steering the 3D shadow-casting key lamp  •  Rendered in PyTorch (Metal MPS)",
            fill=(146, 156, 174),
            font=f_sm,
        )
        return np.asarray(cv, dtype=np.uint8)

    n_opt_frames = len(results[0].opt_frames)
    final_u8 = compose_dashboard("opt", n_opt_frames - 1, f"CLIP Result (Step {steps})")
    png_path = out_dir / "clip_3d_lookdev.png"
    Image.fromarray(final_u8).save(png_path)
    print(f"[TorchGFX] Saved 1+3 Lookdev PNG -> {png_path}", flush=True)

    dummy_d = torch.ones((vid_h, vid_w), dtype=torch.float32)
    mp4_path = out_dir / "clip_3d_lookdev.mp4"
    with gfx.VideoRecorder(mp4_path, vid_w, vid_h, fps=fps) as rec:
        hook_fb = _rgb_u8_to_fb(final_u8, dummy_d)
        # 1.4s crisp hook thumbnail at t=0
        for _ in range(int(fps * 1.4)):
            rec.write_frame(hook_fb)
        # 0.5s neutral clay start
        f0_fb = _rgb_u8_to_fb(compose_dashboard("opt", 0, "Step 0 (Neutral Clay)"), dummy_d)
        for _ in range(int(fps * 0.5)):
            rec.write_frame(f0_fb)
        # 2.8s snappy live CLIP backprop sweep -> hits 360° turntable right at t = 4.7s!
        rep = max(1, int(round((fps * 2.8) / max(n_opt_frames, 1))))
        for i in range(n_opt_frames):
            st_num = min(steps, i * sample_stride)
            fb = _rgb_u8_to_fb(compose_dashboard("opt", i, f"CLIP Backprop {st_num:2d}/{steps}"), dummy_d)
            for _ in range(rep):
                rec.write_frame(fb)
        # 0.4s crisp settle before orbiting
        for _ in range(int(fps * 0.4)):
            rec.write_frame(hook_fb)
        # 4.5s silky 360° 3D turntable orbit (108 frames @ 24fps)
        for oi in range(n_orbit):
            deg = 360.0 * (oi / n_orbit)
            fb = _rgb_u8_to_fb(compose_dashboard("orbit", oi, "360° 3D Turntable Proof", orbit_deg=deg), dummy_d)
            rec.write_frame(fb)
        # 1.4s clean hold at end
        for _ in range(int(fps * 1.4)):
            rec.write_frame(hook_fb)

    print(f"[TorchGFX] Saved fast-spin 1+3 MP4 -> {mp4_path} (total {time.perf_counter() - t0:.1f}s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Text-to-3D Studio Lookdev via CLIP Gradients in TorchGFX.")
    parser.add_argument("--steps", type=int, default=55)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/clip_3d_lookdev"))
    parser.add_argument("--asset-dir", type=Path, default=Path("outputs/vision_backprop_assets"))
    args = parser.parse_args()
    run_lookdev(args.steps, args.out_dir, args.asset_dir, gfx.default_device())


if __name__ == "__main__":
    main()
