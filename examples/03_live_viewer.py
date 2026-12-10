"""Showcase 03: Live Interactive SDL3 + Metal Window driven 100% by PyTorch Tensors.

Controls:
  - Left Mouse Drag : Orbit camera around the active 3D scene
  - Mouse Wheel     : Zoom camera in / out
  - Window resize   : Drag the window edge; the internal framebuffer, camera aspect, TAA history and path-tracer
                      accumulation all follow the new size (HiDPI-aware, letterboxed presentation)
  - [1]             : Hybrid (Metal SDF Raymarch + Metal Mesh Raster + Metal Bloom)
  - [2]             : Rasterizer Only (Metal prefix-sum tile-binned Visibility Buffer)
  - [3]             : Raymarcher Only (Metal SDF Sphere Tracing)
  - [4]             : Linearized Eye-Space Depth Visualizer (Perceptual Colormap)
  - [5]             : Shadow Mapping (Metal ShadowMapPass + 9-tap PCF)
  - [6]             : 3D Gaussian Splatting (Metal prefix-sum tile EWA SplatPipeline)
  - [7]             : Sponza Atrium: Real-Time GGX PBR + 12 Torch PointLights + Fitted Shadows + SSR + GTAO +
                      God-Rays + TAA (Default)
  - [8]             : Sponza Atrium: Live Progressive Multi-Bounce TLAS/BLAS BVH Path Tracer (MIS + Snell Glass)
  - [M]             : Toggle Metal MSL kernel ON / OFF live (metal_enabled)
  - [T]             : Toggle Halton-jittered Temporal Anti-Aliasing (TAAPass + CAS) ON / OFF in Mode [7]
  - [N]             : Toggle Edge-Avoiding A-Trous Wavelet Denoiser ON / OFF in Mode [8]
  - [=] / [+]       : Increase internal render resolution scale live across (0.5 .. 2.0x Retina)
  - [-]             : Decrease internal render resolution scale live across (0.5 .. 2.0x Retina)
  - [Space]         : Pause / Resume animation
  - [Esc]           : Quit

Benchmark: `--bench-seconds 3` renders every mode for 3 s (after warm-up) and prints a per-mode FPS table
(add `--bench-orbit` to keep the camera orbiting, i.e. the worst case while dragging).
"""

from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch import Tensor
import torchgfx as gfx
from torchgfx.metal_kernels import colorize_linear_depth

SCALE_STEPS: tuple[float, ...] = (0.5, 0.65, 0.85, 1.0, 1.25, 1.5, 2.0)

MODE_SPECS: list[tuple[str, str]] = [
    ("hybrid", "[1] Hybrid (SDF+Raster+Bloom)"),
    ("raster_only", "[2] Rasterizer Only"),
    ("ray_only", "[3] Raymarcher Only"),
    ("depth", "[4] Linearized Depth"),
    ("shadows", "[5] 9-Tap PCF Shadows"),
    ("splats", "[6] 3D Gaussian Splatting"),
    ("sponza_rt", "[7] Sponza PBR+Torches+TAA"),
    ("sponza_pt", "[8] Sponza BVH Path Tracer"),
]


def _load_example_class(module_name: str, filename: str, class_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, Path(__file__).parent / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, class_name)


def _orbit_params_from_spec(spec: dict[str, Any]) -> tuple[float, float, float, tuple[float, float, float], float]:
    """Convert `(eye, target, fov_deg)` camera preset into exact `(yaw, pitch, radius, target, fov_deg)`."""
    ex, ey, ez = spec["eye"]
    tx, ty, tz = spec["target"]
    dx, dy, dz = float(ex - tx), float(ey - ty), float(ez - tz)
    radius = max(math.sqrt(dx * dx + dy * dy + dz * dz), 1e-4)
    pitch = math.asin(max(-1.0, min(1.0, dy / radius)))
    yaw = math.atan2(dx, dz)
    return yaw, pitch, radius, (float(tx), float(ty), float(tz)), float(spec.get("fov_deg", 52.0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive SDL3 + PyTorch MPS live renderer.")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=600)
    parser.add_argument("--scale", type=float, default=1.0, help="Internal render resolution scale (default 1.0).")
    parser.add_argument(
        "--pt-scale",
        type=float,
        default=0.55,
        help="Automatic max render scale cap for Mode [8] 4-bounce BVH Path Tracer (>30 FPS; 0 disables cap).",
    )
    parser.add_argument("--mode", type=int, default=7, choices=range(1, 9), help="Initial render mode (1..8, default 7).")
    parser.add_argument("--shadow-res", type=int, default=512, help="Shadow map resolution for modes [5] & [7].")
    parser.add_argument("--no-metal", action="store_true", help="Start with the Metal MSL fast-path disabled.")
    parser.add_argument("--no-denoise", action="store_true", help="Start Mode [8] with A-Trous denoiser disabled.")
    parser.add_argument("--no-taa", action="store_true", help="Start Mode [7] with TAA disabled.")
    parser.add_argument(
        "--cycle-modes",
        action="store_true",
        help="Automatically cycle modes 1..8, Metal/TAA/Denoise ON/OFF (useful with --seconds smoke tests).",
    )
    parser.add_argument("--seconds", type=float, default=None, help="Optional auto-exit duration for smoke testing.")
    parser.add_argument(
        "--bench-seconds",
        type=float,
        default=None,
        help="Benchmark: render each mode 1..8 for this many seconds, print a per-mode FPS table, then exit.",
    )
    parser.add_argument("--bench-orbit", action="store_true", help="Benchmark with a continuously orbiting camera.")
    parser.add_argument(
        "--no-vsync",
        action="store_true",
        help="Disable presentation vsync (implied by --bench-seconds so FPS is not capped at the display rate).",
    )
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = gfx.default_device(args.device)
    HybridSceneGraph = _load_example_class("hybrid_scene", "01_hybrid_scene.py", "HybridSceneGraph")
    ShadowShowcaseGraph = _load_example_class("shadow_scene", "04_shadow_mapping.py", "ShadowShowcaseGraph")
    HybridSplatSceneGraph = _load_example_class("splat_scene", "05_gaussian_splatting.py", "HybridSplatSceneGraph")
    SponzaAtriumGraph = _load_example_class("sponza_scene", "06_sponza_atrium.py", "SponzaAtriumGraph")

    hybrid_graph = HybridSceneGraph(device=device)
    hybrid_graph.passes["ray_sdf"].max_steps = 72
    shadow_graph = ShadowShowcaseGraph(device=device, shadow_res=args.shadow_res)
    splat_graph = HybridSplatSceneGraph(device=device, num_splats=2500)
    sponza_graph = SponzaAtriumGraph(
        device=device, shadow_res=args.shadow_res, tex_size=512, taa=not args.no_taa
    )

    # Pre-build CPU-side transform batching & merged 2-sphere draw for modes [1..5] so per-frame animation
    # uploads happen in ONE host->MPS copy (matching SponzaAtriumGraph.dynamic_transforms) for >60 FPS @ 960x600.
    cpu_dev = torch.device("cpu")
    sh_torus_off_cpu = gfx.translate((0.0, 0.68, 0.0), device=cpu_dev)
    sph_v = shadow_graph.orbit_sphere.vertices
    sph_n = shadow_graph.orbit_sphere.normals
    sph_uv = shadow_graph.orbit_sphere.uvs
    sph_f = shadow_graph.orbit_sphere.faces
    sph_nv = int(sph_v.shape[0])
    sph_pair_faces = torch.cat([sph_f, sph_f + sph_nv], dim=0).contiguous()
    sph_pair_normals = torch.cat([sph_n, sph_n], dim=0).contiguous()
    sph_pair_uvs = torch.cat([sph_uv, sph_uv], dim=0).contiguous()
    sph_pair_colors = torch.cat(
        [
            torch.tensor([0.92, 0.95, 1.00], dtype=torch.float32, device=device).expand(sph_nv, 3),
            torch.tensor([1.00, 0.72, 0.42], dtype=torch.float32, device=device).expand(sph_nv, 3),
        ],
        dim=0,
    ).contiguous()
    cube_base_v = shadow_graph.orbit_cube.vertices
    cube_base_n = shadow_graph.orbit_cube.normals
    cube_base_uv = shadow_graph.orbit_cube.uvs
    cube_base_f = shadow_graph.orbit_cube.faces
    cube_nv = int(cube_base_v.shape[0])
    cube3_faces = torch.cat([cube_base_f, cube_base_f + cube_nv, cube_base_f + 2 * cube_nv], dim=0).contiguous()
    cube3_uvs = torch.cat([cube_base_uv, cube_base_uv, cube_base_uv], dim=0).contiguous()
    cube3_colors = torch.cat(
        [
            torch.tensor([1.14, 0.48, 0.63], dtype=torch.float32, device=device).expand(cube_nv, 3),
            torch.tensor([0.45, 0.98, 1.14], dtype=torch.float32, device=device).expand(cube_nv, 3),
            torch.tensor([1.13, 0.90, 0.39], dtype=torch.float32, device=device).expand(cube_nv, 3),
        ],
        dim=0,
    ).contiguous()

    def _render_hybrid_fast(w: int, h: int, anim_t: float, cam: gfx.Camera, mode: str) -> gfx.Framebuffer:
        fb = gfx.Framebuffer.create(w, h, clear_color=(0.04, 0.05, 0.10, 1.0), device=device)
        # Build all 3 model matrices + 3 metaball centers on CPU and upload in ONE contiguous tensor!
        orb_rows = torch.zeros((4, 4), dtype=torch.float32)
        orb_rows[:3, :3] = hybrid_graph.ray_shader.compute_orb_centers(anim_t, cpu_dev)
        tm_cpu = (
            gfx.rotate_axis_angle((0.0, 1.0, 0.0), anim_t * 0.9, device=cpu_dev)
            @ gfx.rotate_axis_angle((1.0, 0.0, 0.3), 0.65 + 0.25 * math.sin(anim_t * 0.8), device=cpu_dev)
        )
        cms_cpu = []
        for idx in range(2):
            oa = -anim_t * 1.4 + idx * math.pi
            pos = (2.15 * math.cos(oa), 0.35 * math.sin(oa * 2.0), 2.15 * math.sin(oa))
            cms_cpu.append(
                gfx.translate(pos, device=cpu_dev)
                @ gfx.rotate_axis_angle((1.0, 1.0, 0.0), anim_t * 2.2 + idx, device=cpu_dev)
            )
        pack = torch.stack([orb_rows, tm_cpu, cms_cpu[0], cms_cpu[1]], dim=0).to(device, non_blocking=True)

        light_dir = hybrid_graph.light_dir_t
        if mode in ("hybrid", "ray_only", "depth"):
            fb = hybrid_graph.passes["ray_sdf"](
                fb,
                camera=cam,
                time=anim_t,
                twist_s=0.9 * math.sin(anim_t * 1.2),
                orb_centers=pack[0, :3, :3].contiguous(),
                light_dir_t=light_dir,
            )
        if mode in ("hybrid", "raster_only", "depth"):
            cam_vp = cam.vp
            cam_eye = cam.eye
            r_pass = hybrid_graph.passes["raster_mesh"]
            tm = pack[1]
            fb = r_pass(
                fb,
                mesh=hybrid_graph.torus_mesh,
                mvp=cam_vp @ tm,
                model=tm,
                albedo_tex=hybrid_graph.uv_tex,
                light_dir=light_dir,
                camera_pos=cam_eye,
            )
            glows = ((0.81, 0.2025, 0.3825), (0.1575, 0.6975, 0.8325))
            for idx, em in enumerate(glows):
                cm = pack[2 + idx]
                fb = r_pass(
                    fb,
                    mesh=hybrid_graph.cube_mesh,
                    mvp=cam_vp @ cm,
                    model=cm,
                    albedo_tex=hybrid_graph.checker_tex,
                    light_dir=light_dir,
                    camera_pos=cam_eye,
                    emission=em,
                )
        if mode == "depth":
            col_rgba = colorize_linear_depth(fb.depth, near=float(cam.near), far=float(cam.far), max_eye_z=10.0)
            return gfx.Framebuffer(color=col_rgba, depth=fb.depth, vis_tri_id=fb.vis_tri_id)
        return hybrid_graph.passes["post"](fb)

    def _render_shadows_fast(w: int, h: int, anim_t: float, cam: gfx.Camera) -> gfx.Framebuffer:
        # Build all dynamic transforms + SDF orb centers on CPU and upload in ONE contiguous tensor!
        orb_rows = torch.zeros((4, 4), dtype=torch.float32)
        orb_rows[:3, :3] = shadow_graph.ray_shader.compute_orb_centers(anim_t, cpu_dev)
        torus_m_cpu = sh_torus_off_cpu @ (
            gfx.rotate_axis_angle((0.0, 1.0, 0.0), anim_t * 0.85 + 0.45, device=cpu_dev)
            @ gfx.rotate_axis_angle((1.0, 0.0, 0.25), 0.88 + 0.22 * math.sin(anim_t * 0.9), device=cpu_dev)
        )
        mats_cpu: list[Tensor] = [orb_rows, torus_m_cpu]
        for idx in range(3):
            oa = -anim_t * 1.15 + idx * (2.0 * math.pi / 3.0) + 0.25
            pos = (2.38 * math.cos(oa), -0.12 + 0.36 * math.sin(oa * 2.0 + idx), 2.38 * math.sin(oa))
            mats_cpu.append(
                gfx.translate(pos, device=cpu_dev)
                @ gfx.rotate_axis_angle((1.0, 1.0, 0.3), anim_t * 2.0 + idx * 1.1, device=cpu_dev)
            )
        for idx in range(2):
            sa = anim_t * 1.3 + idx * math.pi + 0.8
            spos = (1.82 * math.cos(sa), -0.56 + 0.20 * math.cos(sa * 2.0), 1.82 * math.sin(sa))
            mats_cpu.append(gfx.translate(spos, device=cpu_dev))

        pack = torch.stack(mats_cpu, dim=0).to(device, non_blocking=True)
        orb_centers = pack[0, :3, :3].contiguous()
        torus_m = pack[1]
        cube_ms = pack[2:5]  # (3, 4, 4)
        sph_offsets = pack[5:7, :3, 3]  # (2, 3)

        # Merge the 3 orbiting cubes & 2 orbiting spheres into 2 world-space meshes -> cuts 8 draws to 5!
        c_rot = cube_ms[:, :3, :3]
        c_tr = cube_ms[:, :3, 3].unsqueeze(1)
        c_v = (torch.matmul(cube_base_v.unsqueeze(0), c_rot.transpose(1, 2)) + c_tr).reshape(-1, 3)
        c_n = torch.matmul(cube_base_n.unsqueeze(0), c_rot.transpose(1, 2)).reshape(-1, 3)
        merged_cubes = gfx.Mesh(
            vertices=c_v, faces=cube3_faces, normals=c_n, uvs=cube3_uvs, colors=cube3_colors
        )
        s_v = torch.cat([sph_v + sph_offsets[0:1], sph_v + sph_offsets[1:2]], dim=0)
        merged_spheres = gfx.Mesh(
            vertices=s_v, faces=sph_pair_faces, normals=sph_pair_normals, uvs=sph_pair_uvs, colors=sph_pair_colors
        )

        twist_s = 0.85 * math.sin(anim_t * 1.1 + 0.5)
        mesh_casters = [
            (shadow_graph.pedestal_mesh, None),
            (shadow_graph.torus_mesh, torus_m),
            (merged_cubes, None),
            (merged_spheres, None),
        ]
        smap = shadow_graph.passes["shadow_map"](
            shadow_graph.light,
            mesh_casters=mesh_casters,
            sdf_caster=shadow_graph.ray_shader,
            twist_s=twist_s,
            orb_centers=orb_centers,
        )

        fb = gfx.Framebuffer.create(w, h, clear_color=(0.03, 0.04, 0.08, 1.0), device=device)
        fb = shadow_graph.passes["ray_sdf"](
            fb,
            camera=cam,
            time=anim_t,
            twist_s=twist_s,
            orb_centers=orb_centers,
            light_dir=shadow_graph.light.light_dir,
            shadow_map=smap,
        )

        cam_vp = cam.vp
        cam_eye = cam.eye
        ldir = shadow_graph.light.light_dir
        r_pass = shadow_graph.passes["raster_lit"]
        draws = (
            (shadow_graph.floor_mesh, None, shadow_graph._floor_mat),
            (shadow_graph.pedestal_mesh, None, shadow_graph._pedestal_mat),
            (shadow_graph.torus_mesh, torus_m, shadow_graph._torus_mat),
            (
                merged_cubes,
                None,
                {"albedo_tex": shadow_graph.cube_tex, "shininess": 56.0, "specular_strength": 0.62},
            ),
            (
                merged_spheres,
                None,
                {"shininess": 96.0, "specular_strength": 0.98, "rim_strength": 0.22},
            ),
        )
        for mesh, model, mat_u in draws:
            mvp = cam_vp if model is None else (cam_vp @ model)
            fb = r_pass(
                fb,
                mesh=mesh,
                mvp=mvp,
                model=model,
                light_dir=ldir,
                light_color=(1.65, 1.48, 1.28),
                ambient_sky=(0.09, 0.12, 0.20),
                ambient_ground=(0.03, 0.03, 0.05),
                camera_pos=cam_eye,
                shadow_map=smap,
                **mat_u,
            )
        return shadow_graph.passes["post"](fb)

    user_scale = float(args.scale)
    pt_scale_cap = float(args.pt_scale)

    def _effective_scale(idx: int) -> float:
        if MODE_SPECS[idx][0] == "sponza_pt" and pt_scale_cap > 0.0:
            return min(user_scale, pt_scale_cap)
        return user_scale

    active_mode_idx = args.mode - 1
    win = gfx.SDL3Window(
        width=args.width,
        height=args.height,
        title="TorchGFX Live",
        render_scale=_effective_scale(active_mode_idx),
    )
    vsync_off = args.no_vsync or args.bench_seconds is not None
    if vsync_off and hasattr(win._sdl, "SDL_SetRenderVSync"):
        win._sdl.SDL_SetRenderVSync(win._renderer, 0)

    # Separate saved orbit states for object showcases [1..6] vs Sponza Roman Atrium [7..8]
    object_orbit_state = (0.45, 0.32, 4.5, (0.0, 0.1, 0.0), 50.0)
    atrium_orbit_state = _orbit_params_from_spec(sponza_graph.atrium.camera_presets["hero_view"])

    def _is_atrium_mode(idx: int) -> bool:
        return idx in (6, 7)

    def _save_orbit_state() -> tuple[float, float, float, tuple[float, float, float], float]:
        o = win.orbit
        return (o.yaw, o.pitch, o.radius, o.target, o.fov_deg)

    def _apply_orbit_state(state: tuple[float, float, float, tuple[float, float, float], float]) -> None:
        o = win.orbit
        o.yaw, o.pitch, o.radius, o.target, o.fov_deg = state

    win.mode_index = active_mode_idx
    _apply_orbit_state(atrium_orbit_state if _is_atrium_mode(active_mode_idx) else object_orbit_state)

    use_metal = (device.type == "mps") and (not args.no_metal)
    denoise_pt = not args.no_denoise
    pt_frozen_t = 0.0
    sim_time = 0.0
    fps_ema = 0.0

    def _metal_status_str() -> str:
        return "METAL:ON" if (use_metal and device.type == "mps") else "METAL:OFF"

    def _denoise_status_str() -> str:
        return "DENOISE:ON" if denoise_pt else "DENOISE:OFF"

    def _taa_status_str() -> str:
        return "TAA:ON" if sponza_graph.taa_enabled else "TAA:OFF"

    # Rebuild the Camera only when the orbit / aspect actually change: a stationary view then reuses one Camera
    # object, so per-camera caches (vp, fitted shadow frustum, GI constants) stay warm between frames.
    cam_cache: dict[str, Any] = {"key": None, "cam": None}

    def _current_camera() -> gfx.Camera:
        o = win.orbit
        aspect = win.fb_width / float(win.fb_height)
        key = (o.yaw, o.pitch, o.radius, tuple(o.target), o.fov_deg, aspect)
        if key != cam_cache["key"]:
            with torch.no_grad():
                cam_cache["cam"] = o.to_camera(aspect=aspect, device=device)
            cam_cache["key"] = key
        return cam_cache["cam"]

    last_fb_size = (win.fb_width, win.fb_height)

    def _sync_mode_scale(idx: int) -> None:
        nonlocal last_fb_size
        eff = _effective_scale(idx)
        if abs(win.render_scale - eff) > 1e-6:
            win.render_scale = eff
            win._sync_window_metrics(update_fb=True)
            last_fb_size = (win.fb_width, win.fb_height)

    def _step_render_scale(direction: int) -> None:
        nonlocal user_scale, pt_scale_cap, last_fb_size, fps_ema
        is_pt = MODE_SPECS[active_mode_idx][0] == "sponza_pt"
        cur = win.render_scale if is_pt else user_scale
        if direction > 0:
            higher = [s for s in SCALE_STEPS if s > cur + 1e-4]
            new_s = higher[0] if higher else SCALE_STEPS[-1]
        else:
            lower = [s for s in SCALE_STEPS if s < cur - 1e-4]
            new_s = lower[-1] if lower else SCALE_STEPS[0]
        user_scale = new_s
        if is_pt and pt_scale_cap > 0.0:
            pt_scale_cap = max(pt_scale_cap, new_s) if direction > 0 else min(pt_scale_cap, new_s)
        win.render_scale = _effective_scale(active_mode_idx)
        win._sync_window_metrics(update_fb=True)
        last_fb_size = (win.fb_width, win.fb_height)
        sponza_graph.reset_taa()
        sponza_graph.pt_pipe.reset()
        fps_ema = 0.0
        print(
            f"[TorchGFX] Render scale -> {win.render_scale:.2f}x "
            f"(internal {win.fb_width}x{win.fb_height}, window {win.window_width}x{win.window_height})"
        )

    def _switch_mode(new_idx: int) -> None:
        nonlocal active_mode_idx, object_orbit_state, atrium_orbit_state, pt_frozen_t, fps_ema
        if new_idx == active_mode_idx:
            return
        was_atrium = _is_atrium_mode(active_mode_idx)
        now_atrium = _is_atrium_mode(new_idx)
        if was_atrium and not now_atrium:
            atrium_orbit_state = _save_orbit_state()
            _apply_orbit_state(object_orbit_state)
        elif (not was_atrium) and now_atrium:
            object_orbit_state = _save_orbit_state()
            _apply_orbit_state(atrium_orbit_state)

        active_mode_idx = new_idx
        win.mode_index = new_idx
        _sync_mode_scale(new_idx)
        fps_ema = 0.0
        if MODE_SPECS[new_idx][0] == "sponza_rt":
            sponza_graph.reset_taa()  # history from another mode / older view is stale
        if MODE_SPECS[new_idx][0] == "sponza_pt":
            # Freeze scene geometry while in Mode [8] so stationary camera accumulates 1 -> 512+ SPP cleanly
            pt_frozen_t = sim_time
            sponza_graph.pt_pipe.reset()

    print(
        f"[TorchGFX] Live SDL3 window running on '{device}' ({_metal_status_str()}, {_taa_status_str()}) "
        f"[internal {win.fb_width}x{win.fb_height} ({win.render_scale:.2f}x) -> window {win.window_width}x{win.window_height}, "
        f"{win.pixel_width}x{win.pixel_height} px].\n"
        "  Controls: Drag=Orbit | Wheel=Zoom | Resize=Window edge | +/-=Scale (0.5..2.0x) | "
        "1=Hybrid 2=Raster 3=Raymarch 4=Depth 5=Shadows 6=3DGS 7=SponzaPBR 8=SponzaPathTracer | "
        "M=Toggle Metal | T=Toggle TAA | N=Toggle Denoiser | Space=Pause | Esc=Quit"
    )

    plus_keys = {
        ord("="),
        ord("+"),
        getattr(win._sdl, "SDLK_EQUALS", ord("=")),
        getattr(win._sdl, "SDLK_PLUS", ord("+")),
        getattr(win._sdl, "SDLK_KP_PLUS", ord("+")),
    }
    minus_keys = {
        ord("-"),
        ord("_"),
        getattr(win._sdl, "SDLK_MINUS", ord("-")),
        getattr(win._sdl, "SDLK_UNDERSCORE", ord("_")),
        getattr(win._sdl, "SDLK_KP_MINUS", ord("-")),
    }

    def on_key(key: int) -> None:
        nonlocal use_metal, denoise_pt, fps_ema
        if ord("1") <= key <= ord("8"):
            new_idx = key - ord("1")
            if new_idx != active_mode_idx:
                _switch_mode(new_idx)
                print(f"[TorchGFX] Mode -> {MODE_SPECS[active_mode_idx][1]} | {_metal_status_str()}")
        elif key == ord("9"):
            win.mode_index = active_mode_idx
        elif key in plus_keys:
            _step_render_scale(+1)
        elif key in minus_keys:
            _step_render_scale(-1)
        elif key in (ord("m"), ord("M"), getattr(win._sdl, "SDLK_M", ord("m"))):
            if device.type == "mps":
                use_metal = not use_metal
            else:
                use_metal = False
            fps_ema = 0.0
            print(f"[TorchGFX] Metal MSL kernel -> {_metal_status_str()} ({MODE_SPECS[active_mode_idx][1]})")
        elif key in (ord("t"), ord("T"), getattr(win._sdl, "SDLK_T", ord("t"))):
            sponza_graph.taa_enabled = not sponza_graph.taa_enabled
            fps_ema = 0.0
            print(f"[TorchGFX] Temporal Anti-Aliasing -> {_taa_status_str()} (applies to Mode [7])")
        elif key in (ord("n"), ord("N"), getattr(win._sdl, "SDLK_N", ord("n"))):
            denoise_pt = not denoise_pt
            print(f"[TorchGFX] Path Tracer A-Trous Denoiser -> {_denoise_status_str()}")

    def render_mode_frame(sim_t: float, mode_key: str) -> gfx.Framebuffer:
        with torch.no_grad():
            cam = _current_camera()
            with gfx.metal_enabled(use_metal):
                if mode_key == "sponza_rt":
                    return sponza_graph.render_realtime(win.fb_width, win.fb_height, anim_t=sim_t, camera=cam)
                if mode_key == "sponza_pt":
                    return sponza_graph.render_pathtraced(
                        win.fb_width,
                        win.fb_height,
                        anim_t=pt_frozen_t,
                        camera=cam,
                        spp=1,
                        denoise=denoise_pt,
                    )
                if mode_key == "shadows":
                    return _render_shadows_fast(win.fb_width, win.fb_height, sim_t, cam)
                if mode_key == "splats":
                    return splat_graph.render_frame(win.fb_width, win.fb_height, anim_t=sim_t, camera=cam)
                return _render_hybrid_fast(win.fb_width, win.fb_height, sim_t, cam, mode_key)

    # Benchmark bookkeeping: per mode, warm up `bench_warmup` frames, then time frames for `bench_seconds`
    bench_mode = args.bench_seconds is not None
    bench_warmup = 12
    bench_results: dict[int, tuple[int, float, float, int, int]] = {}
    bench_state: dict[str, Any] = {"mode": 0, "frames": 0, "t0": 0.0, "render_s": 0.0}
    if bench_mode:
        _switch_mode(0)

    t_start = time.perf_counter()
    t_prev = t_start
    frame_idx = 0

    try:
        while win.poll_events(on_key=on_key):
            now = time.perf_counter()
            dt = now - t_prev
            t_prev = now
            if not win.paused and MODE_SPECS[active_mode_idx][0] != "sponza_pt":
                sim_time += dt

            if (win.fb_width, win.fb_height) != last_fb_size:
                # Window resized: TAA history & progressive accumulation are resolution-dependent
                last_fb_size = (win.fb_width, win.fb_height)
                sponza_graph.reset_taa()
                if MODE_SPECS[active_mode_idx][0] == "sponza_pt":
                    sponza_graph.pt_pipe.reset()
                fps_ema = 0.0
                print(
                    f"[TorchGFX] Resized -> window {win.window_width}x{win.window_height} "
                    f"({win.pixel_width}x{win.pixel_height} px), internal {win.fb_width}x{win.fb_height}"
                )

            if args.cycle_modes and not bench_mode:
                # Spend 2 frames on Mode [8] so progressive SPP accumulation (1 -> 2 SPP) and [N] toggle are exercised
                cycle_schedule = [6, 7, 7, 0, 1, 2, 3, 4, 5]
                next_idx = cycle_schedule[frame_idx % len(cycle_schedule)]
                _switch_mode(next_idx)
                denoise_pt = (frame_idx % len(cycle_schedule)) != 2
                lap = frame_idx // len(cycle_schedule)
                sponza_graph.taa_enabled = (lap % 2) == 0 if not args.no_taa else False
                if device.type == "mps":
                    # Keep Metal ON for multi-bounce 25k-tri BVH Path Tracer during fast smoke tests; toggle on others
                    use_metal = True if next_idx == 7 else ((lap % 2) == 0)

            if bench_mode and args.bench_orbit:
                win.orbit.yaw += 0.006

            mode_key, mode_label = MODE_SPECS[active_mode_idx]
            t_render0 = time.perf_counter()
            fb = render_mode_frame(sim_time, mode_key)
            # Render FPS = GPU-synced render time (the window's present() may be paced by display vsync on macOS)
            gfx.synchronize(device)
            t_done = time.perf_counter()
            win.present(fb)
            frame_s = t_done - t_render0
            if bench_mode:
                bench_state["render_s"] = bench_state.get("render_s", 0.0) + frame_s
            inst_fps = 1.0 / max(frame_s, 1e-6)
            fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

            pt_tag = (
                f" | {sponza_graph.pt_pipe.sample_count} SPP | {_denoise_status_str()}"
                if mode_key == "sponza_pt"
                else ""
            )
            taa_tag = f" | {_taa_status_str()}" if mode_key == "sponza_rt" else ""
            pause_tag = " | PAUSED" if win.paused else ""
            win.set_hud_title(
                f"{mode_label} | {_metal_status_str()}{taa_tag}{pt_tag} | {fb.device.type.upper()} "
                f"{win.fb_width}x{win.fb_height} | {fps_ema:5.1f} FPS{pause_tag}"
            )
            frame_idx += 1

            if bench_mode:
                bench_state["frames"] += 1
                if bench_state["frames"] == bench_warmup:
                    bench_state["t0"] = time.perf_counter()
                    bench_state["render_s"] = 0.0
                elif bench_state["frames"] > bench_warmup:
                    elapsed = time.perf_counter() - bench_state["t0"]
                    if elapsed >= float(args.bench_seconds):
                        bench_results[active_mode_idx] = (
                            bench_state["frames"] - bench_warmup,
                            elapsed,
                            bench_state["render_s"],
                            win.fb_width,
                            win.fb_height,
                        )
                        if active_mode_idx == len(MODE_SPECS) - 1:
                            break
                        _switch_mode(active_mode_idx + 1)
                        bench_state["frames"] = 0

            if args.seconds is not None and (time.perf_counter() - t_start) >= args.seconds:
                break
    finally:
        primary_fb_w = max(64, int(round(win.window_width * user_scale)))
        primary_fb_h = max(64, int(round(win.window_height * user_scale)))
        win.close()

    if bench_mode and bench_results:
        orbit_tag = "orbiting camera" if args.bench_orbit else "static camera"
        print(
            f"[TorchGFX] Live viewer benchmark ({orbit_tag}, {_metal_status_str()}, {_taa_status_str()}, "
            f"vsync {'OFF' if vsync_off else 'ON'}, internal {primary_fb_w}x{primary_fb_h} @ scale {user_scale:.2f}x):"
        )
        print(f"  {'Mode':<34s} {'render FPS':>10s} {'ms/frame':>9s} {'window FPS':>11s}  (render = GPU-synced)")
        for idx, (frames, elapsed, render_s, mw, mh) in sorted(bench_results.items()):
            render_ms = 1000.0 * render_s / max(frames, 1)
            win_fps = frames / max(elapsed, 1e-9)
            res_note = f", {mw}x{mh}" if (mw, mh) != (primary_fb_w, primary_fb_h) else ""
            print(
                f"  {MODE_SPECS[idx][1]:<34s} {1000.0 / max(render_ms, 1e-9):10.1f} {render_ms:9.2f} "
                f"{win_fps:11.1f}  ({frames} frames{res_note})"
            )


if __name__ == "__main__":
    main()
