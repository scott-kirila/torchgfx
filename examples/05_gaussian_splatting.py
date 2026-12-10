"""Showcase 05: PyTorch-Native 3D Gaussian Splatting (Hybrid Depth Occlusion + Inverse Training).

Part A — Hybrid 3DGS + Mesh RenderGraph (`outputs/splats_hero.png`, `outputs/splats_turntable.mp4`):
    A glowing 2,500-splat HDR spiral galaxy / crystal cloud (`GaussianCloud.nebula_spiral`) orbits
    around and weaves through a rasterized Blinn-Phong 3D torus & crystalline core sphere, sharing
    the exact `[0.0, 1.0]` NDC depth buffer followed by `BloomPass` + `ACESTonemapPass`.

Part B — Inverse 3D Gaussian Splatting (`outputs/splats_inverse.png`):
    Trains a random 3D Gaussian cloud (`trainable=True`) via `.backward()` and `Adam` against
    multi-view renders of a colored 3D torus mesh, saving a 4-panel Before / Mid / After / Target
    progression strip.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import Tensor
import torch.nn.functional as F

import torchgfx as gfx
from torchgfx.splat import GaussianCloud, GaussianTrainer, SplatPipeline


class HybridSplatSceneGraph(gfx.RenderGraph):
    """Multi-pass RenderGraph: RasterPipeline (3D Torus + Core) -> SplatPipeline (2,500 3DGS) -> Post."""

    def __init__(self, device: torch.device, num_splats: int = 2500) -> None:
        super().__init__()
        self.device = device
        self.torus_mesh = gfx.Mesh.torus(
            major_r=1.30,
            minor_r=0.28,
            major_segments=64,
            minor_segments=32,
            device=device,
        )
        self.core_sphere = gfx.Mesh.uv_sphere(
            radius=0.34,
            lat_segments=24,
            lon_segments=36,
            device=device,
        )
        self.torus_tex = gfx.Texture2D.uv_grid(256, 256, cells=8, device=device)
        self.core_tex = gfx.Texture2D.checkerboard(
            128,
            128,
            tiles=6,
            color_a=(0.95, 0.85, 0.55),
            color_b=(0.22, 0.28, 0.45),
            device=device,
        )

        self.galaxy_cloud = GaussianCloud.nebula_spiral(
            num_points=num_splats,
            radius=2.35,
            arms=3,
            thickness=0.24,
            sh_degree=1,
            trainable=False,
            seed=42,
            device=device,
        )
        self.light_dir = gfx.normalize(torch.tensor([0.55, 0.80, 0.45], dtype=torch.float32, device=device))
        self.register_buffer(
            "_torus_tilt",
            gfx.rotate_axis_angle((1.0, 0.0, 0.25), 0.62, device=device),
        )
        self.register_buffer(
            "_galaxy_tilt",
            gfx.rotate_axis_angle((0.0, 0.0, 1.0), -0.44, device=device)
            @ gfx.rotate_axis_angle((1.0, 0.0, 0.0), 0.18, device=device),
        )

        self.add_pass(
            "raster_mesh",
            gfx.RasterPipeline(
                shader=gfx.BlinnPhongShader(shininess=64.0, specular_strength=0.72, rim_strength=0.32),
                cull="back",
                mode="hard",
            ),
        )
        self.add_pass(
            "gaussian_splats",
            SplatPipeline(tile_size=16, depth_test=True, depth_write=False, low_pass_eps=0.3),
        )
        self.add_pass(
            "post",
            gfx.PostPipeline([
                gfx.BloomPass(threshold=0.98, soft_knee=0.35, intensity=0.40, levels=3),
                gfx.ACESTonemapPass(exposure=1.05, gamma=2.2),
                gfx.VignettePass(strength=0.22),
            ]),
        )

    def render_frame(
        self,
        width: int,
        height: int,
        anim_t: float,
        camera: gfx.Camera | None = None,
    ) -> gfx.Framebuffer:
        dev = self.device
        if camera is None:
            cam_yaw = anim_t
            cam_elev = 1.38 + 0.30 * math.sin(anim_t * 2.0)
            cam_rad = 4.15
            camera = gfx.Camera.create(
                eye=(cam_rad * math.sin(cam_yaw), cam_elev, cam_rad * math.cos(cam_yaw)),
                target=(0.0, 0.0, 0.0),
                fov_deg=48.0,
                aspect=width / float(height),
                device=dev,
            )

        fb = gfx.Framebuffer.create(width, height, clear_color=(0.022, 0.028, 0.058, 1.0), device=dev)

        # Pass 1: Rasterize tilted 3D torus + inner crystalline sphere (writes HDR color + [0, 1] NDC depth)
        torus_model = gfx.rotate_axis_angle((0.0, 1.0, 0.0), anim_t * 0.45, device=dev) @ self._torus_tilt
        fb = self.passes["raster_mesh"](
            fb,
            mesh=self.torus_mesh,
            mvp=camera.mvp(torus_model),
            model=torus_model,
            albedo_tex=self.torus_tex,
            light_dir=self.light_dir,
            camera_pos=camera.eye,
            rim_color=(0.35, 0.70, 1.15),
        )

        core_model = gfx.rotate_axis_angle((0.3, 1.0, 0.2), -anim_t * 1.1, device=dev)
        fb = self.passes["raster_mesh"](
            fb,
            mesh=self.core_sphere,
            mvp=camera.mvp(core_model),
            model=core_model,
            albedo_tex=self.core_tex,
            light_dir=self.light_dir,
            camera_pos=camera.eye,
            emission=(0.14, 0.08, 0.18),
        )

        # Pass 2: 2,500-splat spiral galaxy orbiting & intersecting the torus with exact NDC depth occlusion!
        galaxy_model = gfx.rotate_axis_angle((0.0, 1.0, 0.0), -anim_t * 0.65, device=dev) @ self._galaxy_tilt
        fb = self.passes["gaussian_splats"](
            fb,
            cloud=self.galaxy_cloud,
            camera=camera,
            model=galaxy_model,
        )

        # Pass 3: Multi-scale Conv2d HDR Bloom + ACES filmic tonemapping + lens vignette
        return self.passes["post"](fb)


def _compose_progression_strip(
    panels: list[tuple[str, np.ndarray]],
    header_height: int = 30,
    pad: int = 4,
) -> Image.Image:
    """Assemble labeled RGBA panels into a clean horizontal Before / Mid / After / Target figure."""
    panel_h, panel_w = panels[0][1].shape[:2]
    n = len(panels)
    total_w = n * panel_w + (n + 1) * pad
    total_h = panel_h + header_height + 2 * pad

    canvas = Image.new("RGBA", (total_w, total_h), (14, 17, 28, 255))
    draw = ImageDraw.Draw(canvas)

    for idx, (label, arr) in enumerate(panels):
        x0 = pad + idx * (panel_w + pad)
        y0 = header_height + pad
        tile_img = Image.fromarray(arr, mode="RGBA")
        canvas.paste(tile_img, (x0, y0))
        draw.rectangle([x0 - 1, y0 - 1, x0 + panel_w, y0 + panel_h], outline=(62, 76, 112, 255), width=1)
        draw.text((x0 + 8, 8), label, fill=(228, 235, 248, 255))

    return canvas


def run_inverse_splatting(
    out_dir: Path,
    device: torch.device,
    res: int = 192,
    steps: int = 180,
    num_gaussians: int = 1100,
) -> Path:
    """Part B: Multi-view Inverse 3D Gaussian Splatting reconstructing a colored 3D torus from random init."""
    print(
        f"[TorchGFX] Part B: Running Inverse 3D Gaussian Splatting "
        f"({num_gaussians} splats, {steps} steps @ {res}x{res} on '{device}')..."
    )
    torch.manual_seed(17)

    # 1. Build target colored 3D torus mesh & multi-view camera rig
    base_torus = gfx.Mesh.torus(major_r=0.88, minor_r=0.30, major_segments=56, minor_segments=28, device=device)
    # Assign vivid smooth 3D vertex colors around the ring & tube for crisp multi-view supervision
    verts = base_torus.vertices
    angle_ring = torch.atan2(verts[:, 2], verts[:, 0])
    r_col = 0.52 + 0.45 * torch.cos(angle_ring)
    g_col = 0.50 + 0.44 * torch.cos(angle_ring - 2.094)
    b_col = 0.55 + 0.42 * torch.cos(angle_ring + 2.094)
    tube_tint = 0.78 + 0.22 * (verts[:, 1] / 0.30).clamp(-1.0, 1.0)
    v_colors = (torch.stack([r_col, g_col, b_col], dim=-1) * tube_tint.unsqueeze(-1)).clamp(0.08, 1.0)
    target_mesh = gfx.Mesh(
        vertices=base_torus.vertices,
        faces=base_torus.faces,
        normals=base_torus.normals,
        uvs=base_torus.uvs,
        colors=v_colors,
    )

    gt_model = gfx.euler_to_matrix((0.68, 0.32, -0.18), device=device)
    light_dir = (0.45, 0.80, 0.55)

    # 8 surrounding orbit cameras (Camera 0 is the hero front-oblique evaluation view)
    cam_specs = [
        (0.0, 0.95, 3.10),
        (2.20, 0.90, 2.20),
        (-2.20, 0.90, 2.20),
        (0.0, -1.05, 3.05),
        (2.85, 0.35, -1.20),
        (-2.85, 0.35, -1.20),
        (0.0, 2.55, 1.85),
        (0.0, -0.45, -3.20),
    ]
    cameras = [
        gfx.Camera.create(eye=eye, target=(0.0, 0.0, 0.0), fov_deg=45.0, aspect=1.0, device=device)
        for eye in cam_specs
    ]

    clear_rgba = (0.0, 0.0, 0.0, 0.0)
    vis_bg = torch.tensor([0.05, 0.06, 0.10], dtype=torch.float32, device=device)

    gt_pipe = gfx.RasterPipeline(
        shader=gfx.BlinnPhongShader(shininess=36.0, specular_strength=0.20, rim_strength=0.10),
        cull="back",
        mode="hard",
    )
    targets_rgba: list[Tensor] = []
    for cam in cameras:
        fb_gt = gt_pipe(
            gfx.Framebuffer.create(res, res, clear_color=clear_rgba, device=device),
            mesh=target_mesh,
            mvp=cam.mvp(gt_model),
            model=gt_model,
            light_dir=light_dir,
            camera_pos=cam.eye,
            ambient_sky=(0.34, 0.36, 0.40),
            ambient_ground=(0.24, 0.22, 0.26),
            light_color=(0.82, 0.80, 0.78),
        )
        targets_rgba.append(fb_gt.color.detach())

    def _to_display_uint8(rgba: Tensor) -> np.ndarray:
        a = rgba[..., 3:4].clamp(0.0, 1.0)
        rgb = (rgba[..., :3].clamp(0.0, 1.0) * a + vis_bg * (1.0 - a)).clamp(0.0, 1.0)
        srgb = rgb.clamp(min=1e-8).pow(1.0 / 2.2)
        out = torch.cat([srgb, torch.ones_like(a)], dim=-1)
        return (out.detach() * 255.0 + 0.5).to(torch.uint8).cpu().numpy()

    # 2. Initialize a purely random 3D Gaussian cloud inside [-1.15, +1.15]^3
    cloud = GaussianCloud.random_cloud(
        num_points=num_gaussians,
        bounds=1.15,
        scale_mean=0.11,
        opacity=0.30,
        sh_degree=0,
        trainable=True,
        seed=23,
        device=device,
    )
    splat_pipe = SplatPipeline(tile_size=16, depth_test=False, depth_write=False)

    trainer = GaussianTrainer(
        cloud,
        lr_means=0.028,
        lr_colors=0.035,
        lr_opacities=0.085,
        lr_scales=0.028,
        lr_quats=0.020,
    )

    panels: list[tuple[str, np.ndarray]] = []
    mid_step = 35
    t0 = time.perf_counter()

    for step in range(steps + 1):
        # Capture progression snapshots on hero camera 0 before step 0, at mid_step, and at final step
        if step in (0, mid_step, steps):
            with torch.no_grad():
                eval_fb = splat_pipe(
                    gfx.Framebuffer.create(res, res, clear_color=clear_rgba, device=device),
                    cloud,
                    cameras[0],
                )
                mse_val = float(F.mse_loss(eval_fb.color[..., :3], targets_rgba[0][..., :3]).item())
                psnr = -10.0 * math.log10(max(mse_val, 1e-8))
                tag = "Before" if step == 0 else ("Mid" if step == mid_step else "After")
                panels.append((f"{tag} (Step {step} | {psnr:.1f} dB)", _to_display_uint8(eval_fb.color)))

        if step == steps:
            break

        # Cosine learning-rate decay on 3D positions for crisp late-stage settling
        cosine = 0.5 * (1.0 + math.cos(math.pi * step / float(steps)))
        trainer.optimizer.param_groups[0]["lr"] = 0.004 + 0.024 * cosine

        trainer.zero_grad()
        # Sample 4 views per step (always including view 0 + 3 rotating stereo views) for fast multi-view updates
        view_indices = [0, 1 + (step % 7), 1 + ((step + 2) % 7), 1 + ((step + 5) % 7)]
        loss = torch.zeros((), dtype=torch.float32, device=device)

        for vi in view_indices:
            pred_fb = splat_pipe(
                gfx.Framebuffer.create(res, res, clear_color=clear_rgba, device=device),
                cloud,
                cameras[vi],
            )
            targ = targets_rgba[vi]
            pred_rgb = pred_fb.color[..., :3]
            targ_rgb = targ[..., :3]
            pred_a = pred_fb.color[..., 3]
            targ_a = targ[..., 3]

            rgb_loss = 0.7 * F.l1_loss(pred_rgb, targ_rgb) + 0.3 * F.mse_loss(pred_rgb, targ_rgb)
            sil_loss = 0.5 * F.l1_loss(pred_a, targ_a) + 0.5 * F.mse_loss(pred_a, targ_a)
            loss = loss + (rgb_loss + 0.45 * sil_loss) / float(len(view_indices))

        # Mild scale + opacity regularization prevents oversized needle splats and clears empty space
        scale_reg = 0.004 * cloud.scales.mean()
        opac_reg = 0.0015 * cloud.opacities.mean()
        total_loss = loss + scale_reg + opac_reg
        total_loss.backward()
        trainer.step()

        # Adaptive density control (clone small under-reconstructed, split large over-reconstructed, prune dead)
        if step in (55, 105):
            stats = trainer.densify_and_prune(
                grad_threshold=3.5e-4,
                max_scale=0.14,
                min_opacity=0.025,
                max_world_scale=0.45,
            )
            print(
                f"  [ADC step {step}] cloned={stats['cloned']} split={stats['split']} "
                f"pruned={stats['pruned']} -> {stats['num_points']} Gaussians"
            )

        if step % 30 == 0 or step == steps - 1:
            print(f"  step {step:3d}/{steps} | N={cloud.num_points} | loss={float(loss.item()):.5f}")

    gfx.synchronize(device)
    elapsed = time.perf_counter() - t0

    ply_path = out_dir / "splats_inverse.ply"
    cloud.save_ply(ply_path)

    panels.append(("Target (3D Torus)", _to_display_uint8(targets_rgba[0])))
    strip_img = _compose_progression_strip(panels)
    out_path = out_dir / "splats_inverse.png"
    strip_img.save(out_path)
    print(f"[TorchGFX] Saved inverse 3DGS progression strip -> {out_path} ({elapsed:.2f}s on {device})")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render hybrid 3D Gaussian Splatting + inverse training demos.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=420)
    parser.add_argument("--frames", type=int, default=72)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--inv-size", type=int, default=192)
    parser.add_argument("--inv-steps", type=int, default=180)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = gfx.default_device(args.device)
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[TorchGFX] Part A: Initializing HybridSplatSceneGraph (2,500 3D Gaussians + Torus Mesh) "
        f"on device='{device}' ({args.width}x{args.height})..."
    )
    graph = HybridSplatSceneGraph(device=device, num_splats=2500)

    # Warm-up & save hero still frame at an oblique angle showcasing front blending & back occlusion
    hero_fb = graph.render_frame(args.width, args.height, anim_t=0.72)
    gfx.synchronize(device)
    hero_path = out_dir / "splats_hero.png"
    hero_fb.save(hero_path)
    print(f"[TorchGFX] Saved hybrid hero frame -> {hero_path}")

    # Benchmark pure GPU render speed (without FFmpeg pipe I/O overhead) over 16 frames
    bench_frames = 16
    gfx.synchronize(device)
    t_bench0 = time.perf_counter()
    for i in range(bench_frames):
        _ = graph.render_frame(args.width, args.height, anim_t=i * 0.1)
    gfx.synchronize(device)
    pure_ms = ((time.perf_counter() - t_bench0) / bench_frames) * 1000.0
    print(f"[TorchGFX] Pure Hybrid Render Speed: {pure_ms:.2f} ms/frame ({1000.0 / pure_ms:.1f} FPS on {device})")

    # Record full 360-degree turntable MP4
    mp4_path = out_dir / "splats_turntable.mp4"
    t0 = time.perf_counter()
    with gfx.VideoRecorder(mp4_path, args.width, args.height, fps=args.fps) as rec:
        for frame_i in range(args.frames):
            anim_t = (frame_i / float(max(args.frames, 1))) * (2.0 * math.pi)
            fb = graph.render_frame(args.width, args.height, anim_t=anim_t)
            rec.write_frame(fb)
    gfx.synchronize(device)
    total_ms = ((time.perf_counter() - t0) / max(args.frames, 1)) * 1000.0
    print(
        f"[TorchGFX] Encoded {args.frames} turntable frames -> {mp4_path} "
        f"({total_ms:.1f} ms/frame incl. FFmpeg encode)"
    )

    # Part B: Inverse 3D Gaussian Splatting training progression strip
    run_inverse_splatting(
        out_dir=out_dir,
        device=device,
        res=args.inv_size,
        steps=args.inv_steps,
    )


if __name__ == "__main__":
    main()
