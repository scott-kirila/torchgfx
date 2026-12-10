"""Showcase 02: Differentiable Rendering (`.backward()`) through TorchGFX.

Jointly optimizes:
1. Unknown 3D object rotation & 3D translation (via `RasterPipeline(mode='soft')` RGBA silhouette + RGB gradients), AND
2. A continuous `NeuralMaterialShader` coordinate-MLP learning the mesh's surface texture from 2D observations!
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

import torchgfx as gfx


def main() -> None:
    parser = argparse.ArgumentParser(description="Inverse 3D pose + neural shader optimization via TorchGFX.")
    parser.add_argument("--size", type=int, default=160)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(7)
    device = gfx.default_device(args.device)
    res = args.size
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[TorchGFX] Running Inverse 3D Pose + Neural Material Optimization on device='{device}'...")

    mesh = gfx.Mesh.cube(size=1.35, device=device)
    # Two stereo cameras (front + oblique) resolve 3D depth/pose symmetry cleanly
    cameras = [
        gfx.Camera.create(eye=(0.0, 0.35, 3.4), target=(0.0, 0.0, 0.0), fov_deg=45.0, aspect=1.0, device=device),
        gfx.Camera.create(eye=(2.0, 0.85, 2.8), target=(0.0, 0.0, 0.0), fov_deg=45.0, aspect=1.0, device=device),
    ]
    light_dir = (0.45, 0.75, 0.65)
    # Clear alpha=0.0 so channel 3 carries exact differentiable foreground silhouette coverage!
    clear_rgba = (0.06, 0.07, 0.11, 0.0)
    vis_bg_rgb = torch.tensor([0.06, 0.07, 0.11], dtype=torch.float32, device=device)

    # 1. Render Ground-Truth Target Views with a mystery 3D pose and procedural UV-grid texture
    gt_angles = torch.tensor([0.48, -0.58, 0.26], dtype=torch.float32, device=device)
    gt_offset = torch.tensor([0.24, -0.18, 0.0], dtype=torch.float32, device=device)
    gt_tex = gfx.Texture2D.uv_grid(128, 128, cells=4, device=device)

    gt_pipe = gfx.RasterPipeline(
        shader=gfx.BlinnPhongShader(shininess=32.0, specular_strength=0.0, rim_strength=0.0), mode="hard"
    )
    gt_model = gfx.translate(gt_offset, device=device) @ gfx.euler_to_matrix(gt_angles, device=device)

    targets_rgba: list[torch.Tensor] = []
    gt_display_fb: gfx.Framebuffer | None = None
    for idx, cam in enumerate(cameras):
        fb = gt_pipe(
            gfx.Framebuffer.create(res, res, clear_color=clear_rgba, device=device),
            mesh=mesh,
            mvp=cam.mvp(gt_model),
            model=gt_model,
            albedo_tex=gt_tex,
            light_dir=light_dir,
            ambient_sky=(0.25, 0.25, 0.25),
            ambient_ground=(0.25, 0.25, 0.25),
            light_color=(0.75, 0.75, 0.75),
        )
        targets_rgba.append(fb.color.detach())
        if idx == 0:
            # Composite over dark background for visual display
            a = fb.color[..., 3:4]
            disp_rgb = fb.color[..., :3] * a + vis_bg_rgb * (1.0 - a)
            gt_display_fb = gfx.Framebuffer(
                color=torch.cat([disp_rgb, torch.ones_like(a)], dim=-1),
                depth=fb.depth,
            )
    assert gt_display_fb is not None

    # 2. Initialize WRONG 3D pose + an untrained NeuralMaterialShader (coordinate-MLP fragment shader!)
    pred_angles = nn.Parameter(torch.tensor([-0.05, -0.10, -0.15], dtype=torch.float32, device=device))
    pred_offset = nn.Parameter(torch.tensor([-0.25, 0.22, 0.0], dtype=torch.float32, device=device))
    neural_shader = gfx.NeuralMaterialShader(num_frequencies=5, hidden_dim=64).to(device)

    soft_pipe = gfx.RasterPipeline(
        shader=neural_shader,
        mode="soft",
        soft_sigma_px=2.0,
        soft_gamma=1.5e-2,
        soft_halo_px=14.0,
    )
    hard_eval_pipe = gfx.RasterPipeline(shader=neural_shader, mode="hard")

    pose_opt = torch.optim.Adam([pred_angles, pred_offset], lr=0.04)
    mat_opt = torch.optim.Adam(neural_shader.parameters(), lr=0.015)

    snapshots: list[tuple[str, np.ndarray]] = []
    mp4_path = out_dir / "inverse_optimization.mp4"
    t0 = time.perf_counter()

    with gfx.VideoRecorder(mp4_path, res * 2, res, fps=24) as rec:
        for step in range(args.steps + 1):
            pose_opt.zero_grad()
            mat_opt.zero_grad()

            progress = step / float(max(args.steps, 1))
            soft_pipe.soft_sigma_px = 2.2 * (1.0 - 0.75 * progress) + 0.45

            model = gfx.translate(pred_offset) @ gfx.euler_to_matrix(pred_angles)
            total_loss = torch.zeros((), dtype=torch.float32, device=device)

            for cam, target_rgba in zip(cameras, targets_rgba):
                fb_clear = gfx.Framebuffer.create(res, res, clear_color=clear_rgba, device=device)
                pred_fb = soft_pipe(fb_clear, mesh=mesh, mvp=cam.mvp(model), model=model, light_dir=light_dir)

                # Explicit silhouette loss locks 3D pose without letting texture paint fake backgrounds!
                sil_loss = F.mse_loss(pred_fb.color[..., 3], target_rgba[..., 3])
                pred_comp = pred_fb.color[..., :3] * pred_fb.color[..., 3:4] + vis_bg_rgb * (1.0 - pred_fb.color[..., 3:4])
                targ_comp = target_rgba[..., :3] * target_rgba[..., 3:4] + vis_bg_rgb * (1.0 - target_rgba[..., 3:4])
                rgb_loss = F.mse_loss(pred_comp, targ_comp)

                # First 35 steps prioritize 3D silhouette alignment; afterwards refine RGB + pose jointly
                rgb_weight = 0.15 if step < 35 else 1.0
                total_loss = total_loss + (1.5 * sil_loss + rgb_weight * rgb_loss) / len(cameras)

            total_loss.backward()
            pose_opt.step()
            if step >= 20:
                mat_opt.step()

            with torch.no_grad():
                eval_raw = hard_eval_pipe(
                    gfx.Framebuffer.create(res, res, clear_color=clear_rgba, device=device),
                    mesh=mesh,
                    mvp=cameras[0].mvp(model),
                    model=model,
                    light_dir=light_dir,
                )
                ea = eval_raw.color[..., 3:4]
                eval_rgb = eval_raw.color[..., :3] * ea + vis_bg_rgb * (1.0 - ea)
                eval_fb = gfx.Framebuffer(
                    color=torch.cat([eval_rgb, torch.ones_like(ea)], dim=-1),
                    depth=eval_raw.depth,
                )
                side_by_side = gfx.Framebuffer(
                    color=torch.cat([eval_fb.color, gt_display_fb.color], dim=1),
                    depth=torch.cat([eval_fb.depth, gt_display_fb.depth], dim=1),
                )
                rec.write_frame(side_by_side)

                if step in (0, 35, args.steps):
                    snapshots.append((f"Step {step}", eval_fb.to_uint8().numpy()))

            if step % 20 == 0 or step == args.steps:
                ang_err = torch.linalg.vector_norm(pred_angles.detach() - gt_angles).item()
                pos_err = torch.linalg.vector_norm(pred_offset.detach() - gt_offset).item()
                print(
                    f"  step {step:3d}/{args.steps} | Loss={total_loss.item():.5f} "
                    f"| pose_angle_err={ang_err:.4f} rad | pose_pos_err={pos_err:.4f}"
                )

    snapshots.append(("Ground Truth", gt_display_fb.to_uint8().numpy()))
    strip = np.concatenate([img for _, img in snapshots], axis=1)
    strip_path = out_dir / "inverse_render_progress.png"
    Image.fromarray(strip, mode="RGBA").save(strip_path)

    elapsed = time.perf_counter() - t0
    print(f"[TorchGFX] Finished {args.steps} autograd steps in {elapsed:.2f}s -> {strip_path} & {mp4_path}")


if __name__ == "__main__":
    main()
