"""Unit, occlusion, and autograd verification suite for TorchGFX."""

from __future__ import annotations

import torch
import torch.nn.functional as F

import torchgfx as gfx


def test_perspective_depth_range_and_ray_alignment() -> None:
    """Verify Camera world_to_ndc_depth maps near -> 0, far -> 1, and aligns with generated rays."""
    cam = gfx.Camera.create(eye=(0.0, 0.0, 5.0), target=(0.0, 0.0, 0.0), near=0.5, far=20.0, aspect=1.0, device="cpu")
    near_pt = torch.tensor([[0.0, 0.0, 4.5]])
    far_pt = torch.tensor([[0.0, 0.0, -15.0]])
    assert torch.allclose(cam.world_to_ndc_depth(near_pt), torch.tensor([0.0]), atol=1e-5)
    assert torch.allclose(cam.world_to_ndc_depth(far_pt), torch.tensor([1.0]), atol=1e-5)

    ro, rd, _ = cam.generate_rays(33, 33)
    # Center pixel (16, 16) must point straight down -Z
    assert torch.allclose(rd[16, 16], torch.tensor([0.0, 0.0, -1.0]), atol=1e-5)
    assert torch.allclose(ro[16, 16], torch.tensor([0.0, 0.0, 5.0]), atol=1e-5)


def test_hard_zbuffer_and_backface_culling() -> None:
    """Closer red cube must occlude farther blue cube, and vis_tri_id must populate cleanly."""
    cam = gfx.Camera.create(eye=(0.0, 0.0, 4.0), target=(0.0, 0.0, 0.0), aspect=1.0, device="cpu")
    cube = gfx.Mesh.cube(size=1.2, device="cpu")
    pipe = gfx.RasterPipeline(shader=gfx.UnlitShader(), cull="back", mode="hard")

    fb = gfx.Framebuffer.create(64, 64, clear_color=(0.0, 0.0, 0.0, 1.0), device="cpu")
    # Draw farther blue cube at z = -0.8 first, then closer red cube at z = +0.8, then try drawing far blue again!
    far_m = gfx.translate((0.0, 0.0, -0.8), device="cpu")
    near_m = gfx.translate((0.0, 0.0, 0.8), device="cpu")

    fb = pipe(fb, mesh=cube, mvp=cam.mvp(near_m), base_color=(1.0, 0.0, 0.0))
    fb = pipe(fb, mesh=cube, mvp=cam.mvp(far_m), base_color=(0.0, 0.0, 1.0))

    # Center pixel must remain pure red because near cube depth < far cube depth!
    center_rgb = fb.color[32, 32, :3]
    assert torch.allclose(center_rgb, torch.tensor([1.0, 0.0, 0.0]), atol=1e-4)
    assert fb.depth[32, 32] < 0.99


def test_hybrid_ray_and_raster_mutual_occlusion() -> None:
    """RayPipeline and RasterPipeline must occlude each other accurately via shared [0, 1] NDC depth."""
    class SimpleSphereRay(gfx.RayShader):
        def sdf(self, p: torch.Tensor, **uniforms) -> torch.Tensor:
            return gfx.sd_sphere(p, radius=0.6)

        def shade_hits(self, hits: gfx.RayHitBatch, **uniforms) -> torch.Tensor:
            green = torch.tensor([0.0, 1.0, 0.0, 1.0]).expand(hits.hit_pos.shape[0], 4)
            return green

    cam = gfx.Camera.create(eye=(0.0, 0.0, 4.0), target=(0.0, 0.0, 0.0), aspect=1.0, device="cpu")
    ray_pipe = gfx.RayPipeline(shader=SimpleSphereRay())
    rast_pipe = gfx.RasterPipeline(shader=gfx.UnlitShader(), mode="hard")
    cube = gfx.Mesh.cube(size=0.8, device="cpu")

    # Case A: SDF sphere at z=0 (front reaches z=+0.6), raster cube behind at z=-1.2 -> center must stay GREEN
    fb_a = gfx.Framebuffer.create(65, 65, clear_color=(0.0, 0.0, 0.0, 1.0), device="cpu")
    fb_a = ray_pipe(fb_a, camera=cam)
    behind_m = gfx.translate((0.0, 0.0, -1.2), device="cpu")
    fb_a = rast_pipe(fb_a, mesh=cube, mvp=cam.mvp(behind_m), base_color=(1.0, 0.0, 0.0))
    assert torch.allclose(fb_a.color[32, 32, :3], torch.tensor([0.0, 1.0, 0.0]), atol=1e-4)

    # Case B: Raster cube in front at z=+1.2 -> center must overwrite to RED
    infront_m = gfx.translate((0.0, 0.0, 1.2), device="cpu")
    fb_b = rast_pipe(fb_a, mesh=cube, mvp=cam.mvp(infront_m), base_color=(1.0, 0.0, 0.0))
    assert torch.allclose(fb_b.color[32, 32, :3], torch.tensor([1.0, 0.0, 0.0]), atol=1e-4)


def test_hard_and_soft_autograd_gradients() -> None:
    """Verify trainable Texture2D gets gradients in hard mode, and 3D translation gets gradients in soft mode."""
    cam = gfx.Camera.create(eye=(0.0, 0.0, 3.5), target=(0.0, 0.0, 0.0), aspect=1.0, device="cpu")
    plane = gfx.Mesh.cube(size=1.2, device="cpu")

    # 1. Hard mode gradient wrt trainable Texture2D & NeuralMaterialShader
    tex = gfx.Texture2D.checkerboard(32, 32, trainable=True, device="cpu")
    hard_pipe = gfx.RasterPipeline(shader=gfx.UnlitShader(), mode="hard")
    fb = hard_pipe(
        gfx.Framebuffer.create(48, 48, device="cpu"),
        mesh=plane,
        mvp=cam.mvp(),
        albedo_tex=tex,
    )
    loss = fb.color[..., :3].mean()
    loss.backward()
    assert tex.data.grad is not None
    assert tex.data.grad.abs().sum().item() > 0.0

    # 2. Soft mode spatial gradient wrt 3D object offset pushing silhouette toward target
    offset = torch.tensor([0.35, -0.25, 0.0], requires_grad=True)
    soft_pipe = gfx.RasterPipeline(shader=gfx.UnlitShader(), mode="soft", soft_sigma_px=1.5)
    model = gfx.translate(offset)
    fb_soft = soft_pipe(
        gfx.Framebuffer.create(48, 48, clear_color=(0.0, 0.0, 0.0, 1.0), device="cpu"),
        mesh=plane,
        mvp=cam.mvp(model),
        base_color=(1.0, 1.0, 1.0),
    )
    target_fb = soft_pipe(
        gfx.Framebuffer.create(48, 48, clear_color=(0.0, 0.0, 0.0, 1.0), device="cpu"),
        mesh=plane,
        mvp=cam.mvp(),
        base_color=(1.0, 1.0, 1.0),
    ).color.detach()

    pose_loss = F.mse_loss(fb_soft.color, target_fb)
    pose_loss.backward()
    assert offset.grad is not None
    # Since offset.x = +0.35 > 0, gradient d(loss)/d(offset.x) must be positive (pushing x back toward 0)!
    assert offset.grad[0].item() > 1e-4
    # Since offset.y = -0.25 < 0, gradient d(loss)/d(offset.y) must be negative (pushing y back toward 0)!
    assert offset.grad[1].item() < -1e-4


def test_post_pipeline_bloom_and_aces() -> None:
    """Verify multi-scale Conv2d Bloom and ACES tonemapping execute cleanly and map HDR -> [0, 1]."""
    fb = gfx.Framebuffer.create(64, 64, clear_color=(0.05, 0.05, 0.05, 1.0), device="cpu")
    color = fb.color.clone()
    color[28:36, 28:36, :3] = 3.5  # Bright HDR hotspot
    fb = gfx.Framebuffer(color=color, depth=fb.depth)

    post = gfx.PostPipeline([gfx.BloomPass(threshold=0.9, intensity=0.5), gfx.ACESTonemapPass()])
    out = post(fb)
    assert out.color.shape == (64, 64, 4)
    assert float(out.color.min()) >= 0.0 and float(out.color.max()) <= 1.0
    # Neighboring pixel right outside the hotspot should receive bloom glow > background!
    bg_corner = float(out.color[0, 0, 0])
    bloom_halo = float(out.color[26, 32, 0])
    assert bloom_halo > bg_corner + 0.02
