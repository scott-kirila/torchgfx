"""Unit, hybrid depth occlusion, Metal parity, PLY I/O, and adaptive density tests for 3DGS."""

from __future__ import annotations

import math
from pathlib import Path
import torch
import torch.nn.functional as F

import torchgfx as gfx
from torchgfx.shadows import OrthographicCamera
from torchgfx.splat import (
    GaussianCloud,
    GaussianTrainer,
    SplatPipeline,
    compute_ewa_jacobian,
    project_gaussians,
)


def test_single_centered_gaussian_symmetry_and_peak() -> None:
    """Single 3D Gaussian at origin projects to (W/2, H/2) with symmetric peak brightness."""
    cam = gfx.Camera.create(
        eye=(0.0, 0.0, 4.0),
        target=(0.0, 0.0, 0.0),
        fov_deg=50.0,
        aspect=1.0,
        device="cpu",
    )
    cloud = GaussianCloud(
        means3d=torch.tensor([[0.0, 0.0, 0.0]]),
        log_scales=torch.log(torch.tensor([[0.22, 0.22, 0.22]])),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        logit_opacities=torch.tensor([[2.5]]),
        colors=torch.tensor([[0.9, 0.6, 0.3]]),
        trainable=False,
    )
    pipe = SplatPipeline(tile_size=16)

    # Odd resolution (65x65): exact center (32.5, 32.5) coincides with pixel (32, 32) center
    proj_odd = project_gaussians(cloud, cam, width=65, height=65)
    assert proj_odd.means2d.shape == (1, 2)
    assert torch.allclose(proj_odd.means2d[0], torch.tensor([32.5, 32.5]), atol=1e-5)

    fb_odd = gfx.Framebuffer.create(65, 65, clear_color=(0.0, 0.0, 0.0, 1.0), device="cpu")
    fb_odd = pipe(fb_odd, cloud, cam)
    lum = fb_odd.color[..., :3].sum(dim=-1)
    max_idx = int(lum.argmax().item())
    peak_y, peak_x = divmod(max_idx, 65)
    assert (peak_x, peak_y) == (32, 32)

    # Exact horizontal, vertical, and diagonal symmetry around center pixel (32, 32)
    assert torch.allclose(fb_odd.color[32, :32], fb_odd.color[32, 33:].flip(0), atol=1e-5)
    assert torch.allclose(fb_odd.color[:32, 32], fb_odd.color[33:, 32].flip(0), atol=1e-5)

    # Even resolution (64x64): screen center (32.0, 32.0) sits equally between pixels 31 and 32
    proj_even = project_gaussians(cloud, cam, width=64, height=64)
    assert torch.allclose(proj_even.means2d[0], torch.tensor([32.0, 32.0]), atol=1e-5)
    fb_even = pipe(gfx.Framebuffer.create(64, 64, clear_color=(0.0, 0.0, 0.0, 1.0), device="cpu"), cloud, cam)
    c00 = fb_even.color[31, 31, :3]
    c01 = fb_even.color[31, 32, :3]
    c10 = fb_even.color[32, 31, :3]
    c11 = fb_even.color[32, 32, :3]
    assert torch.allclose(c00, c01, atol=1e-5)
    assert torch.allclose(c00, c10, atol=1e-5)
    assert torch.allclose(c00, c11, atol=1e-5)
    assert float(c00[0]) > 0.75


def test_front_to_back_depth_ordering() -> None:
    """Near opaque red Gaussian in front of far blue Gaussian renders red; reversing Z renders blue."""
    cam = gfx.Camera.create(eye=(0.0, 0.0, 4.0), target=(0.0, 0.0, 0.0), aspect=1.0, device="cpu")
    pipe = SplatPipeline(tile_size=16, slab_size=1)

    cloud_red_front = GaussianCloud(
        means3d=torch.tensor([[0.0, 0.0, -0.8], [0.0, 0.0, 0.8]]),
        log_scales=torch.log(torch.tensor([[0.45, 0.45, 0.45], [0.45, 0.45, 0.45]])),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        logit_opacities=torch.tensor([[14.0], [14.0]]),
        colors=torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
    )
    fb1 = pipe(gfx.Framebuffer.create(65, 65, clear_color=(0.0, 0.0, 0.0, 1.0), device="cpu"), cloud_red_front, cam)
    assert torch.allclose(fb1.color[32, 32, :3], torch.tensor([1.0, 0.0, 0.0]), atol=1e-3)

    cloud_blue_front = GaussianCloud(
        means3d=torch.tensor([[0.0, 0.0, 0.8], [0.0, 0.0, -0.8]]),
        log_scales=torch.log(torch.tensor([[0.45, 0.45, 0.45], [0.45, 0.45, 0.45]])),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        logit_opacities=torch.tensor([[14.0], [14.0]]),
        colors=torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
    )
    fb2 = pipe(gfx.Framebuffer.create(65, 65, clear_color=(0.0, 0.0, 0.0, 1.0), device="cpu"), cloud_blue_front, cam)
    assert torch.allclose(fb2.color[32, 32, :3], torch.tensor([0.0, 0.0, 1.0]), atol=1e-3)


def test_hybrid_mesh_and_splat_depth_occlusion() -> None:
    """Rasterized Mesh.cube in Framebuffer occludes splats behind it while front splats blend over it."""
    cam = gfx.Camera.create(eye=(0.0, 0.0, 4.0), target=(0.0, 0.0, 0.0), aspect=1.0, device="cpu")
    cube = gfx.Mesh.cube(size=1.2, device="cpu")
    raster_pipe = gfx.RasterPipeline(shader=gfx.UnlitShader(), mode="hard")
    splat_pipe = SplatPipeline(tile_size=16, depth_test=True, depth_write=False)

    fb_base = gfx.Framebuffer.create(65, 65, clear_color=(0.0, 0.0, 0.0, 1.0), device="cpu")
    fb_cube = raster_pipe(fb_base, mesh=cube, mvp=cam.mvp(), base_color=(0.0, 1.0, 0.0))
    assert torch.allclose(fb_cube.color[32, 32, :3], torch.tensor([0.0, 1.0, 0.0]), atol=1e-4)

    behind_cloud = GaussianCloud(
        means3d=torch.tensor([[0.0, 0.0, -1.3]]),
        log_scales=torch.log(torch.tensor([[0.45, 0.45, 0.45]])),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        logit_opacities=torch.tensor([[12.0]]),
        colors=torch.tensor([[0.0, 0.0, 1.0]]),
    )
    fb_behind = splat_pipe(fb_cube, behind_cloud, cam)
    assert torch.allclose(fb_behind.color[32, 32, :3], torch.tensor([0.0, 1.0, 0.0]), atol=1e-4)

    both_cloud = GaussianCloud(
        means3d=torch.tensor([[0.0, 0.0, -1.3], [0.0, 0.0, 1.3]]),
        log_scales=torch.log(torch.tensor([[0.45, 0.45, 0.45], [0.45, 0.45, 0.45]])),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        logit_opacities=torch.tensor([[12.0], [0.0]]),
        colors=torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
    )
    fb_hybrid = splat_pipe(fb_cube, both_cloud, cam)
    center_rgb = fb_hybrid.color[32, 32, :3]
    assert torch.allclose(center_rgb, torch.tensor([0.5, 0.5, 0.0]), atol=1e-3)

    splat_dw = SplatPipeline(tile_size=16, depth_test=True, depth_write=True, depth_alpha_threshold=0.5)
    front_opaque = GaussianCloud(
        means3d=torch.tensor([[0.0, 0.0, 1.3]]),
        log_scales=torch.log(torch.tensor([[0.5, 0.5, 0.5]])),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        logit_opacities=torch.tensor([[12.0]]),
        colors=torch.tensor([[1.0, 0.0, 0.0]]),
    )
    fb_first = splat_dw(fb_base, front_opaque, cam)
    fb_then_cube = raster_pipe(fb_first, mesh=cube, mvp=cam.mvp(), base_color=(0.0, 1.0, 0.0))
    assert torch.allclose(fb_then_cube.color[32, 32, :3], torch.tensor([1.0, 0.0, 0.0]), atol=1e-3)


def test_end_to_end_autograd_and_adam_convergence() -> None:
    """Verify non-zero finite gradients on all 5 parameter tensors and MSE reduction under Adam."""
    torch.manual_seed(123)
    cam = gfx.Camera.create(eye=(0.0, 0.0, 3.5), target=(0.0, 0.0, 0.0), aspect=1.0, device="cpu")
    pipe = SplatPipeline(tile_size=16)

    angle = 0.55
    q_rot = torch.tensor([[math.cos(angle * 0.5), 0.0, 0.0, math.sin(angle * 0.5)]])
    target_cloud = GaussianCloud(
        means3d=torch.tensor([[0.18, -0.14, 0.0], [-0.22, 0.16, -0.15]]),
        log_scales=torch.log(torch.tensor([[0.32, 0.14, 0.20], [0.16, 0.28, 0.18]])),
        quats=torch.cat([q_rot, torch.tensor([[0.92, 0.22, -0.18, 0.26]])], dim=0),
        logit_opacities=torch.tensor([[1.6], [1.4]]),
        colors=torch.tensor([[0.95, 0.30, 0.20], [0.20, 0.75, 0.95]]),
        trainable=False,
    )
    bg_clear = (0.04, 0.05, 0.08, 1.0)
    target_img = pipe(
        gfx.Framebuffer.create(48, 48, clear_color=bg_clear, device="cpu"),
        target_cloud,
        cam,
    ).color[..., :3].detach()

    sh_init = torch.zeros((2, 4, 3), dtype=torch.float32)
    sh_init[:, 0, :] = torch.tensor([[0.50, 0.50, 0.50], [0.45, 0.45, 0.55]])
    sh_init[:, 1:, :] = 0.05
    pred_cloud = GaussianCloud(
        means3d=torch.tensor([[0.05, -0.04, 0.08], [-0.08, 0.05, 0.02]]),
        log_scales=torch.log(torch.tensor([[0.25, 0.19, 0.21], [0.19, 0.24, 0.20]])),
        quats=torch.tensor([[1.0, 0.05, 0.02, -0.08], [1.0, -0.03, 0.04, 0.09]]),
        logit_opacities=torch.tensor([[0.4], [0.3]]),
        colors=sh_init,
        trainable=True,
    )

    opt = torch.optim.Adam(pred_cloud.parameters(), lr=0.06)
    initial_loss: float | None = None
    final_loss = 0.0

    for step in range(18):
        opt.zero_grad()
        fb_pred = pipe(gfx.Framebuffer.create(48, 48, clear_color=bg_clear, device="cpu"), pred_cloud, cam)
        loss = F.mse_loss(fb_pred.color[..., :3], target_img)
        loss.backward()

        if step == 0:
            initial_loss = float(loss.item())
            for attr_name in ("means3d", "log_scales", "quats", "logit_opacities", "colors"):
                param = getattr(pred_cloud, attr_name)
                assert isinstance(param, torch.nn.Parameter)
                assert param.grad is not None, f"Missing gradient on {attr_name}"
                assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {attr_name}"
                assert float(param.grad.abs().sum().item()) > 1e-6, f"Zero gradient on {attr_name}"

        opt.step()
        final_loss = float(loss.item())

    assert initial_loss is not None
    assert final_loss < initial_loss * 0.35, f"Expected strong MSE drop, got {initial_loss:.5f} -> {final_loss:.5f}"


def test_procedural_constructors() -> None:
    """Verify from_mesh, nebula_spiral, and random_cloud procedural generators across SH degrees."""
    torus = gfx.Mesh.torus(major_r=1.0, minor_r=0.3, major_segments=16, minor_segments=12, device="cpu")
    tex = gfx.Texture2D.uv_grid(64, 64, cells=4, device="cpu")

    c_mesh = GaussianCloud.from_mesh(torus, num_points=300, albedo_tex=tex, device="cpu")
    assert c_mesh.num_points == 300
    assert c_mesh.means3d.shape == (300, 3)

    c_area = GaussianCloud.from_mesh(torus, samples_per_area=20.0, sh_degree=2, device="cpu")
    assert c_area.num_points > 50
    assert c_area.colors.shape == (c_area.num_points, 9, 3)
    assert c_area.sh_degree == 2

    c_neb = GaussianCloud.nebula_spiral(num_points=400, sh_degree=3, device="cpu")
    assert c_neb.num_points == 400
    assert c_neb.colors.shape == (400, 16, 3)
    assert c_neb.sh_degree == 3

    c_rnd = GaussianCloud.random_cloud(num_points=128, trainable=True, device="cpu")
    assert c_rnd.num_points == 128
    assert c_rnd.trainable is True


def test_ewa_jacobian_orientation_and_tile_invariance() -> None:
    """Verify Y-down screen EWA Jacobian orientation and invariance across tile sizes."""
    cam = gfx.Camera.create(eye=(0.0, 0.0, 4.0), target=(0.0, 0.0, 0.0), aspect=1.0, device="cpu")
    ang = math.pi * 0.25
    q = torch.tensor([[math.cos(ang * 0.5), 0.0, 0.0, math.sin(ang * 0.5)]])
    cloud = GaussianCloud(
        means3d=torch.tensor([[0.0, 0.0, 0.0]]),
        log_scales=torch.log(torch.tensor([[0.55, 0.09, 0.09]])),
        quats=q,
        logit_opacities=torch.tensor([[3.0]]),
        colors=torch.tensor([[1.0, 1.0, 1.0]]),
    )
    fb8 = SplatPipeline(tile_size=8)(
        gfx.Framebuffer.create(65, 65, clear_color=(0.0, 0.0, 0.0, 1.0), device="cpu"), cloud, cam
    )
    fb16 = SplatPipeline(tile_size=16)(
        gfx.Framebuffer.create(65, 65, clear_color=(0.0, 0.0, 0.0, 1.0), device="cpu"), cloud, cam
    )
    assert torch.allclose(fb8.color, fb16.color, atol=1e-5)
    assert float(fb16.color[26, 38, 0]) > float(fb16.color[26, 26, 0]) + 0.35


def _run_corotated_sh_invariance_suite(dev: torch.device, use_metal: bool = False) -> None:
    """Verify 90-degree co-rotation of (model + camera) preserves rendered SH colors (< 1e-4) for degrees 1..3."""
    from torchgfx.metal_kernels import metal_enabled

    gen = torch.Generator(device="cpu").manual_seed(77)
    n = 24
    means = (torch.rand((n, 3), generator=gen) * 1.2 - 0.6).to(dev)
    log_scales = torch.log((0.06 + 0.08 * torch.rand((n, 3), generator=gen)).to(dev))
    quats = gfx.normalize(torch.randn((n, 4), generator=gen).to(dev))
    logit_opac = (0.2 + 1.2 * torch.rand((n, 1), generator=gen)).to(dev)

    # Non-trivial initial model transform (arbitrary rotation + uniform scale + translation)
    model_0 = (
        gfx.translate((0.15, -0.10, 0.08), device=dev)
        @ gfx.rotate_axis_angle((0.35, 0.80, -0.45), 0.63, device=dev)
        @ gfx.scale((1.15, 1.15, 1.15), device=dev)
    )
    rot_90 = gfx.rotate_axis_angle((0.0, 1.0, 0.0), math.pi * 0.5, device=dev)
    model_1 = rot_90 @ model_0

    cam_0 = gfx.Camera.create(
        eye=(1.8, 1.1, 3.4),
        target=(0.15, -0.10, 0.08),
        up=(0.0, 1.0, 0.0),
        fov_deg=48.0,
        aspect=1.0,
        device=dev,
    )
    eye_1 = gfx.transform_points(cam_0.eye.unsqueeze(0), rot_90)[0]
    targ_1 = gfx.transform_points(cam_0.target.unsqueeze(0), rot_90)[0]
    up_1 = gfx.transform_directions(cam_0.up.unsqueeze(0), rot_90)[0]
    cam_1 = gfx.Camera.create(
        eye=(float(eye_1[0]), float(eye_1[1]), float(eye_1[2])),
        target=(float(targ_1[0]), float(targ_1[1]), float(targ_1[2])),
        up=(float(up_1[0]), float(up_1[1]), float(up_1[2])),
        fov_deg=48.0,
        aspect=1.0,
        device=dev,
    )

    pipe = SplatPipeline(tile_size=16)
    for deg, k_bases in ((1, 4), (2, 9), (3, 16)):
        sh = torch.zeros((n, k_bases, 3), dtype=torch.float32)
        sh[:, 0, :] = 0.55 + 0.25 * torch.rand((n, 3), generator=gen)
        sh[:, 1:, :] = (torch.rand((n, k_bases - 1, 3), generator=gen) * 2.0 - 1.0) * 0.16
        cloud = GaussianCloud(
            means3d=means,
            log_scales=log_scales,
            quats=quats,
            logit_opacities=logit_opac,
            colors=sh.to(dev),
            trainable=False,
        )
        assert cloud.sh_degree == deg

        fb_empty = gfx.Framebuffer.create(64, 64, clear_color=(0.02, 0.03, 0.05, 1.0), device=dev)
        with metal_enabled(use_metal):
            out_0 = pipe(fb_empty, cloud, cam_0, model=model_0)
            out_1 = pipe(fb_empty, cloud, cam_1, model=model_1)

        max_diff = float((out_0.color - out_1.color).abs().max().item())
        assert max_diff < 1e-4, f"SH degree {deg} (metal={use_metal}) co-rotation diff {max_diff:.6f} >= 1e-4"


def test_corotated_local_frame_sh_degrees_1_to_3_and_relu_clamp() -> None:
    """90-deg co-rotated model+camera is invariant across SH degrees 1..3, and negative SH gets zero grad."""
    _run_corotated_sh_invariance_suite(torch.device("cpu"), use_metal=False)

    # Verify negative raw SH values clamp to 0.0 with exact 0.0 gradient (preventing -inf SH drift)
    sh_neg = torch.zeros((1, 4, 3), dtype=torch.float32)
    sh_neg[0, 0, :] = torch.tensor([-0.5, 0.4, -0.2])  # R and B negative, G positive
    cloud = GaussianCloud(
        means3d=torch.tensor([[0.0, 0.0, 0.0]]),
        log_scales=torch.log(torch.tensor([[0.25, 0.25, 0.25]])),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        logit_opacities=torch.tensor([[2.0]]),
        colors=sh_neg,
        trainable=True,
    )
    cam = gfx.Camera.create(eye=(0.0, 0.0, 3.0), target=(0.0, 0.0, 0.0), aspect=1.0, device="cpu")
    rgb_eval = cloud.evaluate_colors(camera_pos=cam.eye)
    assert float(rgb_eval[0, 0].item()) == 0.0
    assert float(rgb_eval[0, 1].item()) > 0.35
    assert float(rgb_eval[0, 2].item()) == 0.0

    rgb_eval.sum().backward()
    assert cloud.colors.grad is not None
    assert float(cloud.colors.grad[0, :, 0].abs().sum().item()) == 0.0
    assert float(cloud.colors.grad[0, 0, 1].item()) == 1.0
    assert float(cloud.colors.grad[0, :, 2].abs().sum().item()) == 0.0


def test_orthographic_and_perspective_ewa_jacobian_matches_autograd() -> None:
    """Verify EWA Jacobian matches torch.autograd.functional.jacobian for both Perspective and OrthographicCamera."""
    width, height = 80, 64
    aspect = width / float(height)

    persp_cam = gfx.Camera.create(
        eye=(0.4, -0.3, 4.2),
        target=(0.0, 0.0, 0.0),
        fov_deg=52.0,
        aspect=aspect,
        near=0.2,
        far=25.0,
        device="cpu",
    )
    ortho_cam = OrthographicCamera(
        eye=torch.tensor([0.4, -0.3, 4.2], dtype=torch.float32),
        target=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),
        up=torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32),
        fov_y=math.radians(52.0),
        aspect=aspect,
        near=0.2,
        far=25.0,
        ortho_extent=2.4,
    )

    test_view_pts = torch.tensor(
        [
            [0.0, 0.0, -3.5],
            [0.45, -0.35, -2.2],
            [-0.60, 0.50, -5.8],
        ],
        dtype=torch.float32,
    )

    for cam in (persp_cam, ortho_cam):
        p_mat = cam.proj
        is_ortho = hasattr(cam, "ortho_extent")

        def _view_to_screen(v_pt: torch.Tensor) -> torch.Tensor:
            clip = gfx.transform_homogeneous(v_pt.unsqueeze(0), p_mat)[0]
            ndc = clip[:3] if is_ortho else (clip[:3] / clip[3])
            sx = (ndc[0] + 1.0) * (0.5 * width)
            sy = (1.0 - ndc[1]) * (0.5 * height)
            return torch.stack([sx, sy])

        jac_ewa = compute_ewa_jacobian(test_view_pts, cam, width, height)
        for idx in range(test_view_pts.shape[0]):
            jac_auto = torch.autograd.functional.jacobian(_view_to_screen, test_view_pts[idx])
            assert torch.allclose(jac_ewa[idx], jac_auto, atol=1e-5), (
                f"Jacobian mismatch for {type(cam).__name__}: {jac_ewa[idx]} vs {jac_auto}"
            )

        # Also verify full project_gaussians 2D covariance Sigma_2d == (J @ W) @ Sigma_3d @ (J @ W)^T
        model = gfx.rotate_axis_angle((0.3, 1.0, -0.2), 0.48, device="cpu")
        cloud = GaussianCloud(
            means3d=torch.tensor([[0.25, -0.18, 0.30]]),
            log_scales=torch.log(torch.tensor([[0.28, 0.14, 0.21]])),
            quats=gfx.normalize(torch.tensor([[0.88, 0.21, -0.30, 0.30]])),
            logit_opacities=torch.tensor([[2.0]]),
            colors=torch.tensor([[0.8, 0.5, 0.3]]),
        )
        proj = project_gaussians(cloud, cam, width, height, model=model, low_pass_eps=0.0)
        v_mat = cam.view

        def _local_to_screen(p_loc: torch.Tensor) -> torch.Tensor:
            p_v = gfx.transform_points(p_loc.unsqueeze(0), v_mat @ model)[0]
            return _view_to_screen(p_v)

        jw_auto = torch.autograd.functional.jacobian(_local_to_screen, cloud.means3d[0])
        sigma_3d = cloud.covariances3d()[0]
        expected_cov2d = jw_auto @ sigma_3d @ jw_auto.T
        assert torch.allclose(proj.cov2d[0], expected_cov2d, atol=1e-4)

    # Verify orthographic depth-independence of 2D splat size
    near_far_ortho = GaussianCloud(
        means3d=torch.tensor([[0.0, 0.0, 1.2], [0.0, 0.0, -2.5]]),
        log_scales=torch.log(torch.tensor([[0.25, 0.15, 0.20], [0.25, 0.15, 0.20]])),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        logit_opacities=torch.tensor([[1.5], [1.5]]),
        colors=torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    )
    ortho_front = OrthographicCamera(
        eye=torch.tensor([0.0, 0.0, 4.0], dtype=torch.float32),
        target=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),
        up=torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32),
        fov_y=0.8,
        aspect=1.0,
        near=0.1,
        far=20.0,
        ortho_extent=2.0,
    )
    proj_nf = project_gaussians(near_far_ortho, ortho_front, 64, 64)
    assert torch.allclose(proj_nf.cov2d[0], proj_nf.cov2d[1], atol=1e-6)


def test_concat_and_from_mesh_detach_and_non_mutating_texture() -> None:
    """Verify concat(trainable=False) & from_mesh detach buffers and never mutate albedo_tex in-place."""
    c1 = GaussianCloud.random_cloud(num_points=12, sh_degree=0, trainable=True, seed=1, device="cpu")
    c2 = GaussianCloud.random_cloud(num_points=8, sh_degree=2, trainable=True, seed=2, device="cpu")

    merged = GaussianCloud.concat([c1, c2], trainable=False)
    assert merged.trainable is False
    assert merged.num_points == 20
    assert merged.colors.shape == (20, 9, 3)
    for attr_name in ("means3d", "log_scales", "quats", "logit_opacities", "colors"):
        buf = getattr(merged, attr_name)
        assert not buf.requires_grad, f"{attr_name} retained requires_grad=True on trainable=False concat"
        assert buf.grad_fn is None, f"{attr_name} retained grad_fn on trainable=False concat"

    saved_m0 = merged.means3d[0].clone()
    c1.means3d.data[0] += 10.0
    assert torch.allclose(merged.means3d[0], saved_m0)

    # Mesh with differentiable vertices + trainable Texture2D passed to from_mesh(trainable=False)
    base_mesh = gfx.Mesh.cube(size=1.0, device="cpu")
    diff_verts = (base_mesh.vertices.clone().requires_grad_(True)) * 1.5
    diff_mesh = gfx.Mesh(
        vertices=diff_verts,
        faces=base_mesh.faces,
        normals=base_mesh.normals,
        uvs=base_mesh.uvs,
    )
    tex_cpu = gfx.Texture2D.checkerboard(32, 32, trainable=True, device="cpu")
    orig_tex_ptr = tex_cpu.data.data_ptr()

    sampled_cloud = GaussianCloud.from_mesh(
        diff_mesh,
        num_points=64,
        albedo_tex=tex_cpu,
        trainable=False,
        device="cpu",
    )
    assert tex_cpu.data.device.type == "cpu"
    assert tex_cpu.data.data_ptr() == orig_tex_ptr
    for attr_name in ("means3d", "log_scales", "quats", "logit_opacities", "colors"):
        buf = getattr(sampled_cloud, attr_name)
        assert not buf.requires_grad
        assert buf.grad_fn is None

    if torch.backends.mps.is_available():
        sampled_mps = GaussianCloud.from_mesh(
            diff_mesh,
            num_points=64,
            albedo_tex=tex_cpu,
            trainable=False,
            device="mps",
        )
        assert sampled_mps.device.type == "mps"
        # Caller's CPU Texture2D module must remain untouched on CPU!
        assert tex_cpu.data.device.type == "cpu"
        assert tex_cpu.data.data_ptr() == orig_tex_ptr


def test_render_depth_differentiable_gradients() -> None:
    """Verify render_depth=True flows non-zero finite .backward() gradients wrt means3d, scales, and opacities."""
    cam = gfx.Camera.create(eye=(0.0, 0.0, 3.5), target=(0.0, 0.0, 0.0), aspect=1.0, near=0.2, far=10.0, device="cpu")
    cloud = GaussianCloud(
        means3d=torch.tensor([[0.12, -0.08, 0.35], [-0.15, 0.10, -0.40]]),
        log_scales=torch.log(torch.tensor([[0.32, 0.28, 0.25], [0.30, 0.34, 0.22]])),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.96, 0.15, -0.15, 0.18]]),
        logit_opacities=torch.tensor([[1.4], [1.2]]),
        colors=torch.tensor([[0.8, 0.2, 0.2], [0.2, 0.6, 0.9]]),
        trainable=True,
    )
    pipe = SplatPipeline(tile_size=16, render_depth=True)
    fb_in = gfx.Framebuffer.create(48, 48, clear_color=(0.0, 0.0, 0.0, 1.0), device="cpu")
    fb_out = pipe(fb_in, cloud, cam)

    assert fb_out.depth.requires_grad
    assert float(fb_out.depth.min().item()) < 0.99

    target_depth = torch.full_like(fb_out.depth, 0.30)
    depth_loss = F.mse_loss(fb_out.depth, target_depth)
    depth_loss.backward()

    assert cloud.means3d.grad is not None
    assert torch.isfinite(cloud.means3d.grad).all()
    # Both XY (spatial footprint shift) and Z (z_ndc shift) must receive non-zero gradients from depth alone!
    assert float(cloud.means3d.grad[:, :2].abs().sum().item()) > 1e-5
    assert float(cloud.means3d.grad[:, 2].abs().sum().item()) > 1e-5
    assert cloud.log_scales.grad is not None and float(cloud.log_scales.grad.abs().sum().item()) > 1e-5
    assert cloud.logit_opacities.grad is not None and float(cloud.logit_opacities.grad.abs().sum().item()) > 1e-5


def test_ply_save_and_load_exact_roundtrip(tmp_path: Path) -> None:
    """Verify binary little-endian 3DGS .ply save_ply -> load_ply round-trip across SH degrees 0, 2, and 3."""
    cam = gfx.Camera.create(eye=(1.4, 0.9, 3.2), target=(0.0, 0.0, 0.0), aspect=1.0, device="cpu")
    pipe = SplatPipeline(tile_size=16)

    for deg in (0, 2, 3):
        orig = GaussianCloud.nebula_spiral(num_points=96, sh_degree=deg, trainable=False, seed=10 + deg, device="cpu")
        if deg >= 2:
            # Populate non-zero higher-order SH bands as well
            gen = torch.Generator(device="cpu").manual_seed(50 + deg)
            orig.colors[:, 1:, :] = (torch.rand(orig.colors[:, 1:, :].shape, generator=gen) * 2.0 - 1.0) * 0.25

        ply_file = tmp_path / f"cloud_deg{deg}.ply"
        orig.save_ply(ply_file)
        assert ply_file.exists() and ply_file.stat().st_size > 200

        loaded = GaussianCloud.load_ply(ply_file, trainable=False, device="cpu")
        assert loaded.num_points == orig.num_points
        assert loaded.sh_degree == orig.sh_degree
        assert loaded.colors.shape == orig.colors.shape
        assert torch.allclose(loaded.means3d, orig.means3d, atol=1e-6)
        assert torch.allclose(loaded.log_scales, orig.log_scales, atol=1e-6)
        assert torch.allclose(loaded.quats, orig.quats, atol=1e-6)
        assert torch.allclose(loaded.logit_opacities, orig.logit_opacities, atol=1e-6)
        assert torch.allclose(loaded.colors, orig.colors, atol=1e-5)

        fb0 = pipe(gfx.Framebuffer.create(48, 48, device="cpu"), orig, cam)
        fb1 = pipe(gfx.Framebuffer.create(48, 48, device="cpu"), loaded, cam)
        assert torch.allclose(fb0.color, fb1.color, atol=1e-5)


def test_gaussian_trainer_densify_clone_split_prune_and_convergence() -> None:
    """Verify GaussianTrainer accumulates 2D grads, clones small splats, splits large splats, prunes dead splats, and lowers loss."""
    torch.manual_seed(314)
    pipe = SplatPipeline(tile_size=16, depth_test=False)
    cams = [
        gfx.Camera.create(eye=(0.0, 0.0, 3.6), target=(0.0, 0.0, 0.0), aspect=1.0, device="cpu"),
        gfx.Camera.create(eye=(2.2, 0.8, 2.8), target=(0.0, 0.0, 0.0), aspect=1.0, device="cpu"),
        gfx.Camera.create(eye=(-2.0, -0.6, 2.9), target=(0.0, 0.0, 0.0), aspect=1.0, device="cpu"),
    ]

    # Multi-cluster target cloud
    gt_cloud = GaussianCloud(
        means3d=torch.tensor(
            [
                [-0.42, 0.30, 0.05],
                [-0.26, 0.36, -0.04],
                [0.38, -0.28, 0.06],
                [0.52, -0.18, -0.05],
            ]
        ),
        log_scales=torch.log(torch.tensor([[0.12, 0.10, 0.11]] * 4)),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 4),
        logit_opacities=torch.tensor([[2.2]] * 4),
        colors=torch.tensor(
            [
                [0.95, 0.25, 0.20],
                [0.90, 0.40, 0.15],
                [0.15, 0.80, 0.95],
                [0.25, 0.65, 0.95],
            ]
        ),
    )
    bg = (0.03, 0.04, 0.06, 1.0)
    targets = [
        pipe(gfx.Framebuffer.create(48, 48, clear_color=bg, device="cpu"), gt_cloud, c).color[..., :3].detach()
        for c in cams
    ]

    # Initialize trainable cloud with:
    # - 2 small under-reconstructed splats near left cluster (scale=0.05 <= max_scale=0.12 -> should CLONE)
    # - 2 large over-reconstructed splats near right cluster (scale=0.24 > max_scale=0.12 -> should SPLIT)
    # - 2 dead transparent splats (opacity ~ 0.001 < min_opacity=0.01 -> should PRUNE)
    init_cloud = GaussianCloud(
        means3d=torch.tensor(
            [
                [-0.34, 0.25, 0.0],
                [-0.30, 0.40, 0.0],
                [0.45, -0.23, 0.0],
                [0.40, -0.15, 0.02],
                [0.85, 0.85, -0.5],
                [-0.85, -0.85, 0.4],
            ]
        ),
        log_scales=torch.log(
            torch.tensor(
                [
                    [0.055, 0.055, 0.055],
                    [0.060, 0.050, 0.055],
                    [0.240, 0.220, 0.230],
                    [0.230, 0.250, 0.210],
                    [0.080, 0.080, 0.080],
                    [0.080, 0.080, 0.080],
                ]
            )
        ),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 6),
        logit_opacities=torch.tensor([[0.9], [0.9], [0.9], [0.9], [-7.0], [-7.5]]),
        colors=torch.tensor(
            [
                [0.65, 0.35, 0.30],
                [0.65, 0.35, 0.30],
                [0.30, 0.55, 0.70],
                [0.30, 0.55, 0.70],
                [0.50, 0.50, 0.50],
                [0.50, 0.50, 0.50],
            ]
        ),
        trainable=True,
    )
    trainer = GaussianTrainer(
        init_cloud,
        lr_means=0.03,
        lr_colors=0.04,
        lr_opacities=0.08,
        lr_scales=0.025,
        lr_quats=0.015,
    )

    def _eval_loss() -> torch.Tensor:
        total = torch.zeros((), dtype=torch.float32)
        for cam_i, targ_i in zip(cams, targets):
            fb_i = pipe(gfx.Framebuffer.create(48, 48, clear_color=bg, device="cpu"), init_cloud, cam_i)
            total = total + F.mse_loss(fb_i.color[..., :3], targ_i) / len(cams)
        return total

    with torch.no_grad():
        loss_start = float(_eval_loss().item())

    densify_stats: dict[str, int] | None = None
    for step in range(28):
        trainer.zero_grad()
        loss = _eval_loss()
        loss.backward()
        if step == 5:
            avg_g = trainer.average_grad_norms()
            assert float(avg_g[:4].max().item()) > 2e-4
        trainer.step()

        if step == 8:
            densify_stats = trainer.densify_and_prune(
                grad_threshold=1.5e-4,
                max_scale=0.12,
                min_opacity=0.01,
                n_split=2,
            )

    assert densify_stats is not None
    assert densify_stats["cloned"] >= 1, f"Expected cloned >= 1, got {densify_stats}"
    assert densify_stats["split"] >= 1, f"Expected split >= 1, got {densify_stats}"
    assert densify_stats["pruned"] >= 2, f"Expected pruned >= 2 dead splats, got {densify_stats}"
    # 6 initial - 2 pruned + cloned (>=1) + net split (>=1) >= 6 active Gaussians
    assert init_cloud.num_points == densify_stats["num_points"]
    assert init_cloud.num_points > 4

    with torch.no_grad():
        loss_end = float(_eval_loss().item())
    assert loss_end < loss_start * 0.55, f"Expected multi-view loss drop, got {loss_start:.5f} -> {loss_end:.5f}"

    # Verify reset_opacity clamps all opacities <= max_opacity while preserving trainability
    trainer.reset_opacity(max_opacity=0.04)
    assert float(init_cloud.opacities.max().item()) <= 0.04 + 1e-5
    trainer.zero_grad()
    _eval_loss().backward()
    trainer.step()


def test_mps_splat_forward_and_backward_if_available() -> None:
    """When Metal MPS is available, verify forward + backward match CPU reference closely."""
    if not torch.backends.mps.is_available():
        return
    cloud_cpu = GaussianCloud.random_cloud(num_points=64, trainable=True, seed=9, device="cpu")
    cloud_mps = GaussianCloud(
        means3d=cloud_cpu.means3d.detach().to("mps"),
        log_scales=cloud_cpu.log_scales.detach().to("mps"),
        quats=cloud_cpu.quats.detach().to("mps"),
        logit_opacities=cloud_cpu.logit_opacities.detach().to("mps"),
        colors=cloud_cpu.colors.detach().to("mps"),
        trainable=True,
    )
    cam_cpu = gfx.Camera.create(eye=(0.0, 0.5, 3.6), target=(0.0, 0.0, 0.0), aspect=1.0, device="cpu")
    cam_mps = gfx.Camera.create(eye=(0.0, 0.5, 3.6), target=(0.0, 0.0, 0.0), aspect=1.0, device="mps")

    pipe = SplatPipeline(tile_size=16)
    out_cpu = pipe(gfx.Framebuffer.create(64, 64, device="cpu"), cloud_cpu, cam_cpu)
    out_mps = pipe(gfx.Framebuffer.create(64, 64, device="mps"), cloud_mps, cam_mps)
    assert torch.allclose(out_cpu.color, out_mps.color.cpu(), atol=1e-3)

    out_mps.color[..., :3].mean().backward()
    for attr_name in ("means3d", "log_scales", "quats", "logit_opacities", "colors"):
        grad = getattr(cloud_mps, attr_name).grad
        assert grad is not None, f"Missing MPS gradient on {attr_name}"
        assert torch.isfinite(grad).all(), f"Non-finite MPS gradient on {attr_name}"
        assert float(grad.abs().sum().item()) > 1e-6


def test_mps_metal_vs_pytorch_splat_parity_if_available() -> None:
    """Verify 3-stage prefix-sum Metal EWA pipeline matches pure-PyTorch SplatPipeline on MPS."""
    if not torch.backends.mps.is_available():
        return

    from torchgfx.metal_kernels import metal_enabled

    dev = torch.device("mps")
    cam = gfx.Camera.create(eye=(0.0, 0.0, 4.0), target=(0.0, 0.0, 0.0), fov_deg=50.0, aspect=1.0, device=dev)

    # 1. Center projection & symmetry parity
    single = GaussianCloud(
        means3d=torch.tensor([[0.0, 0.0, 0.0]], device=dev),
        log_scales=torch.log(torch.tensor([[0.22, 0.22, 0.22]], device=dev)),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev),
        logit_opacities=torch.tensor([[2.5]], device=dev),
        colors=torch.tensor([[0.9, 0.6, 0.3]], device=dev),
    )
    pipe = SplatPipeline(tile_size=16)
    fb_empty = gfx.Framebuffer.create(65, 65, clear_color=(0.0, 0.0, 0.0, 1.0), device=dev)
    with metal_enabled(True):
        out_m = pipe(fb_empty, single, cam)
    with metal_enabled(False):
        out_p = pipe(fb_empty, single, cam)
    assert torch.allclose(out_m.color, out_p.color, atol=1e-4)

    # 2. Front-to-back color ordering + render_depth=True parity
    ordered = GaussianCloud(
        means3d=torch.tensor([[0.0, 0.0, -0.8], [0.0, 0.0, 0.8]], device=dev),
        log_scales=torch.log(torch.tensor([[0.45, 0.45, 0.45], [0.45, 0.45, 0.45]], device=dev)),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], device=dev),
        logit_opacities=torch.tensor([[14.0], [14.0]], device=dev),
        colors=torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], device=dev),
    )
    with metal_enabled(True):
        ord_m = pipe(fb_empty, ordered, cam, render_depth=True)
    with metal_enabled(False):
        ord_p = pipe(fb_empty, ordered, cam, render_depth=True)
    assert torch.allclose(ord_m.color, ord_p.color, atol=1e-4)
    assert torch.allclose(ord_m.depth, ord_p.depth, atol=1e-4)
    assert torch.allclose(ord_m.color[32, 32, :3].cpu(), torch.tensor([1.0, 0.0, 0.0]), atol=1e-3)

    # 3. Hybrid mesh fb.depth occlusion + depth_write=True parity
    cube = gfx.Mesh.cube(size=1.2, device=dev)
    raster_pipe = gfx.RasterPipeline(shader=gfx.UnlitShader(), mode="hard")
    fb_cube = raster_pipe(fb_empty, mesh=cube, mvp=cam.mvp(), base_color=(0.0, 1.0, 0.0))

    both_cloud = GaussianCloud(
        means3d=torch.tensor([[0.0, 0.0, -1.3], [0.0, 0.0, 1.3]], device=dev),
        log_scales=torch.log(torch.tensor([[0.45, 0.45, 0.45], [0.45, 0.45, 0.45]], device=dev)),
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], device=dev),
        logit_opacities=torch.tensor([[12.0], [0.0]], device=dev),
        colors=torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], device=dev),
    )
    pipe_dw = SplatPipeline(tile_size=16, depth_test=True, depth_write=True, depth_alpha_threshold=0.45)
    with metal_enabled(True):
        hyb_m = pipe_dw(fb_cube, both_cloud, cam)
    with metal_enabled(False):
        hyb_p = pipe_dw(fb_cube, both_cloud, cam)
    assert torch.allclose(hyb_m.color, hyb_p.color, atol=1e-4)
    assert torch.allclose(hyb_m.depth, hyb_p.depth, atol=1e-4)

    # 4. Full 2,500-splat degree-3 SH spiral galaxy + model transform + non-multiple-of-16 resolution parity
    nebula = GaussianCloud.nebula_spiral(num_points=2500, sh_degree=3, trainable=False, seed=42, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(99)
    nebula.colors[:, 4:, :] = (torch.rand((2500, 12, 3), generator=gen) * 2.0 - 1.0).to(dev) * 0.15
    cam_oblique = gfx.Camera.create(
        eye=(2.6, 1.4, 3.2),
        target=(0.0, 0.0, 0.0),
        fov_deg=48.0,
        aspect=130.0 / 85.0,
        device=dev,
    )
    model_rot = gfx.rotate_axis_angle((0.2, 1.0, -0.3), 0.75, device=dev)
    fb_neb = gfx.Framebuffer.create(130, 85, clear_color=(0.03, 0.04, 0.08, 1.0), device=dev)
    with metal_enabled(True):
        neb_m = pipe(fb_neb, nebula, cam_oblique, model=model_rot)
    with metal_enabled(False):
        neb_p = pipe(fb_neb, nebula, cam_oblique, model=model_rot)
    assert torch.allclose(neb_m.color, neb_p.color, atol=1e-4)

    # 5. OrthographicCamera Metal vs PyTorch parity
    ortho_cam = OrthographicCamera(
        eye=torch.tensor([1.8, 1.2, 3.5], dtype=torch.float32, device=dev),
        target=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=dev),
        up=torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev),
        fov_y=0.8,
        aspect=130.0 / 85.0,
        near=0.2,
        far=20.0,
        ortho_extent=2.6,
    )
    with metal_enabled(True):
        ortho_m = pipe(fb_neb, nebula, ortho_cam, model=model_rot)
    with metal_enabled(False):
        ortho_p = pipe(fb_neb, nebula, ortho_cam, model=model_rot)
    assert torch.allclose(ortho_m.color, ortho_p.color, atol=1e-4)

    # 6. 90-degree co-rotated (model + camera) SH invariance across degrees 1..3 on both PyTorch MPS and Metal MSL
    _run_corotated_sh_invariance_suite(dev, use_metal=False)
    _run_corotated_sh_invariance_suite(dev, use_metal=True)
