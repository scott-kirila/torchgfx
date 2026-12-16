"""Unit, physics, autograd, Metal parity, and 25k-triangle MPS performance tests for `torchgfx.pbr`."""

from __future__ import annotations

import math
import time
import pytest
import torch
import torch.nn.functional as F

import torchgfx as gfx
from torchgfx.metal_kernels import metal_enabled
from torchgfx.pbr import (
    EnvironmentIBL,
    GBuffer,
    PBRMaterial,
    PBRPipeline,
    PBRTextures,
    _periodic_perlin_2d,
    _periodic_perlin_fbm,
    _periodic_worley_2d,
    clear_pbr_caches,
    compute_tangents,
)
from torchgfx.scene import PointLight, Scene, SpotLight

MPS_AVAILABLE = torch.backends.mps.is_available()


def test_compute_tangents_orthonormality_and_degenerate_uv_fallback() -> None:
    """Verify Mikktspace-style tangents are unit, perpendicular to N, and safe on degenerate UVs."""
    meshes = [
        gfx.Mesh.cube(size=1.0, device="cpu"),
        gfx.Mesh.torus(major_segments=24, minor_segments=12, device="cpu"),
        gfx.Mesh.uv_sphere(lat_segments=16, lon_segments=24, device="cpu"),
        gfx.Mesh.plane(width=4.0, depth=4.0, device="cpu"),
    ]
    # Also test completely degenerate zero-UV mesh
    zero_uv_cube = gfx.Mesh.cube(size=1.0, device="cpu")
    zero_uv_cube = gfx.Mesh(
        vertices=zero_uv_cube.vertices,
        faces=zero_uv_cube.faces,
        normals=zero_uv_cube.normals,
        uvs=torch.zeros_like(zero_uv_cube.uvs),
    )
    meshes.append(zero_uv_cube)

    for mesh in meshes:
        tang = compute_tangents(mesh)
        assert tang.shape == (mesh.num_vertices, 4)
        assert tang.dtype == torch.float32
        assert torch.isfinite(tang).all()

        n = gfx.normalize(mesh.normals)
        t = tang[:, :3]
        h = tang[:, 3:4]

        t_norms = torch.linalg.vector_norm(t, dim=-1)
        assert torch.allclose(t_norms, torch.ones_like(t_norms), atol=1e-5)

        n_dot_t = (n * t).sum(dim=-1).abs()
        assert float(n_dot_t.max().item()) < 1e-5

        assert torch.all((h == 1.0) | (h == -1.0))
        b = h * torch.linalg.cross(n, t)
        b_norms = torch.linalg.vector_norm(b, dim=-1)
        assert torch.allclose(b_norms, torch.ones_like(b_norms), atol=1e-5)

    # Check exact orientation on XZ ground plane: +U -> +X, +V -> -Z
    plane = gfx.Mesh.plane(width=4.0, depth=4.0, uv_scale=2.0, device="cpu")
    pt = compute_tangents(plane)
    pn = gfx.normalize(plane.normals)
    pb = pt[:, 3:4] * torch.linalg.cross(pn, pt[:, :3])
    assert torch.allclose(pt[:, :3], torch.tensor([[1.0, 0.0, 0.0]] * 4), atol=1e-5)
    assert torch.allclose(pb, torch.tensor([[0.0, 0.0, -1.0]] * 4), atol=1e-5)


def test_environment_ibl_energy_conservation_and_procedural_textures() -> None:
    """Verify Split-Sum BRDF LUT energy conservation (A + B <= 1), <30ms init, and procedural PBRTextures."""
    _ = EnvironmentIBL.sunlit_sky(sun_dir=(0.42, 0.76, 0.50), device="cpu")
    t0 = time.perf_counter()
    env = EnvironmentIBL.sunlit_sky(sun_dir=(0.38, 0.78, 0.50), device="cpu")
    ibl_ms = (time.perf_counter() - t0) * 1000.0
    assert ibl_ms < 30.0, f"Expected EnvironmentIBL.sunlit_sky < 30 ms, got {ibl_ms:.2f} ms"
    assert env.env_map.shape == (3, 128, 256)
    assert env.irradiance_map.shape == (3, 32, 64)
    assert env.prefiltered_mips.shape == (5, 3, 64, 128)
    assert env.brdf_lut.shape == (2, 128, 128)

    for buf in (env.env_map, env.irradiance_map, env.prefiltered_mips, env.brdf_lut):
        assert torch.isfinite(buf).all()
        assert float(buf.min().item()) >= 0.0

    # Split-Sum energy conservation: 0 <= A + B <= 1 everywhere
    scale_a = env.brdf_lut[0]
    bias_b = env.brdf_lut[1]
    assert float((scale_a + bias_b).max().item()) <= 1.0 + 1e-5

    # Higher roughness mip levels must be smoother (lower directional variance) than mip 0
    var_mip0 = float(env.prefiltered_mips[0].var().item())
    var_mip4 = float(env.prefiltered_mips[4].var().item())
    assert var_mip4 < var_mip0

    # Validate all 4 procedural texture suites
    trav_a, trav_n, trav_o = PBRTextures.travertine_stone(size=128, device="cpu")
    marb_a, marb_n, marb_o = PBRTextures.veined_marble(size=128, device="cpu")
    gold_a, gold_n, gold_o = PBRTextures.brushed_metal(size=128, device="cpu")
    fab_a, fab_n, fab_o = PBRTextures.woven_fabric(size=128, device="cpu")

    for tex in (trav_a, trav_n, trav_o, marb_a, marb_n, marb_o, gold_a, gold_n, gold_o, fab_a, fab_n, fab_o):
        assert tex.data.shape == (3, 128, 128)
        assert torch.isfinite(tex.data).all()
        assert float(tex.data.min().item()) >= 0.0 and float(tex.data.max().item()) <= 1.0

    # Veined marble is glossy on slabs; brushed metal has metallic == 1.0
    assert float(marb_o.data[1].mean().item()) < 0.22
    assert torch.allclose(gold_o.data[2], torch.ones_like(gold_o.data[2]), atol=1e-5)
    assert float(trav_o.data[0].std().item()) > 0.05


def test_pbr_textures_wrap_seam_continuity_and_aperiodic_grain() -> None:
    """Verify exact [0, 1) wrap continuity, per-block unique grain, and non-lattice autocorrelation."""
    ts = torch.linspace(0.0, 0.99, 128, dtype=torch.float32)
    z0 = torch.zeros_like(ts)
    z1 = torch.ones_like(ts)

    # 1. Exact mathematical periodicity at u=0 vs u=1 and v=0 vs v=1 for Perlin, Perlin fBm & Worley
    for fn in (
        lambda u, v: _periodic_perlin_2d(u, v, 7, 11, seed=19),
        lambda u, v: _periodic_perlin_fbm(u, v, 3, 5, octaves=4, persistence=0.52, seed=37),
        lambda u, v: _periodic_worley_2d(u, v, 14, 38, jitter=0.88, seed=89),
    ):
        assert torch.allclose(fn(z0, ts), fn(z1, ts), atol=1e-6)
        assert torch.allclose(fn(ts, z0), fn(ts, z1), atol=1e-6)

    # 2. Wrap-boundary seam continuity on generated 256x256 textures (including staggered odd courses)
    trav_a, trav_n, trav_o = PBRTextures.travertine_stone(size=256, device="cpu")
    marb_a, marb_n, _ = PBRTextures.veined_marble(size=256, device="cpu")
    gold_a, gold_n, _ = PBRTextures.brushed_metal(size=256, device="cpu")

    for tex in (trav_a, trav_n, trav_o, marb_a, marb_n, gold_a, gold_n):
        d = tex.data
        wrap_u_mean = float((d[:, :, 0] - d[:, :, -1]).abs().mean().item())
        wrap_v_mean = float((d[:, 0, :] - d[:, -1, :]).abs().mean().item())
        interior_u_p99 = float(torch.quantile((d[:, :, 1:] - d[:, :, :-1]).abs().reshape(-1), 0.99).item())
        interior_v_p99 = float(torch.quantile((d[:, 1:, :] - d[:, :-1, :]).abs().reshape(-1), 0.99).item())
        assert wrap_u_mean <= interior_u_p99 + 1e-3
        assert wrap_v_mean <= interior_v_p99 + 1e-3

    # Check staggered odd course (row y=48 is center of course cy=3 straddling u=0 <-> u=1)
    assert float((trav_a.data[:, 48, 0] - trav_a.data[:, 48, -1]).abs().max().item()) < 0.025

    # 3. Distinct per-block quarry grain (blocks in same course must NOT be identical repeats)
    blk_left = trav_a.data[:, 198:244, 14:114]
    blk_right = trav_a.data[:, 198:244, 142:242]
    assert float((blk_left - blk_right).abs().mean().item()) > 0.02

    # 4. Non-periodic interior autocorrelation (no pegboard / Fourier harmonic lattice spikes)
    patch = trav_n.data[0, 198:244, 14:114]  # (46, 100) normal X inside single dressed stone block
    p_zero = patch - patch.mean()
    denom = float((p_zero * p_zero).sum().item())
    assert denom > 1e-6
    h_p, w_p = int(p_zero.shape[0]), int(p_zero.shape[1])
    fft_ac = torch.fft.irfft2(torch.abs(torch.fft.rfft2(p_zero)) ** 2, s=(h_p, w_p)) / denom
    yy = torch.minimum(torch.arange(h_p), h_p - torch.arange(h_p)).unsqueeze(1).to(torch.float32)
    xx = torch.minimum(torch.arange(w_p), w_p - torch.arange(w_p)).unsqueeze(0).to(torch.float32)
    far_mask = torch.hypot(xx, yy) >= 9.0
    max_off_origin_corr = float(fft_ac[far_mask].abs().max().item())
    assert max_off_origin_corr < 0.35, f"Expected aperiodic organic grain (<0.35), got {max_off_origin_corr:.3f}"

    # 5. Metal GPU vs CPU parity & <25ms MPS generation speed
    if MPS_AVAILABLE:
        mps_dev = torch.device("mps")
        with metal_enabled(False):
            ref_a, ref_n, ref_o = PBRTextures.travertine_stone(size=128, device=mps_dev)
        with metal_enabled(True):
            mtl_a, mtl_n, mtl_o = PBRTextures.travertine_stone(size=128, device=mps_dev)
            _ = PBRTextures.veined_marble(size=128, device=mps_dev)
            _ = PBRTextures.brushed_metal(size=128, device=mps_dev)
            _ = PBRTextures.woven_fabric(size=128, device=mps_dev)
            torch.mps.synchronize()

            t0 = time.perf_counter()
            _ = PBRTextures.travertine_stone(size=512, device=mps_dev)
            _ = PBRTextures.veined_marble(size=512, device=mps_dev)
            _ = PBRTextures.brushed_metal(size=512, device=mps_dev)
            _ = PBRTextures.woven_fabric(size=256, device=mps_dev)
            torch.mps.synchronize()
            gen_ms = (time.perf_counter() - t0) * 1000.0

        assert torch.allclose(mtl_a.data, ref_a.data, atol=1e-4)
        assert torch.allclose(mtl_n.data, ref_n.data, atol=1e-4)
        assert torch.allclose(mtl_o.data, ref_o.data, atol=1e-4)
        assert gen_ms < 25.0, f"Expected <25ms MPS PBRTextures generation, got {gen_ms:.2f} ms"


def test_tbn_normal_map_perturbation_direction() -> None:
    """Verify tangent-space normal maps perturb world normals along +T (+U) and +B (+V) accurately."""
    dev = torch.device("cpu")
    cam = gfx.Camera.create(eye=(0.0, 2.2, 0.01), target=(0.0, 0.0, 0.0), up=(0.0, 0.0, -1.0), aspect=1.0, device=dev)
    plane = gfx.Mesh.plane(width=4.0, depth=4.0, uv_scale=1.0, device=dev)
    env = EnvironmentIBL.sunlit_sky(sun_dir=(0.85, 0.45, 0.0), device=dev)
    pipe = PBRPipeline()

    def const_nmap(rgb: tuple[float, float, float]) -> gfx.Texture2D:
        t = torch.tensor(rgb, dtype=torch.float32, device=dev).view(3, 1, 1).expand(3, 16, 16).contiguous()
        return gfx.Texture2D(t)

    # 1. Neutral normal map (0.5, 0.5, 1.0) -> world normal (0, 1, 0)
    gb_flat = pipe.render_scene(32, 32, cam, [(plane, None, PBRMaterial(normal_map=const_nmap((0.5, 0.5, 1.0))))], env)
    assert torch.allclose(gb_flat.normal_rough[16, 16, :3], torch.tensor([0.0, 1.0, 0.0]), atol=1e-3)

    # 2. +X tangent tilt (R > 0.5) -> tilts world normal toward +T = +X, facing sun at (+0.85, +0.45, 0)
    gb_pos_x = pipe.render_scene(
        32, 32, cam,
        [(plane, None, PBRMaterial(roughness=0.6, normal_map=const_nmap((0.88, 0.5, 0.80))))],
        env, sun_dir=(0.85, 0.45, 0.0), sun_color=(4.0, 4.0, 4.0),
    )
    # 3. -X tangent tilt (R < 0.5) -> tilts world normal toward -X, facing away from sun
    gb_neg_x = pipe.render_scene(
        32, 32, cam,
        [(plane, None, PBRMaterial(roughness=0.6, normal_map=const_nmap((0.12, 0.5, 0.80))))],
        env, sun_dir=(0.85, 0.45, 0.0), sun_color=(4.0, 4.0, 4.0),
    )
    assert float(gb_pos_x.normal_rough[16, 16, 0].item()) > 0.45
    assert float(gb_neg_x.normal_rough[16, 16, 0].item()) < -0.45
    assert float(gb_pos_x.color[16, 16, 0].item()) > float(gb_neg_x.color[16, 16, 0].item()) * 1.8

    # 4. +Y tangent tilt (G > 0.5) -> tilts world normal toward +B = -Z
    gb_pos_y = pipe.render_scene(32, 32, cam, [(plane, None, PBRMaterial(normal_map=const_nmap((0.5, 0.88, 0.80))))], env)
    assert float(gb_pos_y.normal_rough[16, 16, 2].item()) < -0.45


def test_pbr_autograd_into_albedo_normal_and_orm_maps() -> None:
    """Verify `.backward()` recovers trainable `albedo_map`, `normal_map`, and `orm_map`."""
    dev = torch.device("mps" if MPS_AVAILABLE else "cpu")
    cam = gfx.Camera.create(eye=(0.0, 1.8, 2.4), target=(0.0, 0.0, 0.0), aspect=1.0, device=dev)
    plane = gfx.Mesh.plane(width=2.6, depth=2.6, uv_scale=1.0, device=dev)
    env = EnvironmentIBL.sunlit_sky(sun_dir=(0.45, 0.72, 0.52), device=dev)
    pipe = PBRPipeline()

    gt_alb, gt_nrm, gt_orm = PBRTextures.travertine_stone(size=32, device=dev)
    gt_mat = PBRMaterial(albedo_map=gt_alb, normal_map=gt_nrm, orm_map=gt_orm)
    with torch.no_grad():
        target_col = pipe.render_scene(48, 48, cam, [(plane, None, gt_mat)], env).color[..., :3].detach()

    pred_alb = gfx.Texture2D(torch.full((3, 32, 32), 0.5, device=dev), trainable=True)
    init_n = torch.tensor([0.5, 0.5, 1.0], device=dev).view(3, 1, 1).expand(3, 32, 32).clone()
    pred_nrm = gfx.Texture2D(init_n, trainable=True)
    init_o = torch.tensor([0.9, 0.5, 0.1], device=dev).view(3, 1, 1).expand(3, 32, 32).clone()
    pred_orm = gfx.Texture2D(init_o, trainable=True)

    opt = torch.optim.Adam([pred_alb.data, pred_nrm.data, pred_orm.data], lr=0.06)
    losses: list[float] = []
    for step in range(8):
        opt.zero_grad()
        mat = PBRMaterial(
            albedo_map=gfx.Texture2D(pred_alb.data.clamp(0.02, 0.98)),
            normal_map=gfx.Texture2D(pred_nrm.data.clamp(0.05, 0.99)),
            orm_map=gfx.Texture2D(pred_orm.data.clamp(0.04, 0.98)),
        )
        gb = pipe.render_scene(48, 48, cam, [(plane, None, mat)], env)
        loss = F.mse_loss(gb.color[..., :3], target_col)
        loss.backward()
        if step == 0:
            assert pred_alb.data.grad is not None and float(pred_alb.data.grad.abs().sum().item()) > 0.0
            assert pred_nrm.data.grad is not None and float(pred_nrm.data.grad.abs().sum().item()) > 0.0
            assert pred_orm.data.grad is not None and float(pred_orm.data.grad.abs().sum().item()) > 0.0
            assert torch.isfinite(pred_alb.data.grad).all()
            assert torch.isfinite(pred_nrm.data.grad).all()
            assert torch.isfinite(pred_orm.data.grad).all()
        losses.append(float(loss.item()))
        opt.step()

    assert losses[-1] < losses[0] * 0.45


@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS Metal backend unavailable")
def test_metal_vs_pytorch_gbuffer_and_pbr_parity_psnr() -> None:
    """Verify METAL:ON vs METAL:OFF G-Buffer & HDR color parity exceeds 65 dB PSNR (including shadows & glass)."""
    dev = torch.device("mps")
    w, h = 160, 112
    cam = gfx.Camera.create(eye=(1.6, 2.0, 3.6), target=(0.0, 0.35, 0.0), aspect=w / float(h), device=dev)
    sun_dir = (0.42, 0.76, 0.50)
    env = EnvironmentIBL.sunlit_sky(sun_dir=sun_dir, device=dev)

    trav_a, trav_n, trav_o = PBRTextures.travertine_stone(size=128, device=dev)
    marb_a, marb_n, marb_o = PBRTextures.veined_marble(size=128, device=dev)
    gold_a, gold_n, gold_o = PBRTextures.brushed_metal(size=128, device=dev)

    floor = gfx.Mesh.plane(width=6.0, depth=6.0, uv_scale=2.0, device=dev)
    torus = gfx.Mesh.torus(major_r=0.95, minor_r=0.24, major_segments=36, minor_segments=18, device=dev)
    torus_m = gfx.translate((-0.3, 0.85, -0.2), device=dev) @ gfx.rotate_axis_angle((0.3, 1.0, 0.2), 0.7, device=dev)
    sphere = gfx.Mesh.uv_sphere(radius=0.45, lat_segments=20, lon_segments=30, device=dev)
    glass_m = gfx.translate((0.55, 0.62, 0.75), device=dev)

    light = gfx.DirectionalShadowLight(light_dir=sun_dir, ortho_extent=3.5, distance=7.0, near=0.5, far=16.0, device=dev)
    smap = gfx.ShadowMapPass(resolution=256)(light, mesh_casters=[(torus, torus_m), (floor, None)])

    instances = [
        (floor, None, PBRMaterial(albedo_map=marb_a, normal_map=marb_n, orm_map=marb_o, uv_scale=(2.0, 2.0))),
        (torus, torus_m, PBRMaterial(metallic=1.0, roughness=1.0, albedo_map=gold_a, normal_map=gold_n, orm_map=gold_o)),
        (
            gfx.Mesh.cube(size=0.75, device=dev),
            gfx.translate((-1.1, 0.4, 0.3), device=dev),
            PBRMaterial(albedo_map=trav_a, normal_map=trav_n, orm_map=trav_o),
        ),
        (sphere, glass_m, PBRMaterial(roughness=0.06, ior=1.52, transmission=0.95, absorption_color=(0.90, 0.97, 1.0))),
    ]

    pipe = PBRPipeline()
    with torch.no_grad():
        with metal_enabled(False):
            gb_ref: GBuffer = pipe.render_scene(w, h, cam, instances, env, shadow_map=smap, sun_dir=sun_dir)
        with metal_enabled(True):
            gb_mtl: GBuffer = pipe.render_scene(w, h, cam, instances, env, shadow_map=smap, sun_dir=sun_dir)
        torch.mps.synchronize()

    assert torch.equal(gb_mtl.vis_tri_id, gb_ref.vis_tri_id)
    assert torch.allclose(gb_mtl.depth, gb_ref.depth, atol=1e-4)
    assert torch.allclose(gb_mtl.albedo_metal, gb_ref.albedo_metal, atol=1e-3)
    assert torch.allclose(gb_mtl.normal_rough, gb_ref.normal_rough, atol=1e-3)
    assert torch.allclose(gb_mtl.world_pos, gb_ref.world_pos, atol=1e-3)

    mse = float(F.mse_loss(gb_mtl.color, gb_ref.color).item())
    peak = max(float(gb_ref.color.max().item()), 1.0)
    psnr = 10.0 * math.log10((peak * peak) / max(mse, 1e-12))
    assert psnr > 65.0, f"Expected > 65 dB PSNR parity between Metal and PyTorch PBR, got {psnr:.1f} dB"


@pytest.mark.skipif(not MPS_AVAILABLE, reason="MPS Metal backend unavailable")
def test_metal_pbr_25k_triangle_scene_under_4_5_ms() -> None:
    """Verify a ~25,000-triangle normal-mapped multi-material PBR scene renders in < 4.5 ms on MPS."""
    dev = torch.device("mps")
    w, h = 520, 338
    cam = gfx.Camera.create(eye=(0.0, 2.4, 5.4), target=(0.0, 1.2, 0.0), fov_deg=52.0, aspect=w / float(h), device=dev)
    sun_dir = (0.42, 0.76, 0.50)
    env = EnvironmentIBL.sunlit_sky(sun_dir=sun_dir, device=dev)

    trav_a, trav_n, trav_o = PBRTextures.travertine_stone(size=512, device=dev)
    marb_a, marb_n, marb_o = PBRTextures.veined_marble(size=512, device=dev)
    gold_a, gold_n, gold_o = PBRTextures.brushed_metal(size=512, device=dev)
    fab_a, fab_n, fab_o = PBRTextures.woven_fabric(size=256, device=dev)

    mat_trav = PBRMaterial(albedo_map=trav_a, normal_map=trav_n, orm_map=trav_o, uv_scale=(2.0, 2.0))
    mat_marb = PBRMaterial(albedo_map=marb_a, normal_map=marb_n, orm_map=marb_o, uv_scale=(3.0, 3.0))
    mat_gold = PBRMaterial(metallic=1.0, roughness=1.0, albedo_map=gold_a, normal_map=gold_n, orm_map=gold_o)
    mat_fab = PBRMaterial(albedo_map=fab_a, normal_map=fab_n, orm_map=fab_o)
    mat_glass = PBRMaterial(roughness=0.05, ior=1.52, transmission=0.96, absorption_color=(0.92, 0.98, 1.0))

    floor = gfx.Mesh.plane(width=9.0, depth=12.0, device=dev)
    dense_torus = gfx.Mesh.torus(major_r=0.85, minor_r=0.24, major_segments=64, minor_segments=32, device=dev)  # 4096 tris
    col_sphere = gfx.Mesh.uv_sphere(radius=0.42, lat_segments=28, lon_segments=36, device=dev)  # 2016 tris
    glass_orb = gfx.Mesh.uv_sphere(radius=0.45, lat_segments=24, lon_segments=36, device=dev)  # 1728 tris

    instances: list[tuple[gfx.Mesh, torch.Tensor | None, PBRMaterial]] = [
        (floor, None, mat_marb),
        (dense_torus, gfx.translate((0.0, 1.4, -0.4), device=dev), mat_gold),
        (dense_torus, gfx.translate((0.0, 1.4, -2.8), device=dev) @ gfx.rotate_axis_angle((0.0, 1.0, 0.0), 0.9, device=dev), mat_trav),
        (dense_torus, gfx.translate((-2.2, 2.2, -1.6), device=dev), mat_fab),
        (dense_torus, gfx.translate((2.2, 2.2, -1.6), device=dev), mat_fab),
    ]
    for i in range(4):
        z_p = -3.6 + i * 2.0
        instances.append((col_sphere, gfx.translate((-2.4, 1.0, z_p), device=dev), mat_trav))
        instances.append((col_sphere, gfx.translate((2.4, 1.0, z_p), device=dev), mat_trav))
    instances.append((glass_orb, gfx.translate((0.55, 1.15, 0.65), device=dev), mat_glass))

    total_tris = sum(m.num_faces for m, _, _ in instances)
    assert total_tris >= 24000, f"Expected >= 24k triangles, got {total_tris}"

    light = gfx.DirectionalShadowLight(light_dir=sun_dir, ortho_extent=6.0, distance=12.0, near=0.5, far=25.0, device=dev)
    smap = gfx.ShadowMapPass(resolution=512)(light, mesh_casters=[(m, mod) for m, mod, _ in instances[:6]])

    pipe = PBRPipeline()
    with torch.no_grad():
        for _ in range(8):
            _ = pipe.render_scene(w, h, cam, instances, env, shadow_map=smap, sun_dir=sun_dir)
        torch.mps.synchronize()

        n_runs = 60
        t0 = time.perf_counter()
        for i in range(n_runs):
            instances[1] = (
                dense_torus,
                gfx.translate((0.0, 1.4, -0.4), device=dev) @ gfx.rotate_axis_angle((0.0, 1.0, 0.0), i * 0.03, device=dev),
                mat_gold,
            )
            _ = pipe.render_scene(w, h, cam, instances, env, shadow_map=smap, sun_dir=sun_dir)
        torch.mps.synchronize()
        ms_per_frame = (time.perf_counter() - t0) * 1000.0 / n_runs

    assert ms_per_frame < 4.5, f"Expected < 4.5 ms/frame on {total_tris}-tri PBR scene, got {ms_per_frame:.2f} ms"


def test_pbr_near_plane_clipping_200x200_floor_coverage() -> None:
    """Standing on a 200x200 PBR ground plane must render ~0.5 screen coverage with Metal/PyTorch parity."""
    dev = torch.device("mps" if MPS_AVAILABLE else "cpu")
    w, h = 96, 64
    floor = gfx.Mesh.plane(width=200.0, depth=200.0, uv_scale=24.0, device=dev)
    cam = gfx.Camera.create(
        eye=(0.0, 0.5, 0.0),
        target=(0.0, 0.5, -6.0),
        fov_deg=60.0,
        aspect=w / float(h),
        near=0.1,
        far=160.0,
        device=dev,
    )
    env = EnvironmentIBL.sunlit_sky(sun_dir=(0.4, 0.8, 0.4), device=dev)
    trav_a, trav_n, trav_o = PBRTextures.travertine_stone(size=128, device=dev)
    mat = PBRMaterial(albedo_map=trav_a, normal_map=trav_n, orm_map=trav_o)
    pipe = PBRPipeline()

    with torch.no_grad():
        with metal_enabled(False):
            gb_ref = pipe.render_scene(w, h, cam, [(floor, None, mat)], env)
        cov_ref = float((gb_ref.depth < 0.9999).to(torch.float32).mean().item())
        assert 0.42 < cov_ref < 0.55, f"Expected ~0.5 PBR ground coverage, got {cov_ref:.3f}"

        if MPS_AVAILABLE:
            with metal_enabled(True):
                gb_mtl = pipe.render_scene(w, h, cam, [(floor, None, mat)], env)
            assert torch.equal(gb_mtl.vis_tri_id, gb_ref.vis_tri_id)
            assert torch.allclose(gb_mtl.depth, gb_ref.depth, atol=1e-4)
            mse = float(F.mse_loss(gb_mtl.color, gb_ref.color).item())
            peak = max(float(gb_ref.color.max().item()), 1.0)
            psnr = 10.0 * math.log10((peak * peak) / max(mse, 1e-12))
            assert psnr > 65.0, f"Expected > 65 dB PSNR on near-clipped PBR floor, got {psnr:.1f} dB"


def test_pbr_white_furnace_multiscatter_and_snell_glass_beer_lambert() -> None:
    """Verify Fdez-Aguera multi-scatter GGX white-furnace energy conservation (~1.0) and Snell glass Beer-Lambert."""
    dev = torch.device("mps" if MPS_AVAILABLE else "cpu")
    white_env = EnvironmentIBL(torch.ones((3, 32, 64), dtype=torch.float32, device=dev), sun_dir=(0.0, 1.0, 0.0))
    cam = gfx.Camera.create(eye=(0.0, 0.0, 2.2), target=(0.0, 0.0, 0.0), fov_deg=45.0, aspect=1.0, device=dev)
    quad = gfx.Mesh(
        vertices=torch.tensor([[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [-2.0, 2.0, 0.0]], device=dev),
        faces=torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int64, device=dev),
        normals=torch.tensor([[0.0, 0.0, 1.0]] * 4, device=dev),
        uvs=torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], device=dev),
    )
    pipe = PBRPipeline(cull="none")

    # 1. White-furnace test: rough white conductor (metallic=1, rough=0.85) & dielectric (metallic=0, rough=0.85)
    for met in (1.0, 0.0):
        mat = PBRMaterial(albedo=(1.0, 1.0, 1.0), metallic=met, roughness=0.85)
        gb = pipe.render_scene(32, 32, cam, [(quad, None, mat)], white_env, sun_color=(0.0, 0.0, 0.0))
        center_rgb = gb.color[12:20, 12:20, :3]
        mean_e = float(center_rgb.mean().item())
        assert 0.96 <= mean_e <= 1.03, f"White furnace energy conservation failed (metallic={met}): {mean_e:.4f}"

    # 2. Sphere-chord Beer-Lambert glass thickness: red-absorbing glass (absorption=(0.25, 0.95, 0.95)) absorbs more
    #    red relative to green for thicker solid glass (`thickness=1.10` vs `thickness=0.35`) and at sphere center vs rim!
    backdrop_m = gfx.translate((0.0, 0.0, -1.2), device=dev)
    backdrop_mat = PBRMaterial(albedo=(0.0, 0.0, 0.0), emission=(1.0, 1.0, 1.0))
    sphere_g = gfx.Mesh.uv_sphere(radius=0.55, lat_segments=24, lon_segments=36, device=dev)
    thin_glass = PBRMaterial(
        albedo=(1.0, 1.0, 1.0),
        roughness=0.04,
        ior=1.5,
        transmission=1.0,
        thickness=0.35,
        absorption_color=(0.25, 0.95, 0.95),
    )
    thick_glass = PBRMaterial(
        albedo=(1.0, 1.0, 1.0),
        roughness=0.04,
        ior=1.5,
        transmission=1.0,
        thickness=1.10,
        absorption_color=(0.25, 0.95, 0.95),
    )
    dark_env = EnvironmentIBL(torch.zeros((3, 16, 32), dtype=torch.float32, device=dev), sun_dir=(0.0, 1.0, 0.0))

    gb_thin = pipe.render_scene(
        48, 48, cam, [(quad, backdrop_m, backdrop_mat), (sphere_g, None, thin_glass)], dark_env, sun_color=(0.0, 0.0, 0.0)
    )
    gb_thick = pipe.render_scene(
        48, 48, cam, [(quad, backdrop_m, backdrop_mat), (sphere_g, None, thick_glass)], dark_env, sun_color=(0.0, 0.0, 0.0)
    )
    rg_thin = float((gb_thin.color[24, 24, 0] / gb_thin.color[24, 24, 1].clamp(min=1e-6)).item())
    rg_thick = float((gb_thick.color[24, 24, 0] / gb_thick.color[24, 24, 1].clamp(min=1e-6)).item())
    rg_rim = float((gb_thick.color[24, 31, 0] / gb_thick.color[24, 31, 1].clamp(min=1e-6)).item())
    assert rg_thick < rg_thin * 0.55, (
        f"Expected thicker solid chord to absorb more red (rg_thick={rg_thick:.4f} < rg_thin={rg_thin:.4f})"
    )
    assert rg_thick < rg_rim * 0.94, (
        f"Expected thick sphere center chord to absorb more red than grazing rim (center={rg_thick:.4f} < rim={rg_rim:.4f})"
    )


def test_pbr_trilinear_mipmap_lod_grazing_antialiasing_and_submesh_tangents() -> None:
    """Verify Olano-Greer trilinear mipmap LOD suppresses grazing aliasing and shared-VBO submeshes don't thrash."""
    dev = torch.device("mps" if MPS_AVAILABLE else "cpu")
    # 8x8-texel checkerboard on 256x256 texture (mip 0..2 retain crisp tiles; mip 4+ prefilter smoothly to 0.5)
    yy = torch.div(torch.arange(256, device=dev), 8, rounding_mode="floor").unsqueeze(1)
    xx = torch.div(torch.arange(256, device=dev), 8, rounding_mode="floor").unsqueeze(0)
    chk = ((xx + yy) & 1).to(torch.float32).unsqueeze(0).expand(3, 256, 256).contiguous()
    chk_tex = gfx.Texture2D(chk)

    w, h = 160, 112
    floor = gfx.Mesh.plane(width=18.0, depth=60.0, uv_scale=1.0, device=dev)
    cam = gfx.Camera.create(
        eye=(0.0, 1.35, 6.0),
        target=(0.0, 0.65, -24.0),
        fov_deg=55.0,
        aspect=w / float(h),
        near=0.1,
        far=120.0,
        device=dev,
    )
    white_env = EnvironmentIBL(torch.ones((3, 16, 32), dtype=torch.float32, device=dev))
    mat = PBRMaterial(albedo_map=chk_tex, metallic=0.0, roughness=1.0, uv_scale=(2.0, 6.0))
    pipe = PBRPipeline()

    gb = pipe.render_scene(w, h, cam, [(floor, None, mat)], white_env, sun_color=(0.0, 0.0, 0.0))
    # Horizon row (distant high-LOD floor -> mip >= 4 prefilters 8x8 checks to ~0.5) vs foreground bottom row (LOD 0)
    cov_rows = torch.nonzero((gb.depth[:, w // 4 : (3 * w) // 4] < 0.9999).all(dim=-1), as_tuple=False).squeeze(-1)
    assert cov_rows.numel() >= 12
    horizon_row = gb.color[int(cov_rows[1].item()), w // 4 : (3 * w) // 4, 0]
    near_row = gb.color[int(cov_rows[-1].item()), w // 4 : (3 * w) // 4, 0]
    assert float(near_row.std().item()) > 0.15, f"Expected crisp foreground checkerboard, got std={near_row.std().item():.4f}"
    assert float(horizon_row.std().item()) < float(near_row.std().item()) * 0.25
    assert float(horizon_row.std().item()) < 0.04, "High-LOD distant mipmap must prefilter checkerboard aliasing!"

    if MPS_AVAILABLE:
        with metal_enabled(False):
            gb_ref = pipe.render_scene(w, h, cam, [(floor, None, mat)], white_env, sun_color=(0.0, 0.0, 0.0))
        mse = float(F.mse_loss(gb.color, gb_ref.color).item())
        psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
        assert psnr > 55.0, f"Expected > 55 dB trilinear mipmap parity, got {psnr:.1f} dB"

    # Shared-vertex-buffer submesh tangent cache safety + clear_pbr_caches()
    cube = gfx.Mesh.cube(size=1.0, device="cpu")
    sub_a = gfx.Mesh(vertices=cube.vertices, faces=cube.faces[:6], normals=cube.normals, uvs=cube.uvs)
    sub_b = gfx.Mesh(vertices=cube.vertices, faces=cube.faces[6:], normals=cube.normals, uvs=cube.uvs)
    ta = compute_tangents(sub_a)
    tb = compute_tangents(sub_b)
    ta_again = compute_tangents(sub_a)
    assert ta.data_ptr() == ta_again.data_ptr()
    assert not torch.equal(ta, tb)
    clear_pbr_caches()


def test_pbr_punctual_lights_autograd_and_render_batch() -> None:
    """Verify PointLight & SpotLight direct shading, Scene container input, Metal parity, autograd, and render_batch."""
    dev = torch.device("mps" if MPS_AVAILABLE else "cpu")
    w, h = 80, 64
    floor = gfx.Mesh.plane(width=8.0, depth=8.0, device=dev)
    cam = gfx.Camera.create(eye=(0.0, 3.2, 4.2), target=(0.0, 0.0, 0.0), aspect=w / float(h), device=dev)
    cam2 = gfx.Camera.create(eye=(2.5, 2.8, 3.5), target=(0.0, 0.0, 0.0), aspect=w / float(h), device=dev)
    dark_env = EnvironmentIBL(torch.zeros((3, 16, 32), dtype=torch.float32, device=dev))
    mat = PBRMaterial(albedo=(0.8, 0.8, 0.85), metallic=0.15, roughness=0.35)

    pl = PointLight(position=(-1.5, 1.2, 0.0), color=(1.0, 0.3, 0.1), intensity=6.0, range=6.0)
    sl = SpotLight(
        position=(1.5, 2.2, 0.0),
        direction=(0.0, -1.0, 0.0),
        color=(0.1, 0.5, 1.0),
        intensity=12.0,
        range=8.0,
        inner_cone_deg=15.0,
        outer_cone_deg=28.0,
    )
    scene = Scene(env=dark_env)
    scene.add(floor, material=mat)
    scene.add_point_light(pl)
    scene.add_spot_light(sl)

    pipe = PBRPipeline()
    with torch.no_grad():
        with metal_enabled(False):
            gb_ref = pipe.render_scene(w, h, cam, scene, sun_color=(0.0, 0.0, 0.0))
        # Left half illuminated warm red by PointLight; right half illuminated cool blue by SpotLight
        left_rgb = gb_ref.color[h // 2, w // 4, :3]
        right_rgb = gb_ref.color[h // 2, (3 * w) // 4, :3]
        assert float(left_rgb[0].item()) > float(left_rgb[2].item()) * 2.0
        assert float(right_rgb[2].item()) > float(right_rgb[0].item()) * 2.0

        if MPS_AVAILABLE:
            with metal_enabled(True):
                gb_mtl = pipe.render_scene(w, h, cam, scene, sun_color=(0.0, 0.0, 0.0))
            mse = float(F.mse_loss(gb_mtl.color, gb_ref.color).item())
            peak = max(float(gb_ref.color.max().item()), 1.0)
            psnr = 10.0 * math.log10((peak * peak) / max(mse, 1e-12))
            assert psnr > 65.0, f"Expected > 65 dB PSNR on punctual lights, got {psnr:.1f} dB"

    # Autograd into punctual light position/intensity AND PBRMaterial.ior / normal_scale
    pl_pos = torch.tensor([-1.2, 1.4, 0.2], dtype=torch.float32, device=dev, requires_grad=True)
    sl_int = torch.tensor(10.0, dtype=torch.float32, device=dev, requires_grad=True)
    ior_t = torch.tensor(1.55, dtype=torch.float32, device=dev, requires_grad=True)
    gb_grad = pipe.render_scene(
        48,
        36,
        cam,
        [(floor, None, PBRMaterial(albedo=(0.8, 0.8, 0.8), roughness=0.3, ior=ior_t))],
        dark_env,
        sun_color=(0.0, 0.0, 0.0),
        point_lights=[PointLight(position=pl_pos, color=(1.0, 0.6, 0.3), intensity=5.0, range=7.0)],
        spot_lights=[SpotLight(position=(1.0, 2.0, 0.0), direction=(0.0, -1.0, 0.0), intensity=sl_int, range=8.0)],
    )
    gb_grad.color[..., :3].mean().backward()
    assert pl_pos.grad is not None and float(pl_pos.grad.abs().sum().item()) > 0.0
    assert sl_int.grad is not None and float(sl_int.grad.abs().sum().item()) > 0.0
    assert ior_t.grad is not None and float(ior_t.grad.abs().sum().item()) > 0.0

    # Batch multi-camera rendering
    b_cols, b_deps = pipe.render_batch(w, h, [cam, cam2], scene, sun_color=(0.0, 0.0, 0.0))
    assert b_cols.shape == (2, h, w, 4)
    assert b_deps.shape == (2, h, w)
    assert not torch.allclose(b_cols[0], b_cols[1])


def test_pbr_ball_lens_inversion_chromatic_dispersion_and_glass_punctual_parity() -> None:
    """Verify two-surface ball-lens optical inversion, Cauchy R/G/B dispersion, PointLight catchlight & Metal parity."""
    dev = torch.device("mps" if MPS_AVAILABLE else "cpu")
    w, h = 96, 96
    cam = gfx.Camera.create(eye=(0.0, 0.0, 2.5), target=(0.0, 0.0, 0.0), fov_deg=46.0, aspect=1.0, near=0.1, far=30.0, device=dev)
    dark_env = EnvironmentIBL(torch.zeros((3, 16, 32), dtype=torch.float32, device=dev), sun_dir=(0.0, 1.0, 0.0))
    gray_env = EnvironmentIBL(torch.full((3, 16, 32), 0.12, dtype=torch.float32, device=dev), sun_dir=(0.0, 1.0, 0.0))
    pipe = PBRPipeline()

    sphere = gfx.Mesh.uv_sphere(radius=0.52, lat_segments=28, lon_segments=40, device=dev)
    back_wall = gfx.Mesh(
        vertices=torch.tensor([[-3.0, -3.0, -1.8], [3.0, -3.0, -1.8], [3.0, 3.0, -1.8], [-3.0, 3.0, -1.8]], device=dev),
        faces=torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int64, device=dev),
        normals=torch.tensor([[0.0, 0.0, 1.0]] * 4, device=dev),
        uvs=torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], device=dev),
    )
    target_quad = gfx.Mesh(
        vertices=torch.tensor([[-1.15, 0.22, -1.75], [-0.22, 0.22, -1.75], [-0.22, 1.15, -1.75], [-1.15, 1.15, -1.75]], device=dev),
        faces=torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int64, device=dev),
        normals=torch.tensor([[0.0, 0.0, 1.0]] * 4, device=dev),
        uvs=torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], device=dev),
    )

    dark_wall_mat = PBRMaterial(albedo=(0.0, 0.0, 0.0), roughness=1.0, emission=(0.01, 0.01, 0.01))
    bright_ul_mat = PBRMaterial(albedo=(0.0, 0.0, 0.0), roughness=1.0, emission=(2.5, 2.5, 2.5))
    clear_ball_mat = PBRMaterial(
        albedo=(1.0, 1.0, 1.0),
        roughness=0.03,
        ior=1.52,
        transmission=1.0,
        thickness=1.04,
        dispersion=0.0,
        absorption_color=(1.0, 1.0, 1.0),
    )

    # 1. Two-surface ball-lens optical inversion: upper-left target behind sphere refracts into lower-right of sphere!
    with torch.no_grad():
        gb_no_ball = pipe.render_scene(
            w, h, cam, [(back_wall, None, dark_wall_mat), (target_quad, None, bright_ul_mat)], dark_env, sun_color=(0.0, 0.0, 0.0)
        )
        gb_with_ball = pipe.render_scene(
            w,
            h,
            cam,
            [(back_wall, None, dark_wall_mat), (target_quad, None, bright_ul_mat), (sphere, None, clear_ball_mat)],
            dark_env,
            sun_color=(0.0, 0.0, 0.0),
        )
        # Without sphere, target is strictly in upper-left quadrant (rows < h//2, cols < w//2)
        assert float(gb_no_ball.color[: h // 2, : w // 2, 1].mean().item()) > 0.25
        assert float(gb_no_ball.color[h // 2 :, w // 2 :, 1].max().item()) < 0.02

        # Inside the glass sphere disk, the refracted image of the upper-left target appears in the LOWER-RIGHT quadrant!
        yy, xx = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
        in_sphere = (gb_with_ball.vis_tri_id >= 4) & (((xx - w // 2) ** 2 + (yy - h // 2) ** 2) < (w * 0.19) ** 2)
        ul_sphere = in_sphere & (yy < h // 2 - 2) & (xx < w // 2 - 2)
        lr_sphere = in_sphere & (yy > h // 2 + 2) & (xx > w // 2 + 2)
        lr_energy = float(gb_with_ball.color[..., 1][lr_sphere].mean().item())
        ul_energy = float(gb_with_ball.color[..., 1][ul_sphere].mean().item())
        assert lr_energy > 0.35 and lr_energy > ul_energy * 6.0, (
            f"Expected ball-lens optical inversion into lower-right quadrant (lr={lr_energy:.4f}, ul={ul_energy:.4f})"
        )

    # 2. Cauchy chromatic dispersion: dispersion=0.0 is strictly achromatic (R==G==B); dispersion=0.03 separates R != B!
    right_bright = gfx.Mesh(
        vertices=torch.tensor([[0.05, -3.0, -1.75], [3.0, -3.0, -1.75], [3.0, 3.0, -1.75], [0.05, 3.0, -1.75]], device=dev),
        faces=torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int64, device=dev),
        normals=torch.tensor([[0.0, 0.0, 1.0]] * 4, device=dev),
        uvs=torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], device=dev),
    )
    disp_zero_mat = PBRMaterial(
        albedo=(1.0, 1.0, 1.0),
        roughness=0.03,
        ior=1.52,
        transmission=1.0,
        thickness=1.04,
        dispersion=0.0,
        absorption_color=(1.0, 1.0, 1.0),
    )
    disp_prism_mat = PBRMaterial(
        albedo=(1.0, 1.0, 1.0),
        roughness=0.03,
        ior=1.52,
        transmission=1.0,
        thickness=1.04,
        dispersion=0.03,
        absorption_color=(1.0, 1.0, 1.0),
    )
    with torch.no_grad():
        gb_achrom = pipe.render_scene(
            w,
            h,
            cam,
            [(back_wall, None, dark_wall_mat), (right_bright, None, bright_ul_mat), (sphere, None, disp_zero_mat)],
            gray_env,
            sun_color=(0.0, 0.0, 0.0),
        )
        gb_disp = pipe.render_scene(
            w,
            h,
            cam,
            [(back_wall, None, dark_wall_mat), (right_bright, None, bright_ul_mat), (sphere, None, disp_prism_mat)],
            gray_env,
            sun_color=(0.0, 0.0, 0.0),
        )
        rb_zero = float((gb_achrom.color[..., 0] - gb_achrom.color[..., 2]).abs().max().item())
        rg_zero = float((gb_achrom.color[..., 0] - gb_achrom.color[..., 1]).abs().max().item())
        rb_disp = float((gb_disp.color[..., 0] - gb_disp.color[..., 2]).abs().max().item())
        assert rb_zero < 1e-5 and rg_zero < 1e-5, f"Expected R==G==B when dispersion=0.0, got max diff {rb_zero:.2e}"
        assert rb_disp > 0.15, f"Expected strong R!=B chromatic dispersion fringe across edge, got {rb_disp:.4f}"

    # 3. Punctual PointLight catchlight on transmissive glass + Metal vs PyTorch parity (> 50 dB PSNR) + autograd
    torch_light = PointLight(position=(0.85, 0.90, 1.75), color=(1.0, 0.65, 0.30), intensity=6.0, range=6.0)
    with torch.no_grad():
        gb_unlit = pipe.render_scene(w, h, cam, [(sphere, None, disp_prism_mat)], dark_env, sun_color=(0.0, 0.0, 0.0))
        gb_torch = pipe.render_scene(
            w,
            h,
            cam,
            [(sphere, None, disp_prism_mat)],
            dark_env,
            sun_color=(0.0, 0.0, 0.0),
            point_lights=[torch_light],
        )
        assert float(gb_unlit.color[..., :3].max().item()) < 1e-5
        assert float(gb_torch.color[..., 0].max().item()) > 0.50, "Expected crisp PointLight catchlight on glass sphere!"

        if MPS_AVAILABLE:
            s_light = gfx.DirectionalShadowLight(
                light_dir=(0.42, 0.76, 0.50), ortho_extent=3.5, distance=6.0, near=0.5, far=14.0, device=dev
            )
            smap = gfx.ShadowMapPass(resolution=128)(s_light, mesh_casters=[(back_wall, None)])
            parity_insts = [
                (back_wall, None, dark_wall_mat),
                (right_bright, None, bright_ul_mat),
                (sphere, None, disp_prism_mat),
            ]
            with metal_enabled(False):
                gb_py = pipe.render_scene(
                    w, h, cam, parity_insts, gray_env, shadow_map=smap, sun_dir=(0.42, 0.76, 0.50), point_lights=[torch_light]
                )
            with metal_enabled(True):
                gb_msl = pipe.render_scene(
                    w, h, cam, parity_insts, gray_env, shadow_map=smap, sun_dir=(0.42, 0.76, 0.50), point_lights=[torch_light]
                )
            torch.mps.synchronize()
            mse = float(F.mse_loss(gb_msl.color, gb_py.color).item())
            peak = max(float(gb_py.color.max().item()), 1.0)
            psnr = 10.0 * math.log10((peak * peak) / max(mse, 1e-12))
            assert psnr > 55.0, f"Expected > 50 dB Metal vs PyTorch parity on dispersed glass + PointLight, got {psnr:.1f} dB"

    thick_param = torch.tensor(0.85, dtype=torch.float32, device=dev, requires_grad=True)
    disp_param = torch.tensor(0.02, dtype=torch.float32, device=dev, requires_grad=True)
    grad_glass = PBRMaterial(
        roughness=0.04,
        ior=1.52,
        transmission=0.98,
        thickness=thick_param,
        dispersion=disp_param,
        absorption_color=(0.5, 0.9, 1.0),
    )
    gb_g = pipe.render_scene(
        48,
        48,
        cam,
        [(back_wall, None, dark_wall_mat), (right_bright, None, bright_ul_mat), (sphere, None, grad_glass)],
        gray_env,
        sun_color=(0.0, 0.0, 0.0),
    )
    (gb_g.color[..., 0].mean() * 2.0 + gb_g.color[..., 2].mean()).backward()
    assert thick_param.grad is not None and torch.isfinite(thick_param.grad).all() and abs(float(thick_param.grad.item())) > 0.0
    assert disp_param.grad is not None and torch.isfinite(disp_param.grad).all() and abs(float(disp_param.grad.item())) > 0.0


def test_pbr_metal_cache_no_aba_aliasing_across_ephemeral_textures_and_lights() -> None:
    """Verify _PBRMetalCache pins tensor refs so allocator data_ptr() reuse never returns stale textures or lights."""
    dev = torch.device("mps" if MPS_AVAILABLE else "cpu")
    quad = gfx.Mesh.plane(width=3.0, depth=3.0, device=dev)
    cam = gfx.Camera.create(eye=(0.0, 2.5, 2.5), target=(0.0, 0.0, 0.0), aspect=1.0, device=dev)
    env = EnvironmentIBL(torch.full((3, 16, 32), 0.35, dtype=torch.float32, device=dev), sun_dir=(0.0, 1.0, 0.0))
    pipe = PBRPipeline(cull="none")

    colors_seq = [(0.9, 0.1, 0.1), (0.1, 0.9, 0.1), (0.1, 0.1, 0.9)]
    rendered_means: list[Tensor] = []
    with torch.no_grad():
        for c in colors_seq:
            tex_t = torch.tensor(c, dtype=torch.float32, device=dev).view(3, 1, 1).expand(3, 32, 32).contiguous()
            mat = PBRMaterial(albedo=(1.0, 1.0, 1.0), metallic=0.0, roughness=0.7, albedo_map=gfx.Texture2D(tex_t))
            pl_col = torch.tensor(c, dtype=torch.float32, device=dev)
            pl = PointLight(position=torch.tensor([0.0, 1.5, 0.0], device=dev), color=pl_col, intensity=4.0, range=6.0)
            gb = pipe.render_scene(32, 32, cam, [(quad, None, mat)], env, sun_color=(0.0, 0.0, 0.0), point_lights=[pl])
            rendered_means.append(gb.color[10:22, 10:22, :3].mean(dim=(0, 1)).cpu())

    assert float(rendered_means[0][0]) > float(rendered_means[0][1]) * 2.5
    assert float(rendered_means[1][1]) > float(rendered_means[1][0]) * 2.5
    assert float(rendered_means[2][2]) > float(rendered_means[2][0]) * 2.5


@pytest.mark.skipif(not MPS_AVAILABLE, reason="Metal MPS backend not available")
def test_metal_pbr_autograd_full_parity() -> None:
    """Verify Metal differentiable PBR (vis-buffer, trilinear mips, sky, IBL & lights) matches PyTorch autograd."""
    dev = torch.device("mps")
    w, h = 72, 60
    pipe = PBRPipeline()
    torch.manual_seed(99)
    w_col = torch.randn((h, w, 3), device=dev)

    for train_geom_cam in (True, False):
        def _build():
            torch.manual_seed(2026)
            base_m = gfx.Mesh.uv_sphere(radius=0.85, lat_segments=20, lon_segments=28, device=dev)
            verts = base_m.vertices.detach().clone().requires_grad_(train_geom_cam)
            norms = base_m.normals.detach().clone().requires_grad_(train_geom_cam)
            uvs = base_m.uvs.detach().clone().requires_grad_(train_geom_cam)
            mesh = gfx.Mesh(vertices=verts, faces=base_m.faces, normals=norms, uvs=uvs)

            tex_alb = gfx.Texture2D(torch.rand((3, 32, 32), device=dev) * 0.7 + 0.15, trainable=True)
            nrm_raw = torch.rand((3, 32, 32), device=dev) * 0.2
            nrm_raw[0] += 0.4
            nrm_raw[1] += 0.4
            nrm_raw[2] = 0.9
            tex_nrm = gfx.Texture2D(nrm_raw, trainable=True)
            tex_orm = gfx.Texture2D(torch.rand((3, 32, 32), device=dev) * 0.5 + 0.25, trainable=True)

            mat = PBRMaterial(
                albedo=torch.tensor([0.85, 0.72, 0.58], device=dev, requires_grad=True),
                metallic=torch.tensor(0.45, device=dev, requires_grad=True),
                roughness=torch.tensor(0.38, device=dev, requires_grad=True),
                ior=torch.tensor(1.55, device=dev, requires_grad=True),
                emission=torch.tensor([0.05, 0.02, 0.01], device=dev, requires_grad=True),
                normal_scale=torch.tensor(0.85, device=dev, requires_grad=True),
                uv_scale=torch.tensor([1.7, 1.3], device=dev, requires_grad=True),
                albedo_map=tex_alb,
                normal_map=tex_nrm,
                orm_map=tex_orm,
            )
            eye = torch.tensor([0.25, 0.35, 2.35], device=dev, requires_grad=train_geom_cam)
            cam = gfx.Camera.create(eye=eye, target=(0.0, 0.0, 0.0), aspect=w / float(h), device=dev)
            env_map = EnvironmentIBL.sunlit_sky(device=dev).env_map.detach().clone().requires_grad_(True)
            env = EnvironmentIBL.from_equirect(env_map)
            sun_dir = torch.tensor([0.45, 0.72, 0.52], device=dev, requires_grad=True)
            sun_col = torch.tensor([3.4, 3.0, 2.5], device=dev, requires_grad=True)
            pl = PointLight(
                position=torch.tensor([1.4, 0.9, 1.3], device=dev, requires_grad=True),
                color=torch.tensor([1.0, 0.7, 0.4], device=dev, requires_grad=True),
                intensity=torch.tensor(5.5, device=dev, requires_grad=True),
                range=torch.tensor(5.0, device=dev, requires_grad=True),
            )
            sl = SpotLight(
                position=torch.tensor([-1.5, 1.1, 1.4], device=dev, requires_grad=True),
                direction=torch.tensor([0.65, -0.45, -0.60], device=dev, requires_grad=True),
                color=torch.tensor([0.4, 0.8, 1.0], device=dev, requires_grad=True),
                intensity=torch.tensor(7.0, device=dev, requires_grad=True),
                range=torch.tensor(6.0, device=dev, requires_grad=True),
                inner_cone_deg=torch.tensor(18.0, device=dev, requires_grad=True),
                outer_cone_deg=torch.tensor(42.0, device=dev, requires_grad=True),
            )
            params: dict[str, Tensor] = {
                "albedo": mat.albedo,
                "metallic": mat.metallic,
                "roughness": mat.roughness,
                "ior": mat.ior,
                "emission": mat.emission,
                "normal_scale": mat.normal_scale,
                "uv_scale": mat.uv_scale,
                "tex_alb": tex_alb.data,
                "tex_nrm": tex_nrm.data,
                "tex_orm": tex_orm.data,
                "env_map": env_map,
                "sun_dir": sun_dir,
                "sun_col": sun_col,
                "pl_pos": pl.position,
                "pl_col": pl.color,
                "pl_int": pl.intensity,
                "pl_rng": pl.range,
                "sl_pos": sl.position,
                "sl_dir": sl.direction,
                "sl_col": sl.color,
                "sl_int": sl.intensity,
                "sl_rng": sl.range,
                "sl_in": sl.inner_cone_deg,
                "sl_out": sl.outer_cone_deg,
            }
            if train_geom_cam:
                params.update({"verts": verts, "norms": norms, "uvs": uvs, "eye": eye})
            return mesh, mat, cam, env, sun_dir, sun_col, [pl], [sl], params

        r_in = _build()
        with metal_enabled(False):
            gb_r = pipe.render_scene(
                w, h, r_in[2], [(r_in[0], None, r_in[1])], r_in[3],
                sun_dir=r_in[4], sun_color=r_in[5], point_lights=r_in[6], spot_lights=r_in[7],
            )
            (gb_r.color[..., :3] * w_col).sum().backward()

        m_in = _build()
        with metal_enabled(True):
            gb_m = pipe.render_scene(
                w, h, m_in[2], [(m_in[0], None, m_in[1])], m_in[3],
                sun_dir=m_in[4], sun_color=m_in[5], point_lights=m_in[6], spot_lights=m_in[7],
            )
            (gb_m.color[..., :3] * w_col).sum().backward()

        assert torch.allclose(gb_m.depth, gb_r.depth, atol=1e-4)
        col_rel = ((gb_m.color - gb_r.color).abs() / gb_r.color.abs().clamp(min=1.0)).max().item()
        assert col_rel < 1e-3, f"train_geom_cam={train_geom_cam}: color rel diff {col_rel:.3e}"
        for k in r_in[8]:
            gr = r_in[8][k].grad
            gm = m_in[8][k].grad
            assert gr is not None and gm is not None and torch.isfinite(gm).all()
            abs_e = (gm - gr).abs().max().item()
            rel_e = abs_e / max(gr.abs().max().item(), 1e-4)
            assert abs_e < 2e-3 or rel_e < 2.5e-3, f"geom={train_geom_cam} {k}: abs={abs_e:.3e} rel={rel_e:.3e}"



