"""Unit, hybrid SDF, 9-tap PCF, and MPS Metal parity tests for TorchGFX Shadow Mapping."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
from typing import Any
import pytest
import torch

import torchgfx as gfx
from torchgfx.shadows import (
    DepthOnlyShader,
    DirectionalShadowLight,
    ShadowMap,
    ShadowMapPass,
    ShadowedBlinnPhongShader,
    clear_shadow_caches,
    orthographic,
    sample_shadow_pcf,
)

MPS_AVAILABLE = torch.backends.mps.is_available()


def _load_showcase_module() -> Any:
    mod_name = "_example_04_shadow_mapping_test"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = Path(__file__).resolve().parents[1] / "examples" / "04_shadow_mapping.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_orthographic_projection_depth_and_autograd() -> None:
    """Verify orthographic() maps z_view = -near -> 0.0, -far -> 1.0, w_clip = 1.0, and supports autograd."""
    # Also verify non-grad fast path matches differentiable stack path identically
    proj_fast = orthographic(left=-3.0, right=3.0, bottom=-2.0, top=2.0, near=0.5, far=20.5, device="cpu")
    near_t = torch.tensor(0.5, requires_grad=True)
    far_t = torch.tensor(20.5, requires_grad=True)
    proj = orthographic(left=-3.0, right=3.0, bottom=-2.0, top=2.0, near=near_t, far=far_t, device="cpu")
    assert proj.shape == (4, 4)
    assert torch.allclose(proj_fast, proj.detach(), atol=1e-6)

    pts_view = torch.tensor(
        [
            [0.0, 0.0, -0.5],    # z_view = -near -> ndc_z = 0.0
            [0.0, 0.0, -20.5],   # z_view = -far  -> ndc_z = 1.0
            [0.0, 0.0, -10.5],   # midpoint      -> ndc_z = 0.5
            [-3.0, -2.0, -0.5],  # bottom-left near corner
            [3.0, 2.0, -20.5],   # top-right far corner
        ],
        dtype=torch.float32,
    )
    clip = gfx.transform_homogeneous(pts_view, proj)

    assert torch.allclose(clip[:, 3], torch.ones(5), atol=1e-6)
    assert torch.allclose(clip[0, 2], torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(clip[1, 2], torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(clip[2, 2], torch.tensor(0.5), atol=1e-6)
    assert torch.allclose(clip[3, :2], torch.tensor([-1.0, -1.0]), atol=1e-6)
    assert torch.allclose(clip[4, :2], torch.tensor([1.0, 1.0]), atol=1e-6)

    loss = clip[:, 2].sum()
    loss.backward()
    assert near_t.grad is not None and near_t.grad.abs().item() > 0.0
    assert far_t.grad is not None and far_t.grad.abs().item() > 0.0


def test_mesh_blocker_casts_umbra_on_ground_plane() -> None:
    """Elevated blocker mesh between directional light and ground plane yields vis < 0.1 in umbra, > 0.9 outside."""
    dev = torch.device("cpu")
    light = DirectionalShadowLight(
        light_dir=(0.5, 1.0, 0.25),
        target=(0.0, 0.0, 0.0),
        ortho_extent=4.0,
        distance=8.0,
        near=0.5,
        far=18.0,
        device=dev,
    )
    ground = gfx.Mesh.plane(width=6.0, depth=6.0, device=dev)
    blocker = gfx.Mesh.cube(size=1.2, device=dev)
    blocker_height = 1.6
    blocker_model = gfx.translate((0.0, blocker_height, 0.0), device=dev)

    shadow_pass = ShadowMapPass(resolution=256)
    smap = shadow_pass(light, mesh_casters=[(ground, None), (blocker, blocker_model)])
    assert isinstance(smap, ShadowMap)
    assert smap.depth.shape == (256, 256)
    assert float(smap.depth.min()) < 0.55

    ld = light.light_dir
    umbra_center = torch.tensor([0.0, blocker_height, 0.0]) - (blocker_height / ld[1]) * ld
    umbra_center[1] = 0.0

    query_pts = torch.stack(
        [
            umbra_center,
            torch.tensor([2.2, 0.0, 2.2]),
            torch.tensor([-2.2, 0.0, 2.0]),
            torch.tensor([25.0, 0.0, 25.0]),
        ],
        dim=0,
    )
    normals = torch.tensor([[0.0, 1.0, 0.0]] * 4)

    vis = sample_shadow_pcf(smap, query_pts, normals, kernel_radius=1)
    assert vis.shape == (4,)
    assert float(vis[0]) < 0.1, f"Expected dark umbra (< 0.1), got {float(vis[0])}"
    assert float(vis[1]) > 0.9, f"Expected lit ground (> 0.9), got {float(vis[1])}"
    assert float(vis[2]) > 0.9, f"Expected lit ground (> 0.9), got {float(vis[2])}"
    assert torch.allclose(vis[3], torch.tensor(1.0), atol=1e-6)

    cam = gfx.Camera.create(eye=(0.0, 5.5, 0.01), target=(0.0, 0.0, 0.0), fov_deg=55.0, aspect=1.0, device=dev)
    lit_pipe = gfx.RasterPipeline(shader=ShadowedBlinnPhongShader(), mode="hard")

    fb_shadowed = lit_pipe(
        gfx.Framebuffer.create(96, 96, clear_color=(0.0, 0.0, 0.0, 1.0), device=dev),
        mesh=ground,
        mvp=cam.mvp(),
        light_dir=light.light_dir,
        camera_pos=cam.eye,
        shadow_map=smap,
        base_color=(0.9, 0.9, 0.9),
    )
    fb_unshadowed = lit_pipe(
        gfx.Framebuffer.create(96, 96, clear_color=(0.0, 0.0, 0.0, 1.0), device=dev),
        mesh=ground,
        mvp=cam.mvp(),
        light_dir=light.light_dir,
        camera_pos=cam.eye,
        base_color=(0.9, 0.9, 0.9),
    )
    floor_mask = fb_unshadowed.depth < 0.99
    min_lum_shadowed = float(fb_shadowed.color[..., :3][floor_mask].mean(dim=-1).min())
    min_lum_unshadowed = float(fb_unshadowed.color[..., :3][floor_mask].mean(dim=-1).min())
    max_lum_shadowed = float(fb_shadowed.color[..., :3][floor_mask].mean(dim=-1).max())
    assert min_lum_shadowed < 0.35 * min_lum_unshadowed
    assert max_lum_shadowed > 0.95 * min_lum_unshadowed


def test_hybrid_sdf_sphere_casts_circular_shadow_onto_raster_plane() -> None:
    """Hybrid SDF caster (`sd_sphere`) casts an accurate circular shadow onto a rasterized `Mesh.plane()`."""
    dev = torch.device("cpu")
    light = DirectionalShadowLight(
        light_dir=(0.0, 1.0, 0.0),
        target=(0.0, 0.0, 0.0),
        ortho_extent=3.0,
        distance=6.0,
        near=0.5,
        far=12.0,
        device=dev,
    )
    sphere_radius = 0.85
    sphere_center = torch.tensor([0.25, 1.5, -0.15], dtype=torch.float32, device=dev)

    def sphere_sdf(p: torch.Tensor) -> torch.Tensor:
        return gfx.sd_sphere(p - sphere_center, radius=sphere_radius)

    bounds = ((-1.0, 0.4, -1.3), (1.4, 2.6, 1.0))
    shadow_pass = ShadowMapPass(resolution=256, sdf_max_steps=64)
    smap = shadow_pass(light, mesh_casters=None, sdf_caster=(sphere_sdf, bounds))

    angles = torch.linspace(0.0, 2.0 * math.pi, 17, device=dev)[:-1]
    dirs_xz = torch.stack([torch.cos(angles), torch.zeros_like(angles), torch.sin(angles)], dim=-1)
    proj_center = torch.tensor([0.25, 0.0, -0.15], device=dev)

    inner_pts = proj_center + 0.60 * dirs_xz
    outer_pts = proj_center + 1.05 * dirs_xz
    up_n = torch.tensor([0.0, 1.0, 0.0], device=dev).expand_as(inner_pts)

    vis_inner = sample_shadow_pcf(smap, inner_pts, up_n)
    vis_outer = sample_shadow_pcf(smap, outer_pts, up_n)
    assert torch.all(vis_inner < 0.1), f"Inner circle points should be in umbra (< 0.1), max={float(vis_inner.max())}"
    assert torch.all(vis_outer > 0.9), f"Outer circle points should be lit (> 0.9), min={float(vis_outer.min())}"

    ground = gfx.Mesh.plane(width=4.0, depth=4.0, device=dev)
    ortho_cam = light.to_camera()
    assert isinstance(ortho_cam, gfx.Camera)

    pipe = gfx.RasterPipeline(
        shader=ShadowedBlinnPhongShader(specular_strength=0.0, rim_strength=0.0),
        cull="back",
        mode="hard",
    )
    fb = pipe(
        gfx.Framebuffer.create(128, 128, clear_color=(0.0, 0.0, 0.0, 1.0), device=dev),
        mesh=ground,
        mvp=ortho_cam.mvp(),
        light_dir=light.light_dir,
        light_color=(1.0, 1.0, 1.0),
        ambient_sky=(0.05, 0.05, 0.05),
        ambient_ground=(0.05, 0.05, 0.05),
        base_color=(1.0, 1.0, 1.0),
        shadow_map=smap,
    )
    pixel_area = (6.0 * 6.0) / float(128 * 128)
    plane_pixels = fb.depth < 0.99
    shadowed_pixels = plane_pixels & (fb.color[..., 0] < 0.35)
    measured_area = float(shadowed_pixels.sum().item()) * pixel_area
    expected_area = math.pi * (sphere_radius ** 2)
    assert abs(measured_area - expected_area) / expected_area < 0.08, (
        f"Measured circular shadow area {measured_area:.3f} vs expected {expected_area:.3f}"
    )


def test_soft_9tap_pcf_penumbra_intermediate_values() -> None:
    """9-tap PCF produces smooth intermediate penumbra values (0.1 < vis < 0.9) across shadow edges."""
    dev = torch.device("cpu")
    light = DirectionalShadowLight(
        light_dir=(0.0, 1.0, 0.0),
        target=(0.0, 0.0, 0.0),
        ortho_extent=2.0,
        distance=5.0,
        near=0.5,
        far=10.0,
        device=dev,
    )
    blocker = gfx.Mesh.cube(size=1.6, device=dev)
    blocker_model = gfx.translate((0.0, 1.5, 0.0), device=dev)
    smap = ShadowMapPass(resolution=128)(light, mesh_casters=[(blocker, blocker_model)])

    xs = torch.linspace(0.68, 0.92, 97, device=dev)
    pts = torch.stack([xs, torch.zeros_like(xs), torch.zeros_like(xs)], dim=-1)
    normals = torch.tensor([0.0, 1.0, 0.0], device=dev).expand_as(pts)

    vis_pcf = sample_shadow_pcf(smap, pts, normals, kernel_radius=1)
    vis_hard = sample_shadow_pcf(smap, pts, normals, kernel_radius=0)

    assert torch.all((vis_hard == 0.0) | (vis_hard == 1.0))

    assert float(vis_pcf[0]) < 0.1
    assert float(vis_pcf[-1]) > 0.9
    diffs = vis_pcf[1:] - vis_pcf[:-1]
    assert torch.all(diffs >= -1e-5), "PCF penumbra profile across straight edge must be monotonically non-decreasing"

    penumbra_mask = (vis_pcf > 0.1) & (vis_pcf < 0.9)
    num_penumbra = int(penumbra_mask.sum().item())
    assert num_penumbra >= 15, f"Expected smooth penumbra band with >=15 intermediate samples, got {num_penumbra}"
    assert bool(((vis_pcf > 0.15) & (vis_pcf < 0.45)).any())
    assert bool(((vis_pcf > 0.55) & (vis_pcf < 0.85)).any())


def test_rayshader_and_mesh_combined_shadow_pass() -> None:
    """Verify ShadowMapPass accepts a RayShader subclass alongside triangle mesh casters."""
    class MiniCapsuleRayShader(gfx.RayShader):
        sdf_bounds = ((-1.2, 0.5, -1.2), (1.2, 2.5, 1.2))

        def sdf(self, p: torch.Tensor, **uniforms) -> torch.Tensor:
            offset_x = float(uniforms.get("offset_x", -0.9))
            q = p - torch.tensor([offset_x, 1.4, 0.0], device=p.device)
            return gfx.sd_sphere(q, radius=0.45)

        def shade_hits(self, hits: gfx.RayHitBatch, **uniforms) -> torch.Tensor:
            return torch.ones((hits.hit_pos.shape[0], 4), device=hits.hit_pos.device)

    dev = torch.device("cpu")
    light = DirectionalShadowLight(light_dir=(0.0, 1.0, 0.0), ortho_extent=2.5, distance=6.0, device=dev)
    cube = gfx.Mesh.cube(size=0.8, device=dev)
    cube_m = gfx.translate((0.9, 1.4, 0.0), device=dev)

    smap = ShadowMapPass(resolution=128)(
        light,
        mesh_casters=[(cube, cube_m)],
        sdf_caster=MiniCapsuleRayShader(),
        offset_x=-0.9,
    )
    pts = torch.tensor(
        [
            [-0.9, 0.0, 0.0],
            [0.9, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    normals = torch.tensor([[0.0, 1.0, 0.0]] * 3)
    vis = sample_shadow_pcf(smap, pts, normals)
    assert float(vis[0]) < 0.1
    assert float(vis[1]) < 0.1
    assert float(vis[2]) > 0.9

    depth_fb = gfx.RasterPipeline(shader=DepthOnlyShader(), cull="none")(
        gfx.Framebuffer.create(64, 64, device=dev),
        mesh=cube,
        light_vp=light.light_vp,
        model=cube_m,
    )
    assert float(depth_fb.depth.min()) < 0.9


@pytest.mark.skipif(not MPS_AVAILABLE, reason="Requires Apple Metal MPS backend")
def test_mps_carved_sculpture_and_shadow_map_metal_parity() -> None:
    """Verify JIT MSL shadow depth & camera SDF kernels match pure-PyTorch (`METAL:OFF`) on MPS."""
    mod = _load_showcase_module()
    dev = torch.device("mps")
    graph = mod.ShadowShowcaseGraph(device=dev, shadow_res=256)
    orb = mod.CarvedSculptureRayShader.compute_orb_centers(0.55, dev)
    twist_s = 0.65

    _, caster_draws = graph._build_scene_draws(0.55)
    mesh_casters = [(m, mod_m) for (m, mod_m, _) in caster_draws]

    # 1. Hybrid ShadowMapPass parity (Metal DepthOnly + render_shadow_metal vs PyTorch)
    with gfx.metal_enabled(True):
        smap_metal = graph.passes["shadow_map"](
            graph.light,
            mesh_casters=mesh_casters,
            sdf_caster=graph.ray_shader,
            twist_s=twist_s,
            orb_centers=orb,
        )
    with gfx.metal_enabled(False):
        smap_py = graph.passes["shadow_map"](
            graph.light,
            mesh_casters=mesh_casters,
            sdf_caster=graph.ray_shader,
            twist_s=twist_s,
            orb_centers=orb,
        )
    depth_diff = (smap_metal.depth - smap_py.depth).abs()
    assert float(depth_diff.mean().item()) < 5e-5, f"Shadow depth mean error too large: {float(depth_diff.mean())}"
    assert float(depth_diff.max().item()) < 2e-3, f"Shadow depth max error too large: {float(depth_diff.max())}"

    # 2. CarvedSculptureRayShader.render_metal vs pure-PyTorch RayPipeline parity
    cam = gfx.Camera.create(
        eye=(-0.85, 2.65, 4.78),
        target=(-0.42, -0.18, -0.15),
        fov_deg=47.0,
        aspect=256.0 / 176.0,
        device=dev,
    )
    fb_init = gfx.Framebuffer.create(256, 176, clear_color=(0.03, 0.04, 0.08, 1.0), device=dev)
    fb_ray_metal = graph.ray_shader.render_metal(
        fb_init,
        camera=cam,
        max_steps=60,
        max_dist=28.0,
        hit_eps=1.5e-3,
        depth_test=True,
        depth_write=True,
        time=0.55,
        twist_s=twist_s,
        orb_centers=orb,
        light_dir=graph.light.light_dir,
        shadow_map=smap_py,
    )
    with gfx.metal_enabled(False):
        fb_ray_py = graph.passes["ray_sdf"](
            fb_init,
            camera=cam,
            time=0.55,
            twist_s=twist_s,
            orb_centers=orb,
            light_dir=graph.light.light_dir,
            shadow_map=smap_py,
        )
    assert float((fb_ray_metal.color - fb_ray_py.color).abs().mean().item()) < 5e-4
    assert float((fb_ray_metal.depth - fb_ray_py.depth).abs().mean().item()) < 5e-5

    # 3. Full 4-pass ShadowShowcaseGraph.render_frame parity (`METAL:ON` vs `METAL:OFF`)
    with gfx.metal_enabled(True):
        full_metal = graph.render_frame(256, 176, anim_t=0.55, camera=cam)
    with gfx.metal_enabled(False):
        full_py = graph.render_frame(256, 176, anim_t=0.55, camera=cam)
    full_err = float((full_metal.color - full_py.color).abs().mean().item())
    assert full_err < 1.5e-3, f"Full ShadowShowcaseGraph mean abs diff too high: {full_err}"


@pytest.mark.skipif(not MPS_AVAILABLE, reason="Requires Apple Metal MPS backend")
def test_mps_shadowed_blinn_phong_autograd_and_python_sdf_nosync() -> None:
    """Verify trainable Texture2D autograd and arbitrary Python `sdf_fn` zero-sync shadow pass on MPS."""
    dev = torch.device("mps")
    light = DirectionalShadowLight(light_dir=(0.3, 1.0, 0.2), ortho_extent=3.0, distance=6.0, device=dev)

    sphere_c = torch.tensor([0.0, 1.4, 0.0], device=dev)
    sdf_fn = lambda p: gfx.sd_sphere(p - sphere_c, radius=0.65)
    spass = ShadowMapPass(resolution=128, sdf_max_steps=48)

    with gfx.metal_enabled(True):
        sm_on = spass(light, sdf_caster=(sdf_fn, ((-1.0, 0.5, -1.0), (1.0, 2.3, 1.0))))
    with gfx.metal_enabled(False):
        sm_off = spass(light, sdf_caster=(sdf_fn, ((-1.0, 0.5, -1.0), (1.0, 2.3, 1.0))))
    assert float((sm_on.depth - sm_off.depth).abs().mean().item()) < 5e-5

    # Trainable texture backward pass through ShadowedBlinnPhongShader on MPS with METAL_ENABLED=True
    tex = gfx.Texture2D.checkerboard(32, 32, trainable=True, device=dev)
    ground = gfx.Mesh.plane(width=4.0, depth=4.0, device=dev)
    cam = gfx.Camera.create(eye=(0.0, 3.5, 2.5), target=(0.0, 0.0, 0.0), aspect=1.0, device=dev)
    pipe = gfx.RasterPipeline(shader=ShadowedBlinnPhongShader(), mode="hard")

    with gfx.metal_enabled(True):
        fb = pipe(
            gfx.Framebuffer.create(64, 64, device=dev),
            mesh=ground,
            mvp=cam.mvp(),
            albedo_tex=tex,
            light_dir=light.light_dir,
            camera_pos=cam.eye,
            shadow_map=sm_on,
        )
        loss = fb.color[..., :3].mean()
        loss.backward()
    assert tex.data.grad is not None
    assert float(tex.data.grad.abs().sum().item()) > 0.0


def test_shadow_faces_cache_invalidation_on_inplace_mutation_and_clear() -> None:
    """In-place `mesh.faces.copy_(...)` invalidates `_faces_lru` immediately without stale geometry."""
    dev = torch.device("cpu")
    light = DirectionalShadowLight(light_dir=(0.0, 1.0, 0.0), ortho_extent=2.0, distance=5.0, device=dev)
    cube = gfx.Mesh.cube(size=1.6, device=dev)
    spass = ShadowMapPass(resolution=128)

    sm1 = spass(light, mesh_casters=[(cube, None)])
    occ1 = int((sm1.depth < 0.99).sum().item())
    assert occ1 > 1200

    # Mutate `cube.faces` in-place (degenerate all triangles except 1 thin triangle!)
    mutated = torch.zeros_like(cube.faces)
    mutated[0] = cube.faces[8]  # Keep only one triangle of the +Y top face
    cube.faces.copy_(mutated)

    sm2 = spass(light, mesh_casters=[(cube, None)])
    occ2 = int((sm2.depth < 0.99).sum().item())
    assert occ2 > 100
    assert occ2 < int(0.65 * occ1), f"Expected fewer occluded texels after in-place face collapse ({occ2} vs {occ1})"

    clear_shadow_caches()
    sm3 = spass(light, mesh_casters=[(cube, None)])
    assert torch.allclose(sm2.depth, sm3.depth, atol=1e-6)


def test_deep_frustum_world_consistent_bias_no_peter_panning() -> None:
    """Deep outdoor shadow frustum (`far = 125m`) preserves close contact shadows without Peter-Panning."""
    dev = torch.device("cpu")
    light = DirectionalShadowLight(
        light_dir=(0.35, 0.90, 0.26),
        target=(0.0, 0.0, 0.0),
        ortho_extent=6.0,
        distance=40.0,
        near=0.5,
        far=125.5,
        device=dev,
    )
    ground = gfx.Mesh.plane(width=10.0, depth=10.0, device=dev)
    # Low slab centered only 0.16m above ground (`y in [0.06, 0.26]`); old 0.004*125=0.50m bias erased this!
    low_box = gfx.Mesh.cube(size=1.0, device=dev)
    box_model = gfx.translate((0.0, 0.16, 0.0), device=dev) @ gfx.scale((1.4, 0.20, 1.4), device=dev)

    smap = ShadowMapPass(resolution=512)(light, mesh_casters=[(ground, None), (low_box, box_model)])

    ld = light.light_dir
    contact_pt = torch.tensor([0.0, 0.16, 0.0]) - (0.16 / float(ld[1])) * ld
    contact_pt[1] = 0.0
    lit_pt = torch.tensor([3.5, 0.0, 3.5])
    pts = torch.stack([contact_pt, lit_pt], dim=0)
    up_n = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])

    vis = sample_shadow_pcf(smap, pts, up_n, kernel_radius=1)
    assert float(vis[0]) < 0.15, f"Expected dark contact shadow under low box at far=125m, got {float(vis[0]):.3f}"
    assert float(vis[1]) > 0.99, f"Expected zero shadow acne on lit ground at far=125m, got {float(vis[1]):.3f}"

    vis_wb = sample_shadow_pcf(smap, pts, up_n, kernel_radius=1, world_bias=0.04)
    assert float(vis_wb[0]) < 0.15 and float(vis_wb[1]) > 0.99


def test_fit_to_camera_texel_snapping_and_rotation_invariance() -> None:
    """`DirectionalShadowLight.fit_to_camera` snaps to the light-space texel grid and keeps constant extent."""
    dev = torch.device("cpu")
    res = 512
    ldir = (0.42, 0.82, 0.38)
    cam0 = gfx.Camera.create(eye=(0.0, 2.0, 5.0), target=(0.0, 0.5, 0.0), fov_deg=55.0, aspect=1.5, device=dev)
    fit0 = DirectionalShadowLight.fit_to_camera(cam0, light_dir=ldir, max_distance=14.0, resolution=res)

    # Fixed world landmark projected into shadow-map texel coordinates
    p_world = torch.tensor([[0.37, 0.25, -1.85]], dtype=torch.float32, device=dev)

    def _subtexel_phase(lgt: DirectionalShadowLight) -> tuple[float, float]:
        clip = gfx.transform_homogeneous(p_world, lgt.light_vp)[0]
        su = (float(clip[0].item()) * 0.5 + 0.5) * res
        sv = (0.5 - float(clip[1].item()) * 0.5) * res
        return su - math.floor(su), sv - math.floor(sv)

    fx0, fy0 = _subtexel_phase(fit0)

    # 1. Sub-texel camera translations shift shadow UV by exact integer texels (constant fractional phase!)
    for shift in [(0.013, -0.007, 0.021), (0.194, 0.083, -0.312), (-0.731, 0.412, 0.529)]:
        eye_s = (0.0 + shift[0], 2.0 + shift[1], 5.0 + shift[2])
        tgt_s = (0.0 + shift[0], 0.5 + shift[1], 0.0 + shift[2])
        cam_s = gfx.Camera.create(eye=eye_s, target=tgt_s, fov_deg=55.0, aspect=1.5, device=dev)
        fit_s = fit0.fit_to_camera(cam_s, max_distance=14.0, resolution=res)
        fxs, fys = _subtexel_phase(fit_s)
        dx = min(abs(fxs - fx0), 1.0 - abs(fxs - fx0))
        dy = min(abs(fys - fy0), 1.0 - abs(fys - fy0))
        assert dx < 5e-4 and dy < 5e-4, f"Sub-texel crawl detected: ({fxs:.5f}, {fys:.5f}) vs ({fx0:.5f}, {fy0:.5f})"

    # 2. Rotating the camera preserves exact `ortho_extent` (no shadow resolution breathing)
    for yaw in [0.4, 1.15, 2.35, -1.7]:
        eye_r = (5.0 * math.sin(yaw), 2.0, 5.0 * math.cos(yaw))
        cam_r = gfx.Camera.create(eye=eye_r, target=(0.0, 0.5, 0.0), fov_deg=55.0, aspect=1.5, device=dev)
        fit_r = DirectionalShadowLight.fit_to_camera(cam_r, light_dir=ldir, max_distance=14.0, resolution=res)
        assert abs(float(fit_r.ortho_extent) - float(fit0.ortho_extent)) < 1e-5


def test_tensor_near_far_sdf_march_and_shader_metadata() -> None:
    """Verify Tensor `near`/`far` in `_march_sdf_depth_nosync` and Metal shader IDs + Tensor scalar uniforms."""
    assert DepthOnlyShader().metal_shader_type() == 2
    assert ShadowedBlinnPhongShader().metal_shader_type() == 3

    devs = [torch.device("cpu")]
    if MPS_AVAILABLE:
        devs.append(torch.device("mps"))

    for dev in devs:
        near_t = torch.tensor(2.0, dtype=torch.float32, device=dev)
        far_t = torch.tensor(10.0, dtype=torch.float32, device=dev)
        light = DirectionalShadowLight(
            light_dir=(0.0, 1.0, 0.0),
            target=(0.0, 0.0, 0.0),
            ortho_extent=2.0,
            distance=6.0,
            near=near_t,
            far=far_t,
            device=dev,
        )
        # Sphere top at y = 2.0 -> distance from light eye (y=6.0) is 4.0 -> depth = (4.0 - 2.0)/(10.0 - 2.0) = 0.25!
        sdf_fn = lambda p: gfx.sd_sphere(p - torch.tensor([0.0, 1.0, 0.0], device=p.device), radius=1.0)
        smap = ShadowMapPass(resolution=65, sdf_max_steps=64)(
            light, sdf_caster=(sdf_fn, ((-1.5, -0.5, -1.5), (1.5, 2.5, 1.5)))
        )
        center_d = float(smap.depth[32, 32].item())
        assert abs(center_d - 0.25) < 0.01, f"Expected depth ~0.25 for Tensor near=2, far=10 on {dev}, got {center_d}"

    # Verify Tensor scalar uniform autograd in ShadowedBlinnPhongShader
    spec_s = torch.tensor(0.65, requires_grad=True)
    shin_s = torch.tensor(42.0, requires_grad=True)
    rim_s = torch.tensor(0.25, requires_grad=True)
    quad = gfx.Mesh.plane(width=2.0, depth=2.0, device="cpu")
    cam = gfx.Camera.create(eye=(0.0, 2.2, 1.8), target=(0.0, 0.0, 0.0), aspect=1.0, device="cpu")
    pipe = gfx.RasterPipeline(shader=ShadowedBlinnPhongShader(), mode="hard")
    fb = pipe(
        gfx.Framebuffer.create(32, 32, device="cpu"),
        mesh=quad,
        mvp=cam.mvp(),
        camera_pos=cam.eye,
        light_dir=torch.tensor([0.2, 0.9, 0.4]),
        specular_strength=spec_s,
        shininess=shin_s,
        rim_strength=rim_s,
    )
    fb.color[..., :3].mean().backward()
    assert spec_s.grad is not None and float(spec_s.grad.abs().item()) > 0.0
    assert shin_s.grad is not None and float(shin_s.grad.abs().item()) > 0.0
    assert rim_s.grad is not None and float(rim_s.grad.abs().item()) > 0.0

