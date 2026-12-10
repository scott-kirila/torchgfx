"""Unit, physical light transport, MIS, Two-Level TLAS/BLAS, and 25k-tri MPS speed tests for PathTracerPipeline."""

from __future__ import annotations

import time
import torch

import torchgfx as gfx
from torchgfx.atrium import build_sponza_atrium
from torchgfx.pbr import EnvironmentIBL
from torchgfx.scene import clear_caches
from torchgfx.pathtracer import (
    BVH,
    PathTracerMaterial,
    PathTracerPipeline,
    _BLAS_LRU,
    _ENV_CDF_LRU,
    _compute_denoise_mix,
    _eval_env_bilinear_pytorch,
    _sample_tex_heap_pytorch,
    bvh_intersect_rays_pytorch,
    compute_mesh_tangents,
)


def _bruteforce_ray_triangles(
    bvh: BVH,
    ro: torch.Tensor,
    rd: torch.Tensor,
    t_min: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(R * F) Möller–Trumbore brute-force reference across all world triangles in `bvh`."""
    v0 = bvh.tri_v0_mat[:, :3].unsqueeze(0)  # (1, F, 3)
    e1 = bvh.tri_e1[:, :3].unsqueeze(0)
    e2 = bvh.tri_e2[:, :3].unsqueeze(0)

    ro_e = ro.unsqueeze(1)  # (R, 1, 3)
    rd_e = rd.unsqueeze(1)

    pvec = torch.linalg.cross(rd_e.expand(-1, v0.shape[1], -1), e2.expand(ro.shape[0], -1, -1))
    det = (e1 * pvec).sum(dim=-1)
    valid = det.abs() > 1e-8
    inv_det = torch.where(valid, 1.0 / torch.where(valid, det, torch.ones_like(det)), 0.0)

    tvec = ro_e - v0
    u = (tvec * pvec).sum(dim=-1) * inv_det
    qvec = torch.linalg.cross(tvec, e1.expand(ro.shape[0], -1, -1))
    v = (rd_e * qvec).sum(dim=-1) * inv_det
    t = (e2 * qvec).sum(dim=-1) * inv_det

    hit = valid & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > t_min)
    t_masked = torch.where(hit, t, torch.full_like(t, 1e20))
    min_t, min_idx = t_masked.min(dim=1)
    best_tri = torch.where(min_t < 1e19, min_idx, torch.full_like(min_idx, -1))
    return best_tri, min_t


def test_bvh_exact_ray_triangle_parity_and_tlas_instancing() -> None:
    """Verify 0 mismatches vs brute-force, true BLAS instancing deduplication, and in-place `update_dynamic`."""
    torch.manual_seed(42)
    mat = PathTracerMaterial()
    m_torus = gfx.Mesh.torus(major_r=1.1, minor_r=0.28, major_segments=24, minor_segments=14, device="cpu")
    m_sphere = gfx.Mesh.uv_sphere(radius=0.55, lat_segments=16, lon_segments=20, device="cpu")
    m_cube = gfx.Mesh.cube(size=0.85, device="cpu")
    m_plane = gfx.Mesh.plane(width=5.0, depth=5.0, device="cpu")

    # Verify tangent orthonormality on procedural geometry
    tan = compute_mesh_tangents(m_torus)
    assert tan.shape == (m_torus.num_vertices, 4)
    dots = (tan[:, :3] * gfx.normalize(m_torus.normals)).sum(dim=-1).abs().max().item()
    assert dots < 1e-4

    instances = [
        (m_torus, gfx.euler_to_matrix((0.4, 0.7, -0.2), device="cpu"), mat),
        (m_sphere, gfx.translate((0.65, 0.35, -0.45), device="cpu"), mat),
        (m_cube, gfx.translate((-0.9, 0.1, 0.5), device="cpu") @ gfx.scale((0.8, 1.3, 0.9), device="cpu"), mat),
        (m_plane, gfx.translate((0.0, -1.1, 0.0), device="cpu"), mat),
    ]
    bvh = BVH.build(instances, device="cpu")
    assert bvh.num_triangles > 1250

    # 1,000 random rays spanning arbitrary origins and directions (including axis-aligned directions)
    ro = (torch.rand((1000, 3), dtype=torch.float32) - 0.5) * 6.0
    targets = (torch.rand((1000, 3), dtype=torch.float32) - 0.5) * 3.0
    rd = gfx.normalize(targets - ro)
    rd[0] = torch.tensor([0.0, 0.0, -1.0])
    rd[1] = torch.tensor([1.0, 0.0, 0.0])
    rd[2] = torch.tensor([0.0, -1.0, 0.0])

    tri_bvh, t_bvh, _, _ = bvh_intersect_rays_pytorch(bvh, ro, rd, t_min=1e-4)
    tri_bf, t_bf = _bruteforce_ray_triangles(bvh, ro, rd, t_min=1e-4)

    mismatches = int((tri_bvh != tri_bf).sum().item())
    assert mismatches == 0, f"Expected 0 BVH vs brute-force mismatches, got {mismatches}"
    hit_mask = tri_bf >= 0
    assert int(hit_mask.sum().item()) > 350
    assert torch.allclose(t_bvh[hit_mask], t_bf[hit_mask], atol=1e-4)

    # Verify fast dynamic transform refit (`update_dynamic`) mutates in-place AND returns `self` with 0 mismatches
    moved_instances = [
        (m_torus, gfx.euler_to_matrix((-0.5, 1.1, 0.3), device="cpu"), mat),
        (m_sphere, gfx.translate((-0.45, 0.60, 0.35), device="cpu"), mat),
        (m_cube, gfx.translate((0.8, -0.1, -0.4), device="cpu"), mat),
        (m_plane, gfx.translate((0.0, -1.1, 0.0), device="cpu"), mat),
    ]
    ret_bvh = bvh.update_dynamic(moved_instances)
    assert ret_bvh is bvh
    tri_bvh2, t_bvh2, _, _ = bvh_intersect_rays_pytorch(bvh, ro, rd, t_min=1e-4)
    tri_bf2, t_bf2 = _bruteforce_ray_triangles(bvh, ro, rd, t_min=1e-4)
    assert int((tri_bvh2 != tri_bf2).sum().item()) == 0
    assert torch.allclose(t_bvh2[tri_bf2 >= 0], t_bf2[tri_bf2 >= 0], atol=1e-4)

    # Verify topology change in `update_dynamic` also mutates `bvh` in-place AND returns `bvh`
    expanded_instances = moved_instances + [(m_cube, gfx.translate((0.0, 1.2, 0.0), device="cpu"), mat)]
    ret_top = bvh.update_dynamic(expanded_instances)
    assert ret_top is bvh
    tri_bvh3, _, _, _ = bvh_intersect_rays_pytorch(bvh, ro, rd, t_min=1e-4)
    tri_bf3, _ = _bruteforce_ray_triangles(bvh, ro, rd, t_min=1e-4)
    assert int((tri_bvh3 != tri_bf3).sum().item()) == 0

    # Verify true BLAS deduplication when instancing the same Mesh 8 times
    repeated = [(m_torus, gfx.translate((float(i) * 0.5, 0.0, 0.0), device="cpu"), mat) for i in range(8)]
    bvh_inst = BVH.build(repeated, device="cpu")
    assert bvh_inst.num_triangles == 8 * m_torus.num_faces
    assert bvh_inst.blas_v0.shape[0] == m_torus.num_faces


def test_cornell_red_wall_indirect_color_bleeding() -> None:
    """White diffuse sphere next to a sunlit red wall gains strong red GI bounce at max_bounces >= 2."""
    sphere = gfx.Mesh.uv_sphere(radius=0.55, lat_segments=20, lon_segments=28, device="cpu")
    wall = gfx.Mesh.cube(size=1.0, device="cpu")

    white_mat = PathTracerMaterial(albedo=(0.92, 0.92, 0.92), roughness=0.95, metallic=0.0)
    red_mat = PathTracerMaterial(albedo=(0.96, 0.03, 0.03), roughness=0.95, metallic=0.0)

    wall_model = gfx.translate((0.95, 0.0, 0.0), device="cpu") @ gfx.scale((0.20, 2.8, 2.8), device="cpu")
    instances = [
        (sphere, None, white_mat),
        (wall, wall_model, red_mat),
    ]
    bvh = BVH.build(instances, device="cpu")
    cam = gfx.Camera.create(eye=(0.0, 0.0, 2.4), target=(0.0, 0.0, 0.0), fov_deg=45.0, aspect=1.0, device="cpu")

    sun_dir = (-0.82, 0.35, 0.42)
    sun_col = (6.5, 6.5, 6.5)
    black_env = torch.zeros((3, 16, 32), dtype=torch.float32)

    pt_1b = PathTracerPipeline(
        max_bounces=1, spp_per_frame=8, sun_dir=sun_dir, sun_color=sun_col, denoise=False, tonemap=False
    )
    fb_1b = pt_1b(36, 36, cam, bvh, env=black_env)

    pt_3b = PathTracerPipeline(
        max_bounces=3, spp_per_frame=12, sun_dir=sun_dir, sun_color=sun_col, denoise=False, tonemap=False
    )
    fb_3b = pt_3b(36, 36, cam, bvh, env=black_env)

    patch_1b = fb_1b.color[15:21, 21:25, :3].mean(dim=(0, 1))
    patch_3b = fb_3b.color[15:21, 21:25, :3].mean(dim=(0, 1))

    assert float((patch_1b[0] - patch_1b[1]).abs().item()) < 0.01

    r3, g3, b3 = float(patch_3b[0].item()), float(patch_3b[1].item()), float(patch_3b[2].item())
    assert r3 > g3 + 0.04, f"Expected strong red GI color bleeding (R > G + 0.04), got RGB=({r3:.4f}, {g3:.4f}, {b3:.4f})"
    assert r3 > b3 + 0.04


def test_dielectric_glass_sphere_snell_refraction() -> None:
    """Dielectric glass sphere (transmission=1.0, ior=1.5) refracts & inverts split background cleanly."""
    backdrop = gfx.Mesh.cube(size=1.0, device="cpu")
    left_model = gfx.translate((-1.3, 0.0, -2.3), device="cpu") @ gfx.scale((2.6, 4.0, 0.2), device="cpu")
    right_model = gfx.translate((1.3, 0.0, -2.3), device="cpu") @ gfx.scale((2.6, 4.0, 0.2), device="cpu")

    cyan_mat = PathTracerMaterial(albedo=(0.05, 0.90, 0.95), emission=(0.05, 0.90, 0.95), roughness=1.0)
    orange_mat = PathTracerMaterial(albedo=(0.95, 0.35, 0.05), emission=(0.95, 0.35, 0.05), roughness=1.0)
    glass_mat = PathTracerMaterial(
        albedo=(1.0, 1.0, 1.0),
        roughness=0.04,
        ior=1.5,
        transmission=1.0,
        absorption_color=(0.95, 0.98, 1.0),
    )
    glass_sphere = gfx.Mesh.uv_sphere(radius=0.72, lat_segments=22, lon_segments=32, device="cpu")

    cam = gfx.Camera.create(eye=(0.0, 0.0, 2.7), target=(0.0, 0.0, 0.0), fov_deg=45.0, aspect=1.0, device="cpu")
    dark_env = torch.full((3, 16, 32), 0.05, dtype=torch.float32)

    pt_bg = PathTracerPipeline(max_bounces=2, spp_per_frame=4, sun_color=(0.0, 0.0, 0.0), denoise=False, tonemap=False)
    fb_bg = pt_bg(48, 48, cam, [(backdrop, left_model, cyan_mat), (backdrop, right_model, orange_mat)], env=dark_env)

    bg_right = fb_bg.color[24, 29, :3]
    assert float(bg_right[0]) > float(bg_right[2]) + 0.5

    pt_glass = PathTracerPipeline(max_bounces=4, spp_per_frame=6, sun_color=(0.0, 0.0, 0.0), denoise=False, tonemap=False)
    fb_glass = pt_glass(
        48,
        48,
        cam,
        [
            (backdrop, left_model, cyan_mat),
            (backdrop, right_model, orange_mat),
            (glass_sphere, None, glass_mat),
        ],
        env=dark_env,
    )

    assert torch.isfinite(fb_glass.color).all(), "NaN/Inf detected in dielectric glass path trace!"
    sphere_patch = fb_glass.color[18:30, 18:30, :3]
    assert float(sphere_patch.mean().item()) > 0.25

    refr_right = fb_glass.color[24, 29, :3]
    refr_left = fb_glass.color[24, 18, :3]
    assert float(refr_right[2]) > float(refr_right[0]) + 0.25, f"Expected cyan refraction on right, got {refr_right}"
    assert float(refr_left[0]) > float(refr_left[2]) + 0.25, f"Expected orange refraction on left, got {refr_left}"


def test_mirrored_instance_outward_normals_and_glass_refraction() -> None:
    """Negative-determinant mirrored transforms (`scale((-1, 1, 1))`) preserve outward normals & refraction."""
    cube = gfx.Mesh.cube(size=1.2, device="cpu")
    mirror_m = gfx.scale((-1.0, 1.0, 1.0), device="cpu")
    mat = PathTracerMaterial(albedo=(0.8, 0.8, 0.8), roughness=0.8)
    cam = gfx.Camera.create(eye=(0.0, 0.0, 2.5), target=(0.0, 0.0, 0.0), fov_deg=45.0, aspect=1.0, device="cpu")

    pt = PathTracerPipeline(
        max_bounces=1, spp_per_frame=2, sun_dir=(0.0, 0.0, 1.0), sun_color=(4.0, 4.0, 4.0), denoise=False, tonemap=False
    )
    fb_mir = pt(24, 24, cam, [(cube, mirror_m, mat)], env=torch.zeros((3, 8, 16)))
    assert pt._aov_nd_f4 is not None
    center_n = pt._aov_nd_f4[12, 12, :3]
    assert float(center_n[2].item()) > 0.95, f"Mirrored cube front normal inverted: {center_n}"
    assert float(fb_mir.color[12, 12, 0].item()) > 0.5

    # Mirrored dielectric glass sphere must refract identically without inverted `entering` / `eta`
    backdrop = gfx.Mesh.cube(size=1.0, device="cpu")
    left_m = gfx.translate((-1.3, 0.0, -2.3), device="cpu") @ gfx.scale((2.6, 4.0, 0.2), device="cpu")
    right_m = gfx.translate((1.3, 0.0, -2.3), device="cpu") @ gfx.scale((2.6, 4.0, 0.2), device="cpu")
    cyan_mat = PathTracerMaterial(albedo=(0.05, 0.90, 0.95), emission=(0.05, 0.90, 0.95))
    orange_mat = PathTracerMaterial(albedo=(0.95, 0.35, 0.05), emission=(0.95, 0.35, 0.05))
    glass_mat = PathTracerMaterial(albedo=(1.0, 1.0, 1.0), roughness=0.04, ior=1.5, transmission=1.0)
    glass_sphere = gfx.Mesh.uv_sphere(radius=0.72, lat_segments=20, lon_segments=28, device="cpu")

    pt_g = PathTracerPipeline(max_bounces=4, spp_per_frame=4, sun_color=(0.0, 0.0, 0.0), denoise=False, tonemap=False)
    fb_g = pt_g(
        40,
        40,
        cam,
        [(backdrop, left_m, cyan_mat), (backdrop, right_m, orange_mat), (glass_sphere, mirror_m, glass_mat)],
        env=torch.zeros((3, 8, 16)),
    )
    assert float(fb_g.color[20, 24, 2].item()) > float(fb_g.color[20, 24, 0].item()) + 0.25
    assert float(fb_g.color[20, 15, 0].item()) > float(fb_g.color[20, 15, 2].item()) + 0.25


def test_multihit_shadow_ray_glass_and_opaque_blocker() -> None:
    """Opaque blocker placed above a transparent glass pane casts 0.0 direct shadow on the floor below."""
    floor = gfx.Mesh.plane(width=4.0, depth=4.0, device="cpu")
    glass_pane = gfx.Mesh.plane(width=3.0, depth=3.0, device="cpu")
    opaque_roof = gfx.Mesh.plane(width=3.5, depth=3.5, device="cpu")

    floor_mat = PathTracerMaterial(albedo=(0.9, 0.9, 0.9), roughness=0.9)
    glass_mat = PathTracerMaterial(albedo=(1.0, 1.0, 1.0), roughness=0.04, ior=1.5, transmission=0.95)
    roof_mat = PathTracerMaterial(albedo=(0.2, 0.2, 0.2), roughness=0.9, transmission=0.0)

    cam = gfx.Camera.create(eye=(0.0, 0.6, 2.6), target=(0.0, -0.4, 0.0), fov_deg=40.0, aspect=1.0, device="cpu")
    black_env = torch.zeros((3, 8, 16), dtype=torch.float32)

    # 1. Floor + glass pane only (no opaque roof): sun from +Y passes through glass with attenuated caustics
    pt_glass_only = PathTracerPipeline(
        max_bounces=1, spp_per_frame=4, sun_dir=(0.0, 1.0, 0.0), sun_color=(5.0, 5.0, 5.0), denoise=False, tonemap=False
    )
    fb_open = pt_glass_only(
        24,
        24,
        cam,
        [
            (floor, gfx.translate((0.0, -0.5, 0.0), device="cpu"), floor_mat),
            (glass_pane, gfx.translate((0.0, 0.4, 0.0), device="cpu"), glass_mat),
        ],
        env=black_env,
    )
    assert float(fb_open.color[14:18, 10:14, 0].mean().item()) > 0.30

    # 2. Add solid opaque roof above the glass pane: multi-hit shadow ray MUST hit roof and return 0.0!
    pt_blocked = PathTracerPipeline(
        max_bounces=1, spp_per_frame=4, sun_dir=(0.0, 1.0, 0.0), sun_color=(5.0, 5.0, 5.0), denoise=False, tonemap=False
    )
    fb_blocked = pt_blocked(
        24,
        24,
        cam,
        [
            (floor, gfx.translate((0.0, -0.5, 0.0), device="cpu"), floor_mat),
            (glass_pane, gfx.translate((0.0, 0.4, 0.0), device="cpu"), glass_mat),
            (opaque_roof, gfx.translate((0.0, 1.1, 0.0), device="cpu"), roof_mat),
        ],
        env=black_env,
    )
    max_floor_lit = float(fb_blocked.color[14:18, 10:14, :3].max().item())
    assert max_floor_lit < 1e-5, f"Opaque blocker above glass leaked sunlight onto floor: {max_floor_lit}"


def test_partial_transmission_mixture_and_thin_glass_safety() -> None:
    """Verify `0 < transmission < 1` stochastic mixture and single-sided thin glass air-gap safety."""
    # 1. Rough matte red floor with `transmission=0.02` must stay 98% matte red under white sunlight + blue sky
    floor = gfx.Mesh.plane(width=4.0, depth=4.0, device="cpu")
    red_floor_mat = PathTracerMaterial(albedo=(0.88, 0.04, 0.04), roughness=0.95, transmission=0.02)
    cam = gfx.Camera.create(eye=(0.0, 1.5, 2.5), target=(0.0, 0.0, 0.0), fov_deg=45.0, aspect=1.0, device="cpu")
    blue_sky = torch.tensor([0.05, 0.20, 0.95], dtype=torch.float32).view(3, 1, 1).expand(3, 8, 16).contiguous()

    pt = PathTracerPipeline(
        max_bounces=2, spp_per_frame=8, sun_dir=(0.0, 1.0, 0.2), sun_color=(4.5, 4.5, 4.5), denoise=False, tonemap=False
    )
    fb_mix = pt(20, 20, cam, [(floor, None, red_floor_mat)], env=blue_sky)
    rgb = fb_mix.color[10:14, 8:12, :3].mean(dim=(0, 1))
    assert float(rgb[0].item()) > 0.60, f"Expected strong red diffuse shading on transmission=0.02 floor, got {rgb}"
    assert float(rgb[0].item()) > 3.5 * float(rgb[2].item()), f"transmission=0.02 hijacked floor into blue sky: {rgb}"

    # 2. Single-sided thin glass quad (`Mesh.plane` rotated facing +Z) must NOT decay Beer-Lambert across open air
    thin_pane = gfx.Mesh.plane(width=3.0, depth=3.0, device="cpu")
    pane_m = gfx.euler_to_matrix((1.5707963, 0.0, 0.0), device="cpu")
    thin_glass = PathTracerMaterial(
        albedo=(1.0, 1.0, 1.0),
        roughness=0.04,
        ior=1.5,
        transmission=1.0,
        absorption_color=(0.15, 0.50, 0.90),
        absorption_density=4.0,
    )
    emissive_wall = PathTracerMaterial(albedo=(0.0, 0.0, 0.0), emission=(1.0, 1.0, 1.0))
    wall_mesh = gfx.Mesh.cube(size=6.0, device="cpu")
    cam_z = gfx.Camera.create(eye=(0.0, 0.0, 2.0), target=(0.0, 0.0, 0.0), fov_deg=35.0, aspect=1.0, device="cpu")

    pt_near = PathTracerPipeline(max_bounces=3, spp_per_frame=16, sun_color=(0.0, 0.0, 0.0), denoise=False, tonemap=False)
    fb_near = pt_near(
        16, 16, cam_z,
        [(thin_pane, pane_m, thin_glass), (wall_mesh, gfx.translate((0.0, 0.0, -3.6), device="cpu"), emissive_wall)],
        env=torch.zeros((3, 8, 16)),
    )
    pt_far = PathTracerPipeline(max_bounces=3, spp_per_frame=16, sun_color=(0.0, 0.0, 0.0), denoise=False, tonemap=False)
    fb_far = pt_far(
        16, 16, cam_z,
        [(thin_pane, pane_m, thin_glass), (wall_mesh, gfx.translate((0.0, 0.0, -8.5), device="cpu"), emissive_wall)],
        env=torch.zeros((3, 8, 16)),
    )
    r_near = float(fb_near.color[6:10, 6:10, 0].mean().item())
    r_far = float(fb_far.color[6:10, 6:10, 0].mean().item())
    assert r_far > 0.75 and abs(r_near - r_far) < 0.06, f"Thin glass leaked air-gap Beer-Lambert decay: {r_near} vs {r_far}"


def test_planar_eye_space_ndc_depth_and_clean_sky_aov_normals() -> None:
    """Fronto-parallel wall produces constant planar `[0, 1]` `z_ndc` across center & corners, and sky normal is 0."""
    wall = gfx.Mesh.cube(size=1.0, device="cpu")
    # Place front face of large wall at z = -3.0 (center at z = -3.5, thickness 1.0 -> front face z = -3.0)
    wall_m = gfx.translate((0.0, 0.0, -3.5), device="cpu") @ gfx.scale((20.0, 20.0, 1.0), device="cpu")
    cam = gfx.Camera.create(
        eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, -1.0), fov_deg=75.0, aspect=1.0, near=0.2, far=20.0, device="cpu"
    )
    pt = PathTracerPipeline(max_bounces=1, spp_per_frame=1, denoise=False, tonemap=False)
    fb = pt(32, 32, cam, [(wall, wall_m, PathTracerMaterial())])

    expected_ndc = float(cam.world_to_ndc_depth(torch.tensor([[0.0, 0.0, -3.0]])).item())
    d_center = float(fb.depth[16, 16].item())
    d_corner = float(fb.depth[0, 0].item())
    assert abs(d_center - expected_ndc) < 1e-5, f"Center depth {d_center} != expected NDC {expected_ndc}"
    assert abs(d_center - d_corner) < 1e-5, f"Euclidean ray-t fisheye curvature in depth: center={d_center}, corner={d_corner}"

    # Open sky pixels must keep exact (0, 0, 0) AOV normal and exact 1.0 depth across progressive frames
    small_sphere = gfx.Mesh.uv_sphere(radius=0.35, lat_segments=12, lon_segments=16, device="cpu")
    pt_sky = PathTracerPipeline(max_bounces=1, spp_per_frame=1, denoise=True, tonemap=False)
    for _ in range(4):
        fb_s = pt_sky(24, 24, cam, [(small_sphere, gfx.translate((0.0, 0.0, -3.0), device="cpu"), PathTracerMaterial())])
    assert pt_sky._aov_nd_f4 is not None
    sky_nrm = pt_sky._aov_nd_f4[0, 0, :3]
    assert float(sky_nrm.abs().max().item()) == 0.0
    assert float(fb_s.depth[0, 0].item()) == 1.0


def test_seamless_modulo_texture_wrap_and_env_cdf_mis_and_multiscatter_ggx() -> None:
    """Verify circular modulo texture/env wrap, 2D Env-CDF MIS NEE, and Turquin multi-scatter GGX energy."""
    # 1. 1x2 horizontal texture: texel 0 = red (1, 0, 0), texel 1 = green (0, 1, 0).
    # At u = 0.999, texel coord ix = 0.999 * 2 - 0.5 = 1.498 -> blends ~50% texel 1 (green) and ~50% wrapped texel 0 (red)!
    tex_data = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]], [[0.0, 0.0]]], dtype=torch.float32)  # (3, 1, 2)
    heap = tex_data.reshape(-1)
    meta = torch.tensor([[0, 3, 1, 2]], dtype=torch.int32)
    tids = torch.tensor([0], dtype=torch.int32)
    sampled = _sample_tex_heap_pytorch(heap, meta, tids, torch.tensor([[0.999, 0.5]], dtype=torch.float32))[0]
    assert float(sampled[0].item()) > 0.45 and float(sampled[1].item()) > 0.45, f"Clamp seam at u=0.999: {sampled}"

    # Verify equirectangular env wrap across -X seam (`atan2(-eps, -1)` vs `atan2(+eps, -1)`)
    env_seam = torch.zeros((3, 8, 16), dtype=torch.float32)
    env_seam[0, :, 0] = 1.0   # Red at u -> 0+
    env_seam[1, :, -1] = 1.0  # Green at u -> 1-
    dirs_seam = gfx.normalize(torch.tensor([[-1.0, 0.0, -1e-3], [-1.0, 0.0, 1e-3]], dtype=torch.float32))
    c_seam = _eval_env_bilinear_pytorch(dirs_seam, env_seam)
    assert float((c_seam[0] - c_seam[1]).abs().max().item()) < 0.05

    # 2. 2D HDR Environment CDF importance sampling illuminates a diffuse floor with `sun_color=(0, 0, 0)` at 1 bounce
    hdr_env = torch.full((3, 32, 64), 0.01, dtype=torch.float32)
    hdr_env[:, 4:8, 30:34] = torch.tensor([40.0, 20.0, 5.0]).view(3, 1, 1)  # Bright overhead warm HDR softbox
    floor = gfx.Mesh.plane(width=3.0, depth=3.0, device="cpu")
    cam = gfx.Camera.create(eye=(0.0, 1.6, 2.2), target=(0.0, 0.0, 0.0), fov_deg=40.0, aspect=1.0, device="cpu")
    pt_env = PathTracerPipeline(max_bounces=1, spp_per_frame=8, sun_color=(0.0, 0.0, 0.0), denoise=False, tonemap=False)
    fb_env = pt_env(20, 20, cam, [(floor, None, PathTracerMaterial(albedo=(0.9, 0.9, 0.9), roughness=0.9))], env=hdr_env)
    env_lit = fb_env.color[8:13, 8:13, :3].mean(dim=(0, 1))
    assert float(env_lit[0].item()) > 0.25 and float(env_lit[0].item()) > 1.8 * float(env_lit[2].item())

    # 3. Turquin multi-scatter GGX white-furnace test: rough pure white metal (`roughness=0.9, metallic=1.0`)
    # inside a uniform unit white environment (`L_env = 1.0`) conserves > 0.88 energy instead of losing ~45%!
    white_env = torch.ones((3, 16, 32), dtype=torch.float32)
    rough_metal = PathTracerMaterial(albedo=(1.0, 1.0, 1.0), metallic=1.0, roughness=0.90)
    pt_furnace = PathTracerPipeline(
        max_bounces=2, spp_per_frame=16, sun_color=(0.0, 0.0, 0.0), max_sample_lum=0.0, denoise=False, tonemap=False
    )
    fb_furn = pt_furnace(16, 16, cam, [(floor, None, rough_metal)], env=white_env)
    furn_mean = float(fb_furn.color[7:11, 7:11, 0].mean().item())
    assert 0.88 <= furn_mean <= 1.06, f"Rough white metal failed multi-scatter furnace conservation: {furn_mean:.4f}"


def test_progressive_accumulation_auto_reset_cached_bvh_and_denoiser_decay() -> None:
    """Verify variance convergence, auto-reset on camera/sun/env/scene edits, `_cached_bvh` reuse, & denoiser decay."""
    plane = gfx.Mesh.plane(width=4.0, depth=4.0, device="cpu")
    blocker = gfx.Mesh.uv_sphere(radius=0.5, lat_segments=12, lon_segments=16, device="cpu")
    checker = gfx.Texture2D.checkerboard(64, 64, tiles=4, device="cpu")
    flat_nm = gfx.Texture2D(torch.tensor([0.5, 0.5, 1.0]).view(3, 1, 1).expand(3, 16, 16).clone())

    floor_mat = PathTracerMaterial(albedo=(0.85, 0.85, 0.85), roughness=0.9)
    blk_mat = PathTracerMaterial(albedo=(0.8, 0.3, 0.2), roughness=0.7, albedo_map=checker, normal_map=flat_nm)
    instances = [
        (plane, gfx.translate((0.0, -0.5, 0.0), device="cpu"), floor_mat),
        (blocker, gfx.translate((0.0, 0.2, 0.0), device="cpu"), blk_mat),
    ]
    cam = gfx.Camera.create(eye=(0.0, 1.4, 2.8), target=(0.0, -0.2, 0.0), fov_deg=45.0, aspect=1.0, device="cpu")

    pt = PathTracerPipeline(
        max_bounces=3,
        spp_per_frame=1,
        sun_dir=(0.4, 0.75, 0.45),
        sun_color=(4.0, 4.0, 4.0),
        sun_angular_deg=18.0,
        denoise=False,
        tonemap=False,
    )

    # Pass raw `instances` list directly to test `self._cached_bvh` reuse!
    fb_1 = pt(48, 48, cam, instances)
    assert pt.sample_count == 1
    cached_bvh_ref = pt._cached_bvh
    assert cached_bvh_ref is not None

    penumbra_1 = fb_1.color[34:44, 10:38, 0]
    noise_1 = float((penumbra_1[:, 1:] - penumbra_1[:, :-1]).var().item())
    assert noise_1 > 1e-4

    fb_16 = fb_1
    for _ in range(15):
        fb_16 = pt(48, 48, cam, instances)
    assert pt.sample_count == 16
    assert pt._cached_bvh is cached_bvh_ref

    penumbra_16 = fb_16.color[34:44, 10:38, 0]
    noise_16 = float((penumbra_16[:, 1:] - penumbra_16[:, :-1]).var().item())
    assert noise_16 < 0.2 * noise_1

    # 1. Camera move auto-resets sample_count to 1
    cam_moved = gfx.Camera.create(eye=(0.6, 1.4, 2.8), target=(0.0, -0.2, 0.0), fov_deg=45.0, aspect=1.0, device="cpu")
    _ = pt(32, 32, cam_moved, instances)
    assert pt.sample_count == 1
    _ = pt(32, 32, cam_moved, instances)
    assert pt.sample_count == 2

    # 2. sun_dir change auto-resets sample_count to 1
    _ = pt(32, 32, cam_moved, instances, sun_dir=(-0.5, 0.8, 0.3))
    assert pt.sample_count == 1
    _ = pt(32, 32, cam_moved, instances, sun_dir=(-0.5, 0.8, 0.3))
    assert pt.sample_count == 2

    # 3. sun_color change auto-resets sample_count to 1
    _ = pt(32, 32, cam_moved, instances, sun_dir=(-0.5, 0.8, 0.3), sun_color=(2.0, 1.5, 1.0))
    assert pt.sample_count == 1
    _ = pt(32, 32, cam_moved, instances, sun_dir=(-0.5, 0.8, 0.3), sun_color=(2.0, 1.5, 1.0))
    assert pt.sample_count == 2

    # 4. env tensor change / in-place mutation auto-resets sample_count to 1
    env_a = torch.full((3, 8, 16), 0.2, dtype=torch.float32)
    _ = pt(32, 32, cam_moved, instances, env=env_a)
    assert pt.sample_count == 1
    _ = pt(32, 32, cam_moved, instances, env=env_a)
    assert pt.sample_count == 2
    env_a.add_(0.1)
    _ = pt(32, 32, cam_moved, instances, env=env_a)
    assert pt.sample_count == 1
    _ = pt(32, 32, cam_moved, instances, env=env_a)
    assert pt.sample_count == 2

    # 5. Moving an object in `instances` auto-resets sample_count to 1
    moved_inst = [
        (plane, gfx.translate((0.0, -0.5, 0.0), device="cpu"), floor_mat),
        (blocker, gfx.translate((0.4, 0.3, 0.0), device="cpu"), blk_mat),
    ]
    _ = pt(32, 32, cam_moved, moved_inst, env=env_a)
    assert pt.sample_count == 1

    # 6. Denoiser decay is strictly monotonic and vanishes completely at >= 160 SPP
    m1 = _compute_denoise_mix(1, True, 3)
    m16 = _compute_denoise_mix(16, True, 3)
    m64 = _compute_denoise_mix(64, True, 3)
    m160 = _compute_denoise_mix(160, True, 3)
    assert m1 > m16 > m64 > 0.0
    assert m160 == 0.0

    # 7. Global `clear_caches()` clears BLAS & Env CDF caches
    assert len(_BLAS_LRU) > 0 and len(_ENV_CDF_LRU) > 0
    clear_caches()
    assert len(_BLAS_LRU) == 0 and len(_ENV_CDF_LRU) == 0


def test_mps_25k_sponza_atrium_tlas_speed_and_metal_parity_if_available() -> None:
    """Verify < 80 ms TLAS/BLAS build, < 0.5 ms `update_dynamic`, > 30 FPS on 25,160-tri Atrium, & Metal parity."""
    if not torch.backends.mps.is_available():
        return

    dev = torch.device("mps")
    atrium = build_sponza_atrium(device=dev)
    dyn_0 = atrium.animate(0.2)
    atrium_instances = [
        (
            atrium.meshes[name],
            dyn_0.get(name, None),
            PathTracerMaterial(
                albedo=(0.88, 0.82, 0.72),
                roughness=0.04 if name == "glass_orb" else 0.55,
                metallic=1.0 if "torus" in name else 0.0,
                transmission=0.97 if name == "glass_orb" else 0.0,
            ),
        )
        for name in atrium.part_names
    ]

    # Warm PyTorch MPS caching allocator once, then clear ALL caches to measure true cold TLAS+BLAS build!
    _ = BVH.build(atrium_instances[:2], device=dev)
    torch.mps.synchronize()
    clear_caches()
    torch.mps.synchronize()
    t_b0 = time.perf_counter()
    bvh = BVH.build(atrium_instances, device=dev)
    torch.mps.synchronize()
    build_ms = (time.perf_counter() - t_b0) * 1000.0
    assert bvh.num_triangles == 25160
    assert build_ms < 80.0, f"Expected 25,160-tri TLAS/BLAS build < 80 ms, got {build_ms:.2f} ms"

    # Benchmark rigid dynamic update (`update_dynamic`) on 25,160-triangle Atrium (< 0.5 ms target!)
    dyn_instances = list(atrium_instances)
    m0, tf0, mat0 = dyn_instances[-2]
    dyn_instances[-2] = (m0, gfx.translate((0.1, 0.0, 0.0), device=dev) @ (tf0 if tf0 is not None else torch.eye(4, device=dev)), mat0)
    _ = bvh.update_dynamic(dyn_instances)
    alt_moves = [gfx.translate((0.05 * float(i), 0.0, 0.0), device=dev) for i in range(10)]
    torch.mps.synchronize()
    t_u0 = time.perf_counter()
    for step_i in range(10):
        dyn_instances[-2] = (m0, alt_moves[step_i], mat0)
        bvh.update_dynamic(dyn_instances)
    torch.mps.synchronize()
    upd_ms = ((time.perf_counter() - t_u0) / 10.0) * 1000.0
    assert upd_ms < 0.5, f"Expected < 0.5 ms Two-Level TLAS update_dynamic, got {upd_ms:.3f} ms"

    bvh.update_dynamic(atrium_instances)
    env_ibl = EnvironmentIBL.sunlit_sky(sun_dir=atrium.sun_dir_tuple, device=dev)
    cam = gfx.Camera.create(eye=(-5.2, 2.35, 0.85), target=(2.4, 2.05, -0.15), fov_deg=54.0, aspect=520 / 338, device=dev)
    pt = PathTracerPipeline(max_bounces=4, spp_per_frame=1, denoise=True, tonemap=True)

    # Warm-up JIT MSL compilation
    for _ in range(4):
        fb = pt(520, 338, cam, bvh, env=env_ibl)
    torch.mps.synchronize()
    assert torch.isfinite(fb.color).all()

    n_frames = 32
    t0 = time.perf_counter()
    for _ in range(n_frames):
        fb = pt(520, 338, cam, bvh, env=env_ibl)
    torch.mps.synchronize()
    ms_per_frame = ((time.perf_counter() - t0) / n_frames) * 1000.0
    fps = 1000.0 / ms_per_frame
    assert fps > 30.0, f"Expected > 30 FPS on 25,160-tri Sponza Atrium @ 520x338 1-SPP, got {fps:.1f} FPS ({ms_per_frame:.2f} ms)"


def test_mps_metal_gi_glass_mirrored_and_shadow_occlusion_if_available() -> None:
    """Verify Metal MSL path tracer reproduces GI, mirrored glass refraction, multi-hit shadow, & planar depth."""
    if not torch.backends.mps.is_available():
        return

    dev = torch.device("mps")
    # 1. Red wall GI bounce on Metal MPS
    sphere = gfx.Mesh.uv_sphere(radius=0.55, lat_segments=20, lon_segments=28, device=dev)
    wall = gfx.Mesh.cube(size=1.0, device=dev)
    wall_model = gfx.translate((0.95, 0.0, 0.0), device=dev) @ gfx.scale((0.20, 2.8, 2.8), device=dev)
    bvh_gi = BVH.build(
        [
            (sphere, None, PathTracerMaterial(albedo=(0.92, 0.92, 0.92), roughness=0.95)),
            (wall, wall_model, PathTracerMaterial(albedo=(0.96, 0.03, 0.03), roughness=0.95)),
        ],
        device=dev,
    )
    cam_gi = gfx.Camera.create(eye=(0.0, 0.0, 2.4), target=(0.0, 0.0, 0.0), fov_deg=45.0, aspect=1.0, device=dev)
    black_env = torch.zeros((3, 16, 32), dtype=torch.float32, device=dev)

    pt_1b = PathTracerPipeline(
        max_bounces=1, spp_per_frame=16, sun_dir=(-0.82, 0.35, 0.42), sun_color=(6.5, 6.5, 6.5),
        denoise=False, tonemap=False,
    )
    fb_1b = pt_1b(48, 48, cam_gi, bvh_gi, env=black_env)
    pt_3b = PathTracerPipeline(
        max_bounces=3, spp_per_frame=24, sun_dir=(-0.82, 0.35, 0.42), sun_color=(6.5, 6.5, 6.5),
        denoise=False, tonemap=False,
    )
    fb_3b = pt_3b(48, 48, cam_gi, bvh_gi, env=black_env)

    p1 = fb_1b.color[20:28, 28:33, :3].mean(dim=(0, 1)).cpu()
    p3 = fb_3b.color[20:28, 28:33, :3].mean(dim=(0, 1)).cpu()
    assert float((p1[0] - p1[1]).abs().item()) < 0.01
    assert float(p3[0].item()) > float(p3[1].item()) + 0.04

    # 2. Mirrored (`det < 0`) dielectric glass sphere Snell refraction inversion on Metal MPS
    backdrop = gfx.Mesh.cube(size=1.0, device=dev)
    left_m = gfx.translate((-1.3, 0.0, -2.3), device=dev) @ gfx.scale((2.6, 4.0, 0.2), device=dev)
    right_m = gfx.translate((1.3, 0.0, -2.3), device=dev) @ gfx.scale((2.6, 4.0, 0.2), device=dev)
    glass_s = gfx.Mesh.uv_sphere(radius=0.72, lat_segments=28, lon_segments=40, device=dev)
    mirror_m = gfx.scale((-1.0, 1.0, 1.0), device=dev)
    cam_g = gfx.Camera.create(eye=(0.0, 0.0, 2.7), target=(0.0, 0.0, 0.0), fov_deg=45.0, aspect=1.0, device=dev)
    dark_env = torch.full((3, 16, 32), 0.05, dtype=torch.float32, device=dev)

    pt_g = PathTracerPipeline(max_bounces=4, spp_per_frame=16, sun_color=(0.0, 0.0, 0.0), denoise=False, tonemap=False)
    fb_g = pt_g(
        64,
        64,
        cam_g,
        [
            (backdrop, left_m, PathTracerMaterial(albedo=(0.05, 0.90, 0.95), emission=(0.05, 0.90, 0.95))),
            (backdrop, right_m, PathTracerMaterial(albedo=(0.95, 0.35, 0.05), emission=(0.95, 0.35, 0.05))),
            (glass_s, mirror_m, PathTracerMaterial(albedo=(1.0, 1.0, 1.0), roughness=0.04, ior=1.5, transmission=1.0)),
        ],
        env=dark_env,
    )
    assert torch.isfinite(fb_g.color).all()
    refr_r = fb_g.color[32, 38, :3].cpu()
    refr_l = fb_g.color[32, 25, :3].cpu()
    assert float(refr_r[2]) > float(refr_r[0]) + 0.25
    assert float(refr_l[0]) > float(refr_l[2]) + 0.25

    # 3. Multi-hit shadow ray glass + opaque roof occlusion on Metal MPS -> 0.0 floor illumination!
    floor = gfx.Mesh.plane(width=4.0, depth=4.0, device=dev)
    glass_pane = gfx.Mesh.plane(width=3.0, depth=3.0, device=dev)
    opaque_roof = gfx.Mesh.plane(width=3.5, depth=3.5, device=dev)
    cam_sh = gfx.Camera.create(eye=(0.0, 0.6, 2.6), target=(0.0, -0.4, 0.0), fov_deg=40.0, aspect=1.0, device=dev)
    pt_sh = PathTracerPipeline(
        max_bounces=1, spp_per_frame=8, sun_dir=(0.0, 1.0, 0.0), sun_color=(5.0, 5.0, 5.0), denoise=False, tonemap=False
    )
    fb_sh = pt_sh(
        24,
        24,
        cam_sh,
        [
            (floor, gfx.translate((0.0, -0.5, 0.0), device=dev), PathTracerMaterial(albedo=(0.9, 0.9, 0.9))),
            (glass_pane, gfx.translate((0.0, 0.4, 0.0), device=dev), PathTracerMaterial(transmission=0.95, roughness=0.04)),
            (opaque_roof, gfx.translate((0.0, 1.1, 0.0), device=dev), PathTracerMaterial(albedo=(0.2, 0.2, 0.2))),
        ],
        env=black_env,
    )
    assert float(fb_sh.color[14:18, 10:14, :3].max().cpu().item()) < 1e-5

    # 4. Planar eye-space NDC depth on Metal MPS (center == corner)
    wall_m = gfx.translate((0.0, 0.0, -3.5), device=dev) @ gfx.scale((20.0, 20.0, 1.0), device=dev)
    cam_w = gfx.Camera.create(eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, -1.0), fov_deg=75.0, aspect=1.0, near=0.2, far=20.0, device=dev)
    pt_w = PathTracerPipeline(max_bounces=1, spp_per_frame=1, denoise=False, tonemap=False)
    fb_w = pt_w(32, 32, cam_w, [(wall, wall_m, PathTracerMaterial())])
    d_c = float(fb_w.depth[16, 16].cpu().item())
    d_k = float(fb_w.depth[0, 0].cpu().item())
    assert abs(d_c - d_k) < 1e-5
