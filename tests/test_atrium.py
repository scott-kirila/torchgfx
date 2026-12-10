"""Unit tests for the procedural 25k-triangle Sponza-style sunlit Roman atrium (`torchgfx.atrium`)."""

from __future__ import annotations

import time
import torch

from torchgfx.atrium import AtriumGeometry, build_sponza_atrium
from torchgfx.math3d import normalize, transform_points

EXPECTED_PARTS = (
    "floor",
    "columns",
    "arches_lower",
    "arches_upper",
    "walls_vaults",
    "parapets",
    "banners_crimson",
    "banners_cobalt",
    "pedestal_stone",
    "pedestal_bronze_trim",
    "hero_torus_knot",
    "glass_orb",
    "calib_chrome",
    "calib_gold_rough",
    "calib_ceramic",
)


def test_atrium_triangle_budget_and_build_speed() -> None:
    """Verify total triangle count is in [14_000, 30_000], all 15 parts exist, and build takes < 0.25s."""
    # Warm-up PyTorch allocator once, then time full procedural atrium generation
    _ = build_sponza_atrium(device="cpu")

    t0 = time.perf_counter()
    atrium = AtriumGeometry.build(device="cpu")
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.25, f"Expected atrium build < 0.25s, took {elapsed:.3f}s"
    assert tuple(atrium.part_names) == EXPECTED_PARTS
    for part in EXPECTED_PARTS:
        assert atrium[part] is getattr(atrium, part)

    total_tris = atrium.total_triangles
    assert 14_000 <= total_tris <= 30_000, f"Expected [14_000, 30_000] triangles, got {total_tris}"
    breakdown = atrium.triangle_breakdown()
    assert sum(breakdown.values()) == total_tris
    assert atrium.total_vertices > 10_000


def test_atrium_mesh_validity_normals_uvs_and_ccw_winding() -> None:
    """Verify finite vertices/UVs, unit normals, valid face indices, and outward CCW winding (> 0.7)."""
    atrium = build_sponza_atrium(device="cpu")

    for name, mesh in atrium.meshes.items():
        v = mesh.vertices
        n = mesh.normals
        uv = mesh.uvs
        f = mesh.faces

        assert v.ndim == 2 and v.shape[1] == 3 and v.dtype == torch.float32
        assert n.shape == v.shape and n.dtype == torch.float32
        assert uv.shape == (v.shape[0], 2) and uv.dtype == torch.float32
        assert f.ndim == 2 and f.shape[1] == 3 and f.dtype == torch.int64
        assert v.shape[0] >= 4 and f.shape[0] >= 2

        assert torch.isfinite(v).all(), f"Non-finite vertices in {name}"
        assert torch.isfinite(n).all(), f"Non-finite normals in {name}"
        assert torch.isfinite(uv).all(), f"Non-finite UVs in {name}"

        # Unit-length vertex normals
        n_len = torch.linalg.vector_norm(n, dim=-1)
        assert torch.allclose(n_len, torch.ones_like(n_len), atol=1e-4), f"Non-unit normals in {name}"

        # Valid in-range, distinct triangle corner indices
        assert int(f.min().item()) >= 0, f"Negative face index in {name}"
        assert int(f.max().item()) < v.shape[0], f"Out-of-bounds face index in {name}"
        assert bool((f[:, 0] != f[:, 1]).all() and (f[:, 1] != f[:, 2]).all() and (f[:, 0] != f[:, 2]).all()), (
            f"Degenerate duplicate corner index in {name}"
        )

        # Outward CCW geometric face normal vs vertex normal alignment (> 0.7 required; > 0.92 actual)
        v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        raw_cross = torch.linalg.cross(v1 - v0, v2 - v0)
        tri_area = 0.5 * torch.linalg.vector_norm(raw_cross, dim=-1)
        assert float(tri_area.min().item()) > 1e-7, f"Zero-area triangle in {name}"

        geom_n = normalize(raw_cross)
        vtx_n = normalize(n[f[:, 0]] + n[f[:, 1]] + n[f[:, 2]])
        mean_dot = float((geom_n * vtx_n).sum(dim=-1).mean().item())
        assert mean_dot > 0.7, f"Inward or inconsistent winding on {name}: mean_dot={mean_dot:.4f}"

        # Non-degenerate UV parametrization for tangent-space normal mapping
        uv0, uv1, uv2 = uv[f[:, 0]], uv[f[:, 1]], uv[f[:, 2]]
        duv1 = uv1 - uv0
        duv2 = uv2 - uv0
        uv_det = (duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]).abs()
        assert float((uv_det > 1e-7).to(torch.float32).mean().item()) > 0.98, f"Degenerate UVs in {name}"


def test_atrium_cameras_sun_and_dynamic_animation() -> None:
    """Verify sun direction, camera presets, and dynamic model matrices for centerpiece & banners."""
    atrium = build_sponza_atrium(device="cpu")

    expected_sun = normalize(torch.tensor([0.42, 0.76, 0.50], dtype=torch.float32))
    assert torch.allclose(atrium.sun_dir, expected_sun, atol=1e-5)

    for preset in ("hero_view", "colonnade_vista", "close_sculpture"):
        cam = atrium.get_camera(preset, aspect=16.0 / 10.0)
        assert cam.vp.shape == (4, 4)
        assert torch.isfinite(cam.vp).all()

    dyn0 = atrium.animate(0.0)
    dyn1 = atrium.get_dynamic_transforms(1.15)
    assert set(dyn0.keys()) == {"hero_torus_knot", "glass_orb", "banners_crimson", "banners_cobalt"}

    for key in dyn0:
        m0, m1 = dyn0[key], dyn1[key]
        assert m0.shape == (4, 4) and m1.shape == (4, 4)
        assert torch.isfinite(m0).all() and torch.isfinite(m1).all()
        assert not torch.allclose(m0, m1), f"Dynamic transform {key} did not animate"
        # Rigid rotation matrix determinant must equal +1.0
        det = float(torch.linalg.det(m1[:3, :3]).item())
        assert abs(det - 1.0) < 1e-4, f"Non-rigid transform on {key}: det={det}"

    # Verify orbiting glass orb stays strictly outside the spinning golden torus-knot surface
    knot_world = transform_points(atrium.hero_torus_knot.vertices, dyn0["hero_torus_knot"])
    orb_center = transform_points(torch.zeros((1, 3)), dyn0["glass_orb"])[0]
    min_dist_to_knot = float(torch.linalg.vector_norm(knot_world - orb_center.unsqueeze(0), dim=-1).min().item())
    assert min_dist_to_knot > 0.27, f"Glass orb intersects torus knot (min_dist={min_dist_to_knot:.3f})"

    all_tf = atrium.scene_transforms(0.5)
    assert set(all_tf.keys()) == set(EXPECTED_PARTS)
    assert all_tf["floor"] is None
    assert all_tf["hero_torus_knot"] is not None


def test_atrium_mps_device_build_if_available() -> None:
    """When MPS is available, verify AtriumGeometry builds and animates directly on MPS."""
    if not torch.backends.mps.is_available():
        return
    atrium = AtriumGeometry.build(device="mps")
    assert atrium.device.type == "mps"
    assert atrium.floor.device.type == "mps"
    assert atrium.hero_torus_knot.device.type == "mps"
    cam = atrium.get_camera("hero_view")
    assert cam.device.type == "mps"
    dyn = atrium.animate(0.4)
    assert dyn["hero_torus_knot"].device.type == "mps"


def test_pedestal_flat_facets_and_fluted_column_seam_normals() -> None:
    """Verify octagonal pedestal_stone has flat split normals (dot==1) and fluted columns have welded seam normals."""
    atrium = build_sponza_atrium(device="cpu")
    assert atrium.total_triangles == 25_160

    # 1. Every triangle on octagonal pedestal_stone must have all 3 corner normals equal to its flat facet normal!
    ped = atrium.pedestal_stone
    pf = ped.faces
    pv0, pv1, pv2 = ped.vertices[pf[:, 0]], ped.vertices[pf[:, 1]], ped.vertices[pf[:, 2]]
    p_geom_n = normalize(torch.linalg.cross(pv1 - pv0, pv2 - pv0))
    for corner in range(3):
        cn = ped.normals[pf[:, corner]]
        dots = (cn * p_geom_n).sum(dim=-1)
        assert float(dots.min().item()) > 0.9999, f"Expected flat split normals on pedestal_stone, min_dot={dots.min()}"

    # 2. Coincident u=0 / u=u_repeats (2.0) seam vertices on fluted column shafts must share identical welded normals!
    cols = atrium.columns
    first_turned_v = cols.vertices[20:150]  # 5 lathe segments * 2 rings * 13 radial verts
    first_turned_n = cols.normals[20:150]
    first_turned_uv = cols.uvs[20:150]
    n_rings = first_turned_v.view(10, 13, 3)
    norm_rings = first_turned_n.view(10, 13, 3)
    uv_rings = first_turned_uv.view(10, 13, 2)

    assert torch.allclose(n_rings[:, 0, :], n_rings[:, -1, :], atol=1e-6)
    assert torch.allclose(uv_rings[:, 0, 0], torch.zeros(10), atol=1e-6)
    assert torch.allclose(uv_rings[:, -1, 0], torch.full((10,), 2.0), atol=1e-6)
    max_seam_diff = float((norm_rings[:, 0, :] - norm_rings[:, -1, :]).abs().max().item())
    assert max_seam_diff < 1e-6, f"Fluted column u=0/1 seam normal mismatch: {max_seam_diff}"

