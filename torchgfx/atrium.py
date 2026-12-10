"""Procedural Two-Story Sunlit Sponza-Style Roman Colonnade Atrium (`25,160` triangles).

Generates a structured architectural & hero-sculpture `Mesh` ensemble with outward CCW normals
and clean non-degenerate UVs tailored for tangent-space GGX PBR normal mapping, Split-Sum IBL,
Screen-Space Reflections (`SSR`), Shadow-Mapped Volumetric God-Rays, and Multi-Bounce BVH Path
Tracing with refractive dielectric glass.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import torch
from torch import Tensor

from .device import default_device
from .math3d import Camera, normalize, rotate_axis_angle, translate
from .resources import Mesh


def _concat_meshes(meshes: Sequence[Mesh]) -> Mesh:
    """Concatenate multiple `Mesh` instances into one contiguous `Mesh`."""
    assert len(meshes) > 0, "Cannot concatenate an empty mesh sequence."
    if len(meshes) == 1:
        return meshes[0]

    verts_list: list[Tensor] = []
    norms_list: list[Tensor] = []
    uvs_list: list[Tensor] = []
    faces_list: list[Tensor] = []
    v_offset = 0
    for m in meshes:
        verts_list.append(m.vertices)
        norms_list.append(m.normals)
        uvs_list.append(m.uvs)
        faces_list.append(m.faces + v_offset)
        v_offset += int(m.vertices.shape[0])

    return Mesh(
        vertices=torch.cat(verts_list, dim=0).contiguous(),
        faces=torch.cat(faces_list, dim=0).contiguous(),
        normals=torch.cat(norms_list, dim=0).contiguous(),
        uvs=torch.cat(uvs_list, dim=0).contiguous(),
    )


def _quad_patch(
    origin: tuple[float, float, float],
    u_vec: tuple[float, float, float],
    v_vec: tuple[float, float, float],
    nu: int = 1,
    nv: int = 1,
    uv_scale: tuple[float, float] | None = None,
    uv_density: float = 0.5,
    dev: torch.device = torch.device("cpu"),
) -> Mesh:
    """Create a subdivided planar CCW quad patch with normal `normalize(cross(u_vec, v_vec))`."""
    o = torch.tensor(origin, dtype=torch.float32, device=dev)
    u_t = torch.tensor(u_vec, dtype=torch.float32, device=dev)
    v_t = torch.tensor(v_vec, dtype=torch.float32, device=dev)
    n_t = normalize(torch.linalg.cross(u_t, v_t))

    if uv_scale is None:
        u_len = float(torch.linalg.vector_norm(u_t).item()) * uv_density
        v_len = float(torch.linalg.vector_norm(v_t).item()) * uv_density
        su, sv = max(u_len, 1e-3), max(v_len, 1e-3)
    else:
        su, sv = float(uv_scale[0]), float(uv_scale[1])

    s = torch.linspace(0.0, 1.0, nu + 1, dtype=torch.float32, device=dev)
    t = torch.linspace(0.0, 1.0, nv + 1, dtype=torch.float32, device=dev)
    gs, gt = torch.meshgrid(s, t, indexing="ij")

    pts = o.view(1, 1, 3) + gs.unsqueeze(-1) * u_t.view(1, 1, 3) + gt.unsqueeze(-1) * v_t.view(1, 1, 3)
    vertices = pts.reshape(-1, 3)
    normals = n_t.view(1, 3).expand_as(vertices).clone()
    uvs = torch.stack([gs * su, gt * sv], dim=-1).reshape(-1, 2)

    stride = nv + 1
    ii = torch.arange(nu, dtype=torch.int64, device=dev).unsqueeze(1).expand(nu, nv)
    jj = torch.arange(nv, dtype=torch.int64, device=dev).unsqueeze(0).expand(nu, nv)
    i00 = (ii * stride + jj).reshape(-1)
    i10 = ((ii + 1) * stride + jj).reshape(-1)
    i11 = ((ii + 1) * stride + (jj + 1)).reshape(-1)
    i01 = (ii * stride + (jj + 1)).reshape(-1)

    f1 = torch.stack([i00, i10, i11], dim=-1)
    f2 = torch.stack([i00, i11, i01], dim=-1)
    faces = torch.cat([f1, f2], dim=0)
    return Mesh(vertices=vertices, faces=faces, normals=normals, uvs=uvs)


def _box_mesh(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    uv_density: float = 0.5,
    subdiv: tuple[int, int, int] = (1, 1, 1),
    omit_bottom: bool = False,
    omit_top: bool = False,
    dev: torch.device = torch.device("cpu"),
) -> Mesh:
    """Create a world-aligned split-normal CCW architectural box with uniform metric UVs."""
    cx, cy, cz = center
    sx, sy, sz = size
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    nx, ny, nz = subdiv

    patches = [
        # +Z front: u = +X, v = +Y -> cross(+X, +Y) = +Z
        _quad_patch((cx - hx, cy - hy, cz + hz), (sx, 0.0, 0.0), (0.0, sy, 0.0), nx, ny, uv_density=uv_density, dev=dev),
        # -Z back: u = -X, v = +Y -> cross(-X, +Y) = -Z
        _quad_patch((cx + hx, cy - hy, cz - hz), (-sx, 0.0, 0.0), (0.0, sy, 0.0), nx, ny, uv_density=uv_density, dev=dev),
        # +X right: u = -Z, v = +Y -> cross(-Z, +Y) = +X
        _quad_patch((cx + hx, cy - hy, cz + hz), (0.0, 0.0, -sz), (0.0, sy, 0.0), nz, ny, uv_density=uv_density, dev=dev),
        # -X left: u = +Z, v = +Y -> cross(+Z, +Y) = -X
        _quad_patch((cx - hx, cy - hy, cz - hz), (0.0, 0.0, sz), (0.0, sy, 0.0), nz, ny, uv_density=uv_density, dev=dev),
    ]
    if not omit_top:
        # +Y top: u = +X, v = -Z -> cross(+X, -Z) = +Y
        patches.append(
            _quad_patch((cx - hx, cy + hy, cz + hz), (sx, 0.0, 0.0), (0.0, 0.0, -sz), nx, nz, uv_density=uv_density, dev=dev)
        )
    if not omit_bottom:
        # -Y bottom: u = +X, v = +Z -> cross(+X, +Z) = -Y
        patches.append(
            _quad_patch((cx - hx, cy - hy, cz - hz), (sx, 0.0, 0.0), (0.0, 0.0, sz), nx, nz, uv_density=uv_density, dev=dev)
        )
    return _concat_meshes(patches)


def _clean_sphere_mesh(
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    radius: float = 1.0,
    lat_segments: int = 24,
    lon_segments: int = 36,
    dev: torch.device = torch.device("cpu"),
) -> Mesh:
    """Create a watertight CCW UV sphere with zero degenerate pole triangles."""
    v = torch.linspace(0.0, 1.0, lat_segments + 1, dtype=torch.float32, device=dev)
    u = torch.linspace(0.0, 1.0, lon_segments + 1, dtype=torch.float32, device=dev)
    gv, gu = torch.meshgrid(v, u, indexing="ij")

    phi = (1.0 - gv) * math.pi  # row 0: phi=pi (-Y south pole); row lat: phi=0 (+Y north pole)
    theta = gu * (2.0 * math.pi)

    sin_p, cos_p = torch.sin(phi), torch.cos(phi)
    sin_t, cos_t = torch.sin(theta), torch.cos(theta)

    # Note: As v increases 0->1, phi decreases pi->0 (moving -Y -> +Y, i.e., +Y upward!),
    # and as u increases 0->1, theta increases 0->2pi (+X -> -Z -> -X -> +Z, i.e., +theta CCW from above).
    # Cross(+dtheta, +dv) = Cross((0, 0, -1), (0, +1, 0)) at theta=0, phi=pi/2 = (+1, 0, 0) = OUTWARD!
    nx = sin_p * cos_t
    ny = cos_p
    nz = -sin_p * sin_t

    normals = torch.stack([nx, ny, nz], dim=-1).reshape(-1, 3)
    c_t = torch.tensor(center, dtype=torch.float32, device=dev).view(1, 3)
    vertices = c_t + normals * float(radius)
    uvs = torch.stack([gu, gv], dim=-1).reshape(-1, 2)

    stride = lon_segments + 1
    ii = torch.arange(lat_segments, dtype=torch.int64, device=dev).unsqueeze(1).expand(lat_segments, lon_segments)
    jj = torch.arange(lon_segments, dtype=torch.int64, device=dev).unsqueeze(0).expand(lat_segments, lon_segments)

    i00 = ii * stride + jj          # lower ring (smaller v)
    i01 = ii * stride + (jj + 1)    # lower ring (+dtheta)
    i11 = (ii + 1) * stride + (jj + 1)  # upper ring (+dv, +dtheta)
    i10 = (ii + 1) * stride + jj    # upper ring (+dv)

    # Row ii=0 is south pole (i00 and i01 coincide at south pole -> skip (i00, i01, i11), keep (i00, i11, i10))
    # Row ii=lat-1 is north pole (i10 and i11 coincide at north pole -> keep (i00, i01, i11), skip (i00, i11, i10))
    f_lower = torch.stack([i00[1:], i01[1:], i11[1:]], dim=-1).reshape(-1, 3)
    f_upper = torch.stack([i00[:-1], i11[:-1], i10[:-1]], dim=-1).reshape(-1, 3)
    faces = torch.cat([f_lower, f_upper], dim=0)
    return Mesh(vertices=vertices, faces=faces, normals=normals, uvs=uvs)


def _lathe_frustums_mesh(
    segments_ry: Sequence[tuple[float, float, float, float]],
    radial_segments: int,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    u_repeats: float = 2.0,
    v_density: float = 0.8,
    flute_amp: float = 0.0,
    flute_count: int = 16,
    rotation_offset: float = 0.0,
    flat_facets: bool = False,
    dev: torch.device = torch.device("cpu"),
) -> Mesh:
    """Revolve conical/cylindrical frustum segments `(r0, y0, r1, y1)` around `+Y` with exact CCW normals."""
    valid = [s for s in segments_ry if math.hypot(s[2] - s[0], s[3] - s[1]) >= 1e-6]
    assert len(valid) > 0
    seg_t = torch.tensor(valid, dtype=torch.float32, device=dev)  # (S, 4)
    s_cnt = int(seg_t.shape[0])

    r0 = seg_t[:, 0:1].clamp(min=2e-3)  # (S, 1)
    y0 = seg_t[:, 1:2]
    r1 = seg_t[:, 2:3].clamp(min=2e-3)
    y1 = seg_t[:, 3:4]
    dr = seg_t[:, 2:3] - seg_t[:, 0:1]
    dy = y1 - y0
    seg_len = torch.hypot(dr, dy).clamp(min=1e-6)  # (S, 1)

    u = torch.linspace(0.0, 1.0, radial_segments + 1, dtype=torch.float32, device=dev).unsqueeze(0)  # (1, R+1)
    theta = u * (2.0 * math.pi) + float(rotation_offset)
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)

    if flute_amp != 0.0:
        flute_wave = 1.0 - float(flute_amp) * (0.5 - 0.5 * torch.cos(u * (2.0 * math.pi * flute_count)))
        is_shaft = dy.abs() > 3.0 * dr.abs()
        wave = torch.where(is_shaft, flute_wave.expand(s_cnt, -1), torch.ones((s_cnt, radial_segments + 1), device=dev))
    else:
        wave = torch.ones((s_cnt, radial_segments + 1), dtype=torch.float32, device=dev)

    rr0 = r0 * wave
    rr1 = r1 * wave
    cx, cy, cz = center

    p0 = torch.stack([cx + rr0 * cos_t, (cy + y0).expand_as(rr0), cz - rr0 * sin_t], dim=-1)  # (S, R+1, 3)
    p1 = torch.stack([cx + rr1 * cos_t, (cy + y1).expand_as(rr1), cz - rr1 * sin_t], dim=-1)

    dv_uv = seg_len.squeeze(-1) * float(v_density)
    v1_cum = torch.cumsum(dv_uv, dim=0)
    v0_cum = v1_cum - dv_uv
    u_scaled = (u * float(u_repeats)).expand(s_cnt, -1)
    uv0 = torch.stack([u_scaled, v0_cum.unsqueeze(1).expand_as(u_scaled)], dim=-1)
    uv1 = torch.stack([u_scaled, v1_cum.unsqueeze(1).expand_as(u_scaled)], dim=-1)

    if flat_facets:
        # Split vertex corners across the R flat radial facets so polygonal stone plinths shade crisply flat!
        c00 = p0[:, :-1, :]  # (S, R, 3)
        c01 = p0[:, 1:, :]
        c11 = p1[:, 1:, :]
        c10 = p1[:, :-1, :]
        q_verts = torch.stack([c00, c01, c11, c10], dim=2).reshape(-1, 3)  # (S*R*4, 3)

        t00 = uv0[:, :-1, :]
        t01 = uv0[:, 1:, :]
        t11 = uv1[:, 1:, :]
        t10 = uv1[:, :-1, :]
        q_uvs = torch.stack([t00, t01, t11, t10], dim=2).reshape(-1, 2)

        # Exact flat outward normal per trapezoidal facet (handles flat shelves where c11==c10 may pinch at apex)
        n_tri_a = torch.linalg.cross(c01 - c00, c11 - c00)
        n_tri_b = torch.linalg.cross(c11 - c00, c10 - c00)
        facet_n = normalize(n_tri_a + n_tri_b)
        q_norms = facet_n.unsqueeze(2).expand(-1, -1, 4, -1).reshape(-1, 3).contiguous()

        num_quads = s_cnt * radial_segments
        q_base = (torch.arange(num_quads, dtype=torch.int64, device=dev) * 4).unsqueeze(1)
        f1 = torch.cat([q_base + 0, q_base + 1, q_base + 2], dim=1)
        f2 = torch.cat([q_base + 0, q_base + 2, q_base + 3], dim=1)
        faces = torch.cat([f1, f2], dim=0)
        return Mesh(vertices=q_verts, faces=faces, normals=q_norms, uvs=q_uvs)

    verts = torch.cat([p0, p1], dim=1).reshape(-1, 3)  # (S * 2 * (R+1), 3)

    nr = dy / seg_len
    ny_val = -dr / seg_len
    n_ring = normalize(torch.stack([nr * cos_t, ny_val.expand_as(rr0), -nr * sin_t], dim=-1))
    norms = torch.cat([n_ring, n_ring], dim=1).reshape(-1, 3)
    uvs = torch.cat([uv0, uv1], dim=1).reshape(-1, 2)

    ring_stride = radial_segments + 1
    seg_base = (torch.arange(s_cnt, dtype=torch.int64, device=dev) * (2 * ring_stride)).unsqueeze(1)
    jj = torch.arange(radial_segments, dtype=torch.int64, device=dev).unsqueeze(0)
    i00 = (seg_base + jj).reshape(-1)
    i01 = (seg_base + jj + 1).reshape(-1)
    i10 = (seg_base + ring_stride + jj).reshape(-1)
    i11 = (seg_base + ring_stride + jj + 1).reshape(-1)

    faces = torch.cat([torch.stack([i00, i01, i11], dim=-1), torch.stack([i00, i11, i10], dim=-1)], dim=0)
    if flute_amp != 0.0:
        # Compute area-weighted normals and weld the u=0 / u=1 seam before normalizing so columns have zero seam!
        fv0, fv1, fv2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        fn = torch.linalg.cross(fv1 - fv0, fv2 - fv0)
        v_acc = torch.zeros_like(verts)
        for corner in range(3):
            v_acc = v_acc.scatter_add(0, faces[:, corner].unsqueeze(-1).expand(-1, 3), fn)
        v_rings = v_acc.view(s_cnt * 2, ring_stride, 3)
        seam_sum = v_rings[:, 0, :] + v_rings[:, -1, :]
        v_rings[:, 0, :] = seam_sum
        v_rings[:, -1, :] = seam_sum
        norms = normalize(v_rings.reshape(-1, 3))
    return Mesh(vertices=verts, faces=faces, normals=norms, uvs=uvs)


def _torus_ring_mesh(
    center: tuple[float, float, float],
    major_r: float,
    minor_r: float,
    major_segments: int = 24,
    minor_segments: int = 10,
    rotation_offset: float = 0.0,
    dev: torch.device = torch.device("cpu"),
) -> Mesh:
    """Create a horizontal bronze/stone torus molding ring centered at `center` around `+Y`."""
    u = torch.linspace(0.0, 1.0, major_segments + 1, dtype=torch.float32, device=dev)
    v = torch.linspace(0.0, 1.0, minor_segments + 1, dtype=torch.float32, device=dev)
    gu, gv = torch.meshgrid(u, v, indexing="ij")

    theta = gu * (2.0 * math.pi) + float(rotation_offset)
    phi = gv * (2.0 * math.pi)

    cos_t, sin_t = torch.cos(theta), torch.sin(theta)
    cos_p, sin_p = torch.cos(phi), torch.sin(phi)

    cx, cy, cz = center
    ring = major_r + minor_r * cos_p
    x = cx + ring * cos_t
    y = cy + minor_r * sin_p
    z = cz - ring * sin_t

    nx = cos_p * cos_t
    ny = sin_p
    nz = -cos_p * sin_t

    vertices = torch.stack([x, y, z], dim=-1).reshape(-1, 3)
    normals = normalize(torch.stack([nx, ny, nz], dim=-1).reshape(-1, 3))
    uvs = torch.stack([gu * 4.0, gv], dim=-1).reshape(-1, 2)

    stride = minor_segments + 1
    ii = torch.arange(major_segments, dtype=torch.int64, device=dev).unsqueeze(1).expand(major_segments, minor_segments)
    jj = torch.arange(minor_segments, dtype=torch.int64, device=dev).unsqueeze(0).expand(major_segments, minor_segments)

    i00 = (ii * stride + jj).reshape(-1)
    i10 = ((ii + 1) * stride + jj).reshape(-1)
    i11 = ((ii + 1) * stride + (jj + 1)).reshape(-1)
    i01 = (ii * stride + (jj + 1)).reshape(-1)

    f1 = torch.stack([i00, i10, i11], dim=-1)
    f2 = torch.stack([i00, i11, i01], dim=-1)
    faces = torch.cat([f1, f2], dim=0)
    return Mesh(vertices=vertices, faces=faces, normals=normals, uvs=uvs)


def _classical_column_mesh(
    base_pos: tuple[float, float, float],
    height: float,
    radius: float,
    radial_segments: int = 16,
    fluted: bool = True,
    dev: torch.device = torch.device("cpu"),
) -> Mesh:
    """Build a classical Roman column: Attic square plinth, torus base, entasis fluted shaft, echinus & abacus."""
    bx, by, bz = base_pos
    plinth_h = 0.11 * height
    plinth_w = 2.45 * radius
    abacus_h = 0.08 * height
    abacus_w = 2.40 * radius

    plinth = _box_mesh((bx, by + 0.5 * plinth_h, bz), (plinth_w, plinth_h, plinth_w), uv_density=0.8, omit_bottom=True, dev=dev)
    abacus = _box_mesh(
        (bx, by + height - 0.5 * abacus_h, bz),
        (abacus_w, abacus_h, abacus_w),
        uv_density=0.8,
        omit_top=False,
        dev=dev,
    )

    y_s0 = plinth_h
    y_s1 = height - abacus_h
    span = y_s1 - y_s0

    # Attic base molding -> tapered entasis shaft -> flared Roman Doric/Tuscan echinus
    segs: list[tuple[float, float, float, float]] = [
        (1.20 * radius, y_s0, 1.03 * radius, y_s0 + 0.08 * span),
        (1.03 * radius, y_s0 + 0.08 * span, 0.96 * radius, y_s0 + 0.50 * span),
        (0.96 * radius, y_s0 + 0.50 * span, 0.86 * radius, y_s0 + 0.88 * span),
        (0.86 * radius, y_s0 + 0.88 * span, 1.04 * radius, y_s0 + 0.94 * span),
        (1.04 * radius, y_s0 + 0.94 * span, 1.18 * radius, y_s1),
    ]
    turned = _lathe_frustums_mesh(
        segs,
        radial_segments=radial_segments,
        center=(bx, by, bz),
        u_repeats=2.0,
        v_density=0.65,
        flute_amp=0.035 if fluted else 0.0,
        flute_count=radial_segments,
        dev=dev,
    )
    return _concat_meshes([plinth, turned, abacus])


def _roman_arch_bay_mesh(
    spring_center: tuple[float, float, float],
    tangent_u: tuple[float, float, float],
    half_span: float,
    r_inner: float,
    r_ring: float,
    h_top: float,
    wall_thickness: float,
    archivolt_relief: float = 0.045,
    arc_segments: int = 16,
    add_cornice: bool = True,
    dev: torch.device = torch.device("cpu"),
) -> Mesh:
    """Build a true 3D semicircular curved Roman arch bay (curved soffit + proud archivolt + spandrel wall).

    `tangent_u` is unit horizontal span direction; `up = (0, 1, 0)`; `normal_out = cross(tangent_u, up)`.
    Requires `r_inner < r_ring < min(half_span, h_top)` so every radial spandrel trapezoid is strictly convex.
    """
    assert r_inner < r_ring < min(half_span, h_top) - 1e-3
    c_t = torch.tensor(spring_center, dtype=torch.float32, device=dev)
    u_t = normalize(torch.tensor(tangent_u, dtype=torch.float32, device=dev))
    up_t = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev)
    n_t = normalize(torch.linalg.cross(u_t, up_t))

    # k = 0..arc_segments: alpha goes pi -> 0 so cos(alpha) goes -1 (-u) -> +1 (+u)
    t_param = torch.linspace(0.0, 1.0, arc_segments + 1, dtype=torch.float32, device=dev)
    alpha = math.pi * (1.0 - t_param)
    ca = torch.cos(alpha)
    sa = torch.sin(alpha)

    u_in, v_in = r_inner * ca, r_inner * sa
    u_rg, v_rg = r_ring * ca, r_ring * sa

    tu = half_span / ca.abs().clamp(min=1e-6)
    tv = h_top / sa.clamp(min=1e-6)
    t_box = torch.minimum(tu, tv)
    u_bx, v_bx = t_box * ca, t_box * sa

    hz_wall = 0.5 * wall_thickness
    hz_ring = hz_wall + archivolt_relief
    kk = torch.arange(arc_segments, dtype=torch.int64, device=dev)
    stride = arc_segments + 1

    def _to_3d(uu: Tensor, vv: Tensor, z_off: float) -> Tensor:
        return (
            c_t.view(1, 3)
            + uu.unsqueeze(-1) * u_t.view(1, 3)
            + vv.unsqueeze(-1) * up_t.view(1, 3)
            + float(z_off) * n_t.view(1, 3)
        )

    parts: list[Mesh] = []

    # 1 & 2. Front (+n_t) & Back (-n_t) spandrel walls (between r_ring and outer rectangular frame)
    for sign, z_off in ((1.0, hz_wall), (-1.0, -hz_wall)):
        p_inner = _to_3d(u_rg, v_rg, z_off)
        p_outer = _to_3d(u_bx, v_bx, z_off)
        verts = torch.cat([p_inner, p_outer], dim=0)
        n_face = (sign * n_t).view(1, 3).expand_as(verts).clone()
        uv_in = torch.stack([(u_rg + half_span) * 0.55, v_rg * 0.55], dim=-1)
        uv_out = torch.stack([(u_bx + half_span) * 0.55, v_bx * 0.55], dim=-1)
        uvs = torch.cat([uv_in, uv_out], dim=0)

        i00, i01 = kk, kk + 1
        i10, i11 = stride + kk, stride + kk + 1
        if sign > 0.0:
            faces = torch.cat([torch.stack([i00, i01, i11], dim=-1), torch.stack([i00, i11, i10], dim=-1)], dim=0)
        else:
            faces = torch.cat([torch.stack([i00, i11, i01], dim=-1), torch.stack([i00, i10, i11], dim=-1)], dim=0)
        parts.append(Mesh(vertices=verts, faces=faces, normals=n_face, uvs=uvs))

    # 3 & 4. Front (+n_t) & Back (-n_t) protruding 3D semicircular archivolt rings (r_inner -> r_ring)
    for sign, z_off in ((1.0, hz_ring), (-1.0, -hz_ring)):
        p_inner = _to_3d(u_in, v_in, z_off)
        p_outer = _to_3d(u_rg, v_rg, z_off)
        verts = torch.cat([p_inner, p_outer], dim=0)
        n_face = (sign * n_t).view(1, 3).expand_as(verts).clone()
        uv_in = torch.stack([t_param * 2.5, torch.zeros_like(t_param)], dim=-1)
        uv_out = torch.stack([t_param * 2.5, torch.full_like(t_param, 0.25)], dim=-1)
        uvs = torch.cat([uv_in, uv_out], dim=0)

        i00, i01 = kk, kk + 1
        i10, i11 = stride + kk, stride + kk + 1
        if sign > 0.0:
            faces = torch.cat([torch.stack([i00, i01, i11], dim=-1), torch.stack([i00, i11, i10], dim=-1)], dim=0)
        else:
            faces = torch.cat([torch.stack([i00, i11, i01], dim=-1), torch.stack([i00, i10, i11], dim=-1)], dim=0)
        parts.append(Mesh(vertices=verts, faces=faces, normals=n_face, uvs=uvs))

    # 5. True 3D curved cylindrical soffit / intrados underneath the arch (back -hz_ring -> front +hz_ring)
    p_sof_back = _to_3d(u_in, v_in, -hz_ring)
    p_sof_front = _to_3d(u_in, v_in, hz_ring)
    sof_verts = torch.cat([p_sof_back, p_sof_front], dim=0)
    # Inward radial normal pointing into the arch opening: -cos(alpha)*u_t - sin(alpha)*up_t
    n_rad_in = normalize(-ca.unsqueeze(-1) * u_t.view(1, 3) - sa.unsqueeze(-1) * up_t.view(1, 3))
    sof_norms = torch.cat([n_rad_in, n_rad_in], dim=0)
    sof_uvs = torch.cat(
        [
            torch.stack([t_param * 2.5, torch.zeros_like(t_param)], dim=-1),
            torch.stack([t_param * 2.5, torch.full_like(t_param, 0.5)], dim=-1),
        ],
        dim=0,
    )
    i00, i01 = kk, kk + 1
    i10, i11 = stride + kk, stride + kk + 1
    # k -> k+1 (+u at crown), row0 -> row1 (+n_t): cross(+u, +n_t) = -up (downward into arch opening!)
    sof_faces = torch.cat([torch.stack([i00, i01, i11], dim=-1), torch.stack([i00, i11, i10], dim=-1)], dim=0)
    parts.append(Mesh(vertices=sof_verts, faces=sof_faces, normals=sof_norms, uvs=sof_uvs))

    # 6. Outer archivolt step bevel rims (r_ring connecting spandrel +-hz_wall to archivolt +-hz_ring)
    n_rad_out = -n_rad_in
    for sign in (1.0, -1.0):
        p_w = _to_3d(u_rg, v_rg, sign * hz_wall)
        p_r = _to_3d(u_rg, v_rg, sign * hz_ring)
        rim_verts = torch.cat([p_w, p_r], dim=0)
        rim_norms = torch.cat([n_rad_out, n_rad_out], dim=0)
        rim_uvs = torch.cat(
            [
                torch.stack([t_param * 2.5, torch.zeros_like(t_param)], dim=-1),
                torch.stack([t_param * 2.5, torch.full_like(t_param, 0.08)], dim=-1),
            ],
            dim=0,
        )
        if sign > 0.0:
            # row0 -> row1 goes +n_t; cross(+n_t, +u) = +up (outward radial!)
            rim_faces = torch.cat([torch.stack([i00, i11, i01], dim=-1), torch.stack([i00, i10, i11], dim=-1)], dim=0)
        else:
            rim_faces = torch.cat([torch.stack([i00, i01, i11], dim=-1), torch.stack([i00, i11, i10], dim=-1)], dim=0)
        parts.append(Mesh(vertices=rim_verts, faces=rim_faces, normals=rim_norms, uvs=rim_uvs))

    if add_cornice:
        cornice_h = 0.11
        cornice_c = c_t + (h_top + 0.5 * cornice_h) * up_t
        # Build oriented cornice beam along u_t / n_t
        span_w = 2.0 * half_span
        c_thick = wall_thickness + 0.14
        half_c = 0.5 * c_thick
        y0 = float(cornice_c[1].item()) - 0.5 * cornice_h
        # Front, Back, Top, Bottom strips along u_t
        o_front = c_t - half_span * u_t + h_top * up_t + half_c * n_t
        o_back = c_t + half_span * u_t + h_top * up_t - half_c * n_t
        o_top = c_t - half_span * u_t + (h_top + cornice_h) * up_t + half_c * n_t
        o_bot = c_t - half_span * u_t + h_top * up_t - half_c * n_t
        u_span_v = tuple((span_w * u_t).tolist())
        n_span_v = tuple((c_thick * n_t).tolist())
        neg_u_v = tuple((-span_w * u_t).tolist())
        neg_n_v = tuple((-c_thick * n_t).tolist())
        parts.extend([
            _quad_patch(tuple(o_front.tolist()), u_span_v, (0.0, cornice_h, 0.0), 2, 1, uv_density=0.6, dev=dev),
            _quad_patch(tuple(o_back.tolist()), neg_u_v, (0.0, cornice_h, 0.0), 2, 1, uv_density=0.6, dev=dev),
            _quad_patch(tuple(o_top.tolist()), u_span_v, neg_n_v, 2, 1, uv_density=0.6, dev=dev),
            _quad_patch(tuple(o_bot.tolist()), u_span_v, n_span_v, 2, 1, uv_density=0.6, dev=dev),
        ])
        _ = y0

    return _concat_meshes(parts)


def _draped_banner_mesh(
    top_center: tuple[float, float, float],
    width_vec: tuple[float, float, float],
    drop_height: float = 2.55,
    thickness: float = 0.022,
    nu: int = 10,
    nv: int = 16,
    phase: float = 0.0,
    dev: torch.device = torch.device("cpu"),
) -> Mesh:
    """Create a watertight double-sided CCW sinusoidal/catenary draped silk atrium banner."""
    tc = torch.tensor(top_center, dtype=torch.float32, device=dev)
    w_vec = torch.tensor(width_vec, dtype=torch.float32, device=dev)
    w_len = float(torch.linalg.vector_norm(w_vec).item())
    u_dir = normalize(w_vec)
    up_dir = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev)
    # cross(u_dir, -up_dir) = front normal when u goes left->right and v goes top->bottom
    n_front = normalize(torch.linalg.cross(u_dir, -up_dir))

    su = torch.linspace(0.0, 1.0, nu + 1, dtype=torch.float32, device=dev)
    sv = torch.linspace(0.0, 1.0, nv + 1, dtype=torch.float32, device=dev)
    gu, gv = torch.meshgrid(su, sv, indexing="ij")

    # Pointed Roman pennant/shield hem: deeper in center, tapered slightly toward lower hem
    centered_u = 2.0 * gu - 1.0  # [-1, 1]
    taper = 1.0 - 0.08 * (gv ** 1.4)
    hem_profile = 0.84 + 0.16 * (1.0 - centered_u * centered_u)
    y_off = -gv * float(drop_height) * hem_profile
    x_local = centered_u * (0.5 * w_len) * taper

    # Sinusoidal vertical & catenary cloth folds pinned to 0 at top suspension bar (gv == 0)
    fold = torch.sin(gv * math.pi) * (
        0.048 * torch.sin(centered_u * (2.5 * math.pi) + phase)
        + 0.036 * torch.sin(gv * (1.6 * math.pi) + 0.5 * phase)
    ) + 0.030 * (gv ** 1.5) * math.cos(phase)

    mid_pts = (
        tc.view(1, 1, 3)
        + x_local.unsqueeze(-1) * u_dir.view(1, 1, 3)
        + y_off.unsqueeze(-1) * up_dir.view(1, 1, 3)
        + fold.unsqueeze(-1) * n_front.view(1, 1, 3)
    )

    half_t = 0.5 * float(thickness)
    front_pts = (mid_pts + half_t * n_front.view(1, 1, 3)).reshape(-1, 3)
    back_pts = (mid_pts - half_t * n_front.view(1, 1, 3)).reshape(-1, 3)
    sheet_uvs = torch.stack([gu, 1.0 - gv], dim=-1).reshape(-1, 2)

    stride = nv + 1
    ii = torch.arange(nu, dtype=torch.int64, device=dev).unsqueeze(1).expand(nu, nv)
    jj = torch.arange(nv, dtype=torch.int64, device=dev).unsqueeze(0).expand(nu, nv)
    i00 = (ii * stride + jj).reshape(-1)
    i10 = ((ii + 1) * stride + jj).reshape(-1)
    i11 = ((ii + 1) * stride + (jj + 1)).reshape(-1)
    i01 = (ii * stride + (jj + 1)).reshape(-1)

    # Front sheet: i00->i10 (+u_dir), i00->i01 (-up_dir); cross(+u_dir, -up_dir) = +n_front!
    f_front = torch.cat([torch.stack([i00, i10, i11], dim=-1), torch.stack([i00, i11, i01], dim=-1)], dim=0)
    # Back sheet: reverse winding -> -n_front!
    f_back = torch.cat([torch.stack([i00, i11, i10], dim=-1), torch.stack([i00, i01, i11], dim=-1)], dim=0)

    dummy_n = torch.zeros_like(front_pts)
    front_mesh = Mesh(vertices=front_pts, faces=f_front, normals=dummy_n, uvs=sheet_uvs).recompute_normals()
    back_mesh = Mesh(vertices=back_pts, faces=f_back, normals=dummy_n, uvs=sheet_uvs.clone()).recompute_normals()

    # Suspension wooden/bronze crossbar rod at top_center
    rod = _box_mesh(
        tuple((tc + 0.03 * up_dir).tolist()),
        (
            float(abs(u_dir[0].item()) * (w_len + 0.14) + 0.05),
            0.05,
            float(abs(u_dir[2].item()) * (w_len + 0.14) + 0.05),
        ),
        uv_density=1.0,
        dev=dev,
    )
    return _concat_meshes([front_mesh, back_mesh, rod])


def _torus_knot_mesh(
    p: int = 2,
    q: int = 3,
    major_r: float = 0.42,
    minor_r: float = 0.145,
    tube_r: float = 0.082,
    spine_segments: int = 108,
    tube_segments: int = 26,
    dev: torch.device = torch.device("cpu"),
) -> Mesh:
    """Create a seam-free closed `(p, q)` trefoil torus-knot sculpture centered at local origin."""
    u = torch.linspace(0.0, 1.0, spine_segments + 1, dtype=torch.float32, device=dev)
    v = torch.linspace(0.0, 1.0, tube_segments + 1, dtype=torch.float32, device=dev)
    t = u * (2.0 * math.pi)
    dt = 1e-3

    def _curve(ang: Tensor) -> Tensor:
        rr = major_r + minor_r * torch.cos(float(q) * ang)
        return torch.stack(
            [
                rr * torch.cos(float(p) * ang),
                minor_r * torch.sin(float(q) * ang),
                -rr * torch.sin(float(p) * ang),
            ],
            dim=-1,
        )

    c_mid = _curve(t)
    tang = normalize(_curve(t + dt) - _curve(t - dt))

    # Horizontal speed is strictly > 0 everywhere on a (2, 3) torus knot, so cross(Y, T)
    # gives a smooth, 2*pi-periodic, zero-seam orthonormal tubular frame!
    up_axis = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev).expand_as(tang)
    frame_n = normalize(torch.linalg.cross(up_axis, tang))
    frame_b = normalize(torch.linalg.cross(tang, frame_n))

    phi = v * (2.0 * math.pi)
    cos_p = torch.cos(phi).view(1, -1, 1)
    sin_p = torch.sin(phi).view(1, -1, 1)

    n_grid = cos_p * frame_n.unsqueeze(1) + sin_p * frame_b.unsqueeze(1)
    normals = normalize(n_grid.reshape(-1, 3))
    vertices = (c_mid.unsqueeze(1) + float(tube_r) * n_grid).reshape(-1, 3)

    gu, gv = torch.meshgrid(u, v, indexing="ij")
    uvs = torch.stack([gu * 8.0, gv * 2.0], dim=-1).reshape(-1, 2)

    stride = tube_segments + 1
    ii = torch.arange(spine_segments, dtype=torch.int64, device=dev).unsqueeze(1).expand(spine_segments, tube_segments)
    jj = torch.arange(tube_segments, dtype=torch.int64, device=dev).unsqueeze(0).expand(spine_segments, tube_segments)
    i00 = (ii * stride + jj).reshape(-1)
    i01 = (ii * stride + (jj + 1)).reshape(-1)
    i11 = ((ii + 1) * stride + (jj + 1)).reshape(-1)
    i10 = ((ii + 1) * stride + jj).reshape(-1)

    # cross(dP/dphi, dP/dt) = cross(B, T) = +N (outward from tube!)
    f1 = torch.stack([i00, i01, i11], dim=-1)
    f2 = torch.stack([i00, i11, i10], dim=-1)
    faces = torch.cat([f1, f2], dim=0)
    return Mesh(vertices=vertices, faces=faces, normals=normals, uvs=uvs)


def _vaulted_apse_mesh(
    z_front: float = -5.60,
    radius: float = 1.32,
    spring_y: float = 1.95,
    radial_segments: int = 18,
    ring_segments: int = 8,
    dev: torch.device = torch.device("cpu"),
) -> Mesh:
    """Build an inward-facing semicircular Roman apse drum + quarter-sphere conch half-dome at `z <= z_front`."""
    # Angle theta in [0, pi]: (-radius -> +radius along X, bulging back to z_front - radius*sin(theta))
    u = torch.linspace(0.0, 1.0, radial_segments + 1, dtype=torch.float32, device=dev)
    theta = math.pi * (1.0 - u)  # pi -> 0 so x goes -radius -> +radius
    ct, st = torch.cos(theta), torch.sin(theta)

    # 1. Semicircular apse drum wall (y in [0, spring_y]), inward normal pointing toward (0, y, z_front)
    vy = torch.linspace(0.0, spring_y, 5, dtype=torch.float32, device=dev)
    gu_d, gy_d = torch.meshgrid(u, vy, indexing="ij")
    th_d = math.pi * (1.0 - gu_d)
    x_d = radius * torch.cos(th_d)
    z_d = z_front - radius * torch.sin(th_d)
    drum_verts = torch.stack([x_d, gy_d, z_d], dim=-1).reshape(-1, 3)
    drum_norms = normalize(torch.stack([-torch.cos(th_d), torch.zeros_like(th_d), torch.sin(th_d)], dim=-1).reshape(-1, 3))
    drum_uvs = torch.stack([gu_d * 2.5, gy_d * 0.55], dim=-1).reshape(-1, 2)

    stride_d = 5
    ii_d = torch.arange(radial_segments, dtype=torch.int64, device=dev).unsqueeze(1).expand(radial_segments, 4)
    jj_d = torch.arange(4, dtype=torch.int64, device=dev).unsqueeze(0).expand(radial_segments, 4)
    d00 = (ii_d * stride_d + jj_d).reshape(-1)
    d10 = ((ii_d + 1) * stride_d + jj_d).reshape(-1)
    d11 = ((ii_d + 1) * stride_d + (jj_d + 1)).reshape(-1)
    d01 = (ii_d * stride_d + (jj_d + 1)).reshape(-1)
    # At theta=pi/2 (back of apse, z = z_front - radius): d00->d10 goes +X, d00->d01 goes +Y -> cross(+X, +Y) = +Z (inward!)
    drum_faces = torch.cat([torch.stack([d00, d10, d11], dim=-1), torch.stack([d00, d11, d01], dim=-1)], dim=0)
    drum = Mesh(vertices=drum_verts, faces=drum_faces, normals=drum_norms, uvs=drum_uvs)

    # 2. Quarter-sphere conch half-dome above drum (phi in [0, 0.48*pi] from equator up toward apex)
    vp = torch.linspace(0.0, 1.0, ring_segments + 1, dtype=torch.float32, device=dev)
    gu_c, gv_c = torch.meshgrid(u, vp, indexing="ij")
    th_c = math.pi * (1.0 - gu_c)
    phi_c = gv_c * (0.485 * math.pi)  # clamp just shy of pi/2 so apex ring r > 0 (zero degenerate tris!)

    cp, sp = torch.cos(phi_c), torch.sin(phi_c)
    ctc, stc = torch.cos(th_c), torch.sin(th_c)
    nx_out = cp * ctc
    ny_out = sp
    nz_out = -cp * stc

    dome_verts = torch.stack(
        [radius * nx_out, spring_y + radius * ny_out, z_front + radius * nz_out],
        dim=-1,
    ).reshape(-1, 3)
    dome_norms = normalize(torch.stack([-nx_out, -ny_out, -nz_out], dim=-1).reshape(-1, 3))
    dome_uvs = torch.stack([gu_c * 2.5, gv_c * 1.2], dim=-1).reshape(-1, 2)

    stride_c = ring_segments + 1
    ii_c = torch.arange(radial_segments, dtype=torch.int64, device=dev).unsqueeze(1).expand(radial_segments, ring_segments)
    jj_c = torch.arange(ring_segments, dtype=torch.int64, device=dev).unsqueeze(0).expand(radial_segments, ring_segments)
    c00 = (ii_c * stride_c + jj_c).reshape(-1)
    c10 = ((ii_c + 1) * stride_c + jj_c).reshape(-1)
    c11 = ((ii_c + 1) * stride_c + (jj_c + 1)).reshape(-1)
    c01 = (ii_c * stride_c + (jj_c + 1)).reshape(-1)
    dome_faces = torch.cat([torch.stack([c00, c10, c11], dim=-1), torch.stack([c00, c11, c01], dim=-1)], dim=0)
    dome = Mesh(vertices=dome_verts, faces=dome_faces, normals=dome_norms, uvs=dome_uvs)
    _ = (ct, st)

    return _concat_meshes([drum, dome])


@dataclass
class AtriumGeometry:
    """Complete procedural Two-Story Sunlit Roman Colonnade Atrium (`25,160` triangles)."""

    meshes: dict[str, Mesh]
    sun_dir: Tensor
    sun_dir_tuple: tuple[float, float, float]
    camera_presets: dict[str, dict[str, Any]]
    banner_pivot_y: float = 4.42
    sculpture_center: tuple[float, float, float] = (0.0, 0.0, -0.40)

    def __getitem__(self, key: str) -> Mesh:
        return self.meshes[key]

    def __getattr__(self, name: str) -> Any:
        meshes = object.__getattribute__(self, "meshes")
        if name in meshes:
            return meshes[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    @property
    def device(self) -> torch.device:
        return self.sun_dir.device

    @property
    def part_names(self) -> list[str]:
        return list(self.meshes.keys())

    @property
    def total_triangles(self) -> int:
        return sum(m.num_faces for m in self.meshes.values())

    @property
    def total_vertices(self) -> int:
        return sum(m.num_vertices for m in self.meshes.values())

    def triangle_breakdown(self) -> dict[str, int]:
        return {name: m.num_faces for name, m in self.meshes.items()}

    def to(self, device: torch.device | str) -> AtriumGeometry:
        dev = torch.device(device)
        return AtriumGeometry(
            meshes={k: m.to(dev) for k, m in self.meshes.items()},
            sun_dir=self.sun_dir.to(dev),
            sun_dir_tuple=self.sun_dir_tuple,
            camera_presets=dict(self.camera_presets),
            banner_pivot_y=self.banner_pivot_y,
            sculpture_center=self.sculpture_center,
        )

    def get_camera(
        self,
        preset: str = "hero_view",
        aspect: float = 640.0 / 420.0,
        device: torch.device | str | None = None,
    ) -> Camera:
        """Instantiate a `Camera` from one of `'hero_view'`, `'colonnade_vista'`, or `'close_sculpture'`."""
        if preset not in self.camera_presets:
            raise KeyError(f"Unknown camera preset {preset!r}; expected one of {list(self.camera_presets)}")
        spec = self.camera_presets[preset]
        dev = self.device if device is None else default_device(device)
        return Camera.create(
            eye=spec["eye"],
            target=spec["target"],
            up=spec.get("up", (0.0, 1.0, 0.0)),
            fov_deg=float(spec.get("fov_deg", 52.0)),
            aspect=float(aspect),
            near=float(spec.get("near", 0.12)),
            far=float(spec.get("far", 40.0)),
            device=dev,
        )

    def animate(self, anim_t: float = 0.0) -> dict[str, Tensor]:
        """Return updated `(4, 4)` world model matrices for dynamic centerpiece & banner parts."""
        dev = self.device
        t = float(anim_t)
        sx, _, sz = self.sculpture_center

        # 1. Hovering brushed-gold (2, 3) trefoil torus-knot sculpture tilted upright above the plinth
        knot_y = 1.86 + 0.045 * math.sin(t * 1.35)
        knot_model = (
            translate((sx, knot_y, sz), device=dev)
            @ rotate_axis_angle((0.0, 1.0, 0.0), 0.28 + t * 0.65, device=dev)
            @ rotate_axis_angle((1.0, 0.0, 0.22), 1.12 + 0.10 * math.sin(t * 0.9), device=dev)
        )

        # 2. Refractive dielectric crystal orb orbiting outside the torus-knot envelope (r = 0.96)
        orb_angle = 0.82 + t * 0.85
        orb_r = 0.96
        orb_pos = (
            sx + orb_r * math.sin(orb_angle),
            1.56 + 0.08 * math.sin(t * 1.7 + 0.4),
            sz + orb_r * math.cos(orb_angle),
        )
        orb_model = translate(orb_pos, device=dev)

        # 3. Gently billowing silk banners pivoting around their upper gallery suspension rods (y = 4.42)
        py = self.banner_pivot_y
        p_up = translate((0.0, py, 0.0), device=dev)
        p_dn = translate((0.0, -py, 0.0), device=dev)

        sway_crim = (
            p_up
            @ rotate_axis_angle((0.0, 0.0, 1.0), 0.032 * math.sin(t * 1.75), device=dev)
            @ rotate_axis_angle((1.0, 0.0, 0.0), 0.022 * math.cos(t * 1.25), device=dev)
            @ p_dn
        )
        sway_cob = (
            p_up
            @ rotate_axis_angle((0.0, 0.0, 1.0), 0.032 * math.sin(t * 1.75 + 1.45), device=dev)
            @ rotate_axis_angle((1.0, 0.0, 0.0), 0.022 * math.cos(t * 1.25 + 1.10), device=dev)
            @ p_dn
        )

        return {
            "hero_torus_knot": knot_model,
            "glass_orb": orb_model,
            "banners_crimson": sway_crim,
            "banners_cobalt": sway_cob,
        }

    def get_dynamic_transforms(self, anim_t: float = 0.0) -> dict[str, Tensor]:
        """Alias for `animate(anim_t)` returning dynamic `(4, 4)` model transforms."""
        return self.animate(anim_t)

    def scene_transforms(self, anim_t: float = 0.0) -> dict[str, Tensor | None]:
        """Return `{part_name: model_matrix_or_None}` across all 15 atrium mesh parts."""
        dyn = self.animate(anim_t)
        return {name: dyn.get(name, None) for name in self.meshes}

    @classmethod
    def build(cls, device: torch.device | str | None = None) -> AtriumGeometry:
        return build_sponza_atrium(device=device)


def build_sponza_atrium(device: torch.device | str | None = None) -> AtriumGeometry:
    """Procedurally generate the 25,160-triangle Sponza-style sunlit Roman atrium on `device`."""
    target_dev = default_device(device)
    cpu = torch.device("cpu")

    # -------------------------------------------------------------------------
    # 1. Courtyard Veined-Marble Floor (x in [-4.55, 4.55], z in [-6.55, 6.55], y = 0.0)
    #    Subdivided (22 x 30 = 1,320 tris) for crisp near-camera projection & SSR reflections.
    # -------------------------------------------------------------------------
    floor_mesh = _quad_patch(
        origin=(-4.55, 0.0, 6.55),
        u_vec=(9.10, 0.0, 0.0),
        v_vec=(0.0, 0.0, -13.10),
        nu=22,
        nv=30,
        uv_scale=(6.0, 8.5),
        dev=cpu,
    )

    # -------------------------------------------------------------------------
    # 2. Lower & Upper Classical Roman Colonnade Columns (x = +-2.60, z_posts = -5..+5)
    # -------------------------------------------------------------------------
    z_posts = [-5.0, -3.0, -1.0, 1.0, 3.0, 5.0]
    z_bays = [-4.0, -2.0, 0.0, 2.0, 4.0]
    col_parts: list[Mesh] = []

    for x_col in (-2.60, 2.60):
        for zp in z_posts:
            # Ground-story column (y = 0.0 .. 1.95, r = 0.21)
            col_parts.append(_classical_column_mesh((x_col, 0.0, zp), height=1.95, radius=0.21, radial_segments=12, dev=cpu))
            # Upper-gallery column (y = 2.86 .. 4.45, r = 0.165)
            col_parts.append(_classical_column_mesh((x_col, 2.86, zp), height=1.59, radius=0.165, radial_segments=10, dev=cpu))

    # Monumental engaged columns framing the triumphal end-wall grand arches (z = +-5.52, x = +-1.42)
    for z_end in (-5.52, 5.52):
        for x_end in (-1.42, 1.42):
            col_parts.append(_classical_column_mesh((x_end, 0.0, z_end), height=1.95, radius=0.22, radial_segments=12, dev=cpu))
            col_parts.append(_classical_column_mesh((x_end, 2.86, z_end), height=1.59, radius=0.17, radial_segments=10, dev=cpu))

    columns_mesh = _concat_meshes(col_parts)

    # -------------------------------------------------------------------------
    # 3. True 3D Semicircular Curved Roman Archivolts & Spandrels (Lower & Upper Stories)
    # -------------------------------------------------------------------------
    lower_arch_parts: list[Mesh] = []
    upper_arch_parts: list[Mesh] = []

    # Left colonnade (x = -2.60): nave faces +X -> cross(tangent_u, +Y) = +X => tangent_u = (0, 0, -1)
    # Right colonnade (x = +2.60): nave faces -X -> cross(tangent_u, +Y) = -X => tangent_u = (0, 0, +1)
    for x_col, tan_u in ((-2.60, (0.0, 0.0, -1.0)), (2.60, (0.0, 0.0, 1.0))):
        for zb in z_bays:
            lower_arch_parts.append(
                _roman_arch_bay_mesh(
                    spring_center=(x_col, 1.95, zb),
                    tangent_u=tan_u,
                    half_span=1.00,
                    r_inner=0.74,
                    r_ring=0.88,
                    h_top=0.91,
                    wall_thickness=0.38,
                    archivolt_relief=0.045,
                    arc_segments=10,
                    add_cornice=True,
                    dev=cpu,
                )
            )
            upper_arch_parts.append(
                _roman_arch_bay_mesh(
                    spring_center=(x_col, 4.45, zb),
                    tangent_u=tan_u,
                    half_span=1.00,
                    r_inner=0.72,
                    r_ring=0.86,
                    h_top=0.92,
                    wall_thickness=0.34,
                    archivolt_relief=0.040,
                    arc_segments=10,
                    add_cornice=True,
                    dev=cpu,
                )
            )

    # End-wall triumphal arches at z = -5.60 (faces +Z => tangent_u = (+1, 0, 0))
    # and z = +5.60 (faces -Z => tangent_u = (-1, 0, 0))
    for z_end, tan_u in ((-5.60, (1.0, 0.0, 0.0)), (5.60, (-1.0, 0.0, 0.0))):
        # Central grand arch (half_span = 1.42, opening r_inner = 1.08 -> matches vaulted apse!)
        lower_arch_parts.append(
            _roman_arch_bay_mesh(
                spring_center=(0.0, 1.95, z_end),
                tangent_u=tan_u,
                half_span=1.42,
                r_inner=1.08,
                r_ring=1.24,
                h_top=1.32,
                wall_thickness=0.44,
                archivolt_relief=0.055,
                arc_segments=12,
                add_cornice=True,
                dev=cpu,
            )
        )
        # Flanking lower side-aisle arches (x = +-2.01, half_span = 0.59)
        for x_side in (-2.01, 2.01):
            lower_arch_parts.append(
                _roman_arch_bay_mesh(
                    spring_center=(x_side, 1.95, z_end),
                    tangent_u=tan_u,
                    half_span=0.59,
                    r_inner=0.40,
                    r_ring=0.50,
                    h_top=0.91,
                    wall_thickness=0.40,
                    archivolt_relief=0.04,
                    arc_segments=8,
                    add_cornice=True,
                    dev=cpu,
                )
            )
        # Upper loggia triple arcade across end-wall (x = -1.72, 0.0, +1.72, half_span = 0.86)
        for x_log in (-1.72, 0.0, 1.72):
            upper_arch_parts.append(
                _roman_arch_bay_mesh(
                    spring_center=(x_log, 4.45, z_end),
                    tangent_u=tan_u,
                    half_span=0.86,
                    r_inner=0.60,
                    r_ring=0.73,
                    h_top=0.92,
                    wall_thickness=0.38,
                    archivolt_relief=0.04,
                    arc_segments=10,
                    add_cornice=True,
                    dev=cpu,
                )
            )

    # Skylight roof frame beams bordering the open sunlit central nave (x in [-2.42, +2.42], y = 5.48)
    upper_arch_parts.extend([
        _box_mesh((-2.52, 5.52, 0.0), (0.52, 0.14, 11.40), uv_density=0.5, subdiv=(1, 1, 6), dev=cpu),
        _box_mesh((2.52, 5.52, 0.0), (0.52, 0.14, 11.40), uv_density=0.5, subdiv=(1, 1, 6), dev=cpu),
        _box_mesh((0.0, 5.52, -5.60), (4.52, 0.14, 0.52), uv_density=0.5, subdiv=(4, 1, 1), dev=cpu),
        _box_mesh((0.0, 5.52, 5.60), (4.52, 0.14, 0.52), uv_density=0.5, subdiv=(4, 1, 1), dev=cpu),
    ])

    arches_lower_mesh = _concat_meshes(lower_arch_parts)
    arches_upper_mesh = _concat_meshes(upper_arch_parts)

    # -------------------------------------------------------------------------
    # 4. Recessed Side-Aisle Walls, Clerestory Window Arcades, Gallery Slabs & Vaulted Apse
    # -------------------------------------------------------------------------
    wall_parts: list[Mesh] = [_vaulted_apse_mesh(z_front=-5.58, radius=1.28, spring_y=1.95, dev=cpu)]
    # Rear apse alcove backing wall at z = +6.15 closing the +Z grand arch cleanly
    wall_parts.append(_box_mesh((0.0, 2.75, 6.22), (9.10, 5.50, 0.28), uv_density=0.45, subdiv=(6, 4, 1), dev=cpu))
    # Front (-Z) side-aisle end closures flanking the central vaulted apse + recessed upper loggia gallery wall
    for sx_end in (-2.92, 2.92):
        wall_parts.append(_box_mesh((sx_end, 2.75, -5.92), (3.26, 5.50, 0.28), uv_density=0.45, subdiv=(3, 4, 1), dev=cpu))
    # Upper (-Z) loggia floor deck & recessed gallery backing wall (z = -6.55) framing the triple upper arcade
    wall_parts.append(_box_mesh((0.0, 3.24, -6.08), (3.00, 0.14, 0.96), uv_density=0.5, subdiv=(2, 1, 1), dev=cpu))
    wall_parts.append(_box_mesh((0.0, 5.44, -6.08), (9.10, 0.14, 1.02), uv_density=0.5, subdiv=(4, 1, 1), dev=cpu))
    wall_parts.append(_box_mesh((0.0, 4.35, -6.52), (3.20, 2.24, 0.24), uv_density=0.45, subdiv=(3, 2, 1), dev=cpu))

    for side_sign in (-1.0, 1.0):
        x_aisle_mid = side_sign * 3.55
        x_outer = side_sign * 4.48
        tan_aisle = (0.0, 0.0, -side_sign)

        # Gallery second-story floor / ground-aisle coffered ceiling slab (y = 2.82)
        wall_parts.append(_box_mesh((x_aisle_mid, 2.82, 0.0), (1.96, 0.14, 11.80), uv_density=0.5, subdiv=(2, 1, 8), dev=cpu))
        # Upper gallery roof ceiling slab (y = 5.44)
        wall_parts.append(_box_mesh((x_aisle_mid, 5.44, 0.0), (2.02, 0.14, 11.80), uv_density=0.5, subdiv=(2, 1, 8), dev=cpu))
        # Lower solid ashlar stone outer aisle wall (y = 0.0 .. 2.82) + rhythmic pilasters
        wall_parts.append(_box_mesh((x_outer, 1.41, 0.0), (0.24, 2.82, 12.10), uv_density=0.45, subdiv=(1, 3, 8), dev=cpu))
        for zp in z_posts:
            wall_parts.append(
                _box_mesh((x_outer - side_sign * 0.14, 1.41, zp), (0.18, 2.76, 0.36), uv_density=0.6, omit_bottom=True, dev=cpu)
            )
        # Upper clerestory window sill wall (y = 2.88 .. 3.45) + arched clerestory window bays (y = 3.45 .. 5.40)
        # Letting golden sunlight stream diagonally through the +X upper clerestory windows into the atrium!
        wall_parts.append(_box_mesh((x_outer, 3.16, 0.0), (0.22, 0.58, 12.00), uv_density=0.5, subdiv=(1, 1, 6), dev=cpu))
        for zb in z_bays:
            wall_parts.append(
                _roman_arch_bay_mesh(
                    spring_center=(x_outer, 4.42, zb),
                    tangent_u=tan_aisle,
                    half_span=1.00,
                    r_inner=0.62,
                    r_ring=0.76,
                    h_top=0.95,
                    wall_thickness=0.24,
                    archivolt_relief=0.03,
                    arc_segments=8,
                    add_cornice=False,
                    dev=cpu,
                )
            )
            # Window jamb piers between sill (y=3.45) and arch springer (y=4.42)
            for j_off in (-0.81, 0.81):
                wall_parts.append(
                    _box_mesh((x_outer, 3.935, zb + j_off), (0.24, 0.97, 0.38), uv_density=0.55, dev=cpu)
                )

    walls_vaults_mesh = _concat_meshes(wall_parts)

    # -------------------------------------------------------------------------
    # 5. Upper Gallery Stone Balustrade Parapets (y = 2.88 .. 3.56)
    # -------------------------------------------------------------------------
    parapet_parts: list[Mesh] = []
    for x_col in (-2.60, 2.60):
        for zb in z_bays:
            # Bottom plinth rail & top molded coping handrail spanning between upper column plinths
            parapet_parts.append(_box_mesh((x_col, 2.94, zb), (0.24, 0.10, 1.56), uv_density=0.7, dev=cpu))
            parapet_parts.append(_box_mesh((x_col, 3.52, zb), (0.28, 0.09, 1.58), uv_density=0.7, dev=cpu))
            # 4 carved stone balusters per arcade bay
            for b_idx in range(-2, 2):
                bz = zb + (b_idx + 0.5) * 0.36
                parapet_parts.append(_box_mesh((x_col, 3.23, bz), (0.12, 0.48, 0.12), uv_density=0.9, dev=cpu))

    for z_end in (-5.52, 5.52):
        for x_bay in (-0.86, 0.86):
            parapet_parts.append(_box_mesh((x_bay, 2.94, z_end), (1.28, 0.10, 0.24), uv_density=0.7, dev=cpu))
            parapet_parts.append(_box_mesh((x_bay, 3.52, z_end), (1.30, 0.09, 0.28), uv_density=0.7, dev=cpu))
            for b_idx in (-1, 0, 1):
                parapet_parts.append(_box_mesh((x_bay + b_idx * 0.36, 3.23, z_end), (0.12, 0.48, 0.12), uv_density=0.9, dev=cpu))

    parapets_mesh = _concat_meshes(parapet_parts)

    # -------------------------------------------------------------------------
    # 6. Draped Silk Atrium Banners (Crimson & Cobalt) catching sun & bouncing GI color bleed
    # -------------------------------------------------------------------------
    crimson_parts: list[Mesh] = []
    cobalt_parts: list[Mesh] = []

    # Hang banners slightly inset toward the sunlit central nave (x = +-2.30, y_top = 4.42)
    for side_idx, (x_hang, w_vec) in enumerate(((-2.30, (0.0, 0.0, -0.82)), (2.30, (0.0, 0.0, 0.82)))):
        for bay_i, zb in enumerate((-4.0, -2.0, 0.0, 2.0)):
            banner = _draped_banner_mesh(
                top_center=(x_hang, 4.42, zb),
                width_vec=w_vec,
                drop_height=2.48,
                thickness=0.022,
                nu=6,
                nv=10,
                phase=float(side_idx * 1.3 + bay_i * 0.85),
                dev=cpu,
            )
            if (bay_i + side_idx) % 2 == 0:
                crimson_parts.append(banner)
            else:
                cobalt_parts.append(banner)

    banners_crimson_mesh = _concat_meshes(crimson_parts)
    banners_cobalt_mesh = _concat_meshes(cobalt_parts)

    # -------------------------------------------------------------------------
    # 7. Central Hero Sculpture Ensemble at (0.0, 0.0, -0.40)
    # -------------------------------------------------------------------------
    sx, sy, sz = (0.0, 0.0, -0.40)
    oct_rot = math.pi / 8.0

    # Stepped octagonal plinth (wide lower step y=0..0.30 with r=1.02 flat shelf for calibration spheres,
    # tapered molding y=0.30..0.38, octagonal die y=0.38..0.88, flared cornice cap y=0.88..0.98)
    ped_segs: list[tuple[float, float, float, float]] = [
        (1.06, 0.00, 1.04, 0.30),
        (1.04, 0.30, 0.62, 0.30),  # flat top shelf at y = 0.30 for calibration trio!
        (0.62, 0.30, 0.56, 0.38),
        (0.56, 0.38, 0.55, 0.86),
        (0.55, 0.86, 0.68, 0.92),
        (0.68, 0.92, 0.68, 0.98),
        (0.68, 0.98, 0.004, 0.98),  # closed top cap at y = 0.98
    ]
    pedestal_stone_mesh = _lathe_frustums_mesh(
        ped_segs,
        radial_segments=8,
        center=(sx, sy, sz),
        u_repeats=4.0,
        v_density=0.9,
        rotation_offset=oct_rot,
        flat_facets=True,
        dev=cpu,
    )

    pedestal_bronze_mesh = _concat_meshes([
        _torus_ring_mesh((sx, 0.045, sz), major_r=1.05, minor_r=0.032, major_segments=18, minor_segments=8, dev=cpu),
        _torus_ring_mesh((sx, 0.315, sz), major_r=0.61, minor_r=0.030, major_segments=18, minor_segments=8, dev=cpu),
        _torus_ring_mesh((sx, 0.920, sz), major_r=0.67, minor_r=0.034, major_segments=18, minor_segments=8, dev=cpu),
    ])

    # Dynamic centerpiece meshes built around local (0, 0, 0) and placed via animate(anim_t)
    hero_torus_knot_mesh = _torus_knot_mesh(
        p=2,
        q=3,
        major_r=0.42,
        minor_r=0.145,
        tube_r=0.082,
        spine_segments=96,
        tube_segments=24,
        dev=cpu,
    )
    glass_orb_mesh = _clean_sphere_mesh((0.0, 0.0, 0.0), radius=0.27, lat_segments=24, lon_segments=36, dev=cpu)

    # PBR Material Calibration Trio resting flush on the front lower pedestal shelf (y = 0.30 + 0.135 = 0.435)
    calib_r = 0.135
    calib_y = 0.30 + calib_r
    calib_z = sz + 0.78  # r_shelf = hypot(0.33, 0.78) = 0.847 < 1.04 * cos(pi/8) = 0.961 apothem!
    calib_chrome_mesh = _clean_sphere_mesh((-0.33, calib_y, calib_z), radius=calib_r, lat_segments=12, lon_segments=18, dev=cpu)
    calib_gold_mesh = _clean_sphere_mesh((0.00, calib_y, calib_z), radius=calib_r, lat_segments=12, lon_segments=18, dev=cpu)
    calib_ceramic_mesh = _clean_sphere_mesh((0.33, calib_y, calib_z), radius=calib_r, lat_segments=12, lon_segments=18, dev=cpu)

    cpu_meshes: dict[str, Mesh] = {
        "floor": floor_mesh,
        "columns": columns_mesh,
        "arches_lower": arches_lower_mesh,
        "arches_upper": arches_upper_mesh,
        "walls_vaults": walls_vaults_mesh,
        "parapets": parapets_mesh,
        "banners_crimson": banners_crimson_mesh,
        "banners_cobalt": banners_cobalt_mesh,
        "pedestal_stone": pedestal_stone_mesh,
        "pedestal_bronze_trim": pedestal_bronze_mesh,
        "hero_torus_knot": hero_torus_knot_mesh,
        "glass_orb": glass_orb_mesh,
        "calib_chrome": calib_chrome_mesh,
        "calib_gold_rough": calib_gold_mesh,
        "calib_ceramic": calib_ceramic_mesh,
    }

    if target_dev.type == "cpu":
        meshes = cpu_meshes
    else:
        meshes = {k: m.to(target_dev) for k, m in cpu_meshes.items()}

    raw_sun = (0.42, 0.76, 0.50)
    sn = math.sqrt(raw_sun[0] ** 2 + raw_sun[1] ** 2 + raw_sun[2] ** 2)
    sun_tuple = (raw_sun[0] / sn, raw_sun[1] / sn, raw_sun[2] / sn)
    sun_tensor = torch.tensor(sun_tuple, dtype=torch.float32, device=target_dev)

    camera_presets: dict[str, dict[str, Any]] = {
        "hero_view": {
            "eye": (1.12, 1.82, 4.35),
            "target": (-0.12, 1.52, -0.85),
            "up": (0.0, 1.0, 0.0),
            "fov_deg": 52.0,
            "near": 0.12,
            "far": 40.0,
        },
        "colonnade_vista": {
            "eye": (-3.45, 1.62, 4.20),
            "target": (-1.15, 1.78, -3.50),
            "up": (0.0, 1.0, 0.0),
            "fov_deg": 54.0,
            "near": 0.12,
            "far": 40.0,
        },
        "close_sculpture": {
            "eye": (-0.82, 1.48, 2.18),
            "target": (0.12, 1.24, -0.34),
            "up": (0.0, 1.0, 0.0),
            "fov_deg": 48.0,
            "near": 0.10,
            "far": 30.0,
        },
    }

    return AtriumGeometry(
        meshes=meshes,
        sun_dir=sun_tensor,
        sun_dir_tuple=sun_tuple,
        camera_presets=camera_presets,
    )


__all__ = [
    "AtriumGeometry",
    "build_sponza_atrium",
]
