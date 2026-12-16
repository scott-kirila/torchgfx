"""Physically Based Rendering (Cook-Torrance GGX, Split-Sum IBL, Mikktspace TBN, Procedural PBR Textures & Metal G-Buffer)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any, Literal, Sequence
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from . import metal_kernels as _mk
from ._pbr_diff_metal import (
    interp_gbuffer_geom_metal,
    sample_sky_rgba_metal,
    sample_tex_trilinear_metal,
    shade_pbr_opaque_metal,
)
from .device import default_device
from .math3d import Camera, normalize, transform_homogeneous
from .rasterizer import (
    _clip_near_plane_pytorch,
    _edge_fn,
    _expand_tile_triangle_pairs,
    _prepare_screen_triangles,
)
from .resources import Framebuffer, Mesh, Texture2D
from .shadows import ShadowMap, sample_shadow_pcf


# ---------------------------------------------------------------------------
# 1. Mikktspace-Style Vertex Tangent Generation (with Gram-Schmidt Fallback)
# ---------------------------------------------------------------------------

_TANGENT_CACHE: dict[tuple[Any, ...], Tensor] = {}


def compute_tangents(mesh: Mesh) -> Tensor:
    """Compute `(V, 4)` float32 Mikktspace-style vertex tangents `(tx, ty, tz, handedness)`.

    `handedness` is in `{-1.0, +1.0}` such that the bitangent `B = handedness * cross(N, T)`
    aligns with `+V` in texture space. Degenerate UV triangles safely fall back to an
    orthonormal Gram-Schmidt basis perpendicular to `N`.
    """
    verts = mesh.vertices
    faces = mesh.faces
    normals = mesh.normals
    uvs = mesh.uvs
    dev = verts.device

    use_cache = not (
        torch.is_grad_enabled()
        and (verts.requires_grad or normals.requires_grad or uvs.requires_grad)
    )
    cache_sig = (
        dev.type,
        dev.index or 0,
        getattr(mesh, "_revision", -1),
        verts.data_ptr(),
        verts._version,
        faces.data_ptr(),
        faces._version,
        normals.data_ptr(),
        normals._version,
        uvs.data_ptr(),
        uvs._version,
        int(verts.shape[0]),
        int(faces.shape[0]),
    )
    if use_cache:
        hit = _TANGENT_CACHE.get(cache_sig)
        if hit is not None and hit.device == dev:
            return hit

    num_v = int(verts.shape[0])
    n_unit = normalize(normals)

    if faces.numel() == 0:
        up = torch.where(
            n_unit[:, 1:2].abs() < 0.99,
            torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=dev),
            torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=dev),
        )
        t_fb = normalize(torch.linalg.cross(up, n_unit))
        out = torch.cat([t_fb, torch.ones((num_v, 1), dtype=torch.float32, device=dev)], dim=-1)
        return out

    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    v0, v1, v2 = verts[i0], verts[i1], verts[i2]
    uv0, uv1, uv2 = uvs[i0], uvs[i1], uvs[i2]

    dp1 = v1 - v0
    dp2 = v2 - v0
    duv1 = uv1 - uv0
    duv2 = uv2 - uv0

    det = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]
    valid = det.abs() > 1e-8
    safe_det = torch.where(valid, det, torch.ones_like(det))
    inv_det = torch.where(valid, 1.0 / safe_det, torch.zeros_like(det)).unsqueeze(-1)

    face_t = (dp1 * duv2[:, 1:2] - dp2 * duv1[:, 1:2]) * inv_det
    face_b = (dp2 * duv1[:, 0:1] - dp1 * duv2[:, 0:1]) * inv_det

    area_w = torch.linalg.vector_norm(torch.linalg.cross(dp1, dp2), dim=-1, keepdim=True).clamp(min=1e-8)
    valid_f = valid.to(torch.float32).unsqueeze(-1)
    ft_weighted = normalize(face_t) * (area_w * valid_f)
    fb_weighted = normalize(face_b) * (area_w * valid_f)

    v_t = torch.zeros((num_v, 3), dtype=torch.float32, device=dev)
    v_b = torch.zeros((num_v, 3), dtype=torch.float32, device=dev)
    for corner in (i0, i1, i2):
        idx = corner.unsqueeze(-1).expand(-1, 3)
        v_t = v_t.scatter_add(0, idx, ft_weighted)
        v_b = v_b.scatter_add(0, idx, fb_weighted)

    # Gram-Schmidt orthogonalization against vertex normal N
    t_ortho = v_t - n_unit * (n_unit * v_t).sum(dim=-1, keepdim=True)
    t_len = torch.linalg.vector_norm(t_ortho, dim=-1, keepdim=True)
    has_valid_t = t_len >= 1e-6

    up_axis = torch.where(
        n_unit[:, 1:2].abs() < 0.99,
        torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=dev),
        torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=dev),
    )
    fallback_t = normalize(torch.linalg.cross(up_axis, n_unit))
    t_final = torch.where(has_valid_t, t_ortho / t_len.clamp(min=1e-8), fallback_t)

    c_nt = torch.linalg.cross(n_unit, t_final)
    dot_b = (c_nt * v_b).sum(dim=-1, keepdim=True)
    handedness = torch.where(
        has_valid_t & (dot_b < 0.0),
        -torch.ones_like(dot_b),
        torch.ones_like(dot_b),
    )
    tangents = torch.cat([t_final, handedness], dim=-1)

    if use_cache:
        if len(_TANGENT_CACHE) > 512:
            _TANGENT_CACHE.clear()
        _TANGENT_CACHE[cache_sig] = tangents
    return tangents


def _cofactor_3x3_and_det(upper: Tensor) -> tuple[Tensor, Tensor]:
    """Compute exact 3x3 cofactor matrix `det(M) * M^{-T}` and determinant `det(M)` without LU syncs."""
    m00, m01, m02 = upper[0, 0], upper[0, 1], upper[0, 2]
    m10, m11, m12 = upper[1, 0], upper[1, 1], upper[1, 2]
    m20, m21, m22 = upper[2, 0], upper[2, 1], upper[2, 2]

    c00 = m11 * m22 - m12 * m21
    c01 = m12 * m20 - m10 * m22
    c02 = m10 * m21 - m11 * m20

    c10 = m02 * m21 - m01 * m22
    c11 = m00 * m22 - m02 * m20
    c12 = m01 * m20 - m00 * m21

    c20 = m01 * m12 - m02 * m11
    c21 = m02 * m10 - m00 * m12
    c22 = m00 * m11 - m01 * m10

    det = m00 * c00 + m01 * c01 + m02 * c02
    cof = torch.stack(
        [
            torch.stack([c00, c01, c02]),
            torch.stack([c10, c11, c12]),
            torch.stack([c20, c21, c22]),
        ]
    )
    return cof, det


# ---------------------------------------------------------------------------
# 2. PBRMaterial & Procedural Tileable PBRTextures Suite
# ---------------------------------------------------------------------------


@dataclass
class PBRMaterial:
    """Physically Based Rendering metallic-roughness + dielectric transmission material."""

    albedo: tuple[float, float, float] | Tensor = (1.0, 1.0, 1.0)
    metallic: float | Tensor = 0.0
    roughness: float | Tensor = 0.5
    ior: float | Tensor = 1.5
    transmission: float | Tensor = 0.0
    absorption_color: tuple[float, float, float] | Tensor = (0.92, 0.98, 1.0)
    emission: tuple[float, float, float] | Tensor = (0.0, 0.0, 0.0)
    normal_scale: float | Tensor = 1.0
    uv_scale: tuple[float, float] | Tensor = (1.0, 1.0)
    albedo_map: Texture2D | None = None
    normal_map: Texture2D | None = None
    orm_map: Texture2D | None = None
    thickness: float | Tensor = 0.65
    dispersion: float | Tensor = 0.0


def _hash2d_int64(ix: Tensor, iy: Tensor, seed: int = 0) -> Tensor:
    """64-bit PCG/SplitMix64 integer 2D bit-avalanche hash (zero float32 trig precision loss)."""
    k1 = 6364136223846793005
    k2 = 1442695040888963407
    k3 = 2685821657736338717
    s = (int(seed) * 0x9E3779B97F4A7C15) & 0x7FFFFFFFFFFFFFFF
    h = (ix.to(torch.int64) * k1) ^ (iy.to(torch.int64) * k2) ^ s
    h = (h ^ ((h >> 30) & 0x3FFFFFFFF)) * k3
    h = (h ^ ((h >> 27) & 0x1FFFFFFFFF)) * k1
    h = h ^ ((h >> 31) & 0x1FFFFFFFF)
    return h


def _hash2d_float01(ix: Tensor, iy: Tensor, seed: int = 0) -> Tensor:
    """Map 2D integer lattice coordinates to uniform `[0, 1)` float32 with full 24-bit mantissa."""
    return (_hash2d_int64(ix, iy, seed) & 0xFFFFFF).to(torch.float32) * (1.0 / 16777216.0)


def _periodic_perlin_2d(
    gu: Tensor,
    gv: Tensor,
    period_u: int,
    period_v: int,
    seed: int = 0,
) -> Tensor:
    """Evaluate seamless tileable 2D Perlin Gradient Noise on `[0, 1)^2` with quintic interpolation."""
    pu = max(int(period_u), 1)
    pv = max(int(period_v), 1)
    dev = gu.device

    gy, gx = torch.meshgrid(
        torch.arange(pv, dtype=torch.int64, device=dev),
        torch.arange(pu, dtype=torch.int64, device=dev),
        indexing="ij",
    )
    angles = _hash2d_float01(gx, gy, seed) * (2.0 * math.pi)
    grad_x = torch.cos(angles).reshape(-1)
    grad_y = torch.sin(angles).reshape(-1)

    su = gu * float(pu)
    sv = gv * float(pv)
    su_fl = torch.floor(su)
    sv_fl = torch.floor(sv)
    fx = su - su_fl
    fy = sv - sv_fl

    ix0 = torch.remainder(su_fl.to(torch.int64), pu)
    iy0 = torch.remainder(sv_fl.to(torch.int64), pv)
    ix1 = torch.remainder(ix0 + 1, pu)
    iy1 = torch.remainder(iy0 + 1, pv)

    iy0_pu = iy0 * pu
    iy1_pu = iy1 * pu
    i00 = iy0_pu + ix0
    i10 = iy0_pu + ix1
    i01 = iy1_pu + ix0
    i11 = iy1_pu + ix1

    fx1 = fx - 1.0
    fy1 = fy - 1.0
    n00 = grad_x[i00] * fx + grad_y[i00] * fy
    n10 = grad_x[i10] * fx1 + grad_y[i10] * fy
    n01 = grad_x[i01] * fx + grad_y[i01] * fy1
    n11 = grad_x[i11] * fx1 + grad_y[i11] * fy1

    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)

    nx0 = n00 + ux * (n10 - n00)
    nx1 = n01 + ux * (n11 - n01)
    return (0.5 + 0.70710678 * (nx0 + uy * (nx1 - nx0))).clamp(0.0, 1.0)


def _periodic_perlin_fbm(
    gu: Tensor,
    gv: Tensor,
    base_period_u: int,
    base_period_v: int,
    octaves: int = 4,
    persistence: float = 0.5,
    seed: int = 0,
) -> Tensor:
    """Evaluate seamless multi-octave periodic 2D Perlin fBm on `[0, 1)^2` in `[0, 1]`."""
    acc = torch.zeros_like(gu)
    amp = 1.0
    amp_sum = 0.0
    pu = max(int(base_period_u), 1)
    pv = max(int(base_period_v), 1)
    for i in range(int(octaves)):
        acc = acc + amp * (_periodic_perlin_2d(gu, gv, pu, pv, seed + i * 131) - 0.5)
        amp_sum += amp
        amp *= persistence
        pu *= 2
        pv *= 2
    return (0.5 + acc / max(amp_sum * 0.72, 1e-6)).clamp(0.0, 1.0)


def _periodic_worley_2d(
    gu: Tensor,
    gv: Tensor,
    period_u: int,
    period_v: int,
    jitter: float = 0.88,
    seed: int = 0,
) -> Tensor:
    """Evaluate seamless tileable 2D cellular Worley F1 distance noise on `[0, 1)^2` in `[0, 1]`."""
    pu = max(int(period_u), 1)
    pv = max(int(period_v), 1)
    dev = gu.device

    gy, gx = torch.meshgrid(
        torch.arange(pv, dtype=torch.int64, device=dev),
        torch.arange(pu, dtype=torch.int64, device=dev),
        indexing="ij",
    )
    half_j = 0.5 * jitter
    jx_tbl = (0.5 - half_j + jitter * _hash2d_float01(gx, gy, seed)).reshape(-1)
    jy_tbl = (0.5 - half_j + jitter * _hash2d_float01(gx, gy, seed + 7919)).reshape(-1)

    su = gu * float(pu)
    sv = gv * float(pv)
    su_fl = torch.floor(su)
    sv_fl = torch.floor(sv)
    fx = su - su_fl
    fy = sv - sv_fl
    ix0 = torch.remainder(su_fl.to(torch.int64), pu)
    iy0 = torch.remainder(sv_fl.to(torch.int64), pv)

    min_d2 = torch.full_like(fx, 10.0)
    for dy in (-1, 0, 1):
        ny_pu = torch.remainder(iy0 + dy, pv) * pu
        for dx in (-1, 0, 1):
            idx = ny_pu + torch.remainder(ix0 + dx, pu)
            ddx = float(dx) + jx_tbl[idx] - fx
            ddy = float(dy) + jy_tbl[idx] - fy
            min_d2 = torch.minimum(min_d2, ddx * ddx + ddy * ddy)
    return torch.sqrt(min_d2).clamp(0.0, 1.0)


def _height_to_normal_rgb(height_2d: Tensor, strength: float) -> Tensor:
    """Convert a periodic `(H, W)` heightfield into a `(3, H, W)` `[0, 1]` tangent-space normal tensor.

    Note: In `sample2d`, `v = 0` maps to row `H - 1` (bottom) and `v = 1` maps to row `0` (top),
    so `+dH/du` is `roll(-1, x) - roll(+1, x)` and `+dH/dv` is `roll(+1, y) - roll(-1, y)`.
    """
    h, w = int(height_2d.shape[0]), int(height_2d.shape[1])
    dh_du = (torch.roll(height_2d, shifts=-1, dims=1) - torch.roll(height_2d, shifts=1, dims=1)) * (0.5 * float(w) / 256.0)
    dh_dv = (torch.roll(height_2d, shifts=1, dims=0) - torch.roll(height_2d, shifts=-1, dims=0)) * (0.5 * float(h) / 256.0)

    nx = -dh_du * strength
    ny = -dh_dv * strength
    nz = torch.ones_like(height_2d)
    n = normalize(torch.stack([nx, ny, nz], dim=-1))
    return (0.5 * n + 0.5).permute(2, 0, 1).contiguous().clamp(0.0, 1.0)


def _height_to_normal_map(height_2d: Tensor, strength: float) -> Texture2D:
    """Convert a periodic `(H, W)` heightfield into a `(3, H, W)` `[0, 1]` tangent-space `Texture2D`."""
    return Texture2D(_height_to_normal_rgb(height_2d, strength), trainable=False)


def _pack_texture_trio(
    albedo_3hw: Tensor,
    normal_3hw: Tensor,
    orm_3hw: Tensor,
    target_dev: torch.device,
) -> tuple[Texture2D, Texture2D, Texture2D]:
    """Upload `(albedo, normal, orm)` in a single packed transfer when targeting an accelerator."""
    if target_dev.type != albedo_3hw.device.type:
        packed = torch.stack([albedo_3hw, normal_3hw, orm_3hw], dim=0).contiguous().to(target_dev)
        return (
            Texture2D(packed[0], trainable=False),
            Texture2D(packed[1], trainable=False),
            Texture2D(packed[2], trainable=False),
        )
    return (
        Texture2D(albedo_3hw.contiguous(), trainable=False),
        Texture2D(normal_3hw.contiguous(), trainable=False),
        Texture2D(orm_3hw.contiguous(), trainable=False),
    )


class PBRTextures:
    """Procedural high-detail seamless `(albedo_map, normal_map, orm_map)` generators."""

    @staticmethod
    def _uv_grid_2d(size: int, device: torch.device) -> tuple[Tensor, Tensor]:
        # Row 0 is top (v ~ 1), Row size-1 is bottom (v ~ 0) matching sample2d convention
        xs = (torch.arange(size, dtype=torch.float32, device=device) + 0.5) / float(size)
        ys = 1.0 - (torch.arange(size, dtype=torch.float32, device=device) + 0.5) / float(size)
        gv, gu = torch.meshgrid(ys, xs, indexing="ij")
        return gu, gv

    @staticmethod
    def _try_generate_metal(
        kind: int,
        size: int,
        strength: float,
        base_color: tuple[float, float, float],
        dev: torch.device,
    ) -> tuple[Texture2D, Texture2D, Texture2D] | None:
        if not (_mk.METAL_ENABLED and dev.type == "mps" and torch.backends.mps.is_available()):
            return None
        lib = get_metal_pbr_library()
        s = int(size)
        albedo = torch.empty((3, s, s), dtype=torch.float32, device=dev)
        normal = torch.empty((3, s, s), dtype=torch.float32, device=dev)
        orm = torch.empty((3, s, s), dtype=torch.float32, device=dev)
        height = torch.empty((s, s), dtype=torch.float32, device=dev)
        gx = ((s + 15) // 16) * 16
        lib.gen_pbr_texture_pass1_msl(
            albedo,
            orm,
            height,
            [s, int(kind)],
            [float(base_color[0]), float(base_color[1]), float(base_color[2])],
            threads=(gx, gx),
            group_size=(16, 16),
        )
        lib.height_to_normal_msl(
            height,
            normal,
            s,
            float(strength),
            threads=(gx, gx),
            group_size=(16, 16),
        )
        return (
            Texture2D(albedo, trainable=False),
            Texture2D(normal, trainable=False),
            Texture2D(orm, trainable=False),
        )

    @classmethod
    def travertine_stone(
        cls,
        size: int = 512,
        device: torch.device | str | None = None,
    ) -> tuple[Texture2D, Texture2D, Texture2D]:
        """Warm Roman ashlar travertine stone courses with organic Perlin strata & Worley vugs."""
        target_dev = default_device(device)
        mtl_res = cls._try_generate_metal(0, size, 3.1, (1.0, 1.0, 1.0), target_dev)
        if mtl_res is not None:
            return mtl_res
        dev = torch.device("cpu")
        gu, gv = cls._uv_grid_2d(size, dev)

        # 4 horizontal courses, 2 running-bond blocks per course (seamless across u=0<->1 & v=0<->1)
        courses = 4
        blocks_x = 2
        cy_i = torch.floor(gv * float(courses)).to(torch.int64) % courses
        fy = torch.frac(gv * float(courses))
        stagger = (cy_i % 2).to(torch.float32) * 0.5
        u_stag = torch.frac(gu * float(blocks_x) + stagger)
        cx_i = torch.floor((gu + stagger / float(blocks_x)) * float(blocks_x)).to(torch.int64) % blocks_x

        # Per-block integer hashes -> unique (du, dv) quarry UV shift & warm limestone tint per block
        du_blk = _hash2d_float01(cx_i, cy_i, seed=101)
        dv_blk = _hash2d_float01(cx_i, cy_i, seed=203)
        block_var = (_hash2d_float01(cx_i, cy_i, seed=307) - 0.5) * 0.11

        gu_b = torch.remainder(gu + du_blk, 1.0)
        gv_b = torch.remainder(gv + dv_blk, 1.0)

        # Domain-warped organic sedimentary strata & 4-octave mineral limestone grain
        warp_u = _periodic_perlin_fbm(gu_b, gv_b, 3, 3, octaves=3, persistence=0.55, seed=11) - 0.5
        warp_v = _periodic_perlin_fbm(gu_b, gv_b, 3, 4, octaves=3, persistence=0.55, seed=23) - 0.5
        wu = gu_b + 0.055 * warp_u
        wv = gv_b + 0.032 * warp_v

        strata = _periodic_perlin_fbm(wu, wv, 2, 10, octaves=4, persistence=0.52, seed=37)
        fine = _periodic_perlin_fbm(gu_b + 0.02 * warp_u, gv_b + 0.02 * warp_v, 10, 10, octaves=4, persistence=0.50, seed=53)

        # Distance from mortar joints with subtle hand-dressed Roman chiselling -> beveled edge profile
        dist_x = torch.minimum(u_stag, 1.0 - u_stag)
        dist_y = torch.minimum(fy, 1.0 - fy) * (float(blocks_x) / float(courses))
        edge_d = torch.minimum(dist_x, dist_y) + 0.0028 * (fine - 0.5)
        mortar_w = 0.020
        bevel_w = 0.046
        stone_mask = ((edge_d - mortar_w) / (bevel_w - mortar_w)).clamp(0.0, 1.0)
        stone_mask = stone_mask * stone_mask * (3.0 - 2.0 * stone_mask)

        # Sparse, irregular lenticular travertine vugs clustered along softer sedimentary veins
        pore_zone = _periodic_perlin_fbm(wu, wv, 5, 7, octaves=3, persistence=0.52, seed=71)
        band_gate = ((0.62 - strata) / 0.30).clamp(0.0, 1.0)
        zone_gate = ((pore_zone - 0.43) / 0.27).clamp(0.0, 1.0) * (0.30 + 0.70 * band_gate)

        w_med = _periodic_worley_2d(wu + 0.022 * (fine - 0.5), wv + 0.010 * (strata - 0.5), 14, 38, jitter=0.88, seed=89)
        vug_med = ((0.29 - w_med) / 0.17).clamp(0.0, 1.0)
        vug_med = vug_med * vug_med

        w_fine = _periodic_worley_2d(wu + 0.012 * (strata - 0.5), wv, 26, 62, jitter=0.90, seed=113)
        p_fine = _periodic_perlin_2d(gu_b, gv_b, 28, 56, seed=131)
        vug_fine = ((0.25 - w_fine) / 0.14).clamp(0.0, 1.0) * ((p_fine - 0.42) / 0.30).clamp(0.0, 1.0)

        pores = ((0.75 * vug_med + 0.45 * vug_fine) * zone_gate).clamp(0.0, 1.0) * stone_mask
        strata_vein = (1.0 - torch.abs(2.0 * strata - 1.0).clamp(min=1e-4) ** 0.65) * 0.18

        height = stone_mask * (0.86 + 0.085 * strata + 0.055 * fine) - 0.14 * pores
        normal_3hw = _height_to_normal_rgb(height, strength=3.1)

        stone_col_a = torch.tensor([0.85, 0.77, 0.64], dtype=torch.float32, device=dev)
        stone_col_b = torch.tensor([0.68, 0.58, 0.46], dtype=torch.float32, device=dev)
        mortar_col = torch.tensor([0.43, 0.39, 0.34], dtype=torch.float32, device=dev)

        t_str = (0.56 * strata + 0.36 * fine - strata_vein + block_var).clamp(0.0, 1.0).unsqueeze(-1)
        stone_rgb = stone_col_b + (stone_col_a - stone_col_b) * t_str
        stone_rgb = stone_rgb * (1.0 - 0.16 * pores.unsqueeze(-1))
        albedo_rgb = mortar_col + (stone_rgb - mortar_col) * stone_mask.unsqueeze(-1)
        albedo_3hw = albedo_rgb.permute(2, 0, 1).contiguous().clamp(0.0, 1.0)

        ao = (0.48 + 0.50 * stone_mask - 0.22 * pores).clamp(0.22, 1.0)
        rough = (0.90 - 0.24 * stone_mask + 0.11 * pores + 0.06 * (1.0 - strata)).clamp(0.45, 0.96)
        metal = torch.zeros_like(ao)
        orm_3hw = torch.stack([ao, rough, metal], dim=0).contiguous()
        return _pack_texture_trio(albedo_3hw, normal_3hw, orm_3hw, target_dev)

    @classmethod
    def veined_marble(
        cls,
        size: int = 512,
        device: torch.device | str | None = None,
    ) -> tuple[Texture2D, Texture2D, Texture2D]:
        """Polished Carrara ivory/slate-gold veined courtyard marble with per-slab organic Perlin veins."""
        target_dev = default_device(device)
        mtl_res = cls._try_generate_metal(1, size, 2.2, (1.0, 1.0, 1.0), target_dev)
        if mtl_res is not None:
            return mtl_res
        dev = torch.device("cpu")
        gu, gv = cls._uv_grid_2d(size, dev)

        # 2x2 large courtyard slabs with fine chamfered grout seams & per-slab quarry UV shift
        sx_i = torch.floor(gu * 2.0).to(torch.int64) % 2
        sy_i = torch.floor(gv * 2.0).to(torch.int64) % 2
        tu = torch.frac(gu * 2.0)
        tv = torch.frac(gv * 2.0)
        d_seam = torch.minimum(torch.minimum(tu, 1.0 - tu), torch.minimum(tv, 1.0 - tv))
        slab_mask = ((d_seam - 0.008) / 0.016).clamp(0.0, 1.0)
        slab_mask = slab_mask * slab_mask * (3.0 - 2.0 * slab_mask)

        du_s = _hash2d_float01(sx_i, sy_i, seed=503)
        dv_s = _hash2d_float01(sx_i, sy_i, seed=607)
        slab_tint = (_hash2d_float01(sx_i, sy_i, seed=709) - 0.5) * 0.04
        gu_s = torch.remainder(gu + du_s, 1.0)
        gv_s = torch.remainder(gv + dv_s, 1.0)

        # Domain-warped multi-octave periodic Perlin turbulence for natural branching Carrara veins
        warp_u = _periodic_perlin_fbm(gu_s, gv_s, 2, 2, octaves=4, persistence=0.55, seed=17) - 0.5
        warp_v = _periodic_perlin_fbm(gu_s, gv_s, 3, 2, octaves=4, persistence=0.55, seed=29) - 0.5
        wu = gu_s + 0.14 * warp_u
        wv = gv_s + 0.14 * warp_v

        turb_main = _periodic_perlin_fbm(wu, wv, 3, 2, octaves=4, persistence=0.54, seed=43)
        phase_main = (gu_s * 2.0 + gv_s * 1.0) + 1.45 * (turb_main - 0.5)
        vein_slate = ((1.0 - torch.abs(torch.sin(math.pi * phase_main)).clamp(min=1e-4) ** 0.42).clamp(0.0, 1.0) ** 2.6) * slab_mask

        turb_sec = _periodic_perlin_fbm(wu + 0.06 * warp_v, wv - 0.06 * warp_u, 6, 4, octaves=3, persistence=0.5, seed=67)
        phase_sec = (gu_s * 3.0 - gv_s * 2.0) + 1.25 * (turb_sec - 0.5)
        vein_wisp = ((1.0 - torch.abs(torch.sin(math.pi * phase_sec)).clamp(min=1e-4) ** 0.48).clamp(0.0, 1.0) ** 2.2) * 0.28 * slab_mask

        turb_gold = _periodic_perlin_fbm(wu - 0.05 * warp_u, wv + 0.08 * warp_v, 4, 3, octaves=4, persistence=0.52, seed=83)
        phase_gold = (gu_s * 2.0 - gv_s * 1.0) + 1.35 * (turb_gold - 0.5)
        vein_gold = ((1.0 - torch.abs(torch.sin(math.pi * phase_gold)).clamp(min=1e-4) ** 0.26).clamp(0.0, 1.0) ** 4.0) * slab_mask

        cloud = _periodic_perlin_fbm(gu_s, gv_s, 4, 4, octaves=3, persistence=0.5, seed=97)
        height = slab_mask * (1.0 - 0.038 * vein_slate - 0.022 * vein_gold + 0.012 * cloud)
        normal_3hw = _height_to_normal_rgb(height, strength=2.2)

        ivory_a = torch.tensor([0.94, 0.92, 0.88], dtype=torch.float32, device=dev)
        ivory_b = torch.tensor([0.87, 0.85, 0.81], dtype=torch.float32, device=dev)
        slate_col = torch.tensor([0.46, 0.48, 0.52], dtype=torch.float32, device=dev)
        gold_col = torch.tensor([0.78, 0.64, 0.36], dtype=torch.float32, device=dev)
        grout_col = torch.tensor([0.36, 0.35, 0.33], dtype=torch.float32, device=dev)

        c_t = (cloud + slab_tint).clamp(0.0, 1.0).unsqueeze(-1)
        base_rgb = ivory_b + (ivory_a - ivory_b) * c_t
        slate_w = (0.58 * vein_slate + vein_wisp).clamp(0.0, 0.65).unsqueeze(-1)
        base_rgb = base_rgb * (1.0 - slate_w) + slate_col * slate_w
        gold_w = (0.55 * vein_gold).unsqueeze(-1)
        base_rgb = base_rgb * (1.0 - gold_w) + gold_col * gold_w
        albedo_rgb = grout_col + (base_rgb - grout_col) * slab_mask.unsqueeze(-1)
        albedo_3hw = albedo_rgb.permute(2, 0, 1).contiguous().clamp(0.0, 1.0)

        ao = (0.58 + 0.41 * slab_mask).clamp(0.4, 1.0)
        rough_slab = 0.075 + 0.02 * cloud + 0.20 * vein_slate + 0.15 * vein_gold
        rough = (0.62 + (rough_slab - 0.62) * slab_mask).clamp(0.05, 0.85)
        metal = (0.25 * vein_gold * slab_mask).clamp(0.0, 1.0)
        orm_3hw = torch.stack([ao, rough, metal], dim=0).contiguous()
        return _pack_texture_trio(albedo_3hw, normal_3hw, orm_3hw, target_dev)

    @classmethod
    def brushed_metal(
        cls,
        size: int = 512,
        base_color: tuple[float, float, float] = (1.0, 0.76, 0.32),
        device: torch.device | str | None = None,
    ) -> tuple[Texture2D, Texture2D, Texture2D]:
        """Anisotropic Perlin `(Pu=4, Pv=96)` brushed-metal hairlines + metallic=1.0 ORM."""
        target_dev = default_device(device)
        mtl_res = cls._try_generate_metal(2, size, 1.65, base_color, target_dev)
        if mtl_res is not None:
            return mtl_res
        dev = torch.device("cpu")
        gu, gv = cls._uv_grid_2d(size, dev)

        # True anisotropic periodic Perlin hairlines (low-freq streaks along U, fine grooves across V)
        grooves = _periodic_perlin_fbm(gu, gv, 4, 96, octaves=3, persistence=0.52, seed=149)
        patina = _periodic_perlin_fbm(gu, gv, 4, 4, octaves=3, persistence=0.50, seed=173)

        height = 0.82 * grooves + 0.18 * patina
        normal_3hw = _height_to_normal_rgb(height, strength=1.65)

        bc = torch.tensor(base_color, dtype=torch.float32, device=dev).view(1, 1, 3)
        mod = (0.94 + 0.09 * grooves + 0.04 * (patina - 0.5)).unsqueeze(-1)
        albedo_3hw = (bc * mod).clamp(0.0, 1.0).permute(2, 0, 1).contiguous()

        ao = (0.95 + 0.05 * grooves).clamp(0.88, 1.0)
        rough = (0.18 + 0.08 * (1.0 - grooves) + 0.04 * patina).clamp(0.08, 0.45)
        metal = torch.ones_like(ao)
        orm_3hw = torch.stack([ao, rough, metal], dim=0).contiguous()
        return _pack_texture_trio(albedo_3hw, normal_3hw, orm_3hw, target_dev)

    @classmethod
    def woven_fabric(
        cls,
        size: int = 256,
        base_color: tuple[float, float, float] = (0.68, 0.09, 0.12),
        device: torch.device | str | None = None,
    ) -> tuple[Texture2D, Texture2D, Texture2D]:
        """Cross-hatch silk/linen weave normal + organic Perlin cloth sheen for atrium banners."""
        target_dev = default_device(device)
        mtl_res = cls._try_generate_metal(3, size, 2.4, base_color, target_dev)
        if mtl_res is not None:
            return mtl_res
        dev = torch.device("cpu")
        gu, gv = cls._uv_grid_2d(size, dev)

        threads = 24.0
        tu = gu * threads
        tv = gv * threads
        iu = torch.floor(tu)
        iv = torch.floor(tv)
        fu = torch.frac(tu)
        fv = torch.frac(tv)

        warp_over = ((iu + iv) % 2.0 == 0.0).to(torch.float32)
        prof_u = torch.sin(fu * math.pi).clamp(min=0.0) ** 0.65
        prof_v = torch.sin(fv * math.pi).clamp(min=0.0) ** 0.65

        thread_h = warp_over * (prof_u * (0.75 + 0.25 * prof_v)) + (1.0 - warp_over) * (prof_v * (0.75 + 0.25 * prof_u))
        macro = _periodic_perlin_fbm(gu, gv, 3, 4, octaves=3, persistence=0.52, seed=197)

        height = 0.85 * thread_h + 0.15 * macro
        normal_3hw = _height_to_normal_rgb(height, strength=2.4)

        bc = torch.tensor(base_color, dtype=torch.float32, device=dev).view(1, 1, 3)
        shade = (0.84 + 0.22 * thread_h + 0.08 * (macro - 0.5)).unsqueeze(-1)
        sheen_shift = (warp_over - 0.5).unsqueeze(-1) * 0.04
        albedo_3hw = (bc * (shade + sheen_shift)).clamp(0.0, 1.0).permute(2, 0, 1).contiguous()

        ao = (0.76 + 0.24 * thread_h).clamp(0.65, 1.0)
        rough = (0.74 - 0.16 * thread_h + 0.05 * macro).clamp(0.45, 0.90)
        metal = torch.zeros_like(ao)
        orm_3hw = torch.stack([ao, rough, metal], dim=0).contiguous()
        return _pack_texture_trio(albedo_3hw, normal_3hw, orm_3hw, target_dev)


# ---------------------------------------------------------------------------
# 3. Equirectangular Split-Sum Image-Based Lighting (`EnvironmentIBL`)
# ---------------------------------------------------------------------------


def sample_equirect(tex_3hw: Tensor, dirs: Tensor) -> Tensor:
    """Seam-free equirectangular lookup: `u = atan2(d.z, d.x)/(2*pi) + 0.5`, `v = acos(d.y)/pi`."""
    orig_shape = dirs.shape[:-1]
    d = normalize(dirs.reshape(-1, 3))
    c, h_e, w_e = int(tex_3hw.shape[0]), int(tex_3hw.shape[1]), int(tex_3hw.shape[2])

    u = torch.atan2(d[:, 2], d[:, 0]) * (1.0 / (2.0 * math.pi)) + 0.5
    v = torch.acos(d[:, 1].clamp(-1.0 + 1e-7, 1.0 - 1e-7)) * (1.0 / math.pi)

    fx = u * float(w_e) - 0.5
    fy = v * float(h_e) - 0.5
    x0_f = torch.floor(fx)
    y0_f = torch.floor(fy)
    tx = (fx - x0_f).unsqueeze(-1)
    ty = (fy - y0_f).unsqueeze(-1)

    x0 = torch.remainder(x0_f.to(torch.int64), w_e)
    x1 = torch.remainder(x0 + 1, w_e)
    y0 = y0_f.to(torch.int64).clamp(0, h_e - 1)
    y1 = (y0_f.to(torch.int64) + 1).clamp(0, h_e - 1)

    flat = tex_3hw.reshape(c, h_e * w_e).transpose(0, 1)  # (H*W, C)
    c00 = flat[y0 * w_e + x0]
    c10 = flat[y0 * w_e + x1]
    c01 = flat[y1 * w_e + x0]
    c11 = flat[y1 * w_e + x1]

    top = c00 * (1.0 - tx) + c10 * tx
    bot = c01 * (1.0 - tx) + c11 * tx
    out = top * (1.0 - ty) + bot * ty
    return out.reshape(*orig_shape, c)


def _van_der_corput_radical_inverse(bits_in: Tensor) -> Tensor:
    bits = bits_in.to(torch.int64)
    bits = ((bits << 16) | (bits >> 16)) & 0xFFFFFFFF
    bits = (((bits & 0x55555555) << 1) | ((bits & 0xAAAAAAAA) >> 1)) & 0xFFFFFFFF
    bits = (((bits & 0x33333333) << 2) | ((bits & 0xCCCCCCCC) >> 2)) & 0xFFFFFFFF
    bits = (((bits & 0x0F0F0F0F) << 4) | ((bits & 0xF0F0F0F0) >> 4)) & 0xFFFFFFFF
    bits = (((bits & 0x00FF00FF) << 8) | ((bits & 0xFF00FF00) >> 8)) & 0xFFFFFFFF
    return bits.to(torch.float32) * 2.3283064365386963e-10


def _hammersley_2d(num_samples: int, device: torch.device) -> Tensor:
    idx = torch.arange(num_samples, dtype=torch.int64, device=device)
    u1 = (idx.to(torch.float32) + 0.5) / float(num_samples)
    u2 = _van_der_corput_radical_inverse(idx)
    return torch.stack([u1, u2], dim=-1)  # (K, 2)


@lru_cache(maxsize=2)
def _cached_brdf_lut_cpu(lut_size: int = 128, num_samples: int = 128) -> Tensor:
    """Compute height-correlated Smith GGX Split-Sum BRDF LUT `(2, S, S)` on `[0, 1]^2` texel centers."""
    cpu = torch.device("cpu")
    eval_size = min(lut_size, 64)
    xs = (torch.arange(eval_size, dtype=torch.float32, device=cpu) + 0.5) / float(eval_size)  # NdotV in (0, 1)
    ys = (torch.arange(eval_size, dtype=torch.float32, device=cpu) + 0.5) / float(eval_size)  # roughness in (0, 1)
    g_rough, g_ndotv = torch.meshgrid(ys, xs, indexing="ij")

    xi = _hammersley_2d(num_samples, cpu)
    u1 = xi[:, 0].view(1, 1, -1)
    u2 = xi[:, 1].view(1, 1, -1)

    a = (g_rough.clamp(min=0.04) ** 2).unsqueeze(-1)
    a2 = a * a
    phi = (2.0 * math.pi) * u1
    cos_theta = torch.sqrt(((1.0 - u2) / (1.0 + (a2 - 1.0) * u2).clamp(min=1e-7)).clamp(0.0, 1.0))
    sin_theta = torch.sqrt((1.0 - cos_theta * cos_theta).clamp(0.0, 1.0))

    hx = torch.cos(phi) * sin_theta
    hz = cos_theta

    vx = torch.sqrt((1.0 - g_ndotv * g_ndotv).clamp(0.0, 1.0)).unsqueeze(-1)
    vz = g_ndotv.unsqueeze(-1)
    vdoth = (vx * hx + vz * hz).clamp(0.0, 1.0)
    lz = 2.0 * vdoth * hz - vz

    ndotl = lz.clamp(min=0.0)
    ndoth = hz.clamp(min=1e-5)
    ndotv_3 = g_ndotv.unsqueeze(-1)

    # Height-correlated Smith GGX masking-shadowing G2 (conserves energy without A/(A+B) renormalization)
    term_v = ndotl * torch.sqrt(a2 + (1.0 - a2) * (ndotv_3 * ndotv_3))
    term_l = ndotv_3 * torch.sqrt(a2 + (1.0 - a2) * (ndotl * ndotl))
    hit = (lz > 0.0).to(torch.float32)
    g_vis = hit * (2.0 * ndotl * vdoth) / ((term_v + term_l) * ndoth).clamp(min=1e-6)
    fc = (1.0 - vdoth).clamp(0.0, 1.0) ** 5

    scale_a = ((1.0 - fc) * g_vis).mean(dim=-1).clamp(0.0, 1.0)
    bias_b = torch.minimum((fc * g_vis).mean(dim=-1).clamp(0.0, 1.0), 1.0 - scale_a)
    lut = torch.stack([scale_a, bias_b], dim=0)
    if eval_size != lut_size:
        lut = F.interpolate(lut.unsqueeze(0), size=(lut_size, lut_size), mode="bilinear", align_corners=False).squeeze(0)
    return lut.contiguous()


def _equirect_dirs_grid(height: int, width: int, device: torch.device) -> tuple[Tensor, Tensor]:
    """Return `(dirs (H, W, 3), sin_theta (H, W))` matching `u = atan2(z,x)/(2pi)+0.5, v = acos(y)/pi`."""
    u = (torch.arange(width, dtype=torch.float32, device=device) + 0.5) / float(width)
    v = (torch.arange(height, dtype=torch.float32, device=device) + 0.5) / float(height)
    gv, gu = torch.meshgrid(v, u, indexing="ij")
    phi = (gu - 0.5) * (2.0 * math.pi)
    theta = gv * math.pi
    sin_t = torch.sin(theta)
    cos_t = torch.cos(theta)
    dirs = torch.stack([sin_t * torch.cos(phi), cos_t, sin_t * torch.sin(phi)], dim=-1)
    return dirs, sin_t


@lru_cache(maxsize=2)
def _cached_ibl_tables_cpu(n_samples: int = 20) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Precompute static spherical quadrature & Hammersley GGX sample grids on CPU."""
    dev = torch.device("cpu")
    dirs_env, _ = _equirect_dirs_grid(128, 256, dev)

    irr_dirs, irr_sin = _equirect_dirs_grid(32, 64, dev)
    d_omega = (2.0 * math.pi / 64.0) * (math.pi / 32.0) * irr_sin.reshape(1, -1)
    cos_mat = (irr_dirs.reshape(-1, 3) @ irr_dirs.reshape(-1, 3).transpose(0, 1)).clamp(min=0.0) * (d_omega / math.pi)

    pref_dirs = irr_dirs.reshape(-1, 3)  # (2048, 3)
    up_ref = torch.where(
        pref_dirs[:, 1:2].abs() < 0.99,
        torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=dev),
        torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=dev),
    )
    tang_x = normalize(torch.linalg.cross(up_ref, pref_dirs))
    tang_y = torch.linalg.cross(pref_dirs, tang_x)

    xi = _hammersley_2d(n_samples, dev)
    u1 = xi[:, 0].view(1, 1, n_samples)
    u2 = xi[:, 1].view(1, 1, n_samples)
    phi_s = (2.0 * math.pi) * u1

    r_vals = torch.tensor([0.25, 0.50, 0.75, 1.00], dtype=torch.float32, device=dev).view(4, 1, 1)
    a2 = (r_vals * r_vals) ** 2
    cos_t = torch.sqrt(((1.0 - u2) / (1.0 + (a2 - 1.0) * u2).clamp(min=1e-7)).clamp(0.0, 1.0))
    sin_t = torch.sqrt((1.0 - cos_t * cos_t).clamp(0.0, 1.0))
    hx = (torch.cos(phi_s) * sin_t).unsqueeze(-1)
    hy = (torch.sin(phi_s) * sin_t).unsqueeze(-1)
    hz = cos_t.unsqueeze(-1)

    n_exp = pref_dirs.view(1, 2048, 1, 3)
    h_world = normalize(hx * tang_x.view(1, 2048, 1, 3) + hy * tang_y.view(1, 2048, 1, 3) + hz * n_exp)
    vdoth = (n_exp * h_world).sum(dim=-1, keepdim=True).clamp(min=0.0)
    l_world = normalize(2.0 * vdoth * h_world - n_exp)
    ndotl = (n_exp * l_world).sum(dim=-1, keepdim=True).clamp(min=0.0)

    u = torch.atan2(l_world[..., 2], l_world[..., 0]) * (1.0 / (2.0 * math.pi)) + 0.5
    u = u - torch.floor(u)
    v = torch.acos(l_world[..., 1].clamp(-1.0, 1.0)) * (1.0 / math.pi)
    grid = torch.stack([u * 2.0 - 1.0, v * 2.0 - 1.0], dim=-1).contiguous()  # (4, 2048, S, 2)
    w_norm = (ndotl.squeeze(-1).unsqueeze(1) / ndotl.sum(dim=2, keepdim=True).clamp(min=1e-6).permute(0, 3, 1, 2)).contiguous()
    return dirs_env.contiguous(), cos_mat.contiguous(), grid, w_norm


class EnvironmentIBL(nn.Module):
    """Split-Sum Image-Based Lighting container with equirectangular HDR sky, irradiance, prefiltered mips & BRDF LUT."""

    def __init__(
        self,
        env_map: Tensor,
        irradiance_map: Tensor | None = None,
        prefiltered_mips: Tensor | None = None,
        brdf_lut: Tensor | None = None,
        sun_dir: tuple[float, float, float] | Tensor | None = None,
        sun_color: tuple[float, float, float] = (4.2, 3.7, 3.0),
    ) -> None:
        super().__init__()
        target_dev = env_map.device
        env_f32 = env_map.to(torch.float32).contiguous()
        if irradiance_map is None or prefiltered_mips is None or brdf_lut is None:
            needs_grad_env = torch.is_grad_enabled() and env_f32.requires_grad
            build_dev = target_dev if needs_grad_env else torch.device("cpu")
            env_build = env_f32 if build_dev == target_dev else env_f32.detach().to(build_dev)
            _, cos_mat_cpu, grid_cpu, w_norm_cpu = _cached_ibl_tables_cpu(16)
            cos_mat = cos_mat_cpu.to(build_dev)
            grid = grid_cpu.to(build_dev)
            w_norm = w_norm_cpu.to(build_dev)

            ibl_src = F.interpolate(
                env_build.clamp(max=8.0).unsqueeze(0), size=(64, 128), mode="bilinear", align_corners=False
            ).squeeze(0)
            ibl_32 = F.avg_pool2d(ibl_src.unsqueeze(0), kernel_size=2, stride=2).squeeze(0)
            if irradiance_map is None:
                irr_flat = cos_mat @ ibl_32.permute(1, 2, 0).reshape(-1, 3)
                irradiance_map = irr_flat.reshape(32, 64, 3).permute(2, 0, 1).contiguous().to(target_dev)
            if prefiltered_mips is None:
                ibl_blurred = F.avg_pool2d(
                    F.pad(ibl_src.unsqueeze(0), (1, 1, 1, 1), mode="replicate"),
                    kernel_size=3,
                    stride=1,
                )
                src_batch = torch.cat([ibl_src.unsqueeze(0), ibl_blurred.expand(3, -1, -1, -1)], dim=0)
                sampled = F.grid_sample(src_batch, grid, mode="bilinear", padding_mode="border", align_corners=False)
                mips_32 = (sampled * w_norm).sum(dim=-1).reshape(4, 3, 32, 64)
                mips_pad = torch.cat([mips_32[..., -1:], mips_32, mips_32[..., :1]], dim=-1)
                mips_up = F.interpolate(mips_pad, size=(64, 132), mode="bilinear", align_corners=False)[..., 2:-2]
                prefiltered_mips = torch.cat([ibl_src.unsqueeze(0), mips_up], dim=0).contiguous().to(target_dev)
            if brdf_lut is None:
                brdf_lut = _cached_brdf_lut_cpu(128, 128).to(target_dev)

        self.register_buffer("env_map", env_f32)
        self.register_buffer("irradiance_map", irradiance_map.to(device=target_dev, dtype=torch.float32).contiguous())
        self.register_buffer("prefiltered_mips", prefiltered_mips.to(device=target_dev, dtype=torch.float32).contiguous())
        self.register_buffer("brdf_lut", brdf_lut.to(device=target_dev, dtype=torch.float32).contiguous())
        if isinstance(sun_dir, Tensor) and sun_dir.requires_grad:
            s_dir = normalize(sun_dir.to(device=target_dev, dtype=torch.float32))
        elif isinstance(sun_dir, Tensor):
            s_dir = normalize(sun_dir.detach().to(device="cpu", dtype=torch.float32)).to(target_dev)
        else:
            s_dir = normalize(
                torch.as_tensor(sun_dir if sun_dir is not None else (0.42, 0.76, 0.50), dtype=torch.float32)
            ).to(target_dev)
        self.register_buffer("sun_dir", s_dir)
        self.sun_color = sun_color

    @classmethod
    def from_equirect(
        cls,
        env_map: Tensor,
        sun_dir: tuple[float, float, float] | Tensor | None = None,
        sun_color: tuple[float, float, float] = (4.2, 3.7, 3.0),
    ) -> EnvironmentIBL:
        """Build a complete Split-Sum `EnvironmentIBL` from any `(3, H, W)` equirectangular HDR tensor."""
        return cls(env_map=env_map, sun_dir=sun_dir, sun_color=sun_color)

    @property
    def num_prefiltered_mips(self) -> int:
        return int(self.prefiltered_mips.shape[0])

    def sample_sky(self, dirs: Tensor) -> Tensor:
        return sample_equirect(self.env_map, dirs)

    def sample_irradiance(self, normals: Tensor) -> Tensor:
        return sample_equirect(self.irradiance_map, normals)

    def sample_prefiltered(self, refl_dirs: Tensor, roughness: Tensor) -> Tensor:
        mips = self.prefiltered_mips  # (M, 3, H_e, W_e)
        num_mips, c, h_e, w_e = int(mips.shape[0]), int(mips.shape[1]), int(mips.shape[2]), int(mips.shape[3])
        lod = (roughness.clamp(0.0, 1.0) * float(max(num_mips - 1, 0))).reshape(-1)
        lo_idx = torch.floor(lod).to(torch.int64).clamp(0, num_mips - 1)
        hi_idx = (lo_idx + 1).clamp(0, num_mips - 1)
        frac = (lod - lo_idx.to(torch.float32)).unsqueeze(-1)

        # Evaluate equirectangular coordinates once and gather only the 2 bounding mips (lo_idx, hi_idx)
        d = normalize(refl_dirs.reshape(-1, 3))
        u = torch.atan2(d[:, 2], d[:, 0]) * (1.0 / (2.0 * math.pi)) + 0.5
        v = torch.acos(d[:, 1].clamp(-1.0 + 1e-7, 1.0 - 1e-7)) * (1.0 / math.pi)
        fx = u * float(w_e) - 0.5
        fy = v * float(h_e) - 0.5
        x0_f = torch.floor(fx)
        y0_f = torch.floor(fy)
        tx = (fx - x0_f).unsqueeze(-1)
        ty = (fy - y0_f).unsqueeze(-1)

        x0 = torch.remainder(x0_f.to(torch.int64), w_e)
        x1 = torch.remainder(x0 + 1, w_e)
        y0 = y0_f.to(torch.int64).clamp(0, h_e - 1)
        y1 = (y0_f.to(torch.int64) + 1).clamp(0, h_e - 1)

        hw = h_e * w_e
        r00 = y0 * w_e + x0
        r10 = y0 * w_e + x1
        r01 = y1 * w_e + x0
        r11 = y1 * w_e + x1

        # (M, H*W, 3) -> 1D gather over M * H * W
        flat = mips.permute(0, 2, 3, 1).reshape(num_mips * hw, c)

        def _gather_mip(m_idx: Tensor) -> Tensor:
            base = m_idx * hw
            c00 = flat[base + r00]
            c10 = flat[base + r10]
            c01 = flat[base + r01]
            c11 = flat[base + r11]
            return (c00 * (1.0 - tx) + c10 * tx) * (1.0 - ty) + (c01 * (1.0 - tx) + c11 * tx) * ty

        c_lo = _gather_mip(lo_idx)
        c_hi = _gather_mip(hi_idx)
        out = c_lo * (1.0 - frac) + c_hi * frac
        return out.reshape(*refl_dirs.shape[:-1], c)

    def sample_brdf(self, ndotv: Tensor, roughness: Tensor) -> Tensor:
        orig_shape = ndotv.shape
        lut = self.brdf_lut
        h_l, w_l = int(lut.shape[1]), int(lut.shape[2])
        fx = (ndotv.reshape(-1).clamp(0.0, 1.0) * float(w_l) - 0.5).clamp(0.0, float(w_l - 1))
        fy = (roughness.reshape(-1).clamp(0.0, 1.0) * float(h_l) - 0.5).clamp(0.0, float(h_l - 1))

        x0_f = torch.floor(fx)
        y0_f = torch.floor(fy)
        tx = (fx - x0_f).unsqueeze(-1)
        ty = (fy - y0_f).unsqueeze(-1)

        x0 = x0_f.to(torch.int64).clamp(0, w_l - 1)
        x1 = (x0 + 1).clamp(0, w_l - 1)
        y0 = y0_f.to(torch.int64).clamp(0, h_l - 1)
        y1 = (y0 + 1).clamp(0, h_l - 1)

        flat = lut.reshape(2, h_l * w_l).transpose(0, 1)
        c00 = flat[y0 * w_l + x0]
        c10 = flat[y0 * w_l + x1]
        c01 = flat[y1 * w_l + x0]
        c11 = flat[y1 * w_l + x1]
        out = (c00 * (1.0 - tx) + c10 * tx) * (1.0 - ty) + (c01 * (1.0 - tx) + c11 * tx) * ty
        return out.reshape(*orig_shape, 2)

    @classmethod
    def sunlit_sky(
        cls,
        sun_dir: tuple[float, float, float] | Tensor = (0.42, 0.76, 0.50),
        sun_color: tuple[float, float, float] = (14.0, 12.2, 9.8),
        sun_angular_deg: float = 1.8,
        sky_zenith: tuple[float, float, float] = (0.10, 0.24, 0.62),
        sky_horizon: tuple[float, float, float] = (0.55, 0.68, 0.88),
        ground_bounce: tuple[float, float, float] = (0.18, 0.15, 0.12),
        device: torch.device | str | None = None,
    ) -> EnvironmentIBL:
        """Build procedural HDR sunlit sky `(3, 128, 256)` + Split-Sum IBL pyramid in `< 30 ms`."""
        target_dev = sun_dir.device if isinstance(sun_dir, Tensor) and device is None else default_device(device)
        # Pre-convolve small IBL maps on CPU ATen SIMD to avoid ~110 one-off MPSGraph shape compilations,
        # unless `sun_dir` carries autograd gradients on an accelerator.
        needs_grad_dev = isinstance(sun_dir, Tensor) and torch.is_grad_enabled() and sun_dir.requires_grad
        build_dev = target_dev if needs_grad_dev else torch.device("cpu")

        if isinstance(sun_dir, Tensor) and not needs_grad_dev:
            s_dir = normalize(sun_dir.detach().to(device=build_dev, dtype=torch.float32))
        else:
            s_dir = normalize(torch.as_tensor(sun_dir, dtype=torch.float32, device=build_dev))
        s_col = torch.tensor(sun_color, dtype=torch.float32, device=build_dev)
        z_col = torch.tensor(sky_zenith, dtype=torch.float32, device=build_dev)
        h_col = torch.tensor(sky_horizon, dtype=torch.float32, device=build_dev)
        g_col = torch.tensor(ground_bounce, dtype=torch.float32, device=build_dev)

        # 1. Generate HDR Equirectangular env_map (3, 128, 256)
        dirs_cpu, cos_mat_cpu, grid_cpu, w_norm_cpu = _cached_ibl_tables_cpu(16)
        dirs = dirs_cpu.to(build_dev)
        cos_mat = cos_mat_cpu.to(build_dev)
        grid = grid_cpu.to(build_dev)
        w_norm = w_norm_cpu.to(build_dev)
        dy = dirs[..., 1:2]

        up_w = dy.clamp(0.0, 1.0) ** 0.55
        sky_rgb = z_col * up_w + h_col * (1.0 - up_w)

        sun_dot = (dirs * s_dir).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
        cos_disk = math.cos(math.radians(max(sun_angular_deg, 0.2) * 0.5))
        disk_edge = max(1.0 - cos_disk, 1e-5)
        disk = ((sun_dot - (cos_disk - 1.5 * disk_edge)) / (2.0 * disk_edge)).clamp(0.0, 1.0)
        disk = disk * disk * (3.0 - 2.0 * disk)
        mie_glow = (sun_dot.clamp(min=0.0) ** 24.0) * 0.35 + (sun_dot.clamp(min=0.0) ** 4.0) * 0.06

        upper_rgb = sky_rgb + s_col * (disk + mie_glow * 0.15)
        down_w = (-dy).clamp(0.0, 1.0) ** 0.45
        lower_rgb = h_col * 0.45 * (1.0 - down_w) + g_col * down_w
        smooth_h = ((dy + 0.04) / 0.08).clamp(0.0, 1.0)
        env_hwc = lower_rgb * (1.0 - smooth_h) + upper_rgb * smooth_h
        env_map = env_hwc.permute(2, 0, 1).contiguous()  # (3, 128, 256)

        # Clamped indirect source map so direct sun (handled analytically with shadows) doesn't cause IBL fireflies
        ibl_src = F.avg_pool2d(env_map.clamp(max=4.0).unsqueeze(0), kernel_size=2, stride=2).squeeze(0)  # (3, 64, 128)
        ibl_32 = F.avg_pool2d(ibl_src.unsqueeze(0), kernel_size=2, stride=2).squeeze(0)  # (3, 32, 64)

        # 2. Exact Quadrature Diffuse Irradiance Map (3, 32, 64)
        irradiance_flat = cos_mat @ ibl_32.permute(1, 2, 0).reshape(-1, 3)
        irradiance_map = irradiance_flat.reshape(32, 64, 3).permute(2, 0, 1).contiguous()

        # 3. Batched Split-Sum GGX Prefiltered Specular Mip Chain (5, 3, 64, 128) for roughness [0, 0.25, 0.5, 0.75, 1.0]
        ibl_blurred = F.avg_pool2d(
            F.pad(ibl_src.unsqueeze(0), (1, 1, 1, 1), mode="replicate"),
            kernel_size=3,
            stride=1,
        )
        src_batch = torch.cat([ibl_src.unsqueeze(0), ibl_blurred.expand(3, -1, -1, -1)], dim=0)  # (4, 3, 64, 128)
        sampled = F.grid_sample(src_batch, grid, mode="bilinear", padding_mode="border", align_corners=False)
        mips_32 = (sampled * w_norm).sum(dim=-1).reshape(4, 3, 32, 64)
        mips_pad = torch.cat([mips_32[..., -1:], mips_32, mips_32[..., :1]], dim=-1)
        mips_up = F.interpolate(mips_pad, size=(64, 132), mode="bilinear", align_corners=False)[..., 2:-2]
        prefiltered_mips = torch.cat([ibl_src.unsqueeze(0), mips_up], dim=0).contiguous()  # (5, 3, 64, 128)

        brdf_lut = _cached_brdf_lut_cpu(128, 128)
        if target_dev != build_dev:
            # Single packed host-to-device upload avoids 5 separate MTLBuffer sync roundtrips
            n0 = env_map.numel()
            n1 = irradiance_map.numel()
            n2 = prefiltered_mips.numel()
            n3 = brdf_lut.numel()
            packed = torch.cat(
                [env_map.reshape(-1), irradiance_map.reshape(-1), prefiltered_mips.reshape(-1), brdf_lut.reshape(-1), s_dir.reshape(-1)],
                dim=0,
            ).to(target_dev)
            o0, o1, o2, o3 = n0, n0 + n1, n0 + n1 + n2, n0 + n1 + n2 + n3
            return cls(
                env_map=packed[:o0].reshape_as(env_map),
                irradiance_map=packed[o0:o1].reshape_as(irradiance_map),
                prefiltered_mips=packed[o1:o2].reshape_as(prefiltered_mips),
                brdf_lut=packed[o2:o3].reshape_as(brdf_lut),
                sun_dir=packed[o3:].reshape_as(s_dir),
                sun_color=sun_color,
            )
        return cls(
            env_map=env_map,
            irradiance_map=irradiance_map,
            prefiltered_mips=prefiltered_mips,
            brdf_lut=brdf_lut,
            sun_dir=s_dir,
            sun_color=sun_color,
        )


# ---------------------------------------------------------------------------
# 4. G-Buffer Container
# ---------------------------------------------------------------------------


@dataclass
class GBuffer:
    """Deferred PBR G-Buffer container holding HDR shaded lighting + full material/geometry AOVs.

    Attributes:
        color: (H, W, 4) float32 linear HDR RGBA (direct GGX + PCF shadow + Split-Sum IBL + sky/glass).
        depth: (H, W) float32 [0, 1] NDC depth (`>= 0.9999` on sky).
        albedo_metal: (H, W, 4) float32 (`rgb = final_albedo`, `a = final_metallic`).
        normal_rough: (H, W, 4) float32 (`xyz = world TBN normal`, `w = final_roughness`).
        world_pos: (H, W, 4) float32 (`xyz = world position`, `w = material_ao` on geometry else `0.0`).
        vis_tri_id: (H, W) int64 global scene triangle ID (`-1` on sky).
    """

    color: Tensor
    depth: Tensor
    albedo_metal: Tensor
    normal_rough: Tensor
    world_pos: Tensor
    vis_tri_id: Tensor

    @property
    def height(self) -> int:
        return int(self.color.shape[0])

    @property
    def width(self) -> int:
        return int(self.color.shape[1])

    @property
    def device(self) -> torch.device:
        return self.color.device

    def to_framebuffer(self) -> Framebuffer:
        return Framebuffer(color=self.color, depth=self.depth, vis_tri_id=self.vis_tri_id)


# ---------------------------------------------------------------------------
# 5. JIT Metal Batched Multi-Material G-Buffer + Cook-Torrance GGX + Split-Sum IBL Kernels
# ---------------------------------------------------------------------------

_MSL_PBR_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

constant float PI_F = 3.14159265358979323846f;
constant float INV_PI_F = 0.31830988618379067154f;
constant float INV_TAU_F = 0.15915494309189533577f;

inline float edge_fn_pbr(float ax, float ay, float bx, float by, float px, float py) {
    return (px - ax) * (by - ay) - (py - ay) * (bx - ax);
}

inline float3 load_f3(device const float* buf, long idx) {
    long b = idx * 3;
    return float3(buf[b + 0], buf[b + 1], buf[b + 2]);
}

inline float4 load_f4(device const float* buf, long idx) {
    long b = idx * 4;
    return float4(buf[b + 0], buf[b + 1], buf[b + 2], buf[b + 3]);
}

inline float3 sample_arena_repeat(
    device const float* arena,
    int tex_off,
    int tex_h,
    int tex_w,
    float u,
    float v
) {
    float uw = u - floor(u);
    float vw = v - floor(v);
    float ix = uw * float(tex_w) - 0.5f;
    float iy = (1.0f - vw) * float(tex_h) - 0.5f;

    int x0 = int(floor(ix));
    int y0 = int(floor(iy));
    float tx = ix - float(x0);
    float ty = iy - float(y0);

    int cx0 = ((x0 % tex_w) + tex_w) % tex_w;
    int cx1 = (cx0 + 1 == tex_w) ? 0 : (cx0 + 1);
    int cy0 = ((y0 % tex_h) + tex_h) % tex_h;
    int cy1 = (cy0 + 1 == tex_h) ? 0 : (cy0 + 1);

    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;

    int plane = tex_h * tex_w;
    int r00 = cy0 * tex_w + cx0;
    int r10 = cy0 * tex_w + cx1;
    int r01 = cy1 * tex_w + cx0;
    int r11 = cy1 * tex_w + cx1;

    float3 out_rgb;
    for (int c = 0; c < 3; ++c) {
        int base = tex_off + c * plane;
        out_rgb[c] = w00 * arena[base + r00]
                   + w10 * arena[base + r10]
                   + w01 * arena[base + r01]
                   + w11 * arena[base + r11];
    }
    return out_rgb;
}

inline float compute_tex_lod(
    float du_dx,
    float dv_dx,
    float du_dy,
    float dv_dy,
    int tex_h,
    int tex_w
) {
    float tw = float(tex_w);
    float th = float(tex_h);
    float rx2 = (du_dx * tw) * (du_dx * tw) + (dv_dx * th) * (dv_dx * th);
    float ry2 = (du_dy * tw) * (du_dy * tw) + (dv_dy * th) * (dv_dy * th);
    return 0.5f * log2(max(max(rx2, ry2), 1e-8f));
}

inline float3 sample_arena_trilinear(
    device const float* arena,
    int mip0_off,
    int base_h,
    int base_w,
    int num_mips,
    float u,
    float v,
    float lod
) {
    if (num_mips <= 1 || lod <= 0.0f) {
        return sample_arena_repeat(arena, mip0_off, base_h, base_w, u, v);
    }
    float clod = clamp(lod, 0.0f, float(num_mips - 1));
    int m_lo = clamp(int(floor(clod)), 0, num_mips - 1);
    int m_hi = min(m_lo + 1, num_mips - 1);
    float m_f = clod - float(m_lo);

    int off = mip0_off;
    int mh = base_h;
    int mw = base_w;
    for (int m = 0; m < m_lo; ++m) {
        off += 3 * mh * mw;
        mh >>= 1;
        mw >>= 1;
    }
    float3 c_lo = sample_arena_repeat(arena, off, mh, mw, u, v);
    if (m_hi == m_lo || m_f <= 1e-4f) {
        return c_lo;
    }
    int off_hi = off + 3 * mh * mw;
    float3 c_hi = sample_arena_repeat(arena, off_hi, mh >> 1, mw >> 1, u, v);
    return mix(c_lo, c_hi, m_f);
}

inline float3 sample_equirect_msl(
    device const float* tex,
    int mip_off,
    int h_e,
    int w_e,
    float3 dir_in
) {
    float3 d = dir_in / max(length(dir_in), 1e-8f);
    float u = atan2(d.z, d.x) * INV_TAU_F + 0.5f;
    float v = acos(clamp(d.y, -1.0f + 1e-7f, 1.0f - 1e-7f)) * INV_PI_F;

    float fx = u * float(w_e) - 0.5f;
    float fy = v * float(h_e) - 0.5f;
    float x0_f = floor(fx);
    float y0_f = floor(fy);
    float tx = fx - x0_f;
    float ty = fy - y0_f;

    int ix0 = ((int(x0_f) % w_e) + w_e) % w_e;
    int ix1 = (ix0 + 1 == w_e) ? 0 : (ix0 + 1);
    int iy0 = clamp(int(y0_f), 0, h_e - 1);
    int iy1 = clamp(int(y0_f) + 1, 0, h_e - 1);

    int plane = h_e * w_e;
    int r00 = iy0 * w_e + ix0;
    int r10 = iy0 * w_e + ix1;
    int r01 = iy1 * w_e + ix0;
    int r11 = iy1 * w_e + ix1;

    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;

    float3 rgb;
    for (int c = 0; c < 3; ++c) {
        int base = mip_off + c * plane;
        rgb[c] = w00 * tex[base + r00]
               + w10 * tex[base + r10]
               + w01 * tex[base + r01]
               + w11 * tex[base + r11];
    }
    return rgb;
}

inline float2 sample_brdf_lut_msl(
    device const float* lut,
    int h_l,
    int w_l,
    float ndotv,
    float roughness
) {
    float fx = clamp(clamp(ndotv, 0.0f, 1.0f) * float(w_l) - 0.5f, 0.0f, float(w_l - 1));
    float fy = clamp(clamp(roughness, 0.0f, 1.0f) * float(h_l) - 0.5f, 0.0f, float(h_l - 1));
    int x0 = clamp(int(floor(fx)), 0, w_l - 1);
    int y0 = clamp(int(floor(fy)), 0, h_l - 1);
    int x1 = min(x0 + 1, w_l - 1);
    int y1 = min(y0 + 1, h_l - 1);
    float tx = fx - float(x0);
    float ty = fy - float(y0);

    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;

    int plane = h_l * w_l;
    int r00 = y0 * w_l + x0;
    int r10 = y0 * w_l + x1;
    int r01 = y1 * w_l + x0;
    int r11 = y1 * w_l + x1;

    float a = w00 * lut[r00] + w10 * lut[r10] + w01 * lut[r01] + w11 * lut[r11];
    float b = w00 * lut[plane + r00] + w10 * lut[plane + r10] + w01 * lut[plane + r01] + w11 * lut[plane + r11];
    return float2(a, b);
}

inline float eval_pbr_shadow_pcf(
    device const float*  sm_depth,
    device const float4* sm_vp,
    device const float*  sm_ldir_buf,
    int                  sm_h,
    int                  sm_w,
    int                  pcf_radius,
    float                shadow_bias,
    float                shadow_normal_bias,
    float3               pos,
    float3               n
) {
    float3 sm_ld_raw = float3(sm_ldir_buf[0], sm_ldir_buf[1], sm_ldir_buf[2]);
    float3 sm_ld = sm_ld_raw / max(length(sm_ld_raw), 1e-8f);
    float cos_theta = clamp(dot(n, sm_ld), 0.0f, 1.0f);
    float sin_theta = sqrt(max(1.0f - cos_theta * cos_theta, 0.0f));
    float3 biased_pos = pos + n * (shadow_normal_bias * sin_theta);
    float depth_bias = shadow_bias * (1.5f - cos_theta);

    float4 bp4 = float4(biased_pos, 1.0f);
    float cx = dot(bp4, sm_vp[0]);
    float cy = dot(bp4, sm_vp[1]);
    float cz = dot(bp4, sm_vp[2]);
    float cw = dot(bp4, sm_vp[3]);

    float w_safe = (fabs(cw) < 1e-7f) ? 1.0f : cw;
    float ndc_x = cx / w_safe;
    float ndc_y = cy / w_safe;
    float ndc_z = cz / w_safe;

    if (!(cw > 0.0f && ndc_x >= -1.0f && ndc_x <= 1.0f &&
          ndc_y >= -1.0f && ndc_y <= 1.0f && ndc_z >= 0.0f && ndc_z <= 1.0f)) {
        return 1.0f;
    }

    float su = (ndc_x + 1.0f) * 0.5f;
    float sv = (1.0f - ndc_y) * 0.5f;
    float z_test = ndc_z - depth_bias;

    if (pcf_radius <= 0) {
        int ix = int(floor(su * float(sm_w)));
        int iy = int(floor(sv * float(sm_h)));
        bool in_tex = (ix >= 0) && (ix < sm_w) && (iy >= 0) && (iy < sm_h);
        float sampled_z = sm_depth[clamp(iy, 0, sm_h - 1) * sm_w + clamp(ix, 0, sm_w - 1)];
        return (!in_tex || (z_test <= sampled_z)) ? 1.0f : 0.0f;
    }

    float tx = su * float(sm_w) - 0.5f;
    float ty = sv * float(sm_h) - 0.5f;
    int ix_base = int(floor(tx));
    int iy_base = int(floor(ty));
    float fx = tx - float(ix_base);
    float fy = ty - float(iy_base);

    int k_size = 2 * pcf_radius + 1;
    float inv_k = 1.0f / float(k_size);
    float vis_acc = 0.0f;

    for (int oy = 0; oy <= k_size; ++oy) {
        float wy = (oy == 0) ? ((1.0f - fy) * inv_k) : ((oy == k_size) ? (fy * inv_k) : inv_k);
        int iy = iy_base - pcf_radius + oy;
        bool in_y = (iy >= 0) && (iy < sm_h);
        int row_off = clamp(iy, 0, sm_h - 1) * sm_w;
        for (int ox = 0; ox <= k_size; ++ox) {
            float wx = (ox == 0) ? ((1.0f - fx) * inv_k) : ((ox == k_size) ? (fx * inv_k) : inv_k);
            int ix = ix_base - pcf_radius + ox;
            bool in_tex = in_y && (ix >= 0) && (ix < sm_w);
            float sampled_z = sm_depth[row_off + clamp(ix, 0, sm_w - 1)];
            float tap_lit = (!in_tex || (z_test <= sampled_z)) ? 1.0f : 0.0f;
            vis_acc += (wx * wy) * tap_lit;
        }
    }
    return clamp(vis_acc, 0.0f, 1.0f);
}

kernel void transform_scene_vertices_msl(
    device const float*  local_pos   [[buffer(0)]],
    device const float*  local_norm  [[buffer(1)]],
    device const float*  local_tang  [[buffer(2)]],
    device const int*    vtx_inst    [[buffer(3)]],
    device const float4* inst_models [[buffer(4)]],
    device const float4* vp_mat      [[buffer(5)]],
    device float*        world_pos   [[buffer(6)]],
    device float*        world_norm  [[buffer(7)]],
    device float*        world_tang  [[buffer(8)]],
    device float4*       clip_pos    [[buffer(9)]],
    constant int&        num_verts   [[buffer(10)]],
    uint                 vid         [[thread_position_in_grid]]
) {
    if (int(vid) >= num_verts) {
        return;
    }
    int inst = vtx_inst[vid];
    int mbase = inst * 4;
    float4 r0 = inst_models[mbase + 0];
    float4 r1 = inst_models[mbase + 1];
    float4 r2 = inst_models[mbase + 2];
    float4 r3 = inst_models[mbase + 3];

    float3 lp = load_f3(local_pos, long(vid));
    float4 lp4 = float4(lp, 1.0f);
    float wx = dot(lp4, r0);
    float wy = dot(lp4, r1);
    float wz = dot(lp4, r2);
    float ww = dot(lp4, r3);
    float inv_ww = (fabs(ww) < 1e-8f) ? 1.0f : (1.0f / ww);
    float3 wp = float3(wx, wy, wz) * inv_ww;

    long b3 = long(vid) * 3;
    world_pos[b3 + 0] = wp.x;
    world_pos[b3 + 1] = wp.y;
    world_pos[b3 + 2] = wp.z;

    float4 wp4 = float4(wp, 1.0f);
    clip_pos[vid] = float4(dot(wp4, vp_mat[0]), dot(wp4, vp_mat[1]), dot(wp4, vp_mat[2]), dot(wp4, vp_mat[3]));

    // Exact 3x3 cofactor normal matrix
    float3 c0 = float3(r1.y * r2.z - r1.z * r2.y, r1.z * r2.x - r1.x * r2.z, r1.x * r2.y - r1.y * r2.x);
    float3 c1 = float3(r0.z * r2.y - r0.y * r2.z, r0.x * r2.z - r0.z * r2.x, r0.y * r2.x - r0.x * r2.y);
    float3 c2 = float3(r0.y * r1.z - r0.z * r1.y, r0.z * r1.x - r0.x * r1.z, r0.x * r1.y - r0.y * r1.x);
    float det = dot(r0.xyz, c0);
    float det_sign = (det < 0.0f) ? -1.0f : 1.0f;

    float3 ln = load_f3(local_norm, long(vid));
    float3 wn_raw = float3(dot(ln, c0), dot(ln, c1), dot(ln, c2)) * det_sign;
    float3 wn = wn_raw / max(length(wn_raw), 1e-8f);
    world_norm[b3 + 0] = wn.x;
    world_norm[b3 + 1] = wn.y;
    world_norm[b3 + 2] = wn.z;

    float4 lt = load_f4(local_tang, long(vid));
    float3 wt_raw = float3(dot(lt.xyz, r0.xyz), dot(lt.xyz, r1.xyz), dot(lt.xyz, r2.xyz));
    float3 wt_ortho = wt_raw - wn * dot(wn, wt_raw);
    float wt_len = length(wt_ortho);
    float3 wt;
    if (wt_len >= 1e-6f) {
        wt = wt_ortho / wt_len;
    } else {
        float3 up = (fabs(wn.y) < 0.99f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
        float3 fb = cross(up, wn);
        wt = fb / max(length(fb), 1e-8f);
    }
    long b4 = long(vid) * 4;
    world_tang[b4 + 0] = wt.x;
    world_tang[b4 + 1] = wt.y;
    world_tang[b4 + 2] = wt.z;
    world_tang[b4 + 3] = lt.w * det_sign;
}

kernel void setup_pbr_triangles(
    device const float4* clip_pos     [[buffer(0)]],
    device const int*    faces        [[buffer(1)]],
    device const int*    face_global  [[buffer(2)]],
    device short4*       out_boxes    [[buffer(3)]],
    device float4*       out_geom     [[buffer(4)]],
    device float4*       out_inv_w    [[buffer(5)]],
    device float4*       out_clip_w   [[buffer(6)]],
    device atomic_uint*  counters     [[buffer(7)]],
    constant int&        num_faces    [[buffer(8)]],
    constant int&        width        [[buffer(9)]],
    constant int&        height       [[buffer(10)]],
    constant int&        num_tx       [[buffer(11)]],
    constant int&        num_ty       [[buffer(12)]],
    constant int&        cull_mode    [[buffer(13)]],
    uint                 fid          [[thread_position_in_grid]]
) {
    if (int(fid) >= num_faces) {
        return;
    }
    int i0 = faces[fid * 3u + 0u];
    int i1 = faces[fid * 3u + 1u];
    int i2 = faces[fid * 3u + 2u];

    float4 v0 = clip_pos[i0];
    float4 v1 = clip_pos[i1];
    float4 v2 = clip_pos[i2];

    const float W_CLIP_EPS = 1e-5f;
    bool all_in = (v0.z >= 0.0f && v1.z >= 0.0f && v2.z >= 0.0f &&
                   v0.w >= W_CLIP_EPS && v1.w >= W_CLIP_EPS && v2.w >= W_CLIP_EPS);
    if (!all_in && ((v0.z < 0.0f && v1.z < 0.0f && v2.z < 0.0f) ||
                    (v0.w < W_CLIP_EPS && v1.w < W_CLIP_EPS && v2.w < W_CLIP_EPS))) {
        return;
    }

    float4 poly_p[5];
    float3 poly_c[5];
    int poly_n = 3;
    poly_p[0] = v0; poly_c[0] = float3(1.0f, 0.0f, 0.0f);
    poly_p[1] = v1; poly_c[1] = float3(0.0f, 1.0f, 0.0f);
    poly_p[2] = v2; poly_c[2] = float3(0.0f, 0.0f, 1.0f);
    bool was_clipped = false;

    if (!all_in) {
        was_clipped = true;
        // Stage A: WebGPU/Metal [0, 1] NDC near plane z_clip >= 0
        {
            float4 next_p[5];
            float3 next_c[5];
            int next_n = 0;
            for (int e = 0; e < poly_n; ++e) {
                int en = (e + 1 == poly_n) ? 0 : (e + 1);
                float4 pa = poly_p[e], pb = poly_p[en];
                float3 ca = poly_c[e], cb = poly_c[en];
                float da = pa.z, db = pb.z;
                bool ina = (da >= 0.0f), inb = (db >= 0.0f);
                if (ina) {
                    next_p[next_n] = pa;
                    next_c[next_n] = ca;
                    ++next_n;
                }
                if (ina != inb) {
                    float t = clamp(da / (da - db), 0.0f, 1.0f);
                    float4 pi_c = pa + t * (pb - pa);
                    pi_c.z = max(pi_c.z, 0.0f);
                    next_p[next_n] = pi_c;
                    next_c[next_n] = ca + t * (cb - ca);
                    ++next_n;
                }
            }
            for (int m = 0; m < next_n; ++m) {
                poly_p[m] = next_p[m];
                poly_c[m] = next_c[m];
            }
            poly_n = next_n;
        }
        if (poly_n < 3) {
            return;
        }
        // Stage B: Positive homogeneous w >= 1e-5 guard
        if (poly_p[0].w < W_CLIP_EPS || poly_p[1].w < W_CLIP_EPS || poly_p[2].w < W_CLIP_EPS ||
            (poly_n > 3 && poly_p[3].w < W_CLIP_EPS) || (poly_n > 4 && poly_p[4].w < W_CLIP_EPS)) {
            float4 next_p[5];
            float3 next_c[5];
            int next_n = 0;
            for (int e = 0; e < poly_n; ++e) {
                int en = (e + 1 == poly_n) ? 0 : (e + 1);
                float4 pa = poly_p[e], pb = poly_p[en];
                float3 ca = poly_c[e], cb = poly_c[en];
                float da = pa.w - W_CLIP_EPS, db = pb.w - W_CLIP_EPS;
                bool ina = (da >= 0.0f), inb = (db >= 0.0f);
                if (ina) {
                    next_p[next_n] = pa;
                    next_c[next_n] = ca;
                    ++next_n;
                }
                if (ina != inb) {
                    float t = clamp(da / (da - db), 0.0f, 1.0f);
                    float4 pi_c = pa + t * (pb - pa);
                    pi_c.w = max(pi_c.w, W_CLIP_EPS);
                    next_p[next_n] = pi_c;
                    next_c[next_n] = ca + t * (cb - ca);
                    ++next_n;
                }
            }
            for (int m = 0; m < next_n; ++m) {
                poly_p[m] = next_p[m];
                poly_c[m] = next_c[m];
            }
            poly_n = next_n;
        }
        if (poly_n < 3) {
            return;
        }
    }

    float hw = 0.5f * float(width);
    float hh = 0.5f * float(height);
    int g_tri = face_global[fid];
    int num_sub = poly_n - 2;

    for (int s = 0; s < num_sub; ++s) {
        float4 sv0 = poly_p[0];
        float4 sv1 = poly_p[s + 1];
        float4 sv2 = poly_p[s + 2];

        float iw0 = 1.0f / max(sv0.w, W_CLIP_EPS);
        float iw1 = 1.0f / max(sv1.w, W_CLIP_EPS);
        float iw2 = 1.0f / max(sv2.w, W_CLIP_EPS);

        float3 ndc0 = sv0.xyz * iw0;
        float3 ndc1 = sv1.xyz * iw1;
        float3 ndc2 = sv2.xyz * iw2;

        float sx0 = (ndc0.x + 1.0f) * hw, sy0 = (1.0f - ndc0.y) * hh;
        float sx1 = (ndc1.x + 1.0f) * hw, sy1 = (1.0f - ndc1.y) * hh;
        float sx2 = (ndc2.x + 1.0f) * hw, sy2 = (1.0f - ndc2.y) * hh;

        float area2 = edge_fn_pbr(sx0, sy0, sx1, sy1, sx2, sy2);
        bool facing_ok = (cull_mode == 0) ? (area2 > 1e-7f)
                       : ((cull_mode == 1) ? (area2 < -1e-7f) : (fabs(area2) > 1e-7f));
        if (!facing_ok) {
            continue;
        }

        float min_sx = min(min(sx0, sx1), sx2), max_sx = max(max(sx0, sx1), sx2);
        float min_sy = min(min(sy0, sy1), sy2), max_sy = max(max(sy0, sy1), sy2);
        float min_z  = min(min(ndc0.z, ndc1.z), ndc2.z), max_z = max(max(ndc0.z, ndc1.z), ndc2.z);

        if (!(max_sx >= 0.0f && min_sx < float(width) &&
              max_sy >= 0.0f && min_sy < float(height) &&
              max_z >= -1e-5f && min_z <= 1.0f)) {
            continue;
        }

        int tx0 = clamp(int(floor(min_sx / 16.0f)), 0, num_tx - 1);
        int tx1 = clamp(int(floor(max_sx / 16.0f)), 0, num_tx - 1);
        int ty0 = clamp(int(floor(min_sy / 16.0f)), 0, num_ty - 1);
        int ty1 = clamp(int(floor(max_sy / 16.0f)), 0, num_ty - 1);

        uint slot = atomic_fetch_add_explicit(&counters[0], 1u, memory_order_relaxed);
        out_boxes[slot] = short4(short(tx0), short(tx1), short(ty0), short(ty1));

        uint base = slot * 3u;
        out_geom[base + 0u] = float4(sx0, sy0, sx1, sy1);
        out_geom[base + 1u] = float4(sx2, sy2, 1.0f / area2, as_type<float>(g_tri));
        out_geom[base + 2u] = float4(clamp(ndc0.z, 0.0f, 1.0f), clamp(ndc1.z, 0.0f, 1.0f), clamp(ndc2.z, 0.0f, 1.0f), 0.0f);
        out_inv_w[slot]     = float4(iw0, iw1, iw2, was_clipped ? 1.0f : 0.0f);
        if (was_clipped) {
            float3 c0 = poly_c[0], c1 = poly_c[s + 1], c2 = poly_c[s + 2];
            out_clip_w[base + 0u] = float4(c0, 0.0f);
            out_clip_w[base + 1u] = float4(c1, 0.0f);
            out_clip_w[base + 2u] = float4(c2, 0.0f);
        }
    }
}

kernel void count_pbr_tile_overlaps(
    device const short4* active_boxes [[buffer(0)]],
    device const uint*   counters     [[buffer(1)]],
    device atomic_uint*  tile_counts  [[buffer(2)]],
    constant int&        num_tx       [[buffer(3)]],
    uint                 act_i        [[thread_position_in_grid]]
) {
    uint n_act = counters[0];
    if (act_i >= n_act) {
        return;
    }
    short4 box = active_boxes[act_i];
    for (int ty = int(box.z); ty <= int(box.w); ++ty) {
        int row = ty * num_tx;
        for (int tx = int(box.x); tx <= int(box.y); ++tx) {
            atomic_fetch_add_explicit(&tile_counts[row + tx], 1u, memory_order_relaxed);
        }
    }
}

kernel void exclusive_prefix_sum_pbr_tiles(
    device const uint* tile_counts  [[buffer(0)]],
    device uint*       tile_offsets [[buffer(1)]],
    device uint*       tile_cursors [[buffer(2)]],
    device uint*       counters     [[buffer(3)]],
    constant int&      num_tiles    [[buffer(4)]],
    constant uint&     pair_cap     [[buffer(5)]],
    uint               tid          [[thread_index_in_threadgroup]]
) {
    threadgroup uint warp_totals[8];
    uint simd_lane = tid & 31u;
    uint simd_id   = tid >> 5u;

    uint running = 0u;
    uint n = uint(num_tiles);
    for (uint base = 0u; base < n; base += 256u) {
        uint idx = base + tid;
        uint val = (idx < n) ? tile_counts[idx] : 0u;
        uint prefix = simd_prefix_exclusive_sum(val);
        if (simd_lane == 31u) {
            warp_totals[simd_id] = prefix + val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            uint w_val = (simd_lane < 8u) ? warp_totals[simd_lane] : 0u;
            uint w_pref = simd_prefix_exclusive_sum(w_val);
            if (simd_lane < 8u) {
                warp_totals[simd_lane] = w_pref;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint tile_off = running + warp_totals[simd_id] + prefix;
        if (idx < n) {
            tile_offsets[idx] = tile_off;
            tile_cursors[idx] = tile_off;
        }
        if (tid == 255u) {
            warp_totals[0] = tile_off + val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        running = warp_totals[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        tile_offsets[n] = running;
        counters[2] = (running > pair_cap) ? 1u : 0u;
    }
}

kernel void scatter_pbr_tile_tri_ids(
    device const short4* active_boxes [[buffer(0)]],
    device const uint*   counters     [[buffer(1)]],
    device atomic_uint*  tile_cursors [[buffer(2)]],
    device uint*         tile_pairs   [[buffer(3)]],
    constant int&        num_tx       [[buffer(4)]],
    uint                 act_i        [[thread_position_in_grid]]
) {
    uint n_act = counters[0];
    if (act_i >= n_act || counters[2] != 0u) {
        return;
    }
    short4 box = active_boxes[act_i];
    for (int ty = int(box.z); ty <= int(box.w); ++ty) {
        int row = ty * num_tx;
        for (int tx = int(box.x); tx <= int(box.y); ++tx) {
            uint dst = atomic_fetch_add_explicit(&tile_cursors[row + tx], 1u, memory_order_relaxed);
            tile_pairs[dst] = act_i;
        }
    }
}

kernel void rasterize_pbr_tiles(
    device const short4* active_boxes [[buffer(0)]],
    device const float4* active_geom  [[buffer(1)]],
    device const float4* active_inv_w [[buffer(2)]],
    device const float4* active_clip_w[[buffer(3)]],
    device const uint*   counters     [[buffer(4)]],
    device const uint*   tile_offsets [[buffer(5)]],
    device const uint*   tile_pairs   [[buffer(6)]],
    device const float*  init_depth   [[buffer(7)]],
    device long*         out_vis_tri  [[buffer(8)]],
    device float*        out_bary     [[buffer(9)]],
    device float*        out_depth    [[buffer(10)]],
    constant int&        width        [[buffer(11)]],
    constant int&        height       [[buffer(12)]],
    constant int&        num_tx       [[buffer(13)]],
    constant int&        use_init_d   [[buffer(14)]],
    uint2                gid          [[thread_position_in_grid]],
    uint2                tid          [[thread_position_in_threadgroup]],
    uint2                tgid         [[threadgroup_position_in_grid]]
) {
    threadgroup uint   shared_idx[256];
    threadgroup float4 shared_g0[256];
    threadgroup float4 shared_g1[256];
    threadgroup float4 shared_g2[256];
    threadgroup atomic_uint tg_count;

    uint tid_linear = tid.y * 16u + tid.x;
    int px_i = int(gid.x);
    int py_i = int(gid.y);
    bool in_bounds = (px_i < width) && (py_i < height);
    int pix = py_i * width + px_i;
    float px = float(px_i) + 0.5f;
    float py = float(py_i) + 0.5f;

    float init_d = (in_bounds && use_init_d != 0) ? clamp(init_depth[pix], 0.0f, 1.0f) : 1.0f;
    uint best_zq = uint(int(init_d * 1000000000.0f));
    int best_tri = 0x7FFFFFFF;
    int best_act_idx = -1;
    float best_b0 = 0.0f, best_b1 = 0.0f, best_z = 1.0f;

    int tile_x = int(tgid.x), tile_y = int(tgid.y);
    int tile_id = tile_y * num_tx + tile_x;

    if (counters[2] == 0u) {
        uint start_p = tile_offsets[tile_id];
        uint end_p   = tile_offsets[tile_id + 1];
        for (uint base = start_p; base < end_p; base += 256u) {
            uint count = min(256u, end_p - base);
            if (tid_linear < count) {
                uint gi = tile_pairs[base + tid_linear];
                shared_idx[tid_linear] = gi;
                uint gbase = gi * 3u;
                shared_g0[tid_linear] = active_geom[gbase + 0u];
                shared_g1[tid_linear] = active_geom[gbase + 1u];
                shared_g2[tid_linear] = active_geom[gbase + 2u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (in_bounds) {
                for (uint k = 0u; k < count; ++k) {
                    float4 g0 = shared_g0[k];
                    float4 g1 = shared_g1[k];
                    float4 g2 = shared_g2[k];
                    float inv_area = g1.z;
                    float e0 = edge_fn_pbr(g0.z, g0.w, g1.x, g1.y, px, py) * inv_area;
                    float e1 = edge_fn_pbr(g1.x, g1.y, g0.x, g0.y, px, py) * inv_area;
                    float e2 = 1.0f - e0 - e1;

                    if (e0 >= -1e-6f && e1 >= -1e-6f && e2 >= -1e-6f) {
                        float z_interp = e0 * g2.x + e1 * g2.y + e2 * g2.z;
                        if (z_interp >= 0.0f && z_interp <= 1.0f) {
                            uint zq = uint(int(clamp(z_interp, 0.0f, 1.0f) * 1000000000.0f));
                            int tri_id = as_type<int>(g1.w);
                            if (zq < best_zq || (zq == best_zq && tri_id < best_tri)) {
                                best_zq = zq;
                                best_tri = tri_id;
                                best_act_idx = int(shared_idx[k]);
                                best_b0 = e0;
                                best_b1 = e1;
                                best_z  = z_interp;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        uint n_act = counters[0];
        for (uint base = 0u; base < n_act; base += 256u) {
            if (tid_linear == 0u) {
                atomic_store_explicit(&tg_count, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint act_i = base + tid_linear;
            if (act_i < n_act) {
                short4 box = active_boxes[act_i];
                if (tile_x >= int(box.x) && tile_x <= int(box.y) &&
                    tile_y >= int(box.z) && tile_y <= int(box.w)) {
                    uint slot = atomic_fetch_add_explicit(&tg_count, 1u, memory_order_relaxed);
                    shared_idx[slot] = act_i;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint count = atomic_load_explicit(&tg_count, memory_order_relaxed);
            if (tid_linear < count) {
                uint gi = shared_idx[tid_linear];
                uint gbase = gi * 3u;
                shared_g0[tid_linear] = active_geom[gbase + 0u];
                shared_g1[tid_linear] = active_geom[gbase + 1u];
                shared_g2[tid_linear] = active_geom[gbase + 2u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (in_bounds) {
                for (uint k = 0u; k < count; ++k) {
                    float4 g0 = shared_g0[k];
                    float4 g1 = shared_g1[k];
                    float4 g2 = shared_g2[k];
                    float inv_area = g1.z;
                    float e0 = edge_fn_pbr(g0.z, g0.w, g1.x, g1.y, px, py) * inv_area;
                    float e1 = edge_fn_pbr(g1.x, g1.y, g0.x, g0.y, px, py) * inv_area;
                    float e2 = 1.0f - e0 - e1;

                    if (e0 >= -1e-6f && e1 >= -1e-6f && e2 >= -1e-6f) {
                        float z_interp = e0 * g2.x + e1 * g2.y + e2 * g2.z;
                        if (z_interp >= 0.0f && z_interp <= 1.0f) {
                            uint zq = uint(int(clamp(z_interp, 0.0f, 1.0f) * 1000000000.0f));
                            int tri_id = as_type<int>(g1.w);
                            if (zq < best_zq || (zq == best_zq && tri_id < best_tri)) {
                                best_zq = zq;
                                best_tri = tri_id;
                                best_act_idx = int(shared_idx[k]);
                                best_b0 = e0;
                                best_b1 = e1;
                                best_z  = z_interp;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!in_bounds) {
        return;
    }

    if (best_act_idx >= 0) {
        out_vis_tri[pix] = long(best_tri);
        uint act_u = uint(best_act_idx);
        float4 iw = active_inv_w[act_u];
        float b2 = 1.0f - best_b0 - best_b1;
        float p0 = best_b0 * iw.x;
        float p1 = best_b1 * iw.y;
        float p2 = b2 * iw.z;
        float inv_ps = 1.0f / max(p0 + p1 + p2, 1e-8f);
        float w0 = p0 * inv_ps;
        float w1 = p1 * inv_ps;
        float w2 = p2 * inv_ps;
        if (iw.w > 0.5f) {
            uint cbase = act_u * 3u;
            float3 c0 = active_clip_w[cbase + 0u].xyz;
            float3 c1 = active_clip_w[cbase + 1u].xyz;
            float3 c2 = active_clip_w[cbase + 2u].xyz;
            float3 w_orig = w0 * c0 + w1 * c1 + w2 * c2;
            w0 = w_orig.x;
            w1 = w_orig.y;
            w2 = w_orig.z;
        }
        int bo = pix * 3;
        out_bary[bo + 0] = w0;
        out_bary[bo + 1] = w1;
        out_bary[bo + 2] = w2;
        out_depth[pix] = clamp(best_z, 0.0f, 1.0f);
    } else {
        out_vis_tri[pix] = -1L;
        out_depth[pix] = init_d;
    }
}

kernel void shade_gbuffer_pbr_msl(
    device const int*         all_faces       [[buffer(0)]],
    device const int*         tri_mat_id      [[buffer(1)]],
    device const long*        vis_tri         [[buffer(2)]],
    device const float*       bary            [[buffer(3)]],
    device const float*       world_pos       [[buffer(4)]],
    device const float*       world_norm      [[buffer(5)]],
    device const float*       world_tang      [[buffer(6)]],
    device const float*       local_uv        [[buffer(7)]],
    device const float*       mat_floats      [[buffer(8)]],
    device const int*         mat_tex_meta    [[buffer(9)]],
    device const float*       tex_arena       [[buffer(10)]],
    device const float*       env_map         [[buffer(11)]],
    device const float*       irr_map         [[buffer(12)]],
    device const float*       pref_mips       [[buffer(13)]],
    device const float*       brdf_lut        [[buffer(14)]],
    device const float*       sm_depth        [[buffer(15)]],
    device const float4*      sm_vp           [[buffer(16)]],
    device const float*       sm_ldir         [[buffer(17)]],
    device const float*       cam_eye_buf     [[buffer(18)]],
    device const float4*      view_mat        [[buffer(19)]],
    device float4*            out_color       [[buffer(20)]],
    device float4*            out_alb_met     [[buffer(21)]],
    device float4*            out_nrm_rgh     [[buffer(22)]],
    device float4*            out_wpos_ao     [[buffer(23)]],
    device const float*       sun_dir_buf     [[buffer(24)]],
    device const float*       sun_col_buf     [[buffer(25)]],
    constant const long*      pi              [[buffer(26)]],
    constant const float*     pf              [[buffer(27)]],
    device const float4*      clip_pos        [[buffer(28)]],
    device const float4*      punctual_lights [[buffer(29)]],
    uint2                     gid             [[thread_position_in_grid]]
) {
    // pi: [0]=W, [1]=H, [2]=env_h, [3]=env_w, [4]=irr_h, [5]=irr_w,
    //     [6]=num_mips, [7]=pref_h, [8]=pref_w, [9]=lut_h, [10]=lut_w,
    //     [11]=has_shadow, [12]=sm_h, [13]=sm_w, [14]=pcf_radius,
    //     [15]=sdir_from_buf, [16]=scol_from_buf, [17]=num_punctual, [18]=is_ortho
    // pf: [0]=aspect, [1]=tan_half_fov, [2..4]=sun_dir, [5..7]=sun_color, [8]=s_bias, [9]=sn_bias, [10]=mip_bias, [11]=near, [12]=far
    // mat_floats (18 floats / mat):
    //     [0..2]=albedo, [3]=metallic, [4]=roughness, [5]=ior, [6]=transmission,
    //     [7..9]=absorption, [10..12]=emission, [13]=normal_scale, [14..15]=uv_scale,
    //     [16]=thickness, [17]=dispersion
    // mat_tex_meta (12 ints / mat):
    //     [0..3]=(alb_off, alb_h, alb_w, alb_mips),
    //     [4..7]=(nrm_off, nrm_h, nrm_w, nrm_mips),
    //     [8..11]=(orm_off, orm_h, orm_w, orm_mips) (-1 off = None)
    int W = int(pi[0]);
    int H = int(pi[1]);
    int px_i = int(gid.x);
    int py_i = int(gid.y);
    if (px_i >= W || py_i >= H) {
        return;
    }
    int pix = py_i * W + px_i;
    long tri_id = vis_tri[pix];
    float3 cam_eye = float3(cam_eye_buf[0], cam_eye_buf[1], cam_eye_buf[2]);

    if (tri_id < 0) {
        float3 rd;
        if (pi[18] != 0) {
            rd = -view_mat[2].xyz;
        } else {
            float u = (float(px_i) + 0.5f) / float(W);
            float v = (float(py_i) + 0.5f) / float(H);
            float3 dv = float3((u * 2.0f - 1.0f) * pf[0] * pf[1], (1.0f - v * 2.0f) * pf[1], -1.0f);
            dv /= max(length(dv), 1e-8f);
            rd = dv.x * view_mat[0].xyz + dv.y * view_mat[1].xyz + dv.z * view_mat[2].xyz;
        }
        float3 sky = sample_equirect_msl(env_map, 0, int(pi[2]), int(pi[3]), rd);
        out_color[pix]   = float4(sky, 1.0f);
        out_alb_met[pix] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        out_nrm_rgh[pix] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        out_wpos_ao[pix] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    long f0 = long(all_faces[tri_id * 3 + 0]);
    long f1 = long(all_faces[tri_id * 3 + 1]);
    long f2 = long(all_faces[tri_id * 3 + 2]);
    int bo = pix * 3;
    float w0 = bary[bo + 0], w1 = bary[bo + 1], w2 = bary[bo + 2];

    float3 pos = w0 * load_f3(world_pos, f0) + w1 * load_f3(world_pos, f1) + w2 * load_f3(world_pos, f2);
    float3 ng_raw = w0 * load_f3(world_norm, f0) + w1 * load_f3(world_norm, f1) + w2 * load_f3(world_norm, f2);
    float3 geom_n = ng_raw / max(length(ng_raw), 1e-8f);

    float4 tg_i = w0 * load_f4(world_tang, f0) + w1 * load_f4(world_tang, f1) + w2 * load_f4(world_tang, f2);
    float3 t_ortho = tg_i.xyz - geom_n * dot(geom_n, tg_i.xyz);
    float t_len = length(t_ortho);
    float3 tang_t;
    if (t_len >= 1e-6f) {
        tang_t = t_ortho / t_len;
    } else {
        float3 up = (fabs(geom_n.y) < 0.99f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
        float3 fb = cross(up, geom_n);
        tang_t = fb / max(length(fb), 1e-8f);
    }
    float hand = (tg_i.w < 0.0f) ? -1.0f : 1.0f;
    float3 bitang_b = hand * cross(geom_n, tang_t);

    float u0_t = local_uv[f0 * 2 + 0], u1_t = local_uv[f1 * 2 + 0], u2_t = local_uv[f2 * 2 + 0];
    float v0_t = local_uv[f0 * 2 + 1], v1_t = local_uv[f1 * 2 + 1], v2_t = local_uv[f2 * 2 + 1];
    float u_raw = w0 * u0_t + w1 * u1_t + w2 * u2_t;
    float v_raw = w0 * v0_t + w1 * v1_t + w2 * v2_t;

    int mat_id = tri_mat_id[tri_id];
    int mf = mat_id * 18;
    int mt = mat_id * 12;

    float su = mat_floats[mf + 14];
    float sv = mat_floats[mf + 15];
    float u_s = u_raw * su;
    float v_s = v_raw * sv;

    // Analytical Olano-Greer homogeneous screen-space UV derivatives (exact across near-plane clips)
    float du_s_dx = 0.0f, dv_s_dx = 0.0f, du_s_dy = 0.0f, dv_s_dy = 0.0f;
    if (mat_tex_meta[mt + 3] > 1 || mat_tex_meta[mt + 7] > 1 || mat_tex_meta[mt + 11] > 1) {
        float4 cp0 = clip_pos[f0], cp1 = clip_pos[f1], cp2 = clip_pos[f2];
        float3 q0 = float3(cp0.x, cp0.y, cp0.w);
        float3 q1 = float3(cp1.x, cp1.y, cp1.w);
        float3 q2 = float3(cp2.x, cp2.y, cp2.w);
        float3 e0 = cross(q1, q2);
        float3 e1 = cross(q2, q0);
        float3 e2 = cross(q0, q1);
        float3 e_sum = e0 + e1 + e2;
        float x_ndc = ((float(px_i) + 0.5f) * 2.0f) / float(W) - 1.0f;
        float y_ndc = 1.0f - ((float(py_i) + 0.5f) * 2.0f) / float(H);
        float denom = e_sum.x * x_ndc + e_sum.y * y_ndc + e_sum.z;
        if (fabs(denom) > 1e-12f) {
            float inv_den = 1.0f / denom;
            float2 fu_xy = u0_t * e0.xy + u1_t * e1.xy + u2_t * e2.xy;
            float2 fv_xy = v0_t * e0.xy + v1_t * e1.xy + v2_t * e2.xy;
            float dx_ndc = 2.0f / float(W);
            float dy_ndc = -2.0f / float(H);
            du_s_dx = ((fu_xy.x - u_raw * e_sum.x) * inv_den) * dx_ndc * su;
            du_s_dy = ((fu_xy.y - u_raw * e_sum.y) * inv_den) * dy_ndc * su;
            dv_s_dx = ((fv_xy.x - v_raw * e_sum.x) * inv_den) * dx_ndc * sv;
            dv_s_dy = ((fv_xy.y - v_raw * e_sum.y) * inv_den) * dy_ndc * sv;
        }
    }

    float3 v_dir;
    if (pi[18] != 0) {
        float3 vd_o = -view_mat[2].xyz;
        v_dir = vd_o / max(length(vd_o), 1e-8f);
    } else {
        float3 vd_raw = cam_eye - pos;
        v_dir = vd_raw / max(length(vd_raw), 1e-8f);
    }

    float mip_bias = pf[10];
    float3 final_albedo = float3(mat_floats[mf + 0], mat_floats[mf + 1], mat_floats[mf + 2]);
    if (mat_tex_meta[mt + 0] >= 0) {
        float alb_lod = compute_tex_lod(du_s_dx, dv_s_dx, du_s_dy, dv_s_dy, mat_tex_meta[mt + 1], mat_tex_meta[mt + 2]) + mip_bias;
        final_albedo *= sample_arena_trilinear(
            tex_arena, mat_tex_meta[mt + 0], mat_tex_meta[mt + 1], mat_tex_meta[mt + 2], mat_tex_meta[mt + 3], u_s, v_s, alb_lod
        );
    }

    float3 n = geom_n;
    if (mat_tex_meta[mt + 4] >= 0) {
        float nrm_lod = compute_tex_lod(du_s_dx, dv_s_dx, du_s_dy, dv_s_dy, mat_tex_meta[mt + 5], mat_tex_meta[mt + 6]) + mip_bias;
        float3 ts = sample_arena_trilinear(
            tex_arena, mat_tex_meta[mt + 4], mat_tex_meta[mt + 5], mat_tex_meta[mt + 6], mat_tex_meta[mt + 7], u_s, v_s, nrm_lod
        ) * 2.0f - 1.0f;
        float ns = mat_floats[mf + 13];
        float3 ts_s = float3(ts.x * ns, ts.y * ns, max(ts.z, 1e-3f));
        ts_s /= max(length(ts_s), 1e-8f);
        float3 nw = ts_s.x * tang_t + ts_s.y * bitang_b + ts_s.z * geom_n;
        n = nw / max(length(nw), 1e-8f);
        // Horizon guard: pull back-facing perturbed normals back to the visible hemisphere
        float nv_raw = dot(n, v_dir);
        if (nv_raw < 1e-4f) {
            float3 n_corr = n + (1e-4f - nv_raw) * v_dir;
            n = n_corr / max(length(n_corr), 1e-8f);
        }
    }

    float ao = 1.0f;
    float orm_r = 1.0f;
    float orm_m = 1.0f;
    if (mat_tex_meta[mt + 8] >= 0) {
        float orm_lod = compute_tex_lod(du_s_dx, dv_s_dx, du_s_dy, dv_s_dy, mat_tex_meta[mt + 9], mat_tex_meta[mt + 10]) + mip_bias;
        float3 orm = sample_arena_trilinear(
            tex_arena, mat_tex_meta[mt + 8], mat_tex_meta[mt + 9], mat_tex_meta[mt + 10], mat_tex_meta[mt + 11], u_s, v_s, orm_lod
        );
        ao    = clamp(orm.x, 0.0f, 1.0f);
        orm_r = orm.y;
        orm_m = orm.z;
    }
    float final_rough = clamp(mat_floats[mf + 4] * orm_r, 0.04f, 1.0f);
    float final_metal = clamp(mat_floats[mf + 3] * orm_m, 0.0f, 1.0f);
    float ior = max(mat_floats[mf + 5], 1.01f);
    float f0_d = (ior - 1.0f) / (ior + 1.0f);
    f0_d = f0_d * f0_d;
    float3 f0_rgb = mix(float3(f0_d), final_albedo, final_metal);

    float ndotv = clamp(dot(n, v_dir), 1e-4f, 1.0f);
    float2 brdf_ab = sample_brdf_lut_msl(brdf_lut, int(pi[9]), int(pi[10]), ndotv, final_rough);
    float3 f_ss_ess = f0_rgb * brdf_ab.x + brdf_ab.y;
    float ess = clamp(brdf_ab.x + brdf_ab.y, 1e-4f, 1.0f);
    float ems = 1.0f - ess;
    float3 f_avg = f0_rgb + (1.0f - f0_rgb) * (1.0f / 21.0f);
    float3 f_ms_ems = (f_ss_ess * f_avg / max(1.0f - ems * f_avg, float3(1e-5f))) * ems;
    float3 energy_comp = 1.0f + f0_rgb * (1.0f / max(ess, 1e-3f) - 1.0f);

    float3 l_raw = (pi[15] != 0) ? float3(sun_dir_buf[0], sun_dir_buf[1], sun_dir_buf[2]) : float3(pf[2], pf[3], pf[4]);
    float3 l_dir = l_raw / max(length(l_raw), 1e-8f);
    float3 hv_raw = v_dir + l_dir;
    float3 h_dir = hv_raw / max(length(hv_raw), 1e-8f);

    float ndotl = clamp(dot(n, l_dir), 0.0f, 1.0f);
    float ndoth = clamp(dot(n, h_dir), 0.0f, 1.0f);
    float vdoth = clamp(dot(v_dir, h_dir), 0.0f, 1.0f);

    float alpha = final_rough * final_rough;
    float alpha2 = max(alpha * alpha, 1e-6f);
    float d_den = ndoth * ndoth * (alpha2 - 1.0f) + 1.0f;
    float d_ggx = alpha2 / (PI_F * d_den * d_den + 1e-7f);

    float k_dir = ((final_rough + 1.0f) * (final_rough + 1.0f)) * 0.125f;
    float vis_term = 0.25f / ((ndotv * (1.0f - k_dir) + k_dir) * (ndotl * (1.0f - k_dir) + k_dir));

    float om_vh = 1.0f - vdoth;
    float om_vh5 = om_vh * om_vh * om_vh * om_vh * om_vh;
    float3 f_dir = f0_rgb + (1.0f - f0_rgb) * om_vh5;

    float3 kd_dir = (1.0f - f_dir) * (1.0f - final_metal);
    float3 brdf = kd_dir * final_albedo * INV_PI_F + (d_ggx * vis_term) * f_dir * energy_comp;

    float shadow_vis = 1.0f;
    if (pi[11] != 0) {
        shadow_vis = eval_pbr_shadow_pcf(sm_depth, sm_vp, sm_ldir, int(pi[12]), int(pi[13]), int(pi[14]), pf[8], pf[9], pos, geom_n);
    }
    float3 sun_col = (pi[16] != 0) ? float3(sun_col_buf[0], sun_col_buf[1], sun_col_buf[2]) : float3(pf[5], pf[6], pf[7]);
    float3 lo_direct = brdf * sun_col * (ndotl * shadow_vis);

    // Optional punctual lights (PointLight & SpotLight with Karis inverse-square + glTF cone falloff)
    int num_punctual = int(pi[17]);
    for (int li = 0; li < num_punctual; ++li) {
        int lb = li * 4;
        float4 l0 = punctual_lights[lb + 0];
        float4 l1 = punctual_lights[lb + 1];
        float3 to_l = l0.xyz - pos;
        float dist2 = dot(to_l, to_l);
        float rng = max(l0.w, 1e-3f);
        float rng2 = rng * rng;
        if (dist2 < rng2) {
            float inv_d = rsqrt(max(dist2, 1e-8f));
            float3 pl_dir = to_l * inv_d;
            float pl_ndotl = clamp(dot(n, pl_dir), 0.0f, 1.0f);
            if (pl_ndotl > 0.0f) {
                float d_ratio2 = dist2 / rng2;
                float win = clamp(1.0f - d_ratio2 * d_ratio2, 0.0f, 1.0f);
                float atten = (win * win) / (dist2 + 0.05f);
                if (l1.w > 0.5f) {
                    float4 l2 = punctual_lights[lb + 2];
                    float4 l3 = punctual_lights[lb + 3];
                    float cd = dot(-pl_dir, l2.xyz);
                    float spot_t = clamp((cd - l2.w) * l3.x, 0.0f, 1.0f);
                    atten *= (spot_t * spot_t);
                }
                if (atten > 1e-6f) {
                    float3 pl_hv = v_dir + pl_dir;
                    float3 pl_h = pl_hv / max(length(pl_hv), 1e-8f);
                    float pl_nh = clamp(dot(n, pl_h), 0.0f, 1.0f);
                    float pl_vh = clamp(dot(v_dir, pl_h), 0.0f, 1.0f);
                    float pl_dden = pl_nh * pl_nh * (alpha2 - 1.0f) + 1.0f;
                    float pl_d = alpha2 / (PI_F * pl_dden * pl_dden + 1e-7f);
                    float pl_vis = 0.25f / ((ndotv * (1.0f - k_dir) + k_dir) * (pl_ndotl * (1.0f - k_dir) + k_dir));
                    float pl_om = 1.0f - pl_vh;
                    float pl_om5 = pl_om * pl_om * pl_om * pl_om * pl_om;
                    float3 pl_f = f0_rgb + (1.0f - f0_rgb) * pl_om5;
                    float3 pl_kd = (1.0f - pl_f) * (1.0f - final_metal);
                    float3 pl_brdf = pl_kd * final_albedo * INV_PI_F + (pl_d * pl_vis) * pl_f * energy_comp;
                    lo_direct += pl_brdf * l1.xyz * (pl_ndotl * atten);
                }
            }
        }
    }

    // Energy-conserving Split-Sum IBL + Fdez-Aguera multi-scatter GGX compensation (zero double-Fresnel)
    float3 irr = sample_equirect_msl(irr_map, 0, int(pi[4]), int(pi[5]), n);
    float3 refl = 2.0f * dot(n, v_dir) * n - v_dir;
    int num_mips = int(pi[6]);
    int pref_h = int(pi[7]), pref_w = int(pi[8]);
    int mip_stride = 3 * pref_h * pref_w;
    float lod = final_rough * float(max(num_mips - 1, 0));
    int m_lo = clamp(int(floor(lod)), 0, num_mips - 1);
    int m_hi = min(m_lo + 1, num_mips - 1);
    float m_f = lod - float(m_lo);
    float3 p_lo = sample_equirect_msl(pref_mips, m_lo * mip_stride, pref_h, pref_w, refl);
    float3 p_hi = (m_hi == m_lo) ? p_lo : sample_equirect_msl(pref_mips, m_hi * mip_stride, pref_h, pref_w, refl);
    float3 pref_col = mix(p_lo, p_hi, m_f);

    float3 spec_ibl = pref_col * f_ss_ess;
    float3 kd_ibl = max(float3(0.0f), 1.0f - (f_ss_ess + f_ms_ems)) * (1.0f - final_metal);
    float3 ibl_total = spec_ibl + (f_ms_ems + kd_ibl * final_albedo) * irr;
    float3 emission = float3(mat_floats[mf + 10], mat_floats[mf + 11], mat_floats[mf + 12]);

    float3 hdr = lo_direct + ibl_total * ao + emission;
    out_color[pix]   = float4(hdr, 1.0f);
    out_alb_met[pix] = float4(final_albedo, final_metal);
    out_nrm_rgh[pix] = float4(n, final_rough);
    out_wpos_ao[pix] = float4(pos, ao);
}

inline float linearize_ndc_pbr(float ndc_d, float near_v, float far_v, int is_ortho) {
    float d = clamp(ndc_d, 0.0f, 1.0f);
    if (is_ortho != 0) {
        return near_v + d * (far_v - near_v);
    }
    return (near_v * far_v) / max(far_v - d * (far_v - near_v), 1e-6f);
}

inline float3 sample_opaque_rgb_bilinear_pbr(device const float4* img, int w, int h, float su, float sv) {
    float tx = clamp(su, 0.0f, 1.0f) * float(w) - 0.5f;
    float ty = clamp(sv, 0.0f, 1.0f) * float(h) - 0.5f;
    int x0 = int(floor(tx));
    int y0 = int(floor(ty));
    float fx = tx - float(x0);
    float fy = ty - float(y0);

    int cx0 = clamp(x0, 0, w - 1);
    int cx1 = clamp(x0 + 1, 0, w - 1);
    int cy0 = clamp(y0, 0, h - 1);
    int cy1 = clamp(y0 + 1, 0, h - 1);

    float3 c00 = img[cy0 * w + cx0].xyz;
    float3 c10 = img[cy0 * w + cx1].xyz;
    float3 c01 = img[cy1 * w + cx0].xyz;
    float3 c11 = img[cy1 * w + cx1].xyz;

    return ((1.0f - fx) * (1.0f - fy)) * c00
         + (fx * (1.0f - fy)) * c10
         + ((1.0f - fx) * fy) * c01
         + (fx * fy) * c11;
}

inline float screen_edge_fade_pbr(float u, float v, float cw) {
    if (cw <= 0.05f || u <= 0.0f || u >= 1.0f || v <= 0.0f || v >= 1.0f) {
        return 0.0f;
    }
    float dx = min(u, 1.0f - u);
    float dy = min(v, 1.0f - v);
    float wx = clamp(dx * (1.0f / 0.035f), 0.0f, 1.0f);
    float wy = clamp(dy * (1.0f / 0.035f), 0.0f, 1.0f);
    wx = wx * wx * (3.0f - 2.0f * wx);
    wy = wy * wy * (3.0f - 2.0f * wy);
    return wx * wy;
}

inline float fresnel_dielectric_pbr(float cos_i_in, float eta) {
    float c_i = clamp(cos_i_in, 1e-4f, 1.0f);
    float sin2_t = (eta * eta) * max(1.0f - c_i * c_i, 0.0f);
    if (sin2_t >= 1.0f) {
        return 1.0f;
    }
    float c_t = sqrt(max(1.0f - sin2_t, 0.0f));
    float e_ci = eta * c_i;
    float e_ct = eta * c_t;
    float rs = (e_ci - c_t) / max(e_ci + c_t, 1e-7f);
    float rp = (c_i - e_ct) / max(c_i + e_ct, 1e-7f);
    return clamp(0.5f * (rs * rs + rp * rp), 0.0f, 1.0f);
}

inline float3 ball_lens_exit_dir_pbr(float3 v_dir, float3 n, float ior_c, float cos_i) {
    float eta_c = 1.0f / ior_c;
    float k_in = max(1.0f - eta_c * eta_c * (1.0f - cos_i * cos_i), 0.0f);
    float cos_tc = sqrt(k_in);
    float3 t_in_raw = eta_c * (-v_dir) + (eta_c * cos_i - cos_tc) * n;
    float3 t_in_c = t_in_raw / max(length(t_in_raw), 1e-8f);
    float3 nb_raw = n + (2.0f * cos_tc) * t_in_c;
    float3 n_back_c = nb_raw / max(length(nb_raw), 1e-8f);
    float cos_bc = clamp(dot(t_in_c, n_back_c), 1e-4f, 1.0f);
    float k_out_c = 1.0f - (ior_c * ior_c) * (1.0f - cos_bc * cos_bc);
    float3 exit_raw = (k_out_c > 0.0f)
        ? (ior_c * t_in_c - (ior_c * cos_bc - sqrt(max(k_out_c, 0.0f))) * n_back_c)
        : (t_in_c - 2.0f * dot(t_in_c, n_back_c) * n_back_c);
    return exit_raw / max(length(exit_raw), 1e-8f);
}

inline float3 sample_glass_env_pbr(
    device const float* env_map,
    int env_h,
    int env_w,
    float3 dir_in,
    float final_rough,
    float3 wall_bounce,
    float3 floor_bounce
) {
    float3 d = dir_in / max(length(dir_in), 1e-8f);
    float3 c0 = min(sample_equirect_msl(env_map, 0, env_h, env_w, d), float3(3.2f));
    float3 sky_c = c0;
    if (final_rough > 0.06f) {
        float3 up = (fabs(d.y) < 0.99f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
        float3 t1_raw = cross(up, d);
        float3 t1 = t1_raw / max(length(t1_raw), 1e-8f);
        float3 t2 = cross(d, t1);
        float sp = (final_rough - 0.06f) * 0.50f;
        float3 c1 = min(sample_equirect_msl(env_map, 0, env_h, env_w, d + sp * t1), float3(3.2f));
        float3 c2 = min(sample_equirect_msl(env_map, 0, env_h, env_w, d - sp * t1), float3(3.2f));
        float3 c3 = min(sample_equirect_msl(env_map, 0, env_h, env_w, d + sp * t2), float3(3.2f));
        float3 c4 = min(sample_equirect_msl(env_map, 0, env_h, env_w, d - sp * t2), float3(3.2f));
        sky_c = (c0 + c1 + c2 + c3 + c4) * 0.20f;
    }
    float fw_t = clamp((-d.y - 0.08f) * (1.0f / 0.42f), 0.0f, 1.0f);
    float fw = fw_t * fw_t * (3.0f - 2.0f * fw_t);
    float3 indoor_c = mix(wall_bounce, floor_bounce, fw);
    float ty = clamp((d.y - 0.05f) * (1.0f / 0.33f), 0.0f, 1.0f);
    float sky_w = ty * ty * (3.0f - 2.0f * ty);
    return mix(indoor_c, sky_c, sky_w);
}

inline bool raymarch_screen_opaque_pbr(
    float3 origin,
    float3 ray_dir,
    int num_steps,
    float s_min,
    float s_max,
    float thick_base,
    float thick_slope,
    device const float4* vp_mat,
    float3 cam_z,
    float cam_tz,
    device const float* opaque_depth,
    int W,
    int H,
    float near_v,
    float far_v,
    int is_ortho,
    thread float& out_s_hit,
    thread float& out_hit_conf
) {
    float span = s_max - s_min;
    float inv_nm1 = 1.0f / float(max(num_steps - 1, 1));
    float s_prev = 0.0f;
    bool prev_in_front = true;

    for (int k = 0; k < num_steps; ++k) {
        float f = float(k) * inv_nm1;
        float s = s_min + span * (f * f);
        float3 q = origin + s * ray_dir;
        float4 q4 = float4(q, 1.0f);
        float cx = dot(q4, vp_mat[0]);
        float cy = dot(q4, vp_mat[1]);
        float cw = dot(q4, vp_mat[3]);

        bool step_in_front = false;
        if (cw > 0.05f) {
            float inv_w = 1.0f / cw;
            float u = (cx * inv_w + 1.0f) * 0.5f;
            float v = (1.0f - cy * inv_w) * 0.5f;
            if (u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f) {
                int ix = clamp(int(floor(u * float(W))), 0, W - 1);
                int iy = clamp(int(floor(v * float(H))), 0, H - 1);
                float buf_ndc = opaque_depth[iy * W + ix];
                if (buf_ndc >= 0.9999f) {
                    step_in_front = true;
                } else {
                    float z_ray = -(dot(cam_z, q) + cam_tz);
                    float buf_z = linearize_ndc_pbr(buf_ndc, near_v, far_v, is_ortho);
                    float dz = z_ray - buf_z;
                    float thick_s = thick_base + thick_slope * s;
                    if (dz < -0.0015f) {
                        step_in_front = true;
                    } else if (k == 0 && dz >= thick_s) {
                        step_in_front = false;
                    } else if (prev_in_front) {
                        float lo = s_prev;
                        float hi = s;
                        for (int b = 0; b < 4; ++b) {
                            float mid = 0.5f * (lo + hi);
                            float3 qm = origin + mid * ray_dir;
                            float4 qm4 = float4(qm, 1.0f);
                            float mcx = dot(qm4, vp_mat[0]);
                            float mcy = dot(qm4, vp_mat[1]);
                            float mcw = dot(qm4, vp_mat[3]);
                            bool mid_behind = false;
                            if (mcw > 0.05f) {
                                float minv_w = 1.0f / mcw;
                                float mu = (mcx * minv_w + 1.0f) * 0.5f;
                                float mv = (1.0f - mcy * minv_w) * 0.5f;
                                if (mu >= 0.0f && mu <= 1.0f && mv >= 0.0f && mv <= 1.0f) {
                                    int mix_i = clamp(int(floor(mu * float(W))), 0, W - 1);
                                    int miy_i = clamp(int(floor(mv * float(H))), 0, H - 1);
                                    float mb_ndc = opaque_depth[miy_i * W + mix_i];
                                    if (mb_ndc < 0.9999f) {
                                        float mz_ray = -(dot(cam_z, qm) + cam_tz);
                                        float mb_z = linearize_ndc_pbr(mb_ndc, near_v, far_v, is_ortho);
                                        mid_behind = (mz_ray - mb_z) >= -0.0015f;
                                    }
                                }
                            }
                            if (mid_behind) {
                                hi = mid;
                            } else {
                                lo = mid;
                            }
                        }
                        float3 qh = origin + hi * ray_dir;
                        float4 qh4 = float4(qh, 1.0f);
                        float hcw = dot(qh4, vp_mat[3]);
                        if (hcw > 0.05f) {
                            float hinv_w = 1.0f / hcw;
                            float hu = (dot(qh4, vp_mat[0]) * hinv_w + 1.0f) * 0.5f;
                            float hv = (1.0f - dot(qh4, vp_mat[1]) * hinv_w) * 0.5f;
                            if (hu >= 0.0f && hu <= 1.0f && hv >= 0.0f && hv <= 1.0f) {
                                int hix = clamp(int(floor(hu * float(W))), 0, W - 1);
                                int hiy = clamp(int(floor(hv * float(H))), 0, H - 1);
                                float hb_ndc = opaque_depth[hiy * W + hix];
                                if (hb_ndc < 0.9999f) {
                                    float hz_ray = -(dot(cam_z, qh) + cam_tz);
                                    float hb_z = linearize_ndc_pbr(hb_ndc, near_v, far_v, is_ortho);
                                    float h_dz = hz_ray - hb_z;
                                    float thick_h = thick_base + thick_slope * hi;
                                    if (h_dz >= -0.005f && h_dz < thick_h) {
                                        float tc = clamp((max(h_dz, 0.0f) - thick_h * 0.50f) / max(thick_h * 0.50f, 1e-6f), 0.0f, 1.0f);
                                        out_hit_conf = 1.0f - tc * tc * (3.0f - 2.0f * tc);
                                        out_s_hit = hi;
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        prev_in_front = step_in_front;
        s_prev = s;
    }

    out_s_hit = s_max;
    out_hit_conf = 0.0f;
    return false;
}

kernel void shade_glass_pbr_msl(
    device const int*         all_faces       [[buffer(0)]],
    device const int*         tri_mat_id      [[buffer(1)]],
    device const long*        glass_vis       [[buffer(2)]],
    device const float*       glass_bary      [[buffer(3)]],
    device const float*       world_pos       [[buffer(4)]],
    device const float*       world_norm      [[buffer(5)]],
    device const float*       world_tang      [[buffer(6)]],
    device const float*       local_uv        [[buffer(7)]],
    device const float*       mat_floats      [[buffer(8)]],
    device const int*         mat_tex_meta    [[buffer(9)]],
    device const float*       tex_arena       [[buffer(10)]],
    device const float*       env_map         [[buffer(11)]],
    device const float4*      opaque_color    [[buffer(12)]],
    device const float*       opaque_depth    [[buffer(13)]],
    device const float*       cam_eye_buf     [[buffer(14)]],
    device const float4*      view_mat        [[buffer(15)]],
    device const float4*      vp_mat          [[buffer(16)]],
    device const float*       sm_depth        [[buffer(17)]],
    device const float4*      sm_vp           [[buffer(18)]],
    device const float*       sm_ldir         [[buffer(19)]],
    device const float4*      punctual_lights [[buffer(20)]],
    device float4*            out_color       [[buffer(21)]],
    device float4*            out_alb_met     [[buffer(22)]],
    device float4*            out_nrm_rgh     [[buffer(23)]],
    device float4*            out_wpos_ao     [[buffer(24)]],
    device long*              out_vis_tri     [[buffer(25)]],
    device const float*       sun_dir_buf     [[buffer(26)]],
    device const float*       sun_col_buf     [[buffer(27)]],
    constant const long*      pi              [[buffer(28)]],
    constant const float*     pf              [[buffer(29)]],
    uint2                     gid             [[thread_position_in_grid]]
) {
    int W = int(pi[0]);
    int H = int(pi[1]);
    int px_i = int(gid.x);
    int py_i = int(gid.y);
    if (px_i >= W || py_i >= H) {
        return;
    }
    int pix = py_i * W + px_i;
    long tri_id = glass_vis[pix];
    if (tri_id < 0) {
        return;
    }

    long f0 = long(all_faces[tri_id * 3 + 0]);
    long f1 = long(all_faces[tri_id * 3 + 1]);
    long f2 = long(all_faces[tri_id * 3 + 2]);
    int bo = pix * 3;
    float w0 = glass_bary[bo + 0], w1 = glass_bary[bo + 1], w2 = glass_bary[bo + 2];

    float3 pos = w0 * load_f3(world_pos, f0) + w1 * load_f3(world_pos, f1) + w2 * load_f3(world_pos, f2);
    float3 ng_raw = w0 * load_f3(world_norm, f0) + w1 * load_f3(world_norm, f1) + w2 * load_f3(world_norm, f2);
    float3 geom_n = ng_raw / max(length(ng_raw), 1e-8f);

    float4 tg_i = w0 * load_f4(world_tang, f0) + w1 * load_f4(world_tang, f1) + w2 * load_f4(world_tang, f2);
    float3 t_ortho = tg_i.xyz - geom_n * dot(geom_n, tg_i.xyz);
    float t_len = length(t_ortho);
    float3 tang_t;
    if (t_len >= 1e-6f) {
        tang_t = t_ortho / t_len;
    } else {
        float3 up = (fabs(geom_n.y) < 0.99f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
        float3 fb = cross(up, geom_n);
        tang_t = fb / max(length(fb), 1e-8f);
    }
    float hand = (tg_i.w < 0.0f) ? -1.0f : 1.0f;
    float3 bitang_b = hand * cross(geom_n, tang_t);

    float u_raw = w0 * local_uv[f0 * 2 + 0] + w1 * local_uv[f1 * 2 + 0] + w2 * local_uv[f2 * 2 + 0];
    float v_raw = w0 * local_uv[f0 * 2 + 1] + w1 * local_uv[f1 * 2 + 1] + w2 * local_uv[f2 * 2 + 1];

    int mat_id = tri_mat_id[tri_id];
    int mf = mat_id * 18;
    int mt = mat_id * 12;
    float u_s = u_raw * mat_floats[mf + 14];
    float v_s = v_raw * mat_floats[mf + 15];

    int is_ortho = int(pi[18]);
    float3 cam_eye = float3(cam_eye_buf[0], cam_eye_buf[1], cam_eye_buf[2]);
    float3 v_dir;
    if (is_ortho != 0) {
        float3 vd_o = -view_mat[2].xyz;
        v_dir = vd_o / max(length(vd_o), 1e-8f);
    } else {
        float3 vd_raw = cam_eye - pos;
        v_dir = vd_raw / max(length(vd_raw), 1e-8f);
    }

    float3 final_albedo = float3(mat_floats[mf + 0], mat_floats[mf + 1], mat_floats[mf + 2]);
    if (mat_tex_meta[mt + 0] >= 0) {
        final_albedo *= sample_arena_repeat(tex_arena, mat_tex_meta[mt + 0], mat_tex_meta[mt + 1], mat_tex_meta[mt + 2], u_s, v_s);
    }

    float3 n = geom_n;
    if (mat_tex_meta[mt + 4] >= 0) {
        float3 ts = sample_arena_repeat(tex_arena, mat_tex_meta[mt + 4], mat_tex_meta[mt + 5], mat_tex_meta[mt + 6], u_s, v_s) * 2.0f - 1.0f;
        float ns = mat_floats[mf + 13];
        float3 ts_s = float3(ts.x * ns, ts.y * ns, max(ts.z, 1e-3f));
        ts_s /= max(length(ts_s), 1e-8f);
        float3 nw = ts_s.x * tang_t + ts_s.y * bitang_b + ts_s.z * geom_n;
        n = nw / max(length(nw), 1e-8f);
        float nv_raw = dot(n, v_dir);
        if (nv_raw < 1e-4f) {
            float3 n_corr = n + (1e-4f - nv_raw) * v_dir;
            n = n_corr / max(length(n_corr), 1e-8f);
        }
    }

    float orm_r = 1.0f;
    if (mat_tex_meta[mt + 8] >= 0) {
        orm_r = sample_arena_repeat(tex_arena, mat_tex_meta[mt + 8], mat_tex_meta[mt + 9], mat_tex_meta[mt + 10], u_s, v_s).y;
    }
    float final_rough = clamp(mat_floats[mf + 4] * orm_r, 0.02f, 1.0f);
    float ior = max(mat_floats[mf + 5], 1.01f);
    float transmission = clamp(mat_floats[mf + 6], 0.0f, 1.0f);
    float3 absorb = clamp(float3(mat_floats[mf + 7], mat_floats[mf + 8], mat_floats[mf + 9]), float3(0.01f), float3(1.0f));
    float3 emission = float3(mat_floats[mf + 10], mat_floats[mf + 11], mat_floats[mf + 12]);
    float thickness = max(mat_floats[mf + 16], 0.02f);
    float dispersion = max(mat_floats[mf + 17], 0.0f);

    // 1. Exact Unpolarized Dielectric Fresnel & Two-Surface Ball-Lens Snell Refraction
    float cos_i = clamp(dot(n, v_dir), 1e-4f, 1.0f);
    float eta = 1.0f / ior;
    float k_in = max(1.0f - eta * eta * (1.0f - cos_i * cos_i), 0.0f);
    float cos_t = sqrt(k_in);
    float f_front = fresnel_dielectric_pbr(cos_i, eta);

    float3 t_in_raw = eta * (-v_dir) + (eta * cos_i - cos_t) * n;
    float3 t_in = t_in_raw / max(length(t_in_raw), 1e-8f);
    float chord = thickness * cos_t;
    float3 p_exit = pos + chord * t_in;

    float3 nb_raw = n + (2.0f * cos_t) * t_in;
    float3 n_back = nb_raw / max(length(nb_raw), 1e-8f);
    float cos_b = clamp(dot(t_in, n_back), 1e-4f, 1.0f);
    float k_out = 1.0f - (ior * ior) * (1.0f - cos_b * cos_b);
    float3 t_exit_raw = (k_out > 0.0f)
        ? (ior * t_in - (ior * cos_b - sqrt(max(k_out, 0.0f))) * n_back)
        : (t_in - 2.0f * dot(t_in, n_back) * n_back);
    float3 t_exit_g = t_exit_raw / max(length(t_exit_raw), 1e-8f);
    float f_back = fresnel_dielectric_pbr(cos_b, ior);

    int env_h = int(pi[2]);
    int env_w = int(pi[3]);
    float near_v = pf[11];
    float far_v = pf[12];
    float3 cam_z = view_mat[2].xyz;
    float cam_tz = view_mat[2].w;

    float3 prev_hdr = opaque_color[pix].xyz;
    float3 nadir = sample_equirect_msl(env_map, 0, env_h, env_w, float3(0.0f, -1.0f, 0.0f));
    float3 zenith = min(sample_equirect_msl(env_map, 0, env_h, env_w, float3(0.0f, 1.0f, 0.0f)), float3(2.0f));
    float3 wall_bounce = 0.5f * (nadir * 0.45f) + 0.5f * min(prev_hdr, float3(0.20f));
    float3 floor_bounce = 0.45f * wall_bounce + 0.28f * zenith;

    // 2. 20-Step Post-Bisected Screen-Space Raymarched Refraction + Depth-Coherent Cauchy Chromatic Dispersion
    float s_hit_refr = 14.0f;
    float conf_refr = 0.0f;
    bool hit_refr = raymarch_screen_opaque_pbr(
        p_exit, t_exit_g, 20, 0.04f, 14.0f, 0.40f, 0.085f,
        vp_mat, cam_z, cam_tz, opaque_depth, W, H, near_v, far_v, is_ortho, s_hit_refr, conf_refr
    );

    bool has_disp = (dispersion > 1e-4f);
    float3 t_exit_r = has_disp ? ball_lens_exit_dir_pbr(v_dir, n, max(1.01f, ior - dispersion), cos_i) : t_exit_g;
    float3 t_exit_b = has_disp ? ball_lens_exit_dir_pbr(v_dir, n, ior + dispersion, cos_i) : t_exit_g;

    float3 env_g = sample_glass_env_pbr(env_map, env_h, env_w, t_exit_g, final_rough, wall_bounce, floor_bounce);
    float env_r_ch = has_disp ? sample_glass_env_pbr(env_map, env_h, env_w, t_exit_r, final_rough, wall_bounce, floor_bounce).x : env_g.x;
    float env_b_ch = has_disp ? sample_glass_env_pbr(env_map, env_h, env_w, t_exit_b, final_rough, wall_bounce, floor_bounce).z : env_g.z;
    float3 refr_col = float3(env_r_ch, env_g.y, env_b_ch);

    if (hit_refr) {
        float rough_refr_fade = (1.0f - clamp((final_rough - 0.35f) * (1.0f / 0.55f), 0.0f, 1.0f)) * conf_refr;
        float4 qg4 = float4(p_exit + s_hit_refr * t_exit_g, 1.0f);
        float cwg = dot(qg4, vp_mat[3]);
        float iwg = 1.0f / max(cwg, 1e-6f);
        float ug = (dot(qg4, vp_mat[0]) * iwg + 1.0f) * 0.5f;
        float vg = (1.0f - dot(qg4, vp_mat[1]) * iwg) * 0.5f;
        float wg = screen_edge_fade_pbr(ug, vg, cwg) * rough_refr_fade;
        float3 col_g = sample_opaque_rgb_bilinear_pbr(opaque_color, W, H, ug, vg);

        if (!has_disp) {
            refr_col = mix(refr_col, col_g, wg);
        } else {
            int ixg = clamp(int(floor(ug * float(W))), 0, W - 1);
            int iyg = clamp(int(floor(vg * float(H))), 0, H - 1);
            float bzg = linearize_ndc_pbr(opaque_depth[iyg * W + ixg], near_v, far_v, is_ortho);

            float4 qr4 = float4(p_exit + s_hit_refr * t_exit_r, 1.0f);
            float cwr = dot(qr4, vp_mat[3]);
            float iwr = 1.0f / max(cwr, 1e-6f);
            float ur_raw = (dot(qr4, vp_mat[0]) * iwr + 1.0f) * 0.5f;
            float vr_raw = (1.0f - dot(qr4, vp_mat[1]) * iwr) * 0.5f;
            int ixr = clamp(int(floor(ur_raw * float(W))), 0, W - 1);
            int iyr = clamp(int(floor(vr_raw * float(H))), 0, H - 1);
            float ndcr = opaque_depth[iyr * W + ixr];
            float tr_coh = clamp((fabs(linearize_ndc_pbr(ndcr, near_v, far_v, is_ortho) - bzg) - 0.12f) * (1.0f / 0.24f), 0.0f, 1.0f);
            float coh_r = (cwr > 0.05f && ndcr < 0.9999f) ? (1.0f - tr_coh * tr_coh * (3.0f - 2.0f * tr_coh)) : 0.0f;
            float ur = mix(ug, ur_raw, coh_r);
            float vr = mix(vg, vr_raw, coh_r);
            float wr = screen_edge_fade_pbr(ur, vr, mix(cwg, cwr, coh_r)) * rough_refr_fade;
            float col_r = sample_opaque_rgb_bilinear_pbr(opaque_color, W, H, ur, vr).x;

            float4 qb4 = float4(p_exit + s_hit_refr * t_exit_b, 1.0f);
            float cwb = dot(qb4, vp_mat[3]);
            float iwb = 1.0f / max(cwb, 1e-6f);
            float ub_raw = (dot(qb4, vp_mat[0]) * iwb + 1.0f) * 0.5f;
            float vb_raw = (1.0f - dot(qb4, vp_mat[1]) * iwb) * 0.5f;
            int ixb = clamp(int(floor(ub_raw * float(W))), 0, W - 1);
            int iyb = clamp(int(floor(vb_raw * float(H))), 0, H - 1);
            float ndcb = opaque_depth[iyb * W + ixb];
            float tb_coh = clamp((fabs(linearize_ndc_pbr(ndcb, near_v, far_v, is_ortho) - bzg) - 0.12f) * (1.0f / 0.24f), 0.0f, 1.0f);
            float coh_b = (cwb > 0.05f && ndcb < 0.9999f) ? (1.0f - tb_coh * tb_coh * (3.0f - 2.0f * tb_coh)) : 0.0f;
            float ub = mix(ug, ub_raw, coh_b);
            float vb = mix(vg, vb_raw, coh_b);
            float wb = screen_edge_fade_pbr(ub, vb, mix(cwg, cwb, coh_b)) * rough_refr_fade;
            float col_b = sample_opaque_rgb_bilinear_pbr(opaque_color, W, H, ub, vb).z;

            refr_col = float3(
                mix(env_r_ch, col_r, wr),
                mix(env_g.y,  col_g.y, wg),
                mix(env_b_ch, col_b, wb)
            );
        }
    }

    // 3. Sphere-Chord Beer-Lambert + 14-Step Post-Bisected Screen-Space Front Reflection + Concave Internal Bounce
    float3 beer = exp(-(1.0f - absorb) * (chord * 1.85f)) * final_albedo;

    float3 refl_raw = 2.0f * dot(n, v_dir) * n - v_dir;
    float3 refl = refl_raw / max(length(refl_raw), 1e-8f);
    float3 refl_col = sample_glass_env_pbr(env_map, env_h, env_w, refl, final_rough, wall_bounce, floor_bounce);
    float s_hit_refl = 12.0f;
    float conf_refl = 0.0f;
    bool hit_refl = raymarch_screen_opaque_pbr(
        pos, refl, 14, 0.04f, 12.0f, 0.35f, 0.08f,
        vp_mat, cam_z, cam_tz, opaque_depth, W, H, near_v, far_v, is_ortho, s_hit_refl, conf_refl
    );
    if (hit_refl) {
        float4 qf4 = float4(pos + s_hit_refl * refl, 1.0f);
        float cwf = dot(qf4, vp_mat[3]);
        float iwf = 1.0f / max(cwf, 1e-6f);
        float uf = (dot(qf4, vp_mat[0]) * iwf + 1.0f) * 0.5f;
        float vf = (1.0f - dot(qf4, vp_mat[1]) * iwf) * 0.5f;
        float t_rf = clamp((final_rough - 0.15f) * (1.0f / 0.55f), 0.0f, 1.0f);
        float rough_refl_w = (1.0f - t_rf * t_rf * (3.0f - 2.0f * t_rf)) * conf_refl;
        float wf = screen_edge_fade_pbr(uf, vf, cwf) * rough_refl_w;
        float3 ss_refl = sample_opaque_rgb_bilinear_pbr(opaque_color, W, H, uf, vf);
        refl_col = mix(refl_col, ss_refl, wf);
    }

    float3 refl_in_raw = t_in - 2.0f * dot(t_in, n_back) * n_back;
    float3 refl_in = refl_in_raw / max(length(refl_in_raw), 1e-8f);
    float back_env_rough = clamp(final_rough * 1.5f + 0.04f, 0.04f, 1.0f);
    float3 back_env_col = sample_glass_env_pbr(env_map, env_h, env_w, refl_in, back_env_rough, wall_bounce, floor_bounce);

    // 4. Shadow-Tested Sun Catchlight + All Punctual Lights (Front Convex + Back Concave)
    float shadow_vis = 1.0f;
    if (pi[11] != 0) {
        shadow_vis = eval_pbr_shadow_pcf(sm_depth, sm_vp, sm_ldir, int(pi[12]), int(pi[13]), int(pi[14]), pf[8], pf[9], pos, geom_n);
    }

    float3 l_raw = (pi[15] != 0) ? float3(sun_dir_buf[0], sun_dir_buf[1], sun_dir_buf[2]) : float3(pf[2], pf[3], pf[4]);
    float3 l_dir = l_raw / max(length(l_raw), 1e-8f);
    float3 sun_c = (pi[16] != 0) ? float3(sun_col_buf[0], sun_col_buf[1], sun_col_buf[2]) : float3(pf[5], pf[6], pf[7]);

    float spec_rough = max(final_rough, 0.065f);
    float alpha = spec_rough * spec_rough;
    float alpha2 = max(alpha * alpha, 1e-6f);
    float k_dir = ((spec_rough + 1.0f) * (spec_rough + 1.0f)) * 0.125f;

    float3 hv_raw = v_dir + l_dir;
    float3 h_dir = hv_raw / max(length(hv_raw), 1e-8f);
    float ndotl = clamp(dot(n, l_dir), 0.0f, 1.0f);
    float ndoth = clamp(dot(n, h_dir), 0.0f, 1.0f);
    float vdoth = clamp(dot(v_dir, h_dir), 1e-4f, 1.0f);
    float d_den = ndoth * ndoth * (alpha2 - 1.0f) + 1.0f;
    float d_ggx = alpha2 / (PI_F * d_den * d_den + 1e-7f);
    float vis_term = 0.25f / ((cos_i * (1.0f - k_dir) + k_dir) * (ndotl * (1.0f - k_dir) + k_dir));
    float f_sun = fresnel_dielectric_pbr(vdoth, eta);
    float3 sun_spec = min(sun_c * (d_ggx * vis_term * f_sun * ndotl), float3(24.0f)) * shadow_vis;

    // Subtle inverted concave back-surface sun highlight
    float3 n_in = -n_back;
    float3 v_in = -t_in;
    float back_rough = clamp(final_rough * 2.0f + 0.09f, 0.10f, 1.0f);
    float b_alpha = back_rough * back_rough;
    float b_alpha2 = max(b_alpha * b_alpha, 1e-6f);
    float b_k = ((back_rough + 1.0f) * (back_rough + 1.0f)) * 0.125f;

    float3 hb_raw = v_in + l_dir;
    float3 h_back = hb_raw / max(length(hb_raw), 1e-8f);
    float ndotl_b = clamp(dot(n_in, l_dir), 0.0f, 1.0f);
    float ndoth_b = clamp(dot(n_in, h_back), 0.0f, 1.0f);
    float db_den = ndoth_b * ndoth_b * (b_alpha2 - 1.0f) + 1.0f;
    float db_ggx = b_alpha2 / (PI_F * db_den * db_den + 1e-7f);
    float vis_b = 0.25f / ((cos_b * (1.0f - b_k) + b_k) * (ndotl_b * (1.0f - b_k) + b_k));
    float3 back_sun_spec = (1.0f - f_front) * beer * beer * min(sun_c * (db_ggx * vis_b * f_back * ndotl_b), float3(4.0f)) * (0.5f * shadow_vis);

    float3 punctual_spec = float3(0.0f);
    int num_punctual = int(pi[17]);
    for (int li = 0; li < num_punctual; ++li) {
        int lb = li * 4;
        float4 l0 = punctual_lights[lb + 0];
        float4 l1 = punctual_lights[lb + 1];
        float rng = max(l0.w, 1e-3f);
        float rng2 = rng * rng;

        // Front convex catchlight
        float3 to_l = l0.xyz - pos;
        float dist2 = dot(to_l, to_l);
        if (dist2 < rng2) {
            float3 pl_dir = to_l * rsqrt(max(dist2, 1e-8f));
            float pl_ndotl = clamp(dot(n, pl_dir), 0.0f, 1.0f);
            if (pl_ndotl > 0.0f) {
                float d_ratio2 = dist2 / rng2;
                float win = clamp(1.0f - d_ratio2 * d_ratio2, 0.0f, 1.0f);
                float atten = (win * win) / (dist2 + 0.05f);
                if (l1.w > 0.5f) {
                    float4 l2 = punctual_lights[lb + 2];
                    float4 l3 = punctual_lights[lb + 3];
                    float cd = dot(-pl_dir, l2.xyz);
                    float spot_t = clamp((cd - l2.w) * l3.x, 0.0f, 1.0f);
                    atten *= (spot_t * spot_t);
                }
                if (atten > 1e-6f) {
                    float3 pl_hv = v_dir + pl_dir;
                    float3 pl_h = pl_hv / max(length(pl_hv), 1e-8f);
                    float pl_nh = clamp(dot(n, pl_h), 0.0f, 1.0f);
                    float pl_vh = clamp(dot(v_dir, pl_h), 1e-4f, 1.0f);
                    float pl_dden = pl_nh * pl_nh * (alpha2 - 1.0f) + 1.0f;
                    float pl_d = alpha2 / (PI_F * pl_dden * pl_dden + 1e-7f);
                    float pl_vis = 0.25f / ((cos_i * (1.0f - k_dir) + k_dir) * (pl_ndotl * (1.0f - k_dir) + k_dir));
                    float pl_f = fresnel_dielectric_pbr(pl_vh, eta);
                    punctual_spec += min(l1.xyz * (pl_d * pl_vis * pl_f * pl_ndotl * atten), float3(20.0f));
                }
            }
        }

        // Concave back-surface catchlight
        float3 to_lb = l0.xyz - p_exit;
        float dist2_b = dot(to_lb, to_lb);
        if (dist2_b < rng2) {
            float3 pl_dir_b = to_lb * rsqrt(max(dist2_b, 1e-8f));
            float pl_ndotl_b = clamp(dot(n_in, pl_dir_b), 0.0f, 1.0f);
            if (pl_ndotl_b > 0.0f) {
                float d_ratio2_b = dist2_b / rng2;
                float win_b = clamp(1.0f - d_ratio2_b * d_ratio2_b, 0.0f, 1.0f);
                float atten_b = (win_b * win_b) / (dist2_b + 0.05f);
                if (l1.w > 0.5f) {
                    float4 l2 = punctual_lights[lb + 2];
                    float4 l3 = punctual_lights[lb + 3];
                    float cd_b = dot(-pl_dir_b, l2.xyz);
                    float spot_tb = clamp((cd_b - l2.w) * l3.x, 0.0f, 1.0f);
                    atten_b *= (spot_tb * spot_tb);
                }
                if (atten_b > 1e-6f) {
                    float3 pl_hvb = v_in + pl_dir_b;
                    float3 pl_hb = pl_hvb / max(length(pl_hvb), 1e-8f);
                    float pl_nh_b = clamp(dot(n_in, pl_hb), 0.0f, 1.0f);
                    float pl_dden_b = pl_nh_b * pl_nh_b * (b_alpha2 - 1.0f) + 1.0f;
                    float pl_db = b_alpha2 / (PI_F * pl_dden_b * pl_dden_b + 1e-7f);
                    float pl_vis_b = 0.25f / ((cos_b * (1.0f - b_k) + b_k) * (pl_ndotl_b * (1.0f - b_k) + b_k));
                    float3 b_sp = min(l1.xyz * (pl_db * pl_vis_b * f_back * pl_ndotl_b * atten_b), float3(4.0f));
                    punctual_spec += (1.0f - f_front) * beer * beer * b_sp * 0.5f;
                }
            }
        }
    }

    float3 transmitted = (1.0f - f_front) * (1.0f - f_back) * refr_col * beer;
    float3 back_bounce = (1.0f - f_front) * f_back * beer * beer * back_env_col;
    float3 glass_hdr = transmitted + back_bounce + f_front * refl_col + sun_spec + back_sun_spec + punctual_spec + emission;

    out_color[pix]   = float4(mix(prev_hdr, glass_hdr, transmission), 1.0f);
    out_alb_met[pix] = float4(final_albedo * (1.0f - transmission), 0.0f);
    out_nrm_rgh[pix] = float4(n, mix(final_rough, 1.0f, transmission));
    out_wpos_ao[pix] = float4(pos, 1.0f);
    out_vis_tri[pix] = tri_id;
}

inline int pos_mod_pbr(int a, int m) {
    int r = a % m;
    return (r < 0) ? (r + m) : r;
}

inline float frac_pos_pbr(float x) {
    return x - floor(x);
}

[[clang::noinline]] float hash2d_f01_pbr(long ix, long iy, long seed) {
    ulong k1 = 6364136223846793005UL;
    ulong k2 = 1442695040888963407UL;
    ulong k3 = 2685821657736338717UL;
    ulong s = (ulong(seed) * 0x9E3779B97F4A7C15UL) & 0x7FFFFFFFFFFFFFFFUL;
    ulong h = (ulong(ix) * k1) ^ (ulong(iy) * k2) ^ s;
    h = (h ^ (h >> 30)) * k3;
    h = (h ^ (h >> 27)) * k1;
    h = h ^ (h >> 31);
    return float(h & 0xFFFFFFUL) * (1.0f / 16777216.0f);
}

[[clang::noinline]] float perlin2d_pbr(float gu, float gv, int pu, int pv, long seed) {
    float su = gu * float(pu);
    float sv = gv * float(pv);
    float su_fl = floor(su);
    float sv_fl = floor(sv);
    float fx = su - su_fl;
    float fy = sv - sv_fl;

    int ix0 = pos_mod_pbr(int(su_fl), pu);
    int iy0 = pos_mod_pbr(int(sv_fl), pv);
    int ix1 = pos_mod_pbr(ix0 + 1, pu);
    int iy1 = pos_mod_pbr(iy0 + 1, pv);

    float a00 = hash2d_f01_pbr(long(ix0), long(iy0), seed) * (2.0f * PI_F);
    float a10 = hash2d_f01_pbr(long(ix1), long(iy0), seed) * (2.0f * PI_F);
    float a01 = hash2d_f01_pbr(long(ix0), long(iy1), seed) * (2.0f * PI_F);
    float a11 = hash2d_f01_pbr(long(ix1), long(iy1), seed) * (2.0f * PI_F);

    float fx1 = fx - 1.0f;
    float fy1 = fy - 1.0f;
    float n00 = cos(a00) * fx + sin(a00) * fy;
    float n10 = cos(a10) * fx1 + sin(a10) * fy;
    float n01 = cos(a01) * fx + sin(a01) * fy1;
    float n11 = cos(a11) * fx1 + sin(a11) * fy1;

    float ux = fx * fx * fx * (fx * (fx * 6.0f - 15.0f) + 10.0f);
    float uy = fy * fy * fy * (fy * (fy * 6.0f - 15.0f) + 10.0f);
    float nx0 = n00 + ux * (n10 - n00);
    float nx1 = n01 + ux * (n11 - n01);
    return clamp(0.5f + 0.70710678f * (nx0 + uy * (nx1 - nx0)), 0.0f, 1.0f);
}

[[clang::noinline]] float perlin_fbm_pbr(float gu, float gv, int base_pu, int base_pv, int octaves, float persistence, long seed) {
    float acc = 0.0f;
    float amp = 1.0f;
    float amp_sum = 0.0f;
    int pu = max(base_pu, 1);
    int pv = max(base_pv, 1);
    #pragma clang loop unroll(disable)
    for (int i = 0; i < octaves; ++i) {
        acc += amp * (perlin2d_pbr(gu, gv, pu, pv, seed + long(i) * 131L) - 0.5f);
        amp_sum += amp;
        amp *= persistence;
        pu *= 2;
        pv *= 2;
    }
    return clamp(0.5f + acc / max(amp_sum * 0.72f, 1e-6f), 0.0f, 1.0f);
}

[[clang::noinline]] float worley2d_pbr(float gu, float gv, int pu, int pv, float jitter, long seed) {
    float su = gu * float(pu);
    float sv = gv * float(pv);
    float su_fl = floor(su);
    float sv_fl = floor(sv);
    float fx = su - su_fl;
    float fy = sv - sv_fl;
    int ix0 = pos_mod_pbr(int(su_fl), pu);
    int iy0 = pos_mod_pbr(int(sv_fl), pv);
    float half_j = 0.5f * jitter;

    float min_d2 = 10.0f;
    #pragma clang loop unroll(disable)
    for (int dy = -1; dy <= 1; ++dy) {
        long ny = long(pos_mod_pbr(iy0 + dy, pv));
        #pragma clang loop unroll(disable)
        for (int dx = -1; dx <= 1; ++dx) {
            long nx = long(pos_mod_pbr(ix0 + dx, pu));
            float jx = 0.5f - half_j + jitter * hash2d_f01_pbr(nx, ny, seed);
            float jy = 0.5f - half_j + jitter * hash2d_f01_pbr(nx, ny, seed + 7919L);
            float ddx = float(dx) + jx - fx;
            float ddy = float(dy) + jy - fy;
            min_d2 = min(min_d2, ddx * ddx + ddy * ddy);
        }
    }
    return clamp(sqrt(min_d2), 0.0f, 1.0f);
}

kernel void gen_pbr_texture_pass1_msl(
    device float*         out_albedo [[buffer(0)]],
    device float*         out_orm    [[buffer(1)]],
    device float*         out_height [[buffer(2)]],
    constant const long*  pi         [[buffer(3)]],
    constant const float* pf         [[buffer(4)]],
    uint2                 gid        [[thread_position_in_grid]]
) {
    int S = int(pi[0]);
    int kind = int(pi[1]);
    int px = int(gid.x);
    int py = int(gid.y);
    if (px >= S || py >= S) {
        return;
    }
    int pix = py * S + px;
    int N = S * S;
    float gu = (float(px) + 0.5f) / float(S);
    float gv = 1.0f - (float(py) + 0.5f) / float(S);

    float3 alb = float3(0.5f);
    float3 orm = float3(1.0f, 0.5f, 0.0f);
    float h_val = 0.0f;

    if (kind == 0) {
        int courses = 4;
        int blocks_x = 2;
        long cy_i = long(pos_mod_pbr(int(floor(gv * float(courses))), courses));
        float fy = frac_pos_pbr(gv * float(courses));
        float stagger = float(cy_i % 2L) * 0.5f;
        float u_stag = frac_pos_pbr(gu * float(blocks_x) + stagger);
        long cx_i = long(pos_mod_pbr(int(floor((gu + stagger / float(blocks_x)) * float(blocks_x))), blocks_x));

        float du_blk = hash2d_f01_pbr(cx_i, cy_i, 101L);
        float dv_blk = hash2d_f01_pbr(cx_i, cy_i, 203L);
        float block_var = (hash2d_f01_pbr(cx_i, cy_i, 307L) - 0.5f) * 0.11f;

        float gu_b = frac_pos_pbr(gu + du_blk);
        float gv_b = frac_pos_pbr(gv + dv_blk);

        float warp_u = perlin_fbm_pbr(gu_b, gv_b, 3, 3, 3, 0.55f, 11L) - 0.5f;
        float warp_v = perlin_fbm_pbr(gu_b, gv_b, 3, 4, 3, 0.55f, 23L) - 0.5f;
        float wu = gu_b + 0.055f * warp_u;
        float wv = gv_b + 0.032f * warp_v;

        float strata = perlin_fbm_pbr(wu, wv, 2, 10, 4, 0.52f, 37L);
        float fine = perlin_fbm_pbr(gu_b + 0.02f * warp_u, gv_b + 0.02f * warp_v, 10, 10, 4, 0.50f, 53L);

        float dist_x = min(u_stag, 1.0f - u_stag);
        float dist_y = min(fy, 1.0f - fy) * (float(blocks_x) / float(courses));
        float edge_d = min(dist_x, dist_y) + 0.0028f * (fine - 0.5f);
        float stone_mask = clamp((edge_d - 0.020f) / (0.046f - 0.020f), 0.0f, 1.0f);
        stone_mask = stone_mask * stone_mask * (3.0f - 2.0f * stone_mask);

        float pore_zone = perlin_fbm_pbr(wu, wv, 5, 7, 3, 0.52f, 71L);
        float band_gate = clamp((0.62f - strata) / 0.30f, 0.0f, 1.0f);
        float zone_gate = clamp((pore_zone - 0.43f) / 0.27f, 0.0f, 1.0f) * (0.30f + 0.70f * band_gate);

        float w_med = worley2d_pbr(wu + 0.022f * (fine - 0.5f), wv + 0.010f * (strata - 0.5f), 14, 38, 0.88f, 89L);
        float vug_med = clamp((0.29f - w_med) / 0.17f, 0.0f, 1.0f);
        vug_med *= vug_med;

        float w_fine = worley2d_pbr(wu + 0.012f * (strata - 0.5f), wv, 26, 62, 0.90f, 113L);
        float p_fine = perlin2d_pbr(gu_b, gv_b, 28, 56, 131L);
        float vug_fine = clamp((0.25f - w_fine) / 0.14f, 0.0f, 1.0f) * clamp((p_fine - 0.42f) / 0.30f, 0.0f, 1.0f);

        float pores = clamp((0.75f * vug_med + 0.45f * vug_fine) * zone_gate, 0.0f, 1.0f) * stone_mask;
        float strata_vein = (1.0f - pow(max(abs(2.0f * strata - 1.0f), 1e-4f), 0.65f)) * 0.18f;

        h_val = stone_mask * (0.86f + 0.085f * strata + 0.055f * fine) - 0.14f * pores;

        float3 stone_col_a = float3(0.85f, 0.77f, 0.64f);
        float3 stone_col_b = float3(0.68f, 0.58f, 0.46f);
        float3 mortar_col  = float3(0.43f, 0.39f, 0.34f);
        float t_str = clamp(0.56f * strata + 0.36f * fine - strata_vein + block_var, 0.0f, 1.0f);
        float3 stone_rgb = (stone_col_b + (stone_col_a - stone_col_b) * t_str) * (1.0f - 0.16f * pores);
        alb = clamp(mortar_col + (stone_rgb - mortar_col) * stone_mask, float3(0.0f), float3(1.0f));

        float ao = clamp(0.48f + 0.50f * stone_mask - 0.22f * pores, 0.22f, 1.0f);
        float rough = clamp(0.90f - 0.24f * stone_mask + 0.11f * pores + 0.06f * (1.0f - strata), 0.45f, 0.96f);
        orm = float3(ao, rough, 0.0f);
    } else if (kind == 1) {
        long sx_i = long(pos_mod_pbr(int(floor(gu * 2.0f)), 2));
        long sy_i = long(pos_mod_pbr(int(floor(gv * 2.0f)), 2));
        float tu = frac_pos_pbr(gu * 2.0f);
        float tv = frac_pos_pbr(gv * 2.0f);
        float d_seam = min(min(tu, 1.0f - tu), min(tv, 1.0f - tv));
        float slab_mask = clamp((d_seam - 0.008f) / 0.016f, 0.0f, 1.0f);
        slab_mask = slab_mask * slab_mask * (3.0f - 2.0f * slab_mask);

        float du_s = hash2d_f01_pbr(sx_i, sy_i, 503L);
        float dv_s = hash2d_f01_pbr(sx_i, sy_i, 607L);
        float slab_tint = (hash2d_f01_pbr(sx_i, sy_i, 709L) - 0.5f) * 0.04f;
        float gu_s = frac_pos_pbr(gu + du_s);
        float gv_s = frac_pos_pbr(gv + dv_s);

        float warp_u = perlin_fbm_pbr(gu_s, gv_s, 2, 2, 4, 0.55f, 17L) - 0.5f;
        float warp_v = perlin_fbm_pbr(gu_s, gv_s, 3, 2, 4, 0.55f, 29L) - 0.5f;
        float wu = gu_s + 0.14f * warp_u;
        float wv = gv_s + 0.14f * warp_v;

        float turb_main = perlin_fbm_pbr(wu, wv, 3, 2, 4, 0.54f, 43L);
        float phase_main = (gu_s * 2.0f + gv_s * 1.0f) + 1.45f * (turb_main - 0.5f);
        float vein_slate = pow(clamp(1.0f - pow(max(abs(sin(PI_F * phase_main)), 1e-4f), 0.42f), 0.0f, 1.0f), 2.6f) * slab_mask;

        float turb_sec = perlin_fbm_pbr(wu + 0.06f * warp_v, wv - 0.06f * warp_u, 6, 4, 3, 0.50f, 67L);
        float phase_sec = (gu_s * 3.0f - gv_s * 2.0f) + 1.25f * (turb_sec - 0.5f);
        float vein_wisp = pow(clamp(1.0f - pow(max(abs(sin(PI_F * phase_sec)), 1e-4f), 0.48f), 0.0f, 1.0f), 2.2f) * 0.28f * slab_mask;

        float turb_gold = perlin_fbm_pbr(wu - 0.05f * warp_u, wv + 0.08f * warp_v, 4, 3, 4, 0.52f, 83L);
        float phase_gold = (gu_s * 2.0f - gv_s * 1.0f) + 1.35f * (turb_gold - 0.5f);
        float vein_gold = pow(clamp(1.0f - pow(max(abs(sin(PI_F * phase_gold)), 1e-4f), 0.26f), 0.0f, 1.0f), 4.0f) * slab_mask;

        float cloud = perlin_fbm_pbr(gu_s, gv_s, 4, 4, 3, 0.50f, 97L);
        h_val = slab_mask * (1.0f - 0.038f * vein_slate - 0.022f * vein_gold + 0.012f * cloud);

        float3 ivory_a = float3(0.94f, 0.92f, 0.88f);
        float3 ivory_b = float3(0.87f, 0.85f, 0.81f);
        float3 slate_col = float3(0.46f, 0.48f, 0.52f);
        float3 gold_col  = float3(0.78f, 0.64f, 0.36f);
        float3 grout_col = float3(0.36f, 0.35f, 0.33f);

        float c_t = clamp(cloud + slab_tint, 0.0f, 1.0f);
        float3 base_rgb = ivory_b + (ivory_a - ivory_b) * c_t;
        float slate_w = clamp(0.58f * vein_slate + vein_wisp, 0.0f, 0.65f);
        base_rgb = base_rgb * (1.0f - slate_w) + slate_col * slate_w;
        float gold_w = 0.55f * vein_gold;
        base_rgb = base_rgb * (1.0f - gold_w) + gold_col * gold_w;
        alb = clamp(grout_col + (base_rgb - grout_col) * slab_mask, float3(0.0f), float3(1.0f));

        float ao = clamp(0.58f + 0.41f * slab_mask, 0.4f, 1.0f);
        float rough_slab = 0.075f + 0.02f * cloud + 0.20f * vein_slate + 0.15f * vein_gold;
        float rough = clamp(0.62f + (rough_slab - 0.62f) * slab_mask, 0.05f, 0.85f);
        float metal = clamp(0.25f * vein_gold * slab_mask, 0.0f, 1.0f);
        orm = float3(ao, rough, metal);
    } else if (kind == 2) {
        float3 bc = float3(pf[0], pf[1], pf[2]);
        float grooves = perlin_fbm_pbr(gu, gv, 4, 96, 3, 0.52f, 149L);
        float patina = perlin_fbm_pbr(gu, gv, 4, 4, 3, 0.50f, 173L);
        h_val = 0.82f * grooves + 0.18f * patina;

        float mod_f = 0.94f + 0.09f * grooves + 0.04f * (patina - 0.5f);
        alb = clamp(bc * mod_f, float3(0.0f), float3(1.0f));
        float ao = clamp(0.95f + 0.05f * grooves, 0.88f, 1.0f);
        float rough = clamp(0.18f + 0.08f * (1.0f - grooves) + 0.04f * patina, 0.08f, 0.45f);
        orm = float3(ao, rough, 1.0f);
    } else {
        float3 bc = float3(pf[0], pf[1], pf[2]);
        float tu = gu * 24.0f;
        float tv = gv * 24.0f;
        float iu = floor(tu);
        float iv = floor(tv);
        float fu = frac_pos_pbr(tu);
        float fv = frac_pos_pbr(tv);
        float warp_over = (fmod(iu + iv, 2.0f) == 0.0f) ? 1.0f : 0.0f;
        float prof_u = pow(max(sin(fu * PI_F), 0.0f), 0.65f);
        float prof_v = pow(max(sin(fv * PI_F), 0.0f), 0.65f);
        float thread_h = warp_over * (prof_u * (0.75f + 0.25f * prof_v)) + (1.0f - warp_over) * (prof_v * (0.75f + 0.25f * prof_u));
        float macro = perlin_fbm_pbr(gu, gv, 3, 4, 3, 0.52f, 197L);
        h_val = 0.85f * thread_h + 0.15f * macro;

        float shade = 0.84f + 0.22f * thread_h + 0.08f * (macro - 0.5f) + (warp_over - 0.5f) * 0.04f;
        alb = clamp(bc * shade, float3(0.0f), float3(1.0f));
        float ao = clamp(0.76f + 0.24f * thread_h, 0.65f, 1.0f);
        float rough = clamp(0.74f - 0.16f * thread_h + 0.05f * macro, 0.45f, 0.90f);
        orm = float3(ao, rough, 0.0f);
    }

    out_albedo[0 * N + pix] = alb.x;
    out_albedo[1 * N + pix] = alb.y;
    out_albedo[2 * N + pix] = alb.z;
    out_orm[0 * N + pix] = orm.x;
    out_orm[1 * N + pix] = orm.y;
    out_orm[2 * N + pix] = orm.z;
    out_height[pix] = h_val;
}

kernel void height_to_normal_msl(
    device const float* in_height  [[buffer(0)]],
    device float*       out_normal [[buffer(1)]],
    constant const int& S          [[buffer(2)]],
    constant const float& strength [[buffer(3)]],
    uint2               gid        [[thread_position_in_grid]]
) {
    int px = int(gid.x);
    int py = int(gid.y);
    if (px >= S || py >= S) {
        return;
    }
    int xm = (px - 1 + S) % S;
    int xp = (px + 1) % S;
    int ym = (py - 1 + S) % S;
    int yp = (py + 1) % S;

    float scale = 0.5f * float(S) / 256.0f;
    float dh_du = (in_height[py * S + xp] - in_height[py * S + xm]) * scale;
    float dh_dv = (in_height[ym * S + px] - in_height[yp * S + px]) * scale;
    float3 n = normalize(float3(-dh_du * strength, -dh_dv * strength, 1.0f));
    float3 rgb = clamp(0.5f * n + 0.5f, float3(0.0f), float3(1.0f));

    int pix = py * S + px;
    int N = S * S;
    out_normal[0 * N + pix] = rgb.x;
    out_normal[1 * N + pix] = rgb.y;
    out_normal[2 * N + pix] = rgb.z;
}
"""


@lru_cache(maxsize=1)
def get_metal_pbr_library() -> Any:
    """JIT-compile and cache the TorchGFX MSL multi-material G-Buffer + PBR deferred shader library."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("Metal PBR shaders require an available MPS backend.")
    return torch.mps.compile_shader(_MSL_PBR_SOURCE)


class _PBRMetalCache:
    """Caches static concatenated local-space scene buffers, packed mipmapped texture arenas, and GPU scratch buffers."""

    def __init__(self) -> None:
        self.geom_sig: tuple[Any, ...] | None = None
        self.geom_refs: tuple[Tensor, ...] = ()
        self.geom_data: tuple[Tensor, ...] | None = None
        self.tex_sig: tuple[Any, ...] | None = None
        self.tex_refs: tuple[Tensor, ...] = ()
        self.tex_arena: Tensor | None = None
        self.tex_map: dict[int, tuple[int, int, int, int]] = {}
        self.mat_sig: tuple[Any, ...] | None = None
        self.mat_refs: tuple[Tensor, ...] = ()
        self.mat_floats_t: Tensor | None = None
        self.mat_meta_t: Tensor | None = None
        self.light_sig: tuple[Any, ...] | None = None
        self.light_refs: tuple[Tensor, ...] = ()
        self.light_buf_t: Tensor | None = None

        self.v_cap: int = 0
        self.f_cap: int = 0
        self.p_cap: int = 0
        self.t_cap: int = 0
        self.pair_cap: int = 0
        self.w_pos: Tensor | None = None
        self.w_norm: Tensor | None = None
        self.w_tang: Tensor | None = None
        self.clip_p: Tensor | None = None
        self.boxes: Tensor | None = None
        self.geom: Tensor | None = None
        self.inv_w: Tensor | None = None
        self.clip_w: Tensor | None = None
        self.counters: Tensor | None = None
        self.tile_counts: Tensor | None = None
        self.tile_offsets: Tensor | None = None
        self.tile_cursors: Tensor | None = None
        self.tile_pairs: Tensor | None = None
        self.bary: Tensor | None = None
        self.glass_vis: Tensor | None = None
        self.glass_depth: Tensor | None = None
        self.op_col_copy: Tensor | None = None
        self.op_dep_copy: Tensor | None = None
        self.dummy_f: Tensor | None = None
        self.dummy_f4x4: Tensor | None = None
        self.eye4: Tensor | None = None

    def ensure_scratch(self, num_v: int, num_f: int, num_pix: int, num_tiles: int, dev: torch.device) -> None:
        if self.w_pos is None or self.w_pos.device != dev or self.v_cap < num_v:
            vc = max(16384, 1 << (max(num_v, 1) - 1).bit_length())
            self.v_cap = vc
            self.w_pos = torch.empty((vc, 3), dtype=torch.float32, device=dev)
            self.w_norm = torch.empty((vc, 3), dtype=torch.float32, device=dev)
            self.w_tang = torch.empty((vc, 4), dtype=torch.float32, device=dev)
            self.clip_p = torch.empty((vc, 4), dtype=torch.float32, device=dev)
        need_f = max(num_f * 3, 1)
        if self.boxes is None or self.boxes.device != dev or self.f_cap < need_f:
            fc = max(32768, 1 << (need_f - 1).bit_length())
            self.f_cap = fc
            self.boxes = torch.empty((fc, 4), dtype=torch.int16, device=dev)
            self.geom = torch.empty((fc * 3, 4), dtype=torch.float32, device=dev)
            self.inv_w = torch.empty((fc, 4), dtype=torch.float32, device=dev)
            self.clip_w = torch.empty((fc * 3, 4), dtype=torch.float32, device=dev)
            self.counters = torch.zeros((4,), dtype=torch.int32, device=dev)
            self.dummy_f = torch.zeros((4,), dtype=torch.float32, device=dev)
            self.dummy_f4x4 = torch.zeros((4, 4), dtype=torch.float32, device=dev)
            self.eye4 = torch.eye(4, dtype=torch.float32, device=dev)
        if self.tile_counts is None or self.tile_counts.device != dev or self.t_cap < num_tiles + 1:
            tc = max(4096, 1 << max(num_tiles, 1).bit_length())
            self.t_cap = tc
            self.tile_counts = torch.empty((tc,), dtype=torch.int32, device=dev)
            self.tile_offsets = torch.empty((tc + 1,), dtype=torch.int32, device=dev)
            self.tile_cursors = torch.empty((tc,), dtype=torch.int32, device=dev)
        need_pairs = max(262144, num_f * 16, num_tiles * 64)
        if self.tile_pairs is None or self.tile_pairs.device != dev or self.pair_cap < need_pairs:
            prc = max(262144, 1 << (need_pairs - 1).bit_length())
            self.pair_cap = prc
            self.tile_pairs = torch.empty((prc,), dtype=torch.int32, device=dev)
        if self.bary is None or self.bary.device != dev or self.p_cap < num_pix:
            pc = max(262144, num_pix)
            self.p_cap = pc
            self.bary = torch.empty((pc, 3), dtype=torch.float32, device=dev)
            self.glass_vis = torch.empty((pc,), dtype=torch.int64, device=dev)
            self.glass_depth = torch.empty((pc,), dtype=torch.float32, device=dev)
            self.op_col_copy = torch.empty((pc, 4), dtype=torch.float32, device=dev)
            self.op_dep_copy = torch.empty((pc,), dtype=torch.float32, device=dev)

    def get_scene_geometry(
        self,
        instances: Sequence[tuple[Mesh, Tensor | None, PBRMaterial]],
        dev: torch.device,
    ) -> tuple[Tensor, ...]:
        sig_parts: list[Any] = [dev.type, dev.index or 0, len(instances)]
        for mesh, _, mat in instances:
            tr_val = float(mat.transmission.detach().item()) if isinstance(mat.transmission, Tensor) else float(mat.transmission)
            sig_parts.extend(
                [
                    getattr(mesh, "_revision", -1),
                    mesh.vertices.data_ptr(),
                    mesh.vertices._version,
                    int(mesh.vertices.shape[0]),
                    mesh.faces.data_ptr(),
                    mesh.faces._version,
                    int(mesh.faces.shape[0]),
                    mesh.normals.data_ptr(),
                    mesh.normals._version,
                    mesh.uvs.data_ptr(),
                    mesh.uvs._version,
                    tr_val > 0.0,
                ]
            )
        sig = tuple(sig_parts)
        if self.geom_sig == sig and self.geom_data is not None:
            return self.geom_data

        pos_l: list[Tensor] = []
        nrm_l: list[Tensor] = []
        tng_l: list[Tensor] = []
        uv_l: list[Tensor] = []
        v_inst_l: list[Tensor] = []
        all_faces_l: list[Tensor] = []
        tri_mat_l: list[Tensor] = []
        op_faces_l: list[Tensor] = []
        op_glob_l: list[Tensor] = []
        tr_faces_l: list[Tensor] = []
        tr_glob_l: list[Tensor] = []

        v_off = 0
        f_off = 0
        for idx, (mesh, _, mat) in enumerate(instances):
            nv = int(mesh.vertices.shape[0])
            nf = int(mesh.faces.shape[0])
            pos_l.append(mesh.vertices.to(dev, dtype=torch.float32))
            nrm_l.append(mesh.normals.to(dev, dtype=torch.float32))
            tng_l.append(compute_tangents(mesh).to(dev, dtype=torch.float32))
            uv_l.append(mesh.uvs.to(dev, dtype=torch.float32))
            v_inst_l.append(torch.full((nv,), idx, dtype=torch.int32, device=dev))

            f_shifted = mesh.faces.to(dev, dtype=torch.int32) + v_off
            g_ids = torch.arange(f_off, f_off + nf, dtype=torch.int32, device=dev)
            all_faces_l.append(f_shifted)
            tri_mat_l.append(torch.full((nf,), idx, dtype=torch.int32, device=dev))
            tr_val = float(mat.transmission.detach().item()) if isinstance(mat.transmission, Tensor) else float(mat.transmission)
            if tr_val > 0.0:
                tr_faces_l.append(f_shifted)
                tr_glob_l.append(g_ids)
            else:
                op_faces_l.append(f_shifted)
                op_glob_l.append(g_ids)

            v_off += nv
            f_off += nf

        empty_f = torch.empty((0, 3), dtype=torch.int32, device=dev)
        empty_i = torch.empty((0,), dtype=torch.int32, device=dev)
        packed = (
            torch.cat(pos_l, dim=0).contiguous(),
            torch.cat(nrm_l, dim=0).contiguous(),
            torch.cat(tng_l, dim=0).contiguous(),
            torch.cat(uv_l, dim=0).contiguous(),
            torch.cat(v_inst_l, dim=0).contiguous(),
            torch.cat(all_faces_l, dim=0).contiguous() if all_faces_l else empty_f,
            torch.cat(tri_mat_l, dim=0).contiguous() if tri_mat_l else empty_i,
            torch.cat(op_faces_l, dim=0).contiguous() if op_faces_l else empty_f,
            torch.cat(op_glob_l, dim=0).contiguous() if op_glob_l else empty_i,
            torch.cat(tr_faces_l, dim=0).contiguous() if tr_faces_l else empty_f,
            torch.cat(tr_glob_l, dim=0).contiguous() if tr_glob_l else empty_i,
        )
        self.geom_sig = sig
        self.geom_refs = tuple(
            t.detach()
            for mesh, _, _ in instances
            for t in (mesh.vertices, mesh.faces, mesh.normals, mesh.uvs)
        )
        self.geom_data = packed
        return packed

    def get_texture_arena(
        self,
        instances: Sequence[tuple[Mesh, Tensor | None, PBRMaterial]],
        dev: torch.device,
    ) -> tuple[Tensor, list[int]]:
        unique_list: list[Tensor] = []
        seen_ptrs: dict[int, int] = {}
        for _, _, mat in instances:
            for tex_obj in (mat.albedo_map, mat.normal_map, mat.orm_map):
                if tex_obj is not None:
                    t = tex_obj.data
                    ptr = t.data_ptr()
                    if ptr not in seen_ptrs:
                        seen_ptrs[ptr] = len(unique_list)
                        unique_list.append(t)

        sig = (
            dev.type,
            dev.index or 0,
            *((t.data_ptr(), t._version, int(t.shape[1]), int(t.shape[2])) for t in unique_list),
        )
        if self.tex_sig != sig or self.tex_arena is None:
            if not unique_list:
                self.tex_arena = torch.zeros((4,), dtype=torch.float32, device=dev)
                self.tex_map = {}
            else:
                chunks: list[Tensor] = []
                tmap: dict[int, tuple[int, int, int, int]] = {}
                off = 0
                for t in unique_list:
                    td = t.detach().to(dev, dtype=torch.float32)
                    if td.shape[0] == 1:
                        td = td.expand(3, -1, -1)
                    elif td.shape[0] > 3:
                        td = td[:3]
                    base_h, base_w = int(td.shape[1]), int(td.shape[2])
                    mip0_off = off
                    num_mips = 0
                    cur = td
                    mh, mw = base_h, base_w
                    while True:
                        flat = cur.contiguous().reshape(-1)
                        chunks.append(flat)
                        off += int(flat.numel())
                        num_mips += 1
                        if mh < 2 or mw < 2:
                            break
                        if (mh & 1) == 0 and (mw & 1) == 0:
                            cur = F.avg_pool2d(cur.unsqueeze(0), kernel_size=2, stride=2).squeeze(0)
                        else:
                            cur = F.interpolate(
                                cur.unsqueeze(0), size=(mh >> 1, mw >> 1), mode="bilinear", align_corners=False
                            ).squeeze(0)
                        mh >>= 1
                        mw >>= 1
                    tmap[t.data_ptr()] = (mip0_off, base_h, base_w, num_mips)
                self.tex_arena = torch.cat(chunks, dim=0).contiguous()
                self.tex_map = tmap
            self.tex_sig = sig
            self.tex_refs = tuple(t.detach() for t in unique_list)

        meta_ints: list[int] = []
        for _, _, mat in instances:
            for tex_obj in (mat.albedo_map, mat.normal_map, mat.orm_map):
                if tex_obj is None:
                    meta_ints.extend([-1, 0, 0, 0])
                else:
                    o, h_t, w_t, nm = self.tex_map[tex_obj.data.data_ptr()]
                    meta_ints.extend([o, h_t, w_t, nm])
        return self.tex_arena, meta_ints


_PBR_CACHE_POOL: dict[tuple[str, int], _PBRMetalCache] = {}


def _get_pbr_cache(dev: torch.device) -> _PBRMetalCache:
    key = (dev.type, dev.index or 0)
    cache = _PBR_CACHE_POOL.get(key)
    if cache is None:
        cache = _PBRMetalCache()
        _PBR_CACHE_POOL[key] = cache
    return cache


def clear_pbr_caches() -> None:
    """Release cached tangent vectors, packed mipmap texture arenas, and Metal G-Buffer scratch buffers."""
    _TANGENT_CACHE.clear()
    _PBR_CACHE_POOL.clear()


# ---------------------------------------------------------------------------
# 6. Dual-Backend `PBRPipeline(nn.Module)` (Differentiable PyTorch + Zero-Sync Metal)
# ---------------------------------------------------------------------------


def _as_scalar_float(v: float | int | Tensor) -> float:
    if isinstance(v, Tensor):
        return float(v.detach().cpu().reshape(-1)[0].item())
    return float(v)


def _as_vec2_tuple(v: tuple[float, float] | Tensor) -> tuple[float, float]:
    if isinstance(v, Tensor):
        vals = v.detach().cpu().reshape(-1).tolist()
        return (float(vals[0]), float(vals[1]))
    return (float(v[0]), float(v[1]))


def _as_vec3_tuple(v: tuple[float, float, float] | Tensor) -> tuple[float, float, float]:
    if isinstance(v, Tensor):
        vals = v.detach().cpu().reshape(-1).tolist()
        return (float(vals[0]), float(vals[1]), float(vals[2]))
    return (float(v[0]), float(v[1]), float(vals_2 := v[2]))


def _cache_token(v: Any) -> Any:
    """Zero-sync cache signature token for float, tuple, or GPU Tensor values."""
    if isinstance(v, Tensor):
        return ("T", v.data_ptr(), v._version, tuple(v.shape))
    if isinstance(v, tuple):
        return tuple(float(x) for x in v)
    return float(v)


def _sample_mip_bilinear_repeat_pytorch(mip: Tensor, uv: Tensor) -> Tensor:
    """Differentiable exact modulo-wrapped (`wrap="repeat"`) bilinear gather on a `(3, H, W)` mip tensor."""
    mh = int(mip.shape[1])
    mw = int(mip.shape[2])
    uw = uv[:, 0] - torch.floor(uv[:, 0])
    vw = uv[:, 1] - torch.floor(uv[:, 1])
    ix = uw * float(mw) - 0.5
    iy = (1.0 - vw) * float(mh) - 0.5

    x0_f = torch.floor(ix)
    y0_f = torch.floor(iy)
    tx = (ix - x0_f).unsqueeze(-1)
    ty = (iy - y0_f).unsqueeze(-1)

    cx0 = torch.remainder(x0_f.to(torch.int64), mw)
    cx1 = torch.remainder(cx0 + 1, mw)
    cy0 = torch.remainder(y0_f.to(torch.int64), mh)
    cy1 = torch.remainder(cy0 + 1, mh)

    c00 = mip[:, cy0, cx0].transpose(0, 1)
    c10 = mip[:, cy0, cx1].transpose(0, 1)
    c01 = mip[:, cy1, cx0].transpose(0, 1)
    c11 = mip[:, cy1, cx1].transpose(0, 1)

    c0 = c00 + tx * (c10 - c00)
    c1 = c01 + tx * (c11 - c01)
    return c0 + ty * (c1 - c0)


def _sample_tex_trilinear_repeat_pytorch(
    tex: Texture2D,
    uv: Tensor,
    du_dx: Tensor,
    dv_dx: Tensor,
    du_dy: Tensor,
    dv_dy: Tensor,
    mip_bias: float = 0.0,
) -> Tensor:
    """Differentiable trilinear mipmapped `wrap="repeat"` texture sampler matching `sample_arena_trilinear`."""
    td = tex.data.to(dtype=torch.float32)
    if td.shape[0] == 1:
        td = td.expand(3, -1, -1)
    elif td.shape[0] > 3:
        td = td[:3]
    base_h, base_w = int(td.shape[1]), int(td.shape[2])
    if base_h < 2 or base_w < 2 or uv.shape[0] == 0:
        return _sample_mip_bilinear_repeat_pytorch(td, uv)

    if _mk.METAL_ENABLED and uv.device.type == "mps" and torch.backends.mps.is_available():
        return sample_tex_trilinear_metal(tex, uv, du_dx, dv_dx, du_dy, dv_dy, mip_bias=mip_bias)

    tw_f = float(base_w)
    th_f = float(base_h)
    rx2 = (du_dx * tw_f).square() + (dv_dx * th_f).square()
    ry2 = (du_dy * tw_f).square() + (dv_dy * th_f).square()
    raw_lod = 0.5 * torch.log2(torch.maximum(rx2, ry2).clamp(min=1e-8)) + float(mip_bias)

    mips: list[Tensor] = [td]
    cur = td
    mh, mw = base_h, base_w
    while mh >= 2 and mw >= 2:
        if (mh & 1) == 0 and (mw & 1) == 0:
            cur = F.avg_pool2d(cur.unsqueeze(0), kernel_size=2, stride=2).squeeze(0)
        else:
            cur = F.interpolate(
                cur.unsqueeze(0), size=(mh >> 1, mw >> 1), mode="bilinear", align_corners=False
            ).squeeze(0)
        mips.append(cur)
        mh >>= 1
        mw >>= 1

    num_mips = len(mips)
    clod = raw_lod.clamp(0.0, float(num_mips - 1))
    m_lo = torch.floor(clod).to(torch.int64).clamp(0, num_mips - 1)
    m_hi = (m_lo + 1).clamp(max=num_mips - 1)
    m_f = (clod - m_lo.to(torch.float32)).unsqueeze(-1)

    lo_min = int(m_lo.min().item())
    hi_max = int(m_hi.max().item())
    if lo_min == 0 and hi_max == 0:
        return _sample_mip_bilinear_repeat_pytorch(mips[0], uv)

    n_frag = uv.shape[0]
    c_lo = torch.zeros((n_frag, 3), dtype=torch.float32, device=uv.device)
    c_hi = torch.zeros((n_frag, 3), dtype=torch.float32, device=uv.device)
    for lvl in range(lo_min, hi_max + 1):
        mask_lo = m_lo == lvl
        mask_hi = m_hi == lvl
        mask_any = mask_lo | mask_hi
        if not bool(mask_any.any()):
            continue
        sel = torch.nonzero(mask_any, as_tuple=False).squeeze(-1)
        sampled = _sample_mip_bilinear_repeat_pytorch(mips[lvl], uv[sel])
        sel3 = sel.unsqueeze(1).expand(-1, 3)
        if bool(mask_lo[sel].all()):
            c_lo = c_lo.scatter(0, sel3, sampled)
        elif bool(mask_lo[sel].any()):
            sub_lo = mask_lo[sel]
            c_lo = c_lo.scatter(0, sel[sub_lo].unsqueeze(1).expand(-1, 3), sampled[sub_lo])
        if bool(mask_hi[sel].all()):
            c_hi = c_hi.scatter(0, sel3, sampled)
        elif bool(mask_hi[sel].any()):
            sub_hi = mask_hi[sel]
            c_hi = c_hi.scatter(0, sel[sub_hi].unsqueeze(1).expand(-1, 3), sampled[sub_hi])

    return c_lo + m_f * (c_hi - c_lo)


def _unpack_scene_inputs(
    instances_or_scene: Any,
    env: EnvironmentIBL | None,
    point_lights: Sequence[Any] | None,
    spot_lights: Sequence[Any] | None,
    dev: torch.device,
) -> tuple[Sequence[tuple[Mesh, Tensor | None, PBRMaterial]], EnvironmentIBL, Sequence[Any], Sequence[Any]]:
    """Accept either a sequence of `(mesh, model, mat)` tuples or a unified `Scene` container."""
    if hasattr(instances_or_scene, "to_render_tuples") and hasattr(instances_or_scene, "point_lights"):
        inst_tuples = instances_or_scene.to_render_tuples(device=dev)
        p_lights = point_lights if point_lights is not None else getattr(instances_or_scene, "point_lights", ())
        s_lights = spot_lights if spot_lights is not None else getattr(instances_or_scene, "spot_lights", ())
        resolved_env = env if env is not None else getattr(instances_or_scene, "env", None)
        if resolved_env is None:
            raise ValueError("PBRPipeline requires an EnvironmentIBL (either via `env=` or `scene.env`).")
        return inst_tuples, resolved_env, p_lights or (), s_lights or ()
    if env is None:
        raise ValueError("PBRPipeline requires an EnvironmentIBL `env`.")
    return instances_or_scene, env, point_lights or (), spot_lights or ()


def _fresnel_dielectric_pytorch(cos_i_in: Tensor, eta: Tensor) -> Tensor:
    """Exact unpolarized dielectric Fresnel `(Rs + Rp) * 0.5` matching `fresnel_dielectric_pbr`."""
    c_i = cos_i_in.clamp(1e-4, 1.0)
    sin2_t = (eta * eta) * (1.0 - c_i * c_i).clamp(min=0.0)
    c_t = torch.sqrt((1.0 - sin2_t).clamp(min=0.0))
    e_ci = eta * c_i
    e_ct = eta * c_t
    rs = (e_ci - c_t) / (e_ci + c_t).clamp(min=1e-7)
    rp = (c_i - e_ct) / (c_i + e_ct).clamp(min=1e-7)
    f_val = (0.5 * (rs * rs + rp * rp)).clamp(0.0, 1.0)
    return torch.where(sin2_t >= 1.0, torch.ones_like(f_val), f_val)


def _ball_lens_exit_dir_pytorch(v_dir: Tensor, n: Tensor, ior_c: Tensor, cos_i: Tensor) -> Tensor:
    """Two-surface ball-lens exit Snell direction matching `ball_lens_exit_dir_pbr`."""
    eta_c = 1.0 / ior_c
    k_in = (1.0 - eta_c * eta_c * (1.0 - cos_i * cos_i)).clamp(min=0.0)
    cos_tc = torch.sqrt(k_in)
    t_in_c = normalize(eta_c * (-v_dir) + (eta_c * cos_i - cos_tc) * n)
    n_back_c = normalize(n + (2.0 * cos_tc) * t_in_c)
    cos_bc = (t_in_c * n_back_c).sum(dim=-1, keepdim=True).clamp(1e-4, 1.0)
    k_out_c = 1.0 - (ior_c * ior_c) * (1.0 - cos_bc * cos_bc)
    refr_dir = ior_c * t_in_c - (ior_c * cos_bc - torch.sqrt(k_out_c.clamp(min=0.0))) * n_back_c
    tir_dir = t_in_c - 2.0 * (t_in_c * n_back_c).sum(dim=-1, keepdim=True) * n_back_c
    return normalize(torch.where(k_out_c > 0.0, refr_dir, tir_dir))


def _sample_opaque_rgb_bilinear_pytorch(opaque_col_2d: Tensor, u: Tensor, v: Tensor) -> Tensor:
    """Clamped `[0, 1]^2` bilinear gather on `(H, W, 4)` opaque HDR buffer matching `sample_opaque_rgb_bilinear_pbr`."""
    h, w = int(opaque_col_2d.shape[0]), int(opaque_col_2d.shape[1])
    tx = u.clamp(0.0, 1.0) * float(w) - 0.5
    ty = v.clamp(0.0, 1.0) * float(h) - 0.5
    x0_f = torch.floor(tx)
    y0_f = torch.floor(ty)
    fx = (tx - x0_f).unsqueeze(-1)
    fy = (ty - y0_f).unsqueeze(-1)

    x0 = x0_f.to(torch.int64)
    y0 = y0_f.to(torch.int64)
    cx0 = x0.clamp(0, w - 1)
    cx1 = (x0 + 1).clamp(0, w - 1)
    cy0 = y0.clamp(0, h - 1)
    cy1 = (y0 + 1).clamp(0, h - 1)

    c00 = opaque_col_2d[cy0, cx0, :3]
    c10 = opaque_col_2d[cy0, cx1, :3]
    c01 = opaque_col_2d[cy1, cx0, :3]
    c11 = opaque_col_2d[cy1, cx1, :3]

    return (
        ((1.0 - fx) * (1.0 - fy)) * c00
        + (fx * (1.0 - fy)) * c10
        + ((1.0 - fx) * fy) * c01
        + (fx * fy) * c11
    )


def _screen_edge_fade_pytorch(u: Tensor, v: Tensor, cw: Tensor) -> Tensor:
    """Smooth screen-border Hermite fade matching `screen_edge_fade_pbr`."""
    valid = (cw > 0.05) & (u > 0.0) & (u < 1.0) & (v > 0.0) & (v < 1.0)
    dx = torch.minimum(u, 1.0 - u)
    dy = torch.minimum(v, 1.0 - v)
    wx = (dx * (1.0 / 0.035)).clamp(0.0, 1.0)
    wy = (dy * (1.0 / 0.035)).clamp(0.0, 1.0)
    wx = wx * wx * (3.0 - 2.0 * wx)
    wy = wy * wy * (3.0 - 2.0 * wy)
    return torch.where(valid, wx * wy, torch.zeros_like(wx))


def _sample_glass_env_pytorch(
    env_map: Tensor,
    dir_in: Tensor,
    final_rough: Tensor,
    wall_bounce: Tensor,
    floor_bounce: Tensor,
) -> Tensor:
    """Full-brightness `env_map` lookup + roughness cone blur + underground indoor bounce matching `sample_glass_env_pbr`."""
    d = normalize(dir_in)
    c0 = sample_equirect(env_map, d).clamp(max=3.2)
    if bool((final_rough.detach() > 0.06).any()) or final_rough.requires_grad:
        up = torch.where(
            d[:, 1:2].abs() < 0.99,
            torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=d.device),
            torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=d.device),
        )
        t1 = normalize(torch.linalg.cross(up, d))
        t2 = torch.linalg.cross(d, t1)
        sp = ((final_rough - 0.06) * 0.50).clamp(min=0.0)
        c1 = sample_equirect(env_map, d + sp * t1).clamp(max=3.2)
        c2 = sample_equirect(env_map, d - sp * t1).clamp(max=3.2)
        c3 = sample_equirect(env_map, d + sp * t2).clamp(max=3.2)
        c4 = sample_equirect(env_map, d - sp * t2).clamp(max=3.2)
        c_blur = (c0 + c1 + c2 + c3 + c4) * 0.20
        sky_c = torch.where(final_rough > 0.06, c_blur, c0)
    else:
        sky_c = c0
    fw_t = ((-d[:, 1:2] - 0.08) * (1.0 / 0.42)).clamp(0.0, 1.0)
    fw = fw_t * fw_t * (3.0 - 2.0 * fw_t)
    indoor_c = wall_bounce * (1.0 - fw) + floor_bounce * fw
    ty = ((d[:, 1:2] - 0.05) * (1.0 / 0.33)).clamp(0.0, 1.0)
    sky_w = ty * ty * (3.0 - 2.0 * ty)
    return indoor_c * (1.0 - sky_w) + sky_c * sky_w


def _linearize_ndc_pytorch(ndc_d: Tensor, near_v: float, far_v: float, is_ortho: bool) -> Tensor:
    d = ndc_d.clamp(0.0, 1.0)
    if is_ortho:
        return near_v + d * (far_v - near_v)
    return (near_v * far_v) / (far_v - d * (far_v - near_v)).clamp(min=1e-6)


def _raymarch_screen_opaque_pytorch(
    origin: Tensor,
    ray_dir: Tensor,
    num_steps: int,
    s_min: float,
    s_max: float,
    thick_base: float,
    thick_slope: float,
    vp: Tensor,
    cam_z: Tensor,
    cam_tz: Tensor,
    opaque_dep_2d: Tensor,
    near_v: float,
    far_v: float,
    is_ortho: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Quadratic 3D-to-screen-space raymarch + 4-step post-bisected zero-crossing matching `raymarch_screen_opaque_pbr`."""
    h, w = int(opaque_dep_2d.shape[0]), int(opaque_dep_2d.shape[1])
    n_rays = int(origin.shape[0])
    dev = origin.device

    hit = torch.zeros((n_rays,), dtype=torch.bool, device=dev)
    out_s = torch.full((n_rays,), float(s_max), dtype=torch.float32, device=dev)
    out_conf = torch.zeros((n_rays,), dtype=torch.float32, device=dev)
    prev_in_front = torch.ones((n_rays,), dtype=torch.bool, device=dev)
    s_prev = 0.0
    span = float(s_max - s_min)
    inv_nm1 = 1.0 / float(max(num_steps - 1, 1))
    vp_t = vp.transpose(0, 1)

    for k in range(num_steps):
        f = float(k) * inv_nm1
        s = float(s_min) + span * (f * f)
        thick_s = float(thick_base) + float(thick_slope) * s
        q = origin + s * ray_dir
        cx = q[:, 0] * vp_t[0, 0] + q[:, 1] * vp_t[1, 0] + q[:, 2] * vp_t[2, 0] + vp_t[3, 0]
        cy = q[:, 0] * vp_t[0, 1] + q[:, 1] * vp_t[1, 1] + q[:, 2] * vp_t[2, 1] + vp_t[3, 1]
        cw = q[:, 0] * vp_t[0, 3] + q[:, 1] * vp_t[1, 3] + q[:, 2] * vp_t[2, 3] + vp_t[3, 3]
        inv_w = 1.0 / cw.clamp(min=1e-6)
        u = (cx * inv_w + 1.0) * 0.5
        v = (1.0 - cy * inv_w) * 0.5
        in_uv = (cw > 0.05) & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
        ix = torch.floor(u * float(w)).to(torch.int64).clamp(0, w - 1)
        iy = torch.floor(v * float(h)).to(torch.int64).clamp(0, h - 1)
        buf_ndc = opaque_dep_2d[iy, ix]
        is_sky = buf_ndc >= 0.9999
        z_ray = -((q * cam_z).sum(dim=-1) + cam_tz)
        buf_z = _linearize_ndc_pytorch(buf_ndc, near_v, far_v, is_ortho)
        dz = z_ray - buf_z

        step_in_front = in_uv & (is_sky | (dz < -0.0015))
        if k == 0:
            cand = (~hit) & in_uv & (~is_sky) & (dz >= -0.0015) & (dz < thick_s)
        else:
            cand = (~hit) & in_uv & (~is_sky) & (dz >= -0.0015) & prev_in_front

        if bool(cand.any()):
            ci = torch.nonzero(cand, as_tuple=False).squeeze(-1)
            orig_c = origin[ci]
            dir_c = ray_dir[ci]
            lo = torch.full((ci.shape[0],), float(s_prev), dtype=torch.float32, device=dev)
            hi = torch.full((ci.shape[0],), float(s), dtype=torch.float32, device=dev)
            for _ in range(4):
                mid = 0.5 * (lo + hi)
                qm = orig_c + mid.unsqueeze(-1) * dir_c
                mcx = qm[:, 0] * vp_t[0, 0] + qm[:, 1] * vp_t[1, 0] + qm[:, 2] * vp_t[2, 0] + vp_t[3, 0]
                mcy = qm[:, 0] * vp_t[0, 1] + qm[:, 1] * vp_t[1, 1] + qm[:, 2] * vp_t[2, 1] + vp_t[3, 1]
                mcw = qm[:, 0] * vp_t[0, 3] + qm[:, 1] * vp_t[1, 3] + qm[:, 2] * vp_t[2, 3] + vp_t[3, 3]
                minv_w = 1.0 / mcw.clamp(min=1e-6)
                mu = (mcx * minv_w + 1.0) * 0.5
                mv = (1.0 - mcy * minv_w) * 0.5
                min_uv = (mcw > 0.05) & (mu >= 0.0) & (mu <= 1.0) & (mv >= 0.0) & (mv <= 1.0)
                mix_i = torch.floor(mu * float(w)).to(torch.int64).clamp(0, w - 1)
                miy_i = torch.floor(mv * float(h)).to(torch.int64).clamp(0, h - 1)
                mb_ndc = opaque_dep_2d[miy_i, mix_i]
                mz_ray = -((qm * cam_z).sum(dim=-1) + cam_tz)
                mb_z = _linearize_ndc_pytorch(mb_ndc, near_v, far_v, is_ortho)
                mid_behind = min_uv & (mb_ndc < 0.9999) & ((mz_ray - mb_z) >= -0.0015)
                hi = torch.where(mid_behind, mid, hi)
                lo = torch.where(mid_behind, lo, mid)

            qh = orig_c + hi.unsqueeze(-1) * dir_c
            hcx = qh[:, 0] * vp_t[0, 0] + qh[:, 1] * vp_t[1, 0] + qh[:, 2] * vp_t[2, 0] + vp_t[3, 0]
            hcy = qh[:, 0] * vp_t[0, 1] + qh[:, 1] * vp_t[1, 1] + qh[:, 2] * vp_t[2, 1] + vp_t[3, 1]
            hcw = qh[:, 0] * vp_t[0, 3] + qh[:, 1] * vp_t[1, 3] + qh[:, 2] * vp_t[2, 3] + vp_t[3, 3]
            hinv_w = 1.0 / hcw.clamp(min=1e-6)
            hu = (hcx * hinv_w + 1.0) * 0.5
            hv = (1.0 - hcy * hinv_w) * 0.5
            hin_uv = (hcw > 0.05) & (hu >= 0.0) & (hu <= 1.0) & (hv >= 0.0) & (hv <= 1.0)
            hix = torch.floor(hu * float(w)).to(torch.int64).clamp(0, w - 1)
            hiy = torch.floor(hv * float(h)).to(torch.int64).clamp(0, h - 1)
            hb_ndc = opaque_dep_2d[hiy, hix]
            hz_ray = -((qh * cam_z).sum(dim=-1) + cam_tz)
            hb_z = _linearize_ndc_pytorch(hb_ndc, near_v, far_v, is_ortho)
            h_dz = hz_ray - hb_z
            thick_h = float(thick_base) + float(thick_slope) * hi
            acc = hin_uv & (hb_ndc < 0.9999) & (h_dz >= -0.005) & (h_dz < thick_h)
            if bool(acc.any()):
                acc_ci = ci[acc]
                th_a = thick_h[acc]
                tc = ((h_dz[acc].clamp(min=0.0) - th_a * 0.50) / (th_a * 0.50).clamp(min=1e-6)).clamp(0.0, 1.0)
                conf_a = 1.0 - tc * tc * (3.0 - 2.0 * tc)
                hit = hit.scatter(0, acc_ci, torch.ones_like(acc_ci, dtype=torch.bool))
                out_s = out_s.scatter(0, acc_ci, hi[acc])
                out_conf = out_conf.scatter(0, acc_ci, conf_a)

        prev_in_front = step_in_front
        s_prev = s

    return hit, out_s, out_conf


def _project_uv_cw_pytorch(pts: Tensor, vp: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    cp = transform_homogeneous(pts, vp)
    cw = cp[:, 3]
    inv_w = 1.0 / cw.clamp(min=1e-6)
    u = (cp[:, 0] * inv_w + 1.0) * 0.5
    v = (1.0 - cp[:, 1] * inv_w) * 0.5
    return u, v, cw


class PBRPipeline(nn.Module):
    """Dual-backend Cook-Torrance GGX + Split-Sum IBL + Mikktspace TBN normal-mapped G-Buffer pipeline."""

    def __init__(
        self,
        cull: Literal["back", "front", "none"] = "back",
        shadow_bias: float = 0.003,
        shadow_normal_bias: float = 0.015,
        pcf_radius: int = 1,
        mip_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.cull: Literal["back", "front", "none"] = cull
        self.shadow_bias = shadow_bias
        self.shadow_normal_bias = shadow_normal_bias
        self.pcf_radius = pcf_radius
        self.mip_bias = float(mip_bias)

    @staticmethod
    def _needs_autograd_or_fallback(
        dev: torch.device,
        camera: Camera,
        instances: Sequence[tuple[Mesh, Tensor | None, PBRMaterial]],
        env: EnvironmentIBL,
        shadow_map: ShadowMap | None,
        sun_dir: tuple[float, float, float] | Tensor,
        sun_color: tuple[float, float, float] | Tensor,
        point_lights: Sequence[Any] = (),
        spot_lights: Sequence[Any] = (),
    ) -> bool:
        if not (_mk.METAL_ENABLED and dev.type == "mps" and torch.backends.mps.is_available()):
            return True
        if not torch.is_grad_enabled():
            return False
        if camera.eye.requires_grad or camera.target.requires_grad or camera.up.requires_grad:
            return True
        if isinstance(camera.fov_y, Tensor) and camera.fov_y.requires_grad:
            return True
        if isinstance(sun_dir, Tensor) and sun_dir.requires_grad:
            return True
        if isinstance(sun_color, Tensor) and sun_color.requires_grad:
            return True
        if (
            env.env_map.requires_grad
            or env.irradiance_map.requires_grad
            or env.prefiltered_mips.requires_grad
            or env.brdf_lut.requires_grad
        ):
            return True
        if shadow_map is not None and (
            shadow_map.depth.requires_grad or shadow_map.light_vp.requires_grad or shadow_map.light_dir.requires_grad
        ):
            return True
        for mesh, model, mat in instances:
            if mesh.vertices.requires_grad or mesh.normals.requires_grad or mesh.uvs.requires_grad:
                return True
            if model is not None and model.requires_grad:
                return True
            for val in (
                mat.albedo,
                mat.metallic,
                mat.roughness,
                mat.ior,
                mat.transmission,
                mat.absorption_color,
                mat.emission,
                mat.normal_scale,
                mat.uv_scale,
                mat.thickness,
                mat.dispersion,
            ):
                if isinstance(val, Tensor) and val.requires_grad:
                    return True
            for tex_obj in (mat.albedo_map, mat.normal_map, mat.orm_map):
                if tex_obj is not None and tex_obj.data.requires_grad:
                    return True
        for pl in point_lights:
            for val in (pl.position, pl.color, pl.intensity, pl.range):
                if isinstance(val, Tensor) and val.requires_grad:
                    return True
        for sl in spot_lights:
            for val in (
                sl.position,
                sl.direction,
                sl.color,
                sl.intensity,
                sl.range,
                sl.inner_cone_deg,
                sl.outer_cone_deg,
            ):
                if isinstance(val, Tensor) and val.requires_grad:
                    return True
        return False

    def forward(
        self,
        width: int,
        height: int,
        camera: Camera,
        instances: Sequence[tuple[Mesh, Tensor | None, PBRMaterial]] | Any,
        env: EnvironmentIBL | None = None,
        shadow_map: ShadowMap | None = None,
        sun_dir: tuple[float, float, float] | Tensor = (0.42, 0.76, 0.50),
        sun_color: tuple[float, float, float] | Tensor = (4.2, 3.7, 3.0),
        point_lights: Sequence[Any] | None = None,
        spot_lights: Sequence[Any] | None = None,
        mip_bias: float | None = None,
    ) -> GBuffer:
        return self.render_scene(
            width=width,
            height=height,
            camera=camera,
            instances=instances,
            env=env,
            shadow_map=shadow_map,
            sun_dir=sun_dir,
            sun_color=sun_color,
            point_lights=point_lights,
            spot_lights=spot_lights,
            mip_bias=mip_bias,
        )

    def render_scene(
        self,
        width: int,
        height: int,
        camera: Camera,
        instances: Sequence[tuple[Mesh, Tensor | None, PBRMaterial]] | Any,
        env: EnvironmentIBL | None = None,
        shadow_map: ShadowMap | None = None,
        sun_dir: tuple[float, float, float] | Tensor = (0.42, 0.76, 0.50),
        sun_color: tuple[float, float, float] | Tensor = (4.2, 3.7, 3.0),
        point_lights: Sequence[Any] | None = None,
        spot_lights: Sequence[Any] | None = None,
        mip_bias: float | None = None,
    ) -> GBuffer:
        """Render multi-material PBR instances into a `GBuffer` using Metal MPS or differentiable PyTorch."""
        dev = camera.device
        eff_mip_bias = float(self.mip_bias if mip_bias is None else mip_bias)
        inst_list, resolved_env, p_lights, s_lights = _unpack_scene_inputs(
            instances, env, point_lights, spot_lights, dev
        )
        if not self._needs_autograd_or_fallback(
            dev, camera, inst_list, resolved_env, shadow_map, sun_dir, sun_color, p_lights, s_lights
        ):
            return self._render_scene_metal(
                width,
                height,
                camera,
                inst_list,
                resolved_env,
                shadow_map,
                sun_dir,
                sun_color,
                p_lights,
                s_lights,
                mip_bias=eff_mip_bias,
            )
        return self._render_scene_pytorch(
            width,
            height,
            camera,
            inst_list,
            resolved_env,
            shadow_map,
            sun_dir,
            sun_color,
            p_lights,
            s_lights,
            mip_bias=eff_mip_bias,
        )

    def render_batch(
        self,
        width: int,
        height: int,
        cameras: Sequence[Camera],
        instances: Sequence[tuple[Mesh, Tensor | None, PBRMaterial]] | Any,
        env: EnvironmentIBL | None = None,
        shadow_maps: Sequence[ShadowMap | None] | ShadowMap | None = None,
        sun_dir: tuple[float, float, float] | Tensor = (0.42, 0.76, 0.50),
        sun_color: tuple[float, float, float] | Tensor = (4.2, 3.7, 3.0),
        point_lights: Sequence[Any] | None = None,
        spot_lights: Sequence[Any] | None = None,
        mip_bias: float | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Render a batch of `B` camera views and return `((B, H, W, 4) colors, (B, H, W) depths)`."""
        b_len = len(cameras)
        if b_len == 0:
            dev = env.device if env is not None else default_device()
            return (
                torch.empty((0, height, width, 4), dtype=torch.float32, device=dev),
                torch.empty((0, height, width), dtype=torch.float32, device=dev),
            )

        colors: list[Tensor] = []
        depths: list[Tensor] = []
        for idx, cam in enumerate(cameras):
            if shadow_maps is None or isinstance(shadow_maps, ShadowMap):
                sm_i: ShadowMap | None = shadow_maps
            else:
                sm_i = shadow_maps[idx]
            gb = self.render_scene(
                width=width,
                height=height,
                camera=cam,
                instances=instances,
                env=env,
                shadow_map=sm_i,
                sun_dir=sun_dir,
                sun_color=sun_color,
                point_lights=point_lights,
                spot_lights=spot_lights,
                mip_bias=mip_bias,
            )
            colors.append(gb.color)
            depths.append(gb.depth)
        return torch.stack(colors, dim=0), torch.stack(depths, dim=0)

    @staticmethod
    def _pack_punctual_lights_metal(
        cache: _PBRMetalCache,
        point_lights: Sequence[Any],
        spot_lights: Sequence[Any],
        dev: torch.device,
    ) -> tuple[Tensor, int]:
        assert cache.dummy_f4x4 is not None
        total = min(len(point_lights) + len(spot_lights), 32)
        if total == 0:
            return cache.dummy_f4x4, 0

        sig_tokens: list[Any] = [dev.type, dev.index or 0, len(point_lights), len(spot_lights)]
        light_refs: list[Tensor] = []
        for pl in point_lights:
            vals = (pl.position, pl.color, pl.intensity, pl.range)
            for v in vals:
                sig_tokens.append(_cache_token(v))
                if isinstance(v, Tensor):
                    light_refs.append(v.detach())
        for sl in spot_lights:
            vals = (
                sl.position,
                sl.direction,
                sl.color,
                sl.intensity,
                sl.range,
                sl.inner_cone_deg,
                sl.outer_cone_deg,
            )
            for v in vals:
                sig_tokens.append(_cache_token(v))
                if isinstance(v, Tensor):
                    light_refs.append(v.detach())
        lsig = tuple(sig_tokens)
        if cache.light_sig == lsig and cache.light_buf_t is not None:
            return cache.light_buf_t, total

        rows: list[list[float]] = []
        count = 0
        for pl in point_lights:
            if count >= 32:
                break
            px, py, pz = _as_vec3_tuple(pl.position)
            cr, cg, cb = _as_vec3_tuple(pl.color)
            inten = _as_scalar_float(pl.intensity)
            rng = max(_as_scalar_float(pl.range), 1e-3)
            rows.append([px, py, pz, rng])
            rows.append([cr * inten, cg * inten, cb * inten, 0.0])
            rows.append([0.0, -1.0, 0.0, -1.0])
            rows.append([1.0, 0.0, 0.0, 0.0])
            count += 1
        for sl in spot_lights:
            if count >= 32:
                break
            px, py, pz = _as_vec3_tuple(sl.position)
            dx, dy, dz = _as_vec3_tuple(sl.direction)
            dn = max(math.sqrt(dx * dx + dy * dy + dz * dz), 1e-8)
            dx, dy, dz = dx / dn, dy / dn, dz / dn
            cr, cg, cb = _as_vec3_tuple(sl.color)
            inten = _as_scalar_float(sl.intensity)
            rng = max(_as_scalar_float(sl.range), 1e-3)
            in_deg = _as_scalar_float(sl.inner_cone_deg)
            out_deg = max(_as_scalar_float(sl.outer_cone_deg), in_deg + 1e-3)
            cos_in = math.cos(math.radians(in_deg))
            cos_out = math.cos(math.radians(out_deg))
            inv_cd = 1.0 / max(cos_in - cos_out, 1e-4)
            rows.append([px, py, pz, rng])
            rows.append([cr * inten, cg * inten, cb * inten, 1.0])
            rows.append([dx, dy, dz, cos_out])
            rows.append([inv_cd, 0.0, 0.0, 0.0])
            count += 1

        buf = torch.tensor(rows, dtype=torch.float32).to(device=dev, non_blocking=True).contiguous()
        cache.light_sig = lsig
        cache.light_refs = tuple(light_refs)
        cache.light_buf_t = buf
        return buf, count

    @staticmethod
    def _dispatch_pbr_raster_pass(
        lib: Any,
        cache: _PBRMetalCache,
        faces: Tensor,
        glob_ids: Tensor,
        init_depth: Tensor,
        use_init_d: int,
        vis_out: Tensor,
        bary_view: Tensor,
        depth_out: Tensor,
        width: int,
        height: int,
        num_tx: int,
        num_ty: int,
        cull_code: int,
    ) -> None:
        assert (
            cache.clip_p is not None
            and cache.boxes is not None
            and cache.geom is not None
            and cache.inv_w is not None
            and cache.clip_w is not None
            and cache.counters is not None
            and cache.tile_counts is not None
            and cache.tile_offsets is not None
            and cache.tile_cursors is not None
            and cache.tile_pairs is not None
        )
        num_f = int(faces.shape[0])
        num_tiles = num_tx * num_ty
        max_act = num_f * 3
        cache.counters.zero_()
        cache.tile_counts[:num_tiles].zero_()

        f_threads = ((num_f + 255) // 256) * 256
        lib.setup_pbr_triangles(
            cache.clip_p,
            faces,
            glob_ids,
            cache.boxes,
            cache.geom,
            cache.inv_w,
            cache.clip_w,
            cache.counters,
            num_f,
            width,
            height,
            num_tx,
            num_ty,
            cull_code,
            threads=f_threads,
            group_size=256,
        )

        act_threads = ((max_act + 255) // 256) * 256
        lib.count_pbr_tile_overlaps(
            cache.boxes,
            cache.counters,
            cache.tile_counts,
            num_tx,
            threads=act_threads,
            group_size=256,
        )
        lib.exclusive_prefix_sum_pbr_tiles(
            cache.tile_counts,
            cache.tile_offsets,
            cache.tile_cursors,
            cache.counters,
            num_tiles,
            cache.pair_cap,
            threads=256,
            group_size=256,
        )
        lib.scatter_pbr_tile_tri_ids(
            cache.boxes,
            cache.counters,
            cache.tile_cursors,
            cache.tile_pairs,
            num_tx,
            threads=act_threads,
            group_size=256,
        )
        lib.rasterize_pbr_tiles(
            cache.boxes,
            cache.geom,
            cache.inv_w,
            cache.clip_w,
            cache.counters,
            cache.tile_offsets,
            cache.tile_pairs,
            init_depth,
            vis_out,
            bary_view,
            depth_out,
            width,
            height,
            num_tx,
            use_init_d,
            threads=(num_tx * 16, num_ty * 16),
            group_size=(16, 16),
        )

    def _render_scene_metal(
        self,
        width: int,
        height: int,
        camera: Camera,
        instances: Sequence[tuple[Mesh, Tensor | None, PBRMaterial]],
        env: EnvironmentIBL,
        shadow_map: ShadowMap | None,
        sun_dir: tuple[float, float, float] | Tensor,
        sun_color: tuple[float, float, float] | Tensor,
        point_lights: Sequence[Any] = (),
        spot_lights: Sequence[Any] = (),
        mip_bias: float = 0.0,
    ) -> GBuffer:
        dev = camera.device
        cache = _get_pbr_cache(dev)
        lib = get_metal_pbr_library()
        num_pix = height * width
        num_tx = (width + 15) // 16
        num_ty = (height + 15) // 16
        num_tiles = num_tx * num_ty
        cull_code = {"back": 0, "front": 1, "none": 2}.get(self.cull, 0)
        is_ortho_flag = 1 if bool(getattr(camera, "is_ortho", False)) else 0

        cache.ensure_scratch(1, 1, num_pix, num_tiles, dev)
        assert cache.dummy_f is not None and cache.dummy_f4x4 is not None

        if isinstance(sun_dir, Tensor) and sun_dir.device.type == "mps":
            sdir_from_buf = 1
            sdir_buf = sun_dir.detach().to(torch.float32).contiguous()
            sx_f, sy_f, sz_f = 0.0, 1.0, 0.0
        else:
            sdir_from_buf = 0
            sdir_buf = cache.dummy_f
            rx, ry, rz = _as_vec3_tuple(sun_dir)
            rn = max(math.sqrt(rx * rx + ry * ry + rz * rz), 1e-8)
            sx_f, sy_f, sz_f = rx / rn, ry / rn, rz / rn

        if isinstance(sun_color, Tensor) and sun_color.device.type == "mps":
            scol_from_buf = 1
            scol_buf = sun_color.detach().to(torch.float32).contiguous()
            scr, scg, scb = 0.0, 0.0, 0.0
        else:
            scol_from_buf = 0
            scol_buf = cache.dummy_f
            scr, scg, scb = _as_vec3_tuple(sun_color)

        fov_f = _as_scalar_float(camera.fov_y)
        tan_half = math.tan(fov_f * 0.5)
        near_f = _as_scalar_float(getattr(camera, "near", 0.1))
        far_f = _as_scalar_float(getattr(camera, "far", 100.0))
        punctual_buf, num_punctual = self._pack_punctual_lights_metal(cache, point_lights, spot_lights, dev)

        if len(instances) == 0:
            vis_tri = torch.full((height, width), -1, dtype=torch.int64, device=dev)
            depth = torch.ones((height, width), dtype=torch.float32, device=dev)
            out_color = torch.empty((height, width, 4), dtype=torch.float32, device=dev)
            out_alb = torch.empty((height, width, 4), dtype=torch.float32, device=dev)
            out_nrm = torch.empty((height, width, 4), dtype=torch.float32, device=dev)
            out_pos = torch.empty((height, width, 4), dtype=torch.float32, device=dev)
            dummy_i = torch.zeros((4,), dtype=torch.int32, device=dev)
            df = cache.dummy_f
            pi_empty = [
                width, height,
                int(env.env_map.shape[1]), int(env.env_map.shape[2]),
                int(env.irradiance_map.shape[1]), int(env.irradiance_map.shape[2]),
                int(env.prefiltered_mips.shape[0]), int(env.prefiltered_mips.shape[2]), int(env.prefiltered_mips.shape[3]),
                int(env.brdf_lut.shape[1]), int(env.brdf_lut.shape[2]),
                0, 1, 1, 1, sdir_from_buf, scol_from_buf, 0, is_ortho_flag,
            ]
            pf_empty = [
                float(camera.aspect),
                tan_half,
                sx_f,
                sy_f,
                sz_f,
                scr,
                scg,
                scb,
                self.shadow_bias,
                self.shadow_normal_bias,
                float(mip_bias),
                near_f,
                far_f,
            ]
            lib.shade_gbuffer_pbr_msl(
                dummy_i, dummy_i, vis_tri, df, df, df, df, df, df, dummy_i, df,
                env.env_map.contiguous(), env.irradiance_map.contiguous(),
                env.prefiltered_mips.contiguous(), env.brdf_lut.contiguous(),
                df, cache.dummy_f4x4, df,
                camera.eye.detach().contiguous(), camera.view.detach().contiguous(),
                out_color, out_alb, out_nrm, out_pos,
                sdir_buf, scol_buf, pi_empty, pf_empty,
                cache.dummy_f4x4, punctual_buf,
                threads=(num_tx * 16, num_ty * 16), group_size=(16, 16),
            )
            return GBuffer(out_color, depth, out_alb, out_nrm, out_pos, vis_tri)

        (
            l_pos, l_nrm, l_tng, l_uv, v_inst,
            all_faces, tri_mat, op_faces, op_glob, tr_faces, tr_glob,
        ) = cache.get_scene_geometry(instances, dev)
        tex_arena, tex_meta_ints = cache.get_texture_arena(instances, dev)

        num_v = int(l_pos.shape[0])
        num_f = int(all_faces.shape[0])
        cache.ensure_scratch(num_v, num_f, num_pix, num_tiles, dev)
        assert (
            cache.w_pos is not None
            and cache.w_norm is not None
            and cache.w_tang is not None
            and cache.clip_p is not None
            and cache.bary is not None
            and cache.dummy_f is not None
            and cache.dummy_f4x4 is not None
            and cache.eye4 is not None
        )

        eye4 = cache.eye4
        models_stacked = torch.stack(
            [m.detach().to(dev, dtype=torch.float32) if m is not None else eye4 for _, m, _ in instances],
            dim=0,
        ).contiguous()

        # Zero-sync material cache check (hold tensor refs so allocator cannot reuse data_ptr!)
        mat_tokens: list[Any] = [dev.type, dev.index or 0, tuple(tex_meta_ints)]
        mat_refs: list[Tensor] = []
        for _, _, mat in instances:
            mvals = (
                mat.albedo,
                mat.metallic,
                mat.roughness,
                mat.ior,
                mat.transmission,
                mat.absorption_color,
                mat.emission,
                mat.normal_scale,
                mat.uv_scale,
                mat.thickness,
                mat.dispersion,
            )
            for v in mvals:
                mat_tokens.append(_cache_token(v))
                if isinstance(v, Tensor):
                    mat_refs.append(v.detach())
        mat_sig = tuple(mat_tokens)
        if cache.mat_sig == mat_sig and cache.mat_floats_t is not None and cache.mat_meta_t is not None:
            mat_floats_t = cache.mat_floats_t
            mat_meta_t = cache.mat_meta_t
        else:
            mat_f_list: list[float] = []
            for _, _, mat in instances:
                ar, ag, ab = _as_vec3_tuple(mat.albedo)
                abr, abg, abb = _as_vec3_tuple(mat.absorption_color)
                emr, emg, emb = _as_vec3_tuple(mat.emission)
                uv_u, uv_v = _as_vec2_tuple(mat.uv_scale)
                mat_f_list.extend(
                    [
                        ar, ag, ab,
                        _as_scalar_float(mat.metallic),
                        _as_scalar_float(mat.roughness),
                        _as_scalar_float(mat.ior),
                        _as_scalar_float(mat.transmission),
                        abr, abg, abb,
                        emr, emg, emb,
                        _as_scalar_float(mat.normal_scale),
                        uv_u, uv_v,
                        _as_scalar_float(mat.thickness),
                        _as_scalar_float(mat.dispersion),
                    ]
                )
            mat_floats_t = torch.tensor(mat_f_list, dtype=torch.float32, device=dev)
            mat_meta_t = torch.tensor(tex_meta_ints, dtype=torch.int32, device=dev)
            cache.mat_sig = mat_sig
            cache.mat_refs = tuple(mat_refs)
            cache.mat_floats_t = mat_floats_t
            cache.mat_meta_t = mat_meta_t

        vp_c = camera.vp.detach().contiguous()
        view_c = camera.view.detach().contiguous()
        cam_eye_c = camera.eye.detach().contiguous()

        # 1. Transform all vertices across all instances in 1 Metal kernel dispatch
        v_threads = ((num_v + 255) // 256) * 256
        lib.transform_scene_vertices_msl(
            l_pos, l_nrm, l_tng, v_inst, models_stacked, vp_c,
            cache.w_pos, cache.w_norm, cache.w_tang, cache.clip_p,
            num_v,
            threads=v_threads, group_size=256,
        )

        # 2. Opaque Visibility Buffer pass (homogeneous near-plane clipped + 3-stage prefix-sum binned)
        num_op = int(op_faces.shape[0])
        vis_tri = torch.empty((height, width), dtype=torch.int64, device=dev)
        out_depth = torch.empty((height, width), dtype=torch.float32, device=dev)
        bary_view = cache.bary[:num_pix]

        if num_op > 0:
            self._dispatch_pbr_raster_pass(
                lib, cache, op_faces, op_glob, cache.dummy_f, 0,
                vis_tri, bary_view, out_depth, width, height, num_tx, num_ty, cull_code,
            )
        else:
            vis_tri.fill_(-1)
            out_depth.fill_(1.0)

        # 3. Deferred G-Buffer + trilinear mipmap LOD + GGX + PCF + Split-Sum IBL + punctual multi-light shading
        if shadow_map is not None:
            has_sm = 1
            sm_d_buf = shadow_map.depth.detach().contiguous()
            sm_vp_buf = shadow_map.light_vp.detach().contiguous()
            sm_ld_buf = shadow_map.light_dir.detach().contiguous()
            sm_h, sm_w = int(sm_d_buf.shape[0]), int(sm_d_buf.shape[1])
        else:
            has_sm = 0
            sm_d_buf = cache.dummy_f
            sm_vp_buf = cache.dummy_f4x4
            sm_ld_buf = cache.dummy_f
            sm_h, sm_w = 1, 1

        pi_list = [
            width, height,
            int(env.env_map.shape[1]), int(env.env_map.shape[2]),
            int(env.irradiance_map.shape[1]), int(env.irradiance_map.shape[2]),
            int(env.prefiltered_mips.shape[0]), int(env.prefiltered_mips.shape[2]), int(env.prefiltered_mips.shape[3]),
            int(env.brdf_lut.shape[1]), int(env.brdf_lut.shape[2]),
            has_sm, sm_h, sm_w, max(0, int(self.pcf_radius)),
            sdir_from_buf, scol_from_buf, num_punctual, is_ortho_flag,
        ]
        pf_list = [
            float(camera.aspect), tan_half,
            sx_f, sy_f, sz_f, scr, scg, scb,
            float(self.shadow_bias), float(self.shadow_normal_bias),
            float(mip_bias), near_f, far_f,
        ]

        out_color = torch.empty((height, width, 4), dtype=torch.float32, device=dev)
        out_alb = torch.empty((height, width, 4), dtype=torch.float32, device=dev)
        out_nrm = torch.empty((height, width, 4), dtype=torch.float32, device=dev)
        out_pos = torch.empty((height, width, 4), dtype=torch.float32, device=dev)

        env_map_c = env.env_map.contiguous()
        lib.shade_gbuffer_pbr_msl(
            all_faces, tri_mat, vis_tri, bary_view,
            cache.w_pos, cache.w_norm, cache.w_tang, l_uv,
            mat_floats_t, mat_meta_t, tex_arena,
            env_map_c, env.irradiance_map.contiguous(),
            env.prefiltered_mips.contiguous(), env.brdf_lut.contiguous(),
            sm_d_buf, sm_vp_buf, sm_ld_buf,
            cam_eye_c, view_c,
            out_color, out_alb, out_nrm, out_pos,
            sdir_buf, scol_buf,
            pi_list, pf_list,
            cache.clip_p, punctual_buf,
            threads=(num_tx * 16, num_ty * 16), group_size=(16, 16),
        )

        # 4. Optional Transmissive Dielectric Glass Pass (transmission > 0)
        num_tr = int(tr_faces.shape[0])
        if num_tr > 0:
            assert (
                cache.glass_vis is not None
                and cache.op_col_copy is not None
                and cache.op_dep_copy is not None
            )
            glass_vis = cache.glass_vis[:num_pix].view(height, width)
            opaque_color_copy = cache.op_col_copy[:num_pix].view(height, width, 4)
            opaque_color_copy.copy_(out_color)
            opaque_depth_copy = cache.op_dep_copy[:num_pix].view(height, width)
            opaque_depth_copy.copy_(out_depth)
            self._dispatch_pbr_raster_pass(
                lib, cache, tr_faces, tr_glob, opaque_depth_copy, 1,
                glass_vis, bary_view, out_depth, width, height, num_tx, num_ty, cull_code,
            )
            lib.shade_glass_pbr_msl(
                all_faces, tri_mat, glass_vis, bary_view,
                cache.w_pos, cache.w_norm, cache.w_tang, l_uv,
                mat_floats_t, mat_meta_t, tex_arena,
                env_map_c,
                opaque_color_copy, opaque_depth_copy,
                cam_eye_c, view_c, vp_c,
                sm_d_buf, sm_vp_buf, sm_ld_buf,
                punctual_buf,
                out_color, out_alb, out_nrm, out_pos, vis_tri,
                sdir_buf, scol_buf,
                pi_list, pf_list,
                threads=(num_tx * 16, num_ty * 16), group_size=(16, 16),
            )

        return GBuffer(
            color=out_color,
            depth=out_depth,
            albedo_metal=out_alb,
            normal_rough=out_nrm,
            world_pos=out_pos,
            vis_tri_id=vis_tri,
        )

    @classmethod
    def _rasterize_vis_metal_diff(
        cls,
        clip_pos: Tensor,
        faces: Tensor,
        global_tri_ids: Tensor,
        all_faces: Tensor,
        init_depth: Tensor,
        width: int,
        height: int,
        cull: Literal["back", "front", "none"],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Metal Visibility Buffer + exact differentiable homogeneous Cramer barycentrics & depth."""
        dev = clip_pos.device
        no_hit_vis = torch.full((height, width), -1, dtype=torch.int64, device=dev)
        empty_i = torch.empty((0,), dtype=torch.int64, device=dev)
        empty_b = torch.empty((0, 3), dtype=torch.float32, device=dev)
        if faces.numel() == 0:
            return no_hit_vis, init_depth.clone(), empty_i, empty_b

        num_v = int(clip_pos.shape[0])
        num_f = int(faces.shape[0])
        num_pix = height * width
        num_tx = (width + 15) // 16
        num_ty = (height + 15) // 16
        num_tiles = num_tx * num_ty
        cull_code = {"back": 0, "front": 1, "none": 2}.get(cull, 0)

        cache = _get_pbr_cache(dev)
        lib = get_metal_pbr_library()
        cache.ensure_scratch(num_v, num_f, num_pix, num_tiles, dev)
        assert cache.clip_p is not None and cache.bary is not None

        with torch.no_grad():
            cache.clip_p[:num_v].copy_(clip_pos.detach().to(torch.float32))
            faces_i32 = faces.detach().to(torch.int32).contiguous()
            gids_i32 = global_tri_ids.detach().to(torch.int32).contiguous()
            init_d_c = init_depth.detach().to(torch.float32).contiguous()
            vis_out = torch.empty((height, width), dtype=torch.int64, device=dev)
            depth_tmp = torch.empty((height, width), dtype=torch.float32, device=dev)
            bary_view = cache.bary[:num_pix]
            cls._dispatch_pbr_raster_pass(
                lib, cache, faces_i32, gids_i32, init_d_c, 1,
                vis_out, bary_view, depth_tmp, width, height, num_tx, num_ty, cull_code,
            )
            cov_pix = torch.nonzero(vis_out.reshape(-1) >= 0, as_tuple=False).squeeze(-1)

        if cov_pix.numel() == 0:
            return no_hit_vis, init_depth.clone(), empty_i, empty_b

        if not (torch.is_grad_enabled() and (clip_pos.requires_grad or init_depth.requires_grad)):
            return vis_out, depth_tmp, cov_pix, bary_view[cov_pix].clone()

        cov_gtri = vis_out.reshape(-1)[cov_pix]
        tri_v = all_faces[cov_gtri]
        tri_cp = clip_pos[tri_v]

        cov_py_f = torch.div(cov_pix, width, rounding_mode="floor").to(torch.float32)
        cov_px_f = torch.remainder(cov_pix, width).to(torch.float32)
        x_ndc = ((cov_px_f + 0.5) * 2.0) / float(width) - 1.0
        y_ndc = 1.0 - ((cov_py_f + 0.5) * 2.0) / float(height)

        q0 = tri_cp[:, 0, [0, 1, 3]]
        q1 = tri_cp[:, 1, [0, 1, 3]]
        q2 = tri_cp[:, 2, [0, 1, 3]]
        e0 = torch.linalg.cross(q1, q2)
        e1 = torch.linalg.cross(q2, q0)
        e2 = torch.linalg.cross(q0, q1)

        u0 = e0[:, 0] * x_ndc + e0[:, 1] * y_ndc + e0[:, 2]
        u1 = e1[:, 0] * x_ndc + e1[:, 1] * y_ndc + e1[:, 2]
        u2 = e2[:, 0] * x_ndc + e2[:, 1] * y_ndc + e2[:, 2]
        u_sum = u0 + u1 + u2
        safe_sum = torch.where(u_sum.abs() > 1e-12, u_sum, torch.ones_like(u_sum))
        w_bary = torch.stack([u0 / safe_sum, u1 / safe_sum, u2 / safe_sum], dim=-1)

        z_num = w_bary[:, 0] * tri_cp[:, 0, 2] + w_bary[:, 1] * tri_cp[:, 1, 2] + w_bary[:, 2] * tri_cp[:, 2, 2]
        w_den = (
            w_bary[:, 0] * tri_cp[:, 0, 3] + w_bary[:, 1] * tri_cp[:, 1, 3] + w_bary[:, 2] * tri_cp[:, 2, 3]
        ).clamp(min=1e-7)
        exact_d = (z_num / w_den).clamp(0.0, 1.0)
        new_depth = init_depth.reshape(-1).scatter(0, cov_pix, exact_d).reshape(height, width)
        return vis_out, new_depth, cov_pix, w_bary

    @staticmethod
    def _rasterize_vis_pure_pytorch(
        clip_pos: Tensor,
        faces: Tensor,
        global_tri_ids: Tensor,
        init_depth: Tensor,
        width: int,
        height: int,
        cull: Literal["back", "front", "none"],
        tile_size: int = 16,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Pure-PyTorch Visibility Buffer + homogeneous near-plane clipping + original-triangle barycentrics."""
        dev = clip_pos.device
        no_hit_vis = torch.full((height, width), -1, dtype=torch.int64, device=dev)
        empty_i = torch.empty((0,), dtype=torch.int64, device=dev)
        empty_b = torch.empty((0, 3), dtype=torch.float32, device=dev)
        if faces.numel() == 0:
            return no_hit_vis, init_depth.clone(), empty_i, empty_b

        faces_i64 = faces.to(torch.int64)
        v_ok = (clip_pos[:, 2] >= 0.0) & (clip_pos[:, 3] > 1e-5)
        tri_ok = v_ok[faces_i64]

        has_clipped = False
        n_keep = int(faces_i64.shape[0])
        sub_corners: Tensor | None = None

        if bool(tri_ok.all()):
            work_cp = clip_pos
            work_faces = faces_i64
            work_gids = global_tri_ids
        else:
            all_in = tri_ok.all(dim=-1)
            cp_f = clip_pos[faces_i64]
            completely_out = (cp_f[:, :, 2] < 0.0).all(dim=-1) | (cp_f[:, :, 3] <= 1e-5).all(dim=-1)
            straddle = (~all_in) & (~completely_out)

            faces_keep = faces_i64[all_in]
            gids_keep = global_tri_ids[all_in]
            n_keep = int(faces_keep.shape[0])

            if bool(straddle.any()):
                f_str = faces_i64[straddle]
                k_str = int(f_str.shape[0])
                cp_str = clip_pos[f_str].reshape(3 * k_str, 4)
                f_loc = torch.arange(3 * k_str, dtype=torch.int64, device=dev).reshape(k_str, 3)
                c_basis = (
                    torch.eye(3, dtype=torch.float32, device=dev)
                    .unsqueeze(0)
                    .expand(k_str, 3, 3)
                    .reshape(3 * k_str, 3)
                )
                cp_c, fc_c, var_c, gids_c = _clip_near_plane_pytorch(
                    cp_str, f_loc, {"c": c_basis}, global_tri_ids[straddle]
                )
                if fc_c.numel() > 0:
                    has_clipped = True
                    v_base = int(clip_pos.shape[0])
                    work_cp = torch.cat([clip_pos, cp_c], dim=0)
                    work_faces = torch.cat([faces_keep, fc_c + v_base], dim=0)
                    work_gids = torch.cat([gids_keep, gids_c], dim=0)
                    sub_corners = var_c["c"][fc_c]  # (F_sub, 3, 3)
                else:
                    work_cp = clip_pos
                    work_faces = faces_keep
                    work_gids = gids_keep
            else:
                work_cp = clip_pos
                work_faces = faces_keep
                work_gids = gids_keep

        if work_faces.numel() == 0:
            return no_hit_vis, init_depth.clone(), empty_i, empty_b

        active_ids, sx, sy, sz, inv_w, area2, bounds, _, _ = _prepare_screen_triangles(
            work_cp, work_faces, width, height, cull=cull, pad_px=0.0
        )
        if active_ids.numel() == 0:
            return no_hit_vis, init_depth.clone(), empty_i, empty_b

        num_tx = (width + tile_size - 1) // tile_size
        num_ty = (height + tile_size - 1) // tile_size
        act_bounds = bounds[active_ids]
        tx0 = torch.div(act_bounds[:, 0].floor().to(torch.int64), tile_size, rounding_mode="floor").clamp(0, num_tx - 1)
        tx1 = torch.div(act_bounds[:, 1].floor().to(torch.int64), tile_size, rounding_mode="floor").clamp(0, num_tx - 1)
        ty0 = torch.div(act_bounds[:, 2].floor().to(torch.int64), tile_size, rounding_mode="floor").clamp(0, num_ty - 1)
        ty1 = torch.div(act_bounds[:, 3].floor().to(torch.int64), tile_size, rounding_mode="floor").clamp(0, num_ty - 1)

        pair_tri, pair_tx, pair_ty = _expand_tile_triangle_pairs(active_ids, tx0, tx1, ty0, ty1)
        if pair_tri.numel() == 0:
            return no_hit_vis, init_depth.clone(), empty_i, empty_b

        sentinel_tri = 0x7FFFFFFF
        depth_scale = 1_000_000_000.0
        init_d_q = (init_depth.reshape(-1).clamp(0.0, 1.0) * depth_scale).to(torch.int64)
        vis_key = (init_d_q << 32) | sentinel_tri

        ly = torch.arange(tile_size, dtype=torch.int64, device=dev)
        lx = torch.arange(tile_size, dtype=torch.int64, device=dev)
        gly, glx = torch.meshgrid(ly, lx, indexing="ij")
        gly_flat = gly.reshape(1, -1)
        glx_flat = glx.reshape(1, -1)

        chunk_size = 16384
        with torch.no_grad():
            sx_d, sy_d, sz_d, a2_d = sx.detach(), sy.detach(), sz.detach(), area2.detach()
            for start in range(0, pair_tri.numel(), chunk_size):
                end = min(start + chunk_size, pair_tri.numel())
                c_tri = pair_tri[start:end]
                c_tx = pair_tx[start:end].unsqueeze(1)
                c_ty = pair_ty[start:end].unsqueeze(1)

                px_i = c_tx * tile_size + glx_flat
                py_i = c_ty * tile_size + gly_flat
                in_b = (px_i < width) & (py_i < height)
                px = px_i.to(torch.float32) + 0.5
                py = py_i.to(torch.float32) + 0.5

                t_sx, t_sy, t_sz = sx_d[c_tri], sy_d[c_tri], sz_d[c_tri]
                inv_a = (1.0 / a2_d[c_tri]).unsqueeze(1)
                e0 = _edge_fn(t_sx[:, 1:2], t_sy[:, 1:2], t_sx[:, 2:3], t_sy[:, 2:3], px, py) * inv_a
                e1 = _edge_fn(t_sx[:, 2:3], t_sy[:, 2:3], t_sx[:, 0:1], t_sy[:, 0:1], px, py) * inv_a
                e2 = 1.0 - e0 - e1

                inside = in_b & (e0 >= -1e-6) & (e1 >= -1e-6) & (e2 >= -1e-6)
                if not inside.any():
                    continue
                z_int = e0 * t_sz[:, 0:1] + e1 * t_sz[:, 1:2] + e2 * t_sz[:, 2:3]
                inside = inside & (z_int >= -1e-5) & (z_int <= 1.0)
                if not inside.any():
                    continue

                hp, hl = torch.nonzero(inside, as_tuple=True)
                hit_pix = py_i[hp, hl] * width + px_i[hp, hl]
                hit_z = z_int[hp, hl]
                hit_local_tri = c_tri[hp]
                z_q = (hit_z.clamp(0.0, 1.0) * depth_scale).to(torch.int64)
                keys = (z_q << 32) | hit_local_tri
                vis_key.scatter_reduce_(0, hit_pix, keys, reduce="amin", include_self=True)

        win_local = vis_key & sentinel_tri
        covered = win_local < work_faces.shape[0]
        if not covered.any():
            return no_hit_vis, init_depth.clone(), empty_i, empty_b

        cov_pix = torch.nonzero(covered, as_tuple=False).squeeze(-1)
        cov_local_tri = win_local[cov_pix]
        cov_py = torch.div(cov_pix, width, rounding_mode="floor")
        cov_px = torch.remainder(cov_pix, width)
        px_f = cov_px.to(torch.float32) + 0.5
        py_f = cov_py.to(torch.float32) + 0.5

        v_sx, v_sy, v_sz = sx[cov_local_tri], sy[cov_local_tri], sz[cov_local_tri]
        v_iw = inv_w[cov_local_tri]
        v_ia = 1.0 / area2[cov_local_tri]

        b0 = _edge_fn(v_sx[:, 1], v_sy[:, 1], v_sx[:, 2], v_sy[:, 2], px_f, py_f) * v_ia
        b1 = _edge_fn(v_sx[:, 2], v_sy[:, 2], v_sx[:, 0], v_sy[:, 0], px_f, py_f) * v_ia
        b2 = 1.0 - b0 - b1
        exact_d = (b0 * v_sz[:, 0] + b1 * v_sz[:, 1] + b2 * v_sz[:, 2]).clamp(0.0, 1.0)

        p0, p1, p2 = b0 * v_iw[:, 0], b1 * v_iw[:, 1], b2 * v_iw[:, 2]
        p_sum = (p0 + p1 + p2).clamp(min=1e-8)
        w_bary = torch.stack([p0 / p_sum, p1 / p_sum, p2 / p_sum], dim=-1)

        if has_clipped and sub_corners is not None:
            is_sub = cov_local_tri >= n_keep
            if bool(is_sub.any()):
                sub_idx = torch.nonzero(is_sub, as_tuple=False).squeeze(-1)
                c_sub = sub_corners[cov_local_tri[sub_idx] - n_keep]
                w_orig = (w_bary[sub_idx].unsqueeze(-1) * c_sub).sum(dim=1)
                w_bary = w_bary.scatter(0, sub_idx.unsqueeze(1).expand(-1, 3), w_orig)

        new_depth = init_depth.reshape(-1).scatter(0, cov_pix, exact_d).reshape(height, width)
        vis_global_flat = torch.full((height * width,), -1, dtype=torch.int64, device=dev)
        vis_global_flat = vis_global_flat.scatter(0, cov_pix, work_gids[cov_local_tri])
        return vis_global_flat.reshape(height, width), new_depth, cov_pix, w_bary

    def _render_scene_pytorch(
        self,
        width: int,
        height: int,
        camera: Camera,
        instances: Sequence[tuple[Mesh, Tensor | None, PBRMaterial]],
        env: EnvironmentIBL,
        shadow_map: ShadowMap | None,
        sun_dir: tuple[float, float, float] | Tensor,
        sun_color: tuple[float, float, float] | Tensor,
        point_lights: Sequence[Any] = (),
        spot_lights: Sequence[Any] = (),
        mip_bias: float = 0.0,
    ) -> GBuffer:
        """Differentiable PyTorch reference renderer supporting `.backward()` into all PBR texture maps, lights & geometry."""
        dev = camera.device
        num_pix = height * width
        is_ortho = bool(getattr(camera, "is_ortho", False))
        v_mat = camera.view
        use_metal_diff = _mk.METAL_ENABLED and dev.type == "mps" and torch.backends.mps.is_available()
        if use_metal_diff and (is_ortho or type(camera) is Camera):
            base_color = sample_sky_rgba_metal(env.env_map, camera, width, height, is_ortho=is_ortho)
        else:
            if is_ortho:
                ortho_rd = normalize(-v_mat[2, :3].view(1, 1, 3)).expand(height, width, 3)
                sky_rgb = env.sample_sky(ortho_rd)
            else:
                _, ray_dirs, _ = camera.generate_rays(height, width)
                sky_rgb = env.sample_sky(ray_dirs)  # (H, W, 3)
            base_color = torch.cat([sky_rgb, torch.ones((height, width, 1), dtype=torch.float32, device=dev)], dim=-1)
        base_depth = torch.ones((height, width), dtype=torch.float32, device=dev)
        base_alb_met = torch.zeros((height, width, 4), dtype=torch.float32, device=dev)
        base_nrm_rgh = torch.cat(
            [
                torch.zeros((height, width, 3), dtype=torch.float32, device=dev),
                torch.ones((height, width, 1), dtype=torch.float32, device=dev),
            ],
            dim=-1,
        )
        base_wpos_ao = torch.zeros((height, width, 4), dtype=torch.float32, device=dev)
        base_vis = torch.full((height, width), -1, dtype=torch.int64, device=dev)

        if len(instances) == 0:
            return GBuffer(base_color, base_depth, base_alb_met, base_nrm_rgh, base_wpos_ao, base_vis)

        vp = camera.vp
        l_dir = normalize(torch.as_tensor(sun_dir, dtype=torch.float32, device=dev))
        s_col = torch.as_tensor(sun_color, dtype=torch.float32, device=dev)

        wpos_l: list[Tensor] = []
        wnrm_l: list[Tensor] = []
        wtng_l: list[Tensor] = []
        uv_l: list[Tensor] = []
        clip_l: list[Tensor] = []
        all_faces_l: list[Tensor] = []
        tri_inst_l: list[Tensor] = []
        op_faces_l: list[Tensor] = []
        op_glob_l: list[Tensor] = []
        tr_faces_l: list[Tensor] = []
        tr_glob_l: list[Tensor] = []

        v_off = 0
        f_off = 0
        for idx, (mesh, model, mat) in enumerate(instances):
            v_loc = mesh.vertices
            n_loc = mesh.normals
            t_loc = compute_tangents(mesh)
            uv_loc = mesh.uvs

            if model is not None:
                pts4 = transform_homogeneous(v_loc, model)
                w_s = torch.where(pts4[:, 3:4].abs() < 1e-8, torch.ones_like(pts4[:, 3:4]), pts4[:, 3:4])
                wp = pts4[:, :3] / w_s
                cof, det = _cofactor_3x3_and_det(model[:3, :3])
                det_sign = torch.where(det < 0.0, -torch.ones_like(det), torch.ones_like(det))
                wn = normalize((n_loc @ cof.transpose(0, 1)) * det_sign)

                wt_raw = t_loc[:, :3] @ model[:3, :3].transpose(0, 1)
                wt_ortho = wt_raw - wn * (wn * wt_raw).sum(dim=-1, keepdim=True)
                wt_len = torch.linalg.vector_norm(wt_ortho, dim=-1, keepdim=True)
                up = torch.where(
                    wn[:, 1:2].abs() < 0.99,
                    torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=dev),
                    torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=dev),
                )
                wt_fb = normalize(torch.linalg.cross(up, wn))
                wt_xyz = torch.where(wt_len >= 1e-6, wt_ortho / wt_len.clamp(min=1e-8), wt_fb)
                wt = torch.cat([wt_xyz, t_loc[:, 3:4] * det_sign], dim=-1)
            else:
                wp = v_loc
                wn = normalize(n_loc)
                wt = t_loc

            cp = transform_homogeneous(wp, vp)
            wpos_l.append(wp)
            wnrm_l.append(wn)
            wtng_l.append(wt)
            uv_l.append(uv_loc)
            clip_l.append(cp)

            nf = int(mesh.faces.shape[0])
            f_sh = mesh.faces + v_off
            g_id = torch.arange(f_off, f_off + nf, dtype=torch.int64, device=dev)
            all_faces_l.append(f_sh)
            tri_inst_l.append(torch.full((nf,), idx, dtype=torch.int64, device=dev))
            tr_val = _as_scalar_float(mat.transmission)
            if tr_val > 0.0:
                tr_faces_l.append(f_sh)
                tr_glob_l.append(g_id)
            else:
                op_faces_l.append(f_sh)
                op_glob_l.append(g_id)

            v_off += int(v_loc.shape[0])
            f_off += nf

        wpos_all = torch.cat(wpos_l, dim=0)
        wnrm_all = torch.cat(wnrm_l, dim=0)
        wtng_all = torch.cat(wtng_l, dim=0)
        uv_all = torch.cat(uv_l, dim=0)
        clip_all = torch.cat(clip_l, dim=0)
        all_faces = torch.cat(all_faces_l, dim=0)
        tri_inst = torch.cat(tri_inst_l, dim=0)

        out_col_flat = base_color.reshape(num_pix, 4)
        out_alb_flat = base_alb_met.reshape(num_pix, 4)
        out_nrm_flat = base_nrm_rgh.reshape(num_pix, 4)
        out_pos_flat = base_wpos_ao.reshape(num_pix, 4)
        curr_depth = base_depth
        curr_vis = base_vis

        if op_faces_l:
            op_faces = torch.cat(op_faces_l, dim=0)
            op_glob = torch.cat(op_glob_l, dim=0)
            if use_metal_diff:
                vis_op, depth_op, cov_pix, w_bary = self._rasterize_vis_metal_diff(
                    clip_all, op_faces, op_glob, all_faces, curr_depth, width, height, cull=self.cull
                )
            else:
                vis_op, depth_op, cov_pix, w_bary = self._rasterize_vis_pure_pytorch(
                    clip_all, op_faces, op_glob, curr_depth, width, height, cull=self.cull
                )
            if cov_pix.numel() > 0:
                curr_depth = depth_op
                curr_vis = vis_op
                cov_gtri = vis_op.reshape(-1)[cov_pix]
                n_vis = cov_pix.shape[0]
                frag_inst = tri_inst[cov_gtri]
                geom_cam_grad = torch.is_grad_enabled() and (
                    clip_all.requires_grad
                    or wpos_all.requires_grad
                    or wnrm_all.requires_grad
                    or wtng_all.requires_grad
                    or uv_all.requires_grad
                    or camera.eye.requires_grad
                    or v_mat.requires_grad
                )
                if use_metal_diff and not geom_cam_grad:
                    pos, geom_n, tang_t, bitang_b, uv_i, du_dx_raw, du_dy_raw, dv_dx_raw, dv_dy_raw, v_dir = (
                        interp_gbuffer_geom_metal(
                            cov_pix=cov_pix,
                            vis_op=vis_op,
                            all_faces=all_faces,
                            w_bary=w_bary,
                            wpos_all=wpos_all,
                            wnrm_all=wnrm_all,
                            wtng_all=wtng_all,
                            uv_all=uv_all,
                            clip_all=clip_all,
                            camera=camera,
                            width=width,
                            height=height,
                            is_ortho=is_ortho,
                        )
                    )
                else:
                    tri_v = all_faces[cov_gtri]  # (N_vis, 3)
                    wb3 = w_bary.unsqueeze(-1)

                    pos = (wpos_all[tri_v] * wb3).sum(dim=1)
                    geom_n = normalize((wnrm_all[tri_v] * wb3).sum(dim=1))
                    tg_i = (wtng_all[tri_v] * wb3).sum(dim=1)
                    tri_uv = uv_all[tri_v]  # (N_vis, 3, 2)
                    uv_i = (tri_uv * wb3).sum(dim=1)

                    # Analytical Olano-Greer homogeneous screen-space UV derivatives matching shade_gbuffer_pbr_msl
                    cov_py_f = torch.div(cov_pix, width, rounding_mode="floor").to(torch.float32)
                    cov_px_f = torch.remainder(cov_pix, width).to(torch.float32)
                    x_ndc = ((cov_px_f + 0.5) * 2.0) / float(width) - 1.0
                    y_ndc = 1.0 - ((cov_py_f + 0.5) * 2.0) / float(height)
                    tri_cp = clip_all[tri_v]  # (N_vis, 3, 4)
                    q0 = tri_cp[:, 0, [0, 1, 3]]
                    q1 = tri_cp[:, 1, [0, 1, 3]]
                    q2 = tri_cp[:, 2, [0, 1, 3]]
                    e0 = torch.linalg.cross(q1, q2)
                    e1 = torch.linalg.cross(q2, q0)
                    e2 = torch.linalg.cross(q0, q1)
                    e_sum = e0 + e1 + e2
                    denom = e_sum[:, 0] * x_ndc + e_sum[:, 1] * y_ndc + e_sum[:, 2]
                    valid_den = denom.abs() > 1e-12
                    inv_den = torch.where(valid_den, 1.0 / torch.where(valid_den, denom, torch.ones_like(denom)), torch.zeros_like(denom))
                    fu_xy = tri_uv[:, 0, 0:1] * e0[:, :2] + tri_uv[:, 1, 0:1] * e1[:, :2] + tri_uv[:, 2, 0:1] * e2[:, :2]
                    fv_xy = tri_uv[:, 0, 1:2] * e0[:, :2] + tri_uv[:, 1, 1:2] * e1[:, :2] + tri_uv[:, 2, 1:2] * e2[:, :2]
                    dx_ndc = 2.0 / float(width)
                    dy_ndc = -2.0 / float(height)
                    du_dx_raw = (fu_xy[:, 0] - uv_i[:, 0] * e_sum[:, 0]) * inv_den * dx_ndc
                    du_dy_raw = (fu_xy[:, 1] - uv_i[:, 0] * e_sum[:, 1]) * inv_den * dy_ndc
                    dv_dx_raw = (fv_xy[:, 0] - uv_i[:, 1] * e_sum[:, 0]) * inv_den * dx_ndc
                    dv_dy_raw = (fv_xy[:, 1] - uv_i[:, 1] * e_sum[:, 1]) * inv_den * dy_ndc

                    t_ortho = tg_i[:, :3] - geom_n * (geom_n * tg_i[:, :3]).sum(dim=-1, keepdim=True)
                    t_len = torch.linalg.vector_norm(t_ortho, dim=-1, keepdim=True)
                    up = torch.where(
                        geom_n[:, 1:2].abs() < 0.99,
                        torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=dev),
                        torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=dev),
                    )
                    tang_t = torch.where(t_len >= 1e-6, t_ortho / t_len.clamp(min=1e-8), normalize(torch.linalg.cross(up, geom_n)))
                    hand = torch.where(tg_i[:, 3:4] < 0.0, -torch.ones_like(tg_i[:, 3:4]), torch.ones_like(tg_i[:, 3:4]))
                    bitang_b = hand * torch.linalg.cross(geom_n, tang_t)
                    v_dir = normalize(-v_mat[2, :3].view(1, 3)).expand(n_vis, 3) if is_ortho else normalize(camera.eye.view(1, 3) - pos)

                final_albedo = torch.zeros((n_vis, 3), dtype=torch.float32, device=dev)
                final_n = geom_n
                final_ao = torch.ones((n_vis, 1), dtype=torch.float32, device=dev)
                final_rough = torch.full((n_vis, 1), 0.5, dtype=torch.float32, device=dev)
                final_metal = torch.zeros((n_vis, 1), dtype=torch.float32, device=dev)
                final_f0_d = torch.full((n_vis, 1), 0.04, dtype=torch.float32, device=dev)
                final_em = torch.zeros((n_vis, 3), dtype=torch.float32, device=dev)

                for m_idx, (_, _, mat) in enumerate(instances):
                    if _as_scalar_float(mat.transmission) > 0.0:
                        continue
                    if len(instances) == 1:
                        m_idx_t: Tensor | slice = slice(None)
                        uv_m = uv_i
                        gn_m, tt_m, bb_m, vd_m = geom_n, tang_t, bitang_b, v_dir
                        dudx_m, dudy_m, dvdx_m, dvdy_m = du_dx_raw, du_dy_raw, dv_dx_raw, dv_dy_raw
                    else:
                        mask = frag_inst == m_idx
                        if not mask.any():
                            continue
                        m_idx_t = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        uv_m = uv_i[m_idx_t]
                        gn_m, tt_m, bb_m, vd_m = geom_n[m_idx_t], tang_t[m_idx_t], bitang_b[m_idx_t], v_dir[m_idx_t]
                        dudx_m, dudy_m = du_dx_raw[m_idx_t], du_dy_raw[m_idx_t]
                        dvdx_m, dvdy_m = dv_dx_raw[m_idx_t], dv_dy_raw[m_idx_t]

                    uv_scale_t = torch.as_tensor(mat.uv_scale, dtype=torch.float32, device=dev).view(1, 2)
                    uv_s = uv_m * uv_scale_t
                    su_t = uv_scale_t[0, 0]
                    sv_t = uv_scale_t[0, 1]
                    du_s_dx = dudx_m * su_t
                    du_s_dy = dudy_m * su_t
                    dv_s_dx = dvdx_m * sv_t
                    dv_s_dy = dvdy_m * sv_t

                    alb_base = torch.as_tensor(mat.albedo, dtype=torch.float32, device=dev).view(1, 3)
                    if mat.albedo_map is not None:
                        alb_tex = _sample_tex_trilinear_repeat_pytorch(
                            mat.albedo_map, uv_s, du_s_dx, dv_s_dx, du_s_dy, dv_s_dy, mip_bias=mip_bias
                        )
                        alb_val = alb_base * alb_tex
                    else:
                        alb_val = alb_base.expand(uv_m.shape[0], 3)

                    if mat.normal_map is not None:
                        ts = (
                            _sample_tex_trilinear_repeat_pytorch(
                                mat.normal_map, uv_s, du_s_dx, dv_s_dx, du_s_dy, dv_s_dy, mip_bias=mip_bias
                            )
                            * 2.0
                            - 1.0
                        )
                        ns_t = torch.as_tensor(mat.normal_scale, dtype=torch.float32, device=dev)
                        ts_s = normalize(
                            torch.cat(
                                [
                                    ts[:, 0:1] * ns_t,
                                    ts[:, 1:2] * ns_t,
                                    ts[:, 2:3].clamp(min=1e-3),
                                ],
                                dim=-1,
                            )
                        )
                        n_raw = normalize(ts_s[:, 0:1] * tt_m + ts_s[:, 1:2] * bb_m + ts_s[:, 2:3] * gn_m)
                        nv_raw = (n_raw * vd_m).sum(dim=-1, keepdim=True)
                        n_val = torch.where(nv_raw < 1e-4, normalize(n_raw + (1e-4 - nv_raw) * vd_m), n_raw)
                    else:
                        n_val = gn_m

                    r_base = torch.as_tensor(mat.roughness, dtype=torch.float32, device=dev).view(1, 1)
                    m_base = torch.as_tensor(mat.metallic, dtype=torch.float32, device=dev).view(1, 1)
                    if mat.orm_map is not None:
                        orm = _sample_tex_trilinear_repeat_pytorch(
                            mat.orm_map, uv_s, du_s_dx, dv_s_dx, du_s_dy, dv_s_dy, mip_bias=mip_bias
                        )
                        ao_val = orm[:, 0:1].clamp(0.0, 1.0)
                        rgh_val = (r_base * orm[:, 1:2]).clamp(0.04, 1.0)
                        met_val = (m_base * orm[:, 2:3]).clamp(0.0, 1.0)
                    else:
                        ao_val = torch.ones((uv_m.shape[0], 1), dtype=torch.float32, device=dev)
                        rgh_val = r_base.expand(uv_m.shape[0], 1).clamp(0.04, 1.0)
                        met_val = m_base.expand(uv_m.shape[0], 1).clamp(0.0, 1.0)

                    ior_t = torch.as_tensor(mat.ior, dtype=torch.float32, device=dev).clamp(min=1.01)
                    f0_s = ((ior_t - 1.0) / (ior_t + 1.0)).square().view(1, 1)
                    f0d_val = f0_s.expand(uv_m.shape[0], 1)
                    em_val = torch.as_tensor(mat.emission, dtype=torch.float32, device=dev).view(1, 3).expand(uv_m.shape[0], 3)

                    if isinstance(m_idx_t, slice):
                        final_albedo = alb_val
                        final_n = n_val
                        final_ao = ao_val
                        final_rough = rgh_val
                        final_metal = met_val
                        final_f0_d = f0d_val
                        final_em = em_val
                    else:
                        idx3 = m_idx_t.unsqueeze(1).expand(-1, 3)
                        idx1 = m_idx_t.unsqueeze(1)
                        final_albedo = final_albedo.scatter(0, idx3, alb_val)
                        final_n = final_n.scatter(0, idx3, n_val)
                        final_ao = final_ao.scatter(0, idx1, ao_val)
                        final_rough = final_rough.scatter(0, idx1, rgh_val)
                        final_metal = final_metal.scatter(0, idx1, met_val)
                        final_f0_d = final_f0_d.scatter(0, idx1, f0d_val)
                        final_em = final_em.scatter(0, idx3, em_val)

                if shadow_map is not None:
                    sh_vis: Tensor | float = sample_shadow_pcf(
                        shadow_map=shadow_map,
                        world_pos=pos,
                        world_normal=geom_n,
                        bias=self.shadow_bias,
                        normal_bias=self.shadow_normal_bias,
                        kernel_radius=self.pcf_radius,
                    ).unsqueeze(-1)
                else:
                    sh_vis = 1.0

                if use_metal_diff:
                    hdr = shade_pbr_opaque_metal(
                        pos=pos,
                        final_n=final_n,
                        v_dir=v_dir,
                        final_albedo=final_albedo,
                        final_rough=final_rough,
                        final_metal=final_metal,
                        final_f0_d=final_f0_d,
                        final_ao=final_ao,
                        final_em=final_em,
                        sh_vis=sh_vis,
                        l_dir=l_dir,
                        s_col=s_col,
                        point_lights=point_lights,
                        spot_lights=spot_lights,
                        env=env,
                    )
                else:
                    f0 = final_f0_d * (1.0 - final_metal) + final_albedo * final_metal
                    ndotv = (final_n * v_dir).sum(dim=-1, keepdim=True).clamp(1e-4, 1.0)

                    brdf_ab = env.sample_brdf(ndotv.squeeze(-1), final_rough.squeeze(-1))
                    f_ss_ess = f0 * brdf_ab[:, 0:1] + brdf_ab[:, 1:2]
                    ess = (brdf_ab[:, 0:1] + brdf_ab[:, 1:2]).clamp(1e-4, 1.0)
                    ems = 1.0 - ess
                    f_avg = f0 + (1.0 - f0) * (1.0 / 21.0)
                    f_ms_ems = (f_ss_ess * f_avg / (1.0 - ems * f_avg).clamp(min=1e-5)) * ems
                    energy_comp = 1.0 + f0 * (1.0 / ess.clamp(min=1e-3) - 1.0)

                    h_dir = normalize(v_dir + l_dir.view(1, 3))
                    ndotl = (final_n * l_dir.view(1, 3)).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
                    ndoth = (final_n * h_dir).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
                    vdoth = (v_dir * h_dir).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)

                    alpha = final_rough * final_rough
                    alpha2 = (alpha * alpha).clamp(min=1e-6)
                    d_den = ndoth * ndoth * (alpha2 - 1.0) + 1.0
                    d_ggx = alpha2 / (math.pi * d_den * d_den + 1e-7)

                    k_dir = ((final_rough + 1.0) ** 2) * 0.125
                    vis_term = 0.25 / ((ndotv * (1.0 - k_dir) + k_dir) * (ndotl * (1.0 - k_dir) + k_dir))
                    f_dir = f0 + (1.0 - f0) * ((1.0 - vdoth) ** 5)
                    kd_dir = (1.0 - f_dir) * (1.0 - final_metal)
                    brdf = kd_dir * final_albedo * (1.0 / math.pi) + (d_ggx * vis_term) * f_dir * energy_comp

                    lo_direct = brdf * s_col.view(1, 3) * (ndotl * sh_vis)

                    # Punctual multi-light direct shading (PointLight & SpotLight, up to 32 lights)
                    all_punctual: list[tuple[bool, Any]] = [(False, pl) for pl in point_lights] + [
                        (True, sl) for sl in spot_lights
                    ]
                    for is_spot, light in all_punctual[:32]:
                        l_pos = torch.as_tensor(light.position, dtype=torch.float32, device=dev).view(1, 3)
                        l_col = torch.as_tensor(light.color, dtype=torch.float32, device=dev).view(1, 3)
                        l_int = torch.as_tensor(light.intensity, dtype=torch.float32, device=dev).view(1, 1)
                        l_rng = torch.as_tensor(light.range, dtype=torch.float32, device=dev).clamp(min=1e-3).view(1, 1)
                        to_l = l_pos - pos
                        dist2 = (to_l * to_l).sum(dim=-1, keepdim=True)
                        rng2 = l_rng * l_rng
                        in_rng = (dist2 < rng2).to(torch.float32)
                        pl_dir = to_l * torch.rsqrt(dist2.clamp(min=1e-8))
                        pl_ndotl = (final_n * pl_dir).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
                        d_ratio2 = dist2 / rng2
                        win = (1.0 - d_ratio2 * d_ratio2).clamp(0.0, 1.0)
                        atten = ((win * win) / (dist2 + 0.05)) * in_rng
                        if is_spot:
                            sp_dir = normalize(torch.as_tensor(light.direction, dtype=torch.float32, device=dev)).view(1, 3)
                            in_rad = torch.as_tensor(light.inner_cone_deg, dtype=torch.float32, device=dev) * (math.pi / 180.0)
                            out_rad = torch.as_tensor(light.outer_cone_deg, dtype=torch.float32, device=dev) * (math.pi / 180.0)
                            cos_in = torch.cos(in_rad)
                            cos_out = torch.cos(out_rad)
                            inv_cd = 1.0 / (cos_in - cos_out).clamp(min=1e-4)
                            cd = (-pl_dir * sp_dir).sum(dim=-1, keepdim=True)
                            spot_t = ((cd - cos_out) * inv_cd).clamp(0.0, 1.0)
                            atten = atten * (spot_t * spot_t)

                        pl_h = normalize(v_dir + pl_dir)
                        pl_nh = (final_n * pl_h).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
                        pl_vh = (v_dir * pl_h).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
                        pl_dden = pl_nh * pl_nh * (alpha2 - 1.0) + 1.0
                        pl_d = alpha2 / (math.pi * pl_dden * pl_dden + 1e-7)
                        pl_vis = 0.25 / ((ndotv * (1.0 - k_dir) + k_dir) * (pl_ndotl * (1.0 - k_dir) + k_dir))
                        pl_f = f0 + (1.0 - f0) * ((1.0 - pl_vh) ** 5)
                        pl_kd = (1.0 - pl_f) * (1.0 - final_metal)
                        pl_brdf = pl_kd * final_albedo * (1.0 / math.pi) + (pl_d * pl_vis) * pl_f * energy_comp
                        lo_direct = lo_direct + pl_brdf * (l_col * l_int) * (pl_ndotl * atten)

                    irr = env.sample_irradiance(final_n)
                    refl = 2.0 * (final_n * v_dir).sum(dim=-1, keepdim=True) * final_n - v_dir
                    pref_col = env.sample_prefiltered(refl, final_rough.squeeze(-1))
                    spec_ibl = pref_col * f_ss_ess
                    kd_ibl = (1.0 - (f_ss_ess + f_ms_ems)).clamp(min=0.0) * (1.0 - final_metal)
                    ibl_total = spec_ibl + (f_ms_ems + kd_ibl * final_albedo) * irr

                    hdr = lo_direct + ibl_total * final_ao + final_em
                shaded4 = torch.cat([hdr, torch.ones((n_vis, 1), dtype=torch.float32, device=dev)], dim=-1)
                alb_met4 = torch.cat([final_albedo, final_metal], dim=-1)
                nrm_rgh4 = torch.cat([final_n, final_rough], dim=-1)
                pos_ao4 = torch.cat([pos, final_ao], dim=-1)

                idx4 = cov_pix.unsqueeze(1).expand(-1, 4)
                out_col_flat = out_col_flat.scatter(0, idx4, shaded4)
                out_alb_flat = out_alb_flat.scatter(0, idx4, alb_met4)
                out_nrm_flat = out_nrm_flat.scatter(0, idx4, nrm_rgh4)
                out_pos_flat = out_pos_flat.scatter(0, idx4, pos_ao4)

        # Optional Dielectric Glass Pass (transmission > 0)
        if tr_faces_l:
            tr_faces = torch.cat(tr_faces_l, dim=0)
            tr_glob = torch.cat(tr_glob_l, dim=0)
            if use_metal_diff:
                vis_tr, depth_tr, g_pix, g_bary = self._rasterize_vis_metal_diff(
                    clip_all, tr_faces, tr_glob, all_faces, curr_depth, width, height, cull=self.cull
                )
            else:
                vis_tr, depth_tr, g_pix, g_bary = self._rasterize_vis_pure_pytorch(
                    clip_all, tr_faces, tr_glob, curr_depth, width, height, cull=self.cull
                )
            if g_pix.numel() > 0:
                opaque_col_2d = out_col_flat.reshape(height, width, 4)
                opaque_dep_2d = curr_depth
                curr_depth = depth_tr
                curr_vis = torch.where(vis_tr >= 0, vis_tr, curr_vis)

                g_gtri = vis_tr.reshape(-1)[g_pix]
                tri_v = all_faces[g_gtri]
                wb3 = g_bary.unsqueeze(-1)
                pos = (wpos_all[tri_v] * wb3).sum(dim=1)
                geom_n = normalize((wnrm_all[tri_v] * wb3).sum(dim=1))
                tg_i = (wtng_all[tri_v] * wb3).sum(dim=1)
                uv_i = (uv_all[tri_v] * wb3).sum(dim=1)
                frag_inst = tri_inst[g_gtri]

                t_ortho = tg_i[:, :3] - geom_n * (geom_n * tg_i[:, :3]).sum(dim=-1, keepdim=True)
                t_len = torch.linalg.vector_norm(t_ortho, dim=-1, keepdim=True)
                up_g = torch.where(
                    geom_n[:, 1:2].abs() < 0.99,
                    torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=dev),
                    torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=dev),
                )
                tang_t = torch.where(t_len >= 1e-6, t_ortho / t_len.clamp(min=1e-8), normalize(torch.linalg.cross(up_g, geom_n)))
                hand = torch.where(tg_i[:, 3:4] < 0.0, -torch.ones_like(tg_i[:, 3:4]), torch.ones_like(tg_i[:, 3:4]))
                bitang_b = hand * torch.linalg.cross(geom_n, tang_t)

                ng = g_pix.shape[0]
                near_v = _as_scalar_float(getattr(camera, "near", 0.1))
                far_v = _as_scalar_float(getattr(camera, "far", 100.0))
                cam_z = v_mat[2, :3].view(1, 3)
                cam_tz = v_mat[2, 3]

                nadir_dir = torch.tensor([[0.0, -1.0, 0.0]], dtype=torch.float32, device=dev)
                zenith_dir = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32, device=dev)
                nadir = sample_equirect(env.env_map, nadir_dir)
                zenith = sample_equirect(env.env_map, zenith_dir).clamp(max=2.0)

                all_punctual_g: list[tuple[bool, Any]] = [(False, pl) for pl in point_lights] + [
                    (True, sl) for sl in spot_lights
                ]

                g_hdr_out = out_col_flat[g_pix, :3]
                g_alb_out = torch.ones((ng, 3), dtype=torch.float32, device=dev)
                g_nrm_out = geom_n
                g_rgh_out = torch.full((ng, 1), 0.08, dtype=torch.float32, device=dev)

                for m_idx, (_, _, mat) in enumerate(instances):
                    if _as_scalar_float(mat.transmission) <= 0.0:
                        continue
                    mask = frag_inst == m_idx
                    if not mask.any():
                        continue
                    mi = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                    n_m_frag = int(mi.shape[0])
                    pos_m = pos[mi]
                    gn_m = geom_n[mi]
                    tt_m = tang_t[mi]
                    bb_m = bitang_b[mi]
                    uv_m = uv_i[mi]
                    uv_s = uv_m * torch.as_tensor(mat.uv_scale, dtype=torch.float32, device=dev).view(1, 2)

                    vd = (
                        normalize(-v_mat[2, :3].view(1, 3)).expand(n_m_frag, 3)
                        if is_ortho
                        else normalize(camera.eye.view(1, 3) - pos_m)
                    )

                    alb_b = torch.as_tensor(mat.albedo, dtype=torch.float32, device=dev).view(1, 3)
                    if mat.albedo_map is not None:
                        td_g = mat.albedo_map.data.to(dtype=torch.float32)
                        if td_g.shape[0] == 1:
                            td_g = td_g.expand(3, -1, -1)
                        elif td_g.shape[0] > 3:
                            td_g = td_g[:3]
                        alb_m = alb_b * _sample_mip_bilinear_repeat_pytorch(td_g, uv_s)
                    else:
                        alb_m = alb_b.expand(n_m_frag, 3)

                    if mat.normal_map is not None:
                        td_n = mat.normal_map.data.to(dtype=torch.float32)
                        if td_n.shape[0] == 1:
                            td_n = td_n.expand(3, -1, -1)
                        elif td_n.shape[0] > 3:
                            td_n = td_n[:3]
                        ts = _sample_mip_bilinear_repeat_pytorch(td_n, uv_s) * 2.0 - 1.0
                        ns_t = torch.as_tensor(mat.normal_scale, dtype=torch.float32, device=dev)
                        ts_s = normalize(
                            torch.cat([ts[:, 0:1] * ns_t, ts[:, 1:2] * ns_t, ts[:, 2:3].clamp(min=1e-3)], dim=-1)
                        )
                        n_raw = normalize(ts_s[:, 0:1] * tt_m + ts_s[:, 1:2] * bb_m + ts_s[:, 2:3] * gn_m)
                        nv_raw = (n_raw * vd).sum(dim=-1, keepdim=True)
                        n_m = torch.where(nv_raw < 1e-4, normalize(n_raw + (1e-4 - nv_raw) * vd), n_raw)
                    else:
                        n_m = gn_m

                    r_base = torch.as_tensor(mat.roughness, dtype=torch.float32, device=dev).view(1, 1)
                    if mat.orm_map is not None:
                        td_o = mat.orm_map.data.to(dtype=torch.float32)
                        if td_o.shape[0] == 1:
                            td_o = td_o.expand(3, -1, -1)
                        elif td_o.shape[0] > 3:
                            td_o = td_o[:3]
                        orm_r = _sample_mip_bilinear_repeat_pytorch(td_o, uv_s)[:, 1:2]
                        rgh_m = (r_base * orm_r).clamp(0.02, 1.0)
                    else:
                        rgh_m = r_base.expand(n_m_frag, 1).clamp(0.02, 1.0)

                    ior_t = torch.as_tensor(mat.ior, dtype=torch.float32, device=dev).clamp(min=1.01).view(1, 1)
                    eta = 1.0 / ior_t
                    trans = torch.as_tensor(mat.transmission, dtype=torch.float32, device=dev).clamp(0.0, 1.0)
                    absorb = torch.as_tensor(mat.absorption_color, dtype=torch.float32, device=dev).view(1, 3).clamp(0.01, 1.0)
                    em_m = torch.as_tensor(mat.emission, dtype=torch.float32, device=dev).view(1, 3)
                    thick_t = torch.as_tensor(mat.thickness, dtype=torch.float32, device=dev).clamp(min=0.02).view(1, 1)
                    disp_t = torch.as_tensor(mat.dispersion, dtype=torch.float32, device=dev).clamp(min=0.0).view(1, 1)

                    # 1. Exact Unpolarized Dielectric Fresnel & Two-Surface Ball-Lens Snell Refraction
                    cos_i = (n_m * vd).sum(dim=-1, keepdim=True).clamp(1e-4, 1.0)
                    k_in = (1.0 - eta * eta * (1.0 - cos_i * cos_i)).clamp(min=0.0)
                    cos_t = torch.sqrt(k_in)
                    f_front = _fresnel_dielectric_pytorch(cos_i, eta)

                    t_in = normalize(eta * (-vd) + (eta * cos_i - cos_t) * n_m)
                    chord = thick_t * cos_t
                    p_exit = pos_m + chord * t_in

                    n_back = normalize(n_m + (2.0 * cos_t) * t_in)
                    cos_b = (t_in * n_back).sum(dim=-1, keepdim=True).clamp(1e-4, 1.0)
                    k_out = 1.0 - (ior_t * ior_t) * (1.0 - cos_b * cos_b)
                    refr_dir = ior_t * t_in - (ior_t * cos_b - torch.sqrt(k_out.clamp(min=0.0))) * n_back
                    tir_dir = t_in - 2.0 * (t_in * n_back).sum(dim=-1, keepdim=True) * n_back
                    t_exit_g = normalize(torch.where(k_out > 0.0, refr_dir, tir_dir))
                    f_back = _fresnel_dielectric_pytorch(cos_b, ior_t)

                    prev_m = out_col_flat[g_pix[mi], :3]
                    wall_bounce = 0.5 * (nadir * 0.45) + 0.5 * prev_m.clamp(max=0.20)
                    floor_bounce = 0.45 * wall_bounce + 0.28 * zenith

                    # 2. 20-Step Post-Bisected Screen-Space Raymarched Refraction + Depth-Coherent Cauchy Chromatic Dispersion
                    hit_refr, s_hit_refr, conf_refr = _raymarch_screen_opaque_pytorch(
                        p_exit, t_exit_g, 20, 0.04, 14.0, 0.40, 0.085,
                        vp, cam_z, cam_tz, opaque_dep_2d, near_v, far_v, is_ortho,
                    )

                    has_disp = bool((disp_t.detach() > 1e-4).any()) or disp_t.requires_grad
                    if has_disp:
                        t_exit_r = _ball_lens_exit_dir_pytorch(vd, n_m, (ior_t - disp_t).clamp(min=1.01), cos_i)
                        t_exit_b = _ball_lens_exit_dir_pytorch(vd, n_m, ior_t + disp_t, cos_i)
                        env_g = _sample_glass_env_pytorch(env.env_map, t_exit_g, rgh_m, wall_bounce, floor_bounce)
                        env_r_ch = _sample_glass_env_pytorch(env.env_map, t_exit_r, rgh_m, wall_bounce, floor_bounce)[:, 0:1]
                        env_b_ch = _sample_glass_env_pytorch(env.env_map, t_exit_b, rgh_m, wall_bounce, floor_bounce)[:, 2:3]
                        refr_col = torch.cat([env_r_ch, env_g[:, 1:2], env_b_ch], dim=-1)
                    else:
                        t_exit_r = t_exit_g
                        t_exit_b = t_exit_g
                        env_g = _sample_glass_env_pytorch(env.env_map, t_exit_g, rgh_m, wall_bounce, floor_bounce)
                        env_r_ch = env_g[:, 0:1]
                        env_b_ch = env_g[:, 2:3]
                        refr_col = env_g

                    if bool(hit_refr.any()):
                        hit_f = hit_refr.to(torch.float32).unsqueeze(-1) * conf_refr.unsqueeze(-1)
                        rough_refr_fade = (1.0 - ((rgh_m - 0.35) * (1.0 / 0.55)).clamp(0.0, 1.0)) * hit_f
                        s_col_v = s_hit_refr.unsqueeze(-1)
                        ug, vg, cwg = _project_uv_cw_pytorch(p_exit + s_col_v * t_exit_g, vp)
                        wg = _screen_edge_fade_pytorch(ug, vg, cwg).unsqueeze(-1) * rough_refr_fade
                        col_g = _sample_opaque_rgb_bilinear_pytorch(opaque_col_2d, ug, vg)
                        if not has_disp:
                            refr_col = refr_col * (1.0 - wg) + col_g * wg
                        else:
                            ixg = torch.floor(ug * float(width)).to(torch.int64).clamp(0, width - 1)
                            iyg = torch.floor(vg * float(height)).to(torch.int64).clamp(0, height - 1)
                            bzg = _linearize_ndc_pytorch(opaque_dep_2d[iyg, ixg], near_v, far_v, is_ortho)

                            ur_raw, vr_raw, cwr = _project_uv_cw_pytorch(p_exit + s_col_v * t_exit_r, vp)
                            ixr = torch.floor(ur_raw * float(width)).to(torch.int64).clamp(0, width - 1)
                            iyr = torch.floor(vr_raw * float(height)).to(torch.int64).clamp(0, height - 1)
                            ndcr = opaque_dep_2d[iyr, ixr]
                            tr_coh = (((_linearize_ndc_pytorch(ndcr, near_v, far_v, is_ortho) - bzg).abs() - 0.12) * (1.0 / 0.24)).clamp(0.0, 1.0)
                            coh_r = torch.where((cwr > 0.05) & (ndcr < 0.9999), 1.0 - tr_coh * tr_coh * (3.0 - 2.0 * tr_coh), torch.zeros_like(tr_coh))
                            ur = ug + (ur_raw - ug) * coh_r
                            vr = vg + (vr_raw - vg) * coh_r
                            wr = _screen_edge_fade_pytorch(ur, vr, cwg + (cwr - cwg) * coh_r).unsqueeze(-1) * rough_refr_fade
                            col_r = _sample_opaque_rgb_bilinear_pytorch(opaque_col_2d, ur, vr)[:, 0:1]

                            ub_raw, vb_raw, cwb = _project_uv_cw_pytorch(p_exit + s_col_v * t_exit_b, vp)
                            ixb = torch.floor(ub_raw * float(width)).to(torch.int64).clamp(0, width - 1)
                            iyb = torch.floor(vb_raw * float(height)).to(torch.int64).clamp(0, height - 1)
                            ndcb = opaque_dep_2d[iyb, ixb]
                            tb_coh = (((_linearize_ndc_pytorch(ndcb, near_v, far_v, is_ortho) - bzg).abs() - 0.12) * (1.0 / 0.24)).clamp(0.0, 1.0)
                            coh_b = torch.where((cwb > 0.05) & (ndcb < 0.9999), 1.0 - tb_coh * tb_coh * (3.0 - 2.0 * tb_coh), torch.zeros_like(tb_coh))
                            ub = ug + (ub_raw - ug) * coh_b
                            vb = vg + (vb_raw - vg) * coh_b
                            wb = _screen_edge_fade_pytorch(ub, vb, cwg + (cwb - cwg) * coh_b).unsqueeze(-1) * rough_refr_fade
                            col_b = _sample_opaque_rgb_bilinear_pytorch(opaque_col_2d, ub, vb)[:, 2:3]

                            refr_col = torch.cat(
                                [
                                    env_r_ch * (1.0 - wr) + col_r * wr,
                                    env_g[:, 1:2] * (1.0 - wg) + col_g[:, 1:2] * wg,
                                    env_b_ch * (1.0 - wb) + col_b * wb,
                                ],
                                dim=-1,
                            )

                    # 3. Sphere-Chord Beer-Lambert + 14-Step Post-Bisected Screen-Space Front Reflection + Concave Internal Bounce
                    beer = torch.exp(-(1.0 - absorb) * (chord * 1.85)) * alb_m

                    refl = normalize(2.0 * (n_m * vd).sum(dim=-1, keepdim=True) * n_m - vd)
                    refl_col = _sample_glass_env_pytorch(env.env_map, refl, rgh_m, wall_bounce, floor_bounce)
                    hit_refl, s_hit_refl, conf_refl = _raymarch_screen_opaque_pytorch(
                        pos_m, refl, 14, 0.04, 12.0, 0.35, 0.08,
                        vp, cam_z, cam_tz, opaque_dep_2d, near_v, far_v, is_ortho,
                    )
                    if bool(hit_refl.any()):
                        uf, vf, cwf = _project_uv_cw_pytorch(pos_m + s_hit_refl.unsqueeze(-1) * refl, vp)
                        t_rf = ((rgh_m - 0.15) * (1.0 / 0.55)).clamp(0.0, 1.0)
                        rough_refl_w = (1.0 - t_rf * t_rf * (3.0 - 2.0 * t_rf)) * conf_refl.unsqueeze(-1)
                        wf = (
                            _screen_edge_fade_pytorch(uf, vf, cwf).unsqueeze(-1)
                            * rough_refl_w
                            * hit_refl.to(torch.float32).unsqueeze(-1)
                        )
                        ss_refl = _sample_opaque_rgb_bilinear_pytorch(opaque_col_2d, uf, vf)
                        refl_col = refl_col * (1.0 - wf) + ss_refl * wf

                    refl_in = normalize(t_in - 2.0 * (t_in * n_back).sum(dim=-1, keepdim=True) * n_back)
                    back_env_rough = (rgh_m * 1.5 + 0.04).clamp(0.04, 1.0)
                    back_env_col = _sample_glass_env_pytorch(env.env_map, refl_in, back_env_rough, wall_bounce, floor_bounce)

                    # 4. Shadow-Tested Sun Catchlight + All Punctual Lights (Front Convex + Back Concave)
                    if shadow_map is not None:
                        sh_vis_g = sample_shadow_pcf(
                            shadow_map=shadow_map,
                            world_pos=pos_m,
                            world_normal=gn_m,
                            bias=self.shadow_bias,
                            normal_bias=self.shadow_normal_bias,
                            kernel_radius=self.pcf_radius,
                        ).unsqueeze(-1)
                    else:
                        sh_vis_g = 1.0

                    spec_rough = rgh_m.clamp(min=0.065)
                    a2 = ((spec_rough * spec_rough) ** 2).clamp(min=1e-6)
                    kd = ((spec_rough + 1.0) ** 2) * 0.125

                    hd = normalize(vd + l_dir.view(1, 3))
                    ndotl = (n_m * l_dir.view(1, 3)).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
                    ndoth = (n_m * hd).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
                    vdoth = (vd * hd).sum(dim=-1, keepdim=True).clamp(1e-4, 1.0)
                    d_den = ndoth * ndoth * (a2 - 1.0) + 1.0
                    d_ggx = a2 / (math.pi * d_den * d_den + 1e-7)
                    vt = 0.25 / ((cos_i * (1.0 - kd) + kd) * (ndotl * (1.0 - kd) + kd))
                    f_sun = _fresnel_dielectric_pytorch(vdoth, eta)
                    sun_sp = (s_col.view(1, 3) * (d_ggx * vt * f_sun * ndotl)).clamp(max=24.0) * sh_vis_g

                    n_in = -n_back
                    v_in = -t_in
                    back_rough = (rgh_m * 2.0 + 0.09).clamp(0.10, 1.0)
                    b_a2 = ((back_rough * back_rough) ** 2).clamp(min=1e-6)
                    b_kd = ((back_rough + 1.0) ** 2) * 0.125
                    h_back = normalize(v_in + l_dir.view(1, 3))
                    ndotl_b = (n_in * l_dir.view(1, 3)).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
                    ndoth_b = (n_in * h_back).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
                    db_den = ndoth_b * ndoth_b * (b_a2 - 1.0) + 1.0
                    db_ggx = b_a2 / (math.pi * db_den * db_den + 1e-7)
                    vis_b = 0.25 / ((cos_b * (1.0 - b_kd) + b_kd) * (ndotl_b * (1.0 - b_kd) + b_kd))
                    back_sun_sp = (
                        (1.0 - f_front)
                        * beer
                        * beer
                        * (s_col.view(1, 3) * (db_ggx * vis_b * f_back * ndotl_b)).clamp(max=4.0)
                        * (0.5 * sh_vis_g)
                    )

                    punctual_sp = torch.zeros_like(sun_sp)
                    for is_spot, light in all_punctual_g[:32]:
                        l_pos = torch.as_tensor(light.position, dtype=torch.float32, device=dev).view(1, 3)
                        l_col = torch.as_tensor(light.color, dtype=torch.float32, device=dev).view(1, 3)
                        l_int = torch.as_tensor(light.intensity, dtype=torch.float32, device=dev).view(1, 1)
                        l_rng = torch.as_tensor(light.range, dtype=torch.float32, device=dev).clamp(min=1e-3).view(1, 1)
                        l_rad = l_col * l_int
                        rng2 = l_rng * l_rng
                        sp_dir: Tensor | None = None
                        cos_out: Tensor | None = None
                        inv_cd: Tensor | None = None
                        if is_spot:
                            sp_dir = normalize(torch.as_tensor(light.direction, dtype=torch.float32, device=dev)).view(1, 3)
                            in_rad = torch.as_tensor(light.inner_cone_deg, dtype=torch.float32, device=dev) * (math.pi / 180.0)
                            out_rad = torch.as_tensor(light.outer_cone_deg, dtype=torch.float32, device=dev) * (math.pi / 180.0)
                            cos_in = torch.cos(in_rad)
                            cos_out = torch.cos(out_rad)
                            inv_cd = 1.0 / (cos_in - cos_out).clamp(min=1e-4)

                        # Front convex catchlight
                        to_l = l_pos - pos_m
                        dist2 = (to_l * to_l).sum(dim=-1, keepdim=True)
                        in_rng = (dist2 < rng2).to(torch.float32)
                        pl_dir = to_l * torch.rsqrt(dist2.clamp(min=1e-8))
                        pl_ndotl = (n_m * pl_dir).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
                        d_ratio2 = dist2 / rng2
                        win = (1.0 - d_ratio2 * d_ratio2).clamp(0.0, 1.0)
                        atten = ((win * win) / (dist2 + 0.05)) * in_rng
                        if is_spot and sp_dir is not None and cos_out is not None and inv_cd is not None:
                            cd = (-pl_dir * sp_dir).sum(dim=-1, keepdim=True)
                            spot_t = ((cd - cos_out) * inv_cd).clamp(0.0, 1.0)
                            atten = atten * (spot_t * spot_t)
                        pl_h = normalize(vd + pl_dir)
                        pl_nh = (n_m * pl_h).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
                        pl_vh = (vd * pl_h).sum(dim=-1, keepdim=True).clamp(1e-4, 1.0)
                        pl_dden = pl_nh * pl_nh * (a2 - 1.0) + 1.0
                        pl_d = a2 / (math.pi * pl_dden * pl_dden + 1e-7)
                        pl_vis = 0.25 / ((cos_i * (1.0 - kd) + kd) * (pl_ndotl * (1.0 - kd) + kd))
                        pl_f = _fresnel_dielectric_pytorch(pl_vh, eta)
                        punctual_sp = punctual_sp + (l_rad * (pl_d * pl_vis * pl_f * pl_ndotl * atten)).clamp(max=20.0)

                        # Concave back-surface catchlight
                        to_lb = l_pos - p_exit
                        dist2_b = (to_lb * to_lb).sum(dim=-1, keepdim=True)
                        in_rng_b = (dist2_b < rng2).to(torch.float32)
                        pl_dir_b = to_lb * torch.rsqrt(dist2_b.clamp(min=1e-8))
                        pl_ndotl_b = (n_in * pl_dir_b).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
                        d_ratio2_b = dist2_b / rng2
                        win_b = (1.0 - d_ratio2_b * d_ratio2_b).clamp(0.0, 1.0)
                        atten_b = ((win_b * win_b) / (dist2_b + 0.05)) * in_rng_b
                        if is_spot and sp_dir is not None and cos_out is not None and inv_cd is not None:
                            cd_b = (-pl_dir_b * sp_dir).sum(dim=-1, keepdim=True)
                            spot_tb = ((cd_b - cos_out) * inv_cd).clamp(0.0, 1.0)
                            atten_b = atten_b * (spot_tb * spot_tb)
                        pl_hb = normalize(v_in + pl_dir_b)
                        pl_nh_b = (n_in * pl_hb).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
                        pl_dden_b = pl_nh_b * pl_nh_b * (b_a2 - 1.0) + 1.0
                        pl_db = b_a2 / (math.pi * pl_dden_b * pl_dden_b + 1e-7)
                        pl_vis_b = 0.25 / ((cos_b * (1.0 - b_kd) + b_kd) * (pl_ndotl_b * (1.0 - b_kd) + b_kd))
                        b_sp = (l_rad * (pl_db * pl_vis_b * f_back * pl_ndotl_b * atten_b)).clamp(max=4.0)
                        punctual_sp = punctual_sp + (1.0 - f_front) * beer * beer * b_sp * 0.5

                    transmitted = (1.0 - f_front) * (1.0 - f_back) * refr_col * beer
                    back_bounce = (1.0 - f_front) * f_back * beer * beer * back_env_col
                    gl_hdr = transmitted + back_bounce + f_front * refl_col + sun_sp + back_sun_sp + punctual_sp + em_m
                    blended = prev_m * (1.0 - trans) + gl_hdr * trans

                    i3 = mi.unsqueeze(1).expand(-1, 3)
                    g_hdr_out = g_hdr_out.scatter(0, i3, blended)
                    g_alb_out = g_alb_out.scatter(0, i3, alb_m * (1.0 - trans))
                    g_nrm_out = g_nrm_out.scatter(0, i3, n_m)
                    g_rgh_out = g_rgh_out.scatter(0, mi.unsqueeze(1), rgh_m * (1.0 - trans) + trans)

                g_idx4 = g_pix.unsqueeze(1).expand(-1, 4)
                out_col_flat = out_col_flat.scatter(0, g_idx4, torch.cat([g_hdr_out, torch.ones((ng, 1), device=dev)], dim=-1))
                out_alb_flat = out_alb_flat.scatter(0, g_idx4, torch.cat([g_alb_out, torch.zeros((ng, 1), device=dev)], dim=-1))
                out_nrm_flat = out_nrm_flat.scatter(0, g_idx4, torch.cat([g_nrm_out, g_rgh_out], dim=-1))
                out_pos_flat = out_pos_flat.scatter(0, g_idx4, torch.cat([pos, torch.ones((ng, 1), device=dev)], dim=-1))

        return GBuffer(
            color=out_col_flat.reshape(height, width, 4),
            depth=curr_depth,
            albedo_metal=out_alb_flat.reshape(height, width, 4),
            normal_rough=out_nrm_flat.reshape(height, width, 4),
            world_pos=out_pos_flat.reshape(height, width, 4),
            vis_tri_id=curr_vis,
        )


__all__ = [
    "EnvironmentIBL",
    "GBuffer",
    "PBRMaterial",
    "PBRPipeline",
    "PBRTextures",
    "clear_pbr_caches",
    "compute_tangents",
    "get_metal_pbr_library",
    "sample_equirect",
]
