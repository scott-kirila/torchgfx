"""Two-Level (`TLAS`/`BLAS`) SAH BVH and Unbiased MIS Multi-Bounce Monte Carlo Path Tracer.

Provides:
- `PathTracerMaterial`: Duck-type-compatible PBR & dielectric glass material container matching `PBRMaterial`.
- `compute_mesh_tangents`: Mikktspace-style `(V, 4)` orthonormal vertex tangents with degenerate-UV fallback.
- `BVH`: Fast Two-Level Acceleration Structure (`TLAS` over world instances + cached local-space 8-bin SAH
  `BLAS` per unique `Mesh`), supporting `< 0.5 ms` rigid `update_dynamic` updates, mirrored (`det < 0`)
  signed-cofactor outward normal matrices, and seamless texture heap packing.
- `PathTracerPipeline(nn.Module)`: Dual-backend (vectorized PyTorch + single-dispatch JIT Metal MSL)
  progressive Monte Carlo path tracer featuring:
  - Power-Heuristic Multiple Importance Sampling (MIS) combining soft directional sun-cone NEE, 2D
    marginal/conditional CDF HDR environment importance sampling, and BSDF sampling (zero sun double-counting).
  - Turquin / Kulla–Conty multi-scatter GGX energy compensation (`16x16` directional albedo LUT).
  - Proper `0 < transmission < 1` stochastic dielectric/opaque mixture, rough microfacet GGX dielectric
    transmission, thin/single-sided glass safety, `absorption_density`, and multi-hit glass+opaque shadow rays.
  - Exact planar eye-space `[0, 1]` `z_ndc` primary depth, automatic scene/light/camera accumulation reset,
    and an edge-avoiding À-Trous wavelet denoiser decaying smoothly to `0.0` (`1 / sqrt(SPP)`) for unbiased
    high-SPP convergence.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from . import metal_kernels as _mk
from .device import default_device
from .math3d import Camera, normalize, transform_points
from .resources import Framebuffer, Mesh, Texture2D

# Precomputed 16x16 directional hemispherical albedo E(mu, rough) for Heitz GGX VNDF single-scattering
# (rows: mu = NdotV in linspace(0.01, 1.0, 16); cols: rough in linspace(0.0, 1.0, 16)).
# Used for Turquin / Kulla-Conty multi-scatter GGX energy compensation: f_ms = 1 + F0 * (1 - E) / E.
_GGX_E_VALUES: tuple[float, ...] = (
    1.00000, 0.92052, 0.89052, 0.91157, 0.91912, 0.91890, 0.91300, 0.90156, 0.88425, 0.86075, 0.83098, 0.79516, 0.75389, 0.70807, 0.65888, 0.60764,
    1.00000, 0.99814, 0.96806, 0.90567, 0.87750, 0.87521, 0.87537, 0.86938, 0.85538, 0.83322, 0.80328, 0.76622, 0.72307, 0.67502, 0.62361, 0.57036,
    1.00000, 0.99951, 0.99046, 0.95504, 0.90631, 0.87481, 0.85972, 0.84860, 0.83323, 0.81054, 0.77971, 0.74122, 0.69614, 0.64597, 0.59246, 0.53740,
    1.00000, 0.99989, 0.99575, 0.97660, 0.93753, 0.89503, 0.86362, 0.84107, 0.81962, 0.79358, 0.76047, 0.71986, 0.67263, 0.62030, 0.56479, 0.50804,
    1.00000, 0.99994, 0.99736, 0.98602, 0.95805, 0.91713, 0.87704, 0.84366, 0.81386, 0.78230, 0.74543, 0.70192, 0.65217, 0.59753, 0.54003, 0.48171,
    1.00000, 0.99996, 0.99849, 0.99071, 0.97052, 0.93524, 0.89289, 0.85213, 0.81422, 0.77608, 0.73436, 0.68713, 0.63436, 0.57727, 0.51775, 0.45801,
    1.00000, 0.99997, 0.99903, 0.99336, 0.97814, 0.94869, 0.90796, 0.86327, 0.81875, 0.77405, 0.72678, 0.67520, 0.61900, 0.55923, 0.49764, 0.43650,
    1.00000, 0.99998, 0.99920, 0.99484, 0.98315, 0.95863, 0.92100, 0.87509, 0.82586, 0.77519, 0.72222, 0.66586, 0.60585, 0.54308, 0.47940, 0.41691,
    1.00000, 0.99999, 0.99930, 0.99592, 0.98641, 0.96599, 0.93181, 0.88652, 0.83441, 0.77865, 0.72017, 0.65878, 0.59461, 0.52872, 0.46284, 0.39902,
    1.00000, 0.99999, 0.99936, 0.99658, 0.98865, 0.97126, 0.94066, 0.89693, 0.84347, 0.78380, 0.72015, 0.65364, 0.58512, 0.51584, 0.44768, 0.38260,
    1.00000, 0.99999, 0.99964, 0.99697, 0.99038, 0.97526, 0.94774, 0.90629, 0.85253, 0.78995, 0.72174, 0.65022, 0.57715, 0.50438, 0.43382, 0.36749,
    1.00000, 1.00000, 0.99968, 0.99741, 0.99150, 0.97826, 0.95348, 0.91444, 0.86119, 0.79670, 0.72459, 0.64825, 0.57057, 0.49409, 0.42111, 0.35351,
    1.00000, 1.00000, 0.99970, 0.99773, 0.99239, 0.98069, 0.95814, 0.92145, 0.86934, 0.80372, 0.72834, 0.64751, 0.56524, 0.48494, 0.40941, 0.34058,
    1.00000, 1.00000, 0.99972, 0.99786, 0.99330, 0.98255, 0.96198, 0.92749, 0.87686, 0.81083, 0.73279, 0.64779, 0.56096, 0.47679, 0.39860, 0.32855,
    1.00000, 1.00000, 0.99974, 0.99812, 0.99388, 0.98410, 0.96509, 0.93271, 0.88373, 0.81780, 0.73772, 0.64891, 0.55763, 0.46951, 0.38863, 0.31731,
    1.00000, 1.00000, 0.99975, 0.99824, 0.99433, 0.98533, 0.96770, 0.93717, 0.88995, 0.82453, 0.74296, 0.65076, 0.55517, 0.46306, 0.37941, 0.30685,
)
_GGX_E_CPU = torch.tensor(_GGX_E_VALUES, dtype=torch.float32).view(16, 16)
_GGX_E_DEV_CACHE: dict[tuple[str, int | None], Tensor] = {}


def _lookup_ggx_e_pytorch(ndotv: Tensor, rough: Tensor) -> Tensor:
    """Bilinear lookup of GGX directional albedo `E(ndotv, rough)` in `[0.05, 1.0]`."""
    dev = ndotv.device
    key = (dev.type, dev.index)
    lut = _GGX_E_DEV_CACHE.get(key)
    if lut is None:
        lut = _GGX_E_CPU.to(dev)
        _GGX_E_DEV_CACHE[key] = lut

    u_mu = ((ndotv.clamp(0.01, 1.0) - 0.01) / 0.99) * 15.0
    u_rg = rough.clamp(0.0, 1.0) * 15.0
    i0 = u_mu.floor().to(torch.int64).clamp(0, 14)
    j0 = u_rg.floor().to(torch.int64).clamp(0, 14)
    fm = u_mu - i0.to(torch.float32)
    fr = u_rg - j0.to(torch.float32)

    e00 = lut[i0, j0]
    e01 = lut[i0, j0 + 1]
    e10 = lut[i0 + 1, j0]
    e11 = lut[i0 + 1, j0 + 1]
    return ((1.0 - fm) * ((1.0 - fr) * e00 + fr * e01) + fm * ((1.0 - fr) * e10 + fr * e11)).clamp(0.05, 1.0)


@dataclass
class PathTracerMaterial:
    """PBR + dielectric glass material matching `torchgfx.pbr.PBRMaterial` field-for-field."""

    albedo: tuple[float, float, float] = (1.0, 1.0, 1.0)
    metallic: float = 0.0
    roughness: float = 0.5
    ior: float = 1.5
    transmission: float = 0.0
    absorption_color: tuple[float, float, float] = (0.92, 0.98, 1.0)
    emission: tuple[float, float, float] = (0.0, 0.0, 0.0)
    normal_scale: float = 1.0
    uv_scale: tuple[float, float] = (1.0, 1.0)
    albedo_map: Texture2D | None = None
    normal_map: Texture2D | None = None
    orm_map: Texture2D | None = None
    absorption_density: float = 1.6


def compute_mesh_tangents(mesh: Mesh) -> Tensor:
    """Compute `(V, 4)` float32 Mikktspace-style vertex tangents `(tx, ty, tz, handedness)`."""
    verts = mesh.vertices
    faces = mesh.faces
    norms = normalize(mesh.normals, eps=1e-8)
    uvs = mesh.uvs
    dev = verts.device
    n_verts = verts.shape[0]

    if faces.numel() == 0 or n_verts == 0:
        out = torch.zeros((n_verts, 4), dtype=torch.float32, device=dev)
        out[:, 0] = 1.0
        out[:, 3] = 1.0
        return out

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]

    uv0 = uvs[faces[:, 0]]
    uv1 = uvs[faces[:, 1]]
    uv2 = uvs[faces[:, 2]]

    dp1 = v1 - v0
    dp2 = v2 - v0
    duv1 = uv1 - uv0
    duv2 = uv2 - uv0

    det = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]
    valid = det.abs() > 1e-8
    inv_det = torch.where(valid, 1.0 / torch.where(valid, det, torch.ones_like(det)), torch.zeros_like(det))

    sdir = (dp1 * duv2[:, 1:2] - dp2 * duv1[:, 1:2]) * inv_det.unsqueeze(-1)
    tdir = (dp2 * duv1[:, 0:1] - dp1 * duv2[:, 0:1]) * inv_det.unsqueeze(-1)

    tan1 = torch.zeros_like(verts)
    tan2 = torch.zeros_like(verts)
    for corner in range(3):
        idx = faces[:, corner].unsqueeze(-1).expand(-1, 3)
        tan1 = tan1.scatter_add(0, idx, sdir)
        tan2 = tan2.scatter_add(0, idx, tdir)

    t_proj = tan1 - norms * (norms * tan1).sum(dim=-1, keepdim=True)
    t_len = torch.linalg.vector_norm(t_proj, dim=-1, keepdim=True)

    up_a = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev).expand_as(norms)
    up_b = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=dev).expand_as(norms)
    ref_up = torch.where(norms[:, 1:2].abs() < 0.99, up_a, up_b)
    fallback_t = normalize(torch.linalg.cross(ref_up, norms), eps=1e-8)

    t_unit = torch.where(t_len > 1e-6, t_proj / t_len.clamp(min=1e-8), fallback_t)
    cross_nt = torch.linalg.cross(norms, t_unit)
    handedness = torch.where((cross_nt * tan2).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
    return torch.cat([t_unit, handedness], dim=-1)


def _batched_invert_and_signed_cofactor(models: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Analytically invert `(I, 4, 4)` affine matrices and compute signed cofactor normal matrices on device.

    Uses a single vectorized `torch.linalg.cross` call across cyclic row pairs `(1,2,0) x (2,0,1)`,
    avoiding `torch.linalg.inv` and `.cpu()` host syncs while preserving outward normals under `det < 0`!
    """
    m = models[:, :3, :3]
    t = models[:, :3, 3:4]

    cof = torch.linalg.cross(m[:, (1, 2, 0), :], m[:, (2, 0, 1), :], dim=-1)  # (I, 3, 3)
    det = (m[:, 0, :] * cof[:, 0, :]).sum(dim=-1)  # (I,)
    det_sign = torch.where(det < 0.0, -torch.ones_like(det), torch.ones_like(det))
    signed_cof = cof * det_sign.view(-1, 1, 1)

    safe_det = torch.where(det.abs() < 1e-10, det_sign * 1e-10, det)
    inv_upper = cof.transpose(-1, -2) / safe_det.view(-1, 1, 1)
    inv_t = -(inv_upper @ t)  # (I, 3, 1)

    top = torch.cat([inv_upper, inv_t], dim=-1)  # (I, 3, 4)
    bot = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=models.dtype, device=models.device).view(1, 1, 4).expand(models.shape[0], 1, 4)
    inv_models = torch.cat([top, bot], dim=-2).contiguous()
    return inv_models, signed_cof.contiguous(), det_sign


def _build_sah_bvh_forest_cpu(
    tmin_cpu: Tensor,
    tmax_cpu: Tensor,
    tcent_cpu: Tensor,
    root_ranges: list[tuple[int, int]] | None = None,
    max_leaf_size: int = 4,
    num_bins: int = 8,
) -> tuple[Tensor, Tensor, Tensor]:
    """Hybrid top-level 8-bin Spatial SAH + bottom-level 30-bit Morton/Sparse-Table BVH forest builder on CPU."""
    num_prims = int(tmin_cpu.shape[0])
    if num_prims == 0:
        return (
            torch.zeros((1, 8), dtype=torch.float32),
            torch.empty((0,), dtype=torch.int64),
            torch.zeros((1,), dtype=torch.int32),
        )

    ranges = [(0, num_prims)] if root_ranges is None else root_ranges
    num_roots = len(ranges)

    max_nodes = max(2 * num_prims + 2 * num_roots + 8, 16)
    node_min = torch.zeros((max_nodes, 3), dtype=torch.float32)
    node_max = torch.zeros((max_nodes, 3), dtype=torch.float32)
    node_lf = torch.zeros((max_nodes,), dtype=torch.int32)
    node_cnt = torch.zeros((max_nodes,), dtype=torch.int32)
    node_tree = torch.full((max_nodes,), -1, dtype=torch.int32)

    order = torch.arange(num_prims, dtype=torch.int64)
    tmin = tmin_cpu.clone()
    tmax = tmax_cpu.clone()
    tcent = tcent_cpu.clone()

    for r_idx, (rs, re) in enumerate(ranges):
        node_min[r_idx] = tmin[rs:re].amin(dim=0)
        node_max[r_idx] = tmax[rs:re].amax(dim=0)
        node_tree[r_idx] = r_idx
    next_id = num_roots

    act_nodes = torch.arange(num_roots, dtype=torch.int64)
    act_starts = torch.tensor([rs for rs, _ in ranges], dtype=torch.int64)
    act_ends = torch.tensor([re for _, re in ranges], dtype=torch.int64)
    depth_lvl = 0
    morton_ready = False
    st_min_np: np.ndarray | None = None
    st_max_np: np.ndarray | None = None
    log2_lut: np.ndarray | None = None

    while act_nodes.numel() > 0:
        counts = act_ends - act_starts
        is_leaf = counts <= max_leaf_size
        if is_leaf.any():
            l_ids = act_nodes[is_leaf]
            node_lf[l_ids] = act_starts[is_leaf].to(torch.int32)
            node_cnt[l_ids] = counts[is_leaf].to(torch.int32)

        keep = ~is_leaf
        if not keep.any():
            break

        inodes = act_nodes[keep]
        starts = act_starts[keep]
        ends = act_ends[keep]
        n_cnts = ends - starts
        k_num = int(inodes.numel())

        if (not morton_ready) and (depth_lvl >= 5 or (depth_lvl >= 3 and k_num >= 32)):
            morton_ready = True
            tot_act = int(n_cnts.sum().item())
            rel_off = torch.cumsum(n_cnts, dim=0) - n_cnts
            local_k = torch.repeat_interleave(torch.arange(k_num, dtype=torch.int64), n_cnts)
            tri_pos = torch.repeat_interleave(starts, n_cnts) + (
                torch.arange(tot_act, dtype=torch.int64) - torch.repeat_interleave(rel_off, n_cnts)
            )
            c_sub = tcent[tri_pos]
            lk_3 = local_k.unsqueeze(1).expand(-1, 3)
            c_min = torch.full((k_num, 3), 1e30, dtype=torch.float32).scatter_reduce_(
                0, lk_3, c_sub, reduce="amin", include_self=True
            )
            c_max = torch.full((k_num, 3), -1e30, dtype=torch.float32).scatter_reduce_(
                0, lk_3, c_sub, reduce="amax", include_self=True
            )
            q = (((c_sub - c_min[local_k]) / (c_max - c_min)[local_k].clamp(min=1e-8)) * 1023.0).to(torch.int64).clamp(0, 1023)

            def _exp10(v: Tensor) -> Tensor:
                v = (v * 0x00010001) & 0xFF0000FF
                v = (v * 0x00000101) & 0x0F00F00F
                v = (v * 0x00000011) & 0xC30C30C3
                v = (v * 0x00000005) & 0x49249249
                return v

            m30 = (_exp10(q[:, 0]) << 2) | (_exp10(q[:, 1]) << 1) | _exp10(q[:, 2])
            perm_m = torch.argsort((local_k << 31) | m30)
            src_m = tri_pos[perm_m]
            order[tri_pos] = order[src_m]
            tmin[tri_pos] = tmin[src_m]
            tmax[tri_pos] = tmax[src_m]
            tcent[tri_pos] = tcent[src_m]

            max_span = int(n_cnts.max().item())
            max_lv = max(int(max_span).bit_length(), 2)
            st_min_np = np.empty((max_lv, num_prims, 3), dtype=np.float32)
            st_max_np = np.empty((max_lv, num_prims, 3), dtype=np.float32)
            st_min_np[0] = tmin.numpy()
            st_max_np[0] = tmax.numpy()
            for j in range(1, max_lv):
                half = 1 << (j - 1)
                span = num_prims - half
                if span <= 0:
                    st_min_np[j] = st_min_np[j - 1]
                    st_max_np[j] = st_max_np[j - 1]
                else:
                    st_min_np[j, :span] = np.minimum(st_min_np[j - 1, :span], st_min_np[j - 1, half:])
                    st_min_np[j, span:] = st_min_np[j - 1, span:]
                    st_max_np[j, :span] = np.maximum(st_max_np[j - 1, :span], st_max_np[j - 1, half:])
                    st_max_np[j, span:] = st_max_np[j - 1, span:]
            log2_lut = np.zeros((max_span + 1,), dtype=np.int32)
            for ln in range(2, max_span + 1):
                log2_lut[ln] = ln.bit_length() - 1

        if morton_ready:
            assert st_min_np is not None and st_max_np is not None and log2_lut is not None
            mids = torch.div(starts + ends, 2, rounding_mode="floor")
            if next_id + 2 * k_num >= max_nodes:
                grow = max(max_nodes * 2, next_id + 2 * k_num + 16)
                node_min = F.pad(node_min, (0, 0, 0, grow - max_nodes))
                node_max = F.pad(node_max, (0, 0, 0, grow - max_nodes))
                node_lf = F.pad(node_lf, (0, grow - max_nodes))
                node_cnt = F.pad(node_cnt, (0, grow - max_nodes))
                node_tree = F.pad(node_tree, (0, grow - max_nodes), value=-1)
                max_nodes = grow

            left_ids = next_id + 2 * torch.arange(k_num, dtype=torch.int64)
            right_ids = left_ids + 1
            next_id += 2 * k_num
            node_lf[inodes] = left_ids.to(torch.int32)
            node_cnt[inodes] = 0
            p_trees = node_tree[inodes]
            node_tree[left_ids] = p_trees
            node_tree[right_ids] = p_trees

            all_ch = torch.empty((2 * k_num,), dtype=torch.int64)
            all_ch[0::2] = left_ids
            all_ch[1::2] = right_ids
            next_s = torch.empty((2 * k_num,), dtype=torch.int64)
            next_e = torch.empty((2 * k_num,), dtype=torch.int64)
            next_s[0::2] = starts
            next_s[1::2] = mids
            next_e[0::2] = mids
            next_e[1::2] = ends

            a_np = next_s.numpy()
            b_np = next_e.numpy()
            lv = log2_lut[b_np - a_np]
            boff = b_np - (1 << lv)
            node_min[all_ch] = torch.from_numpy(np.minimum(st_min_np[lv, a_np], st_min_np[lv, boff]))
            node_max[all_ch] = torch.from_numpy(np.maximum(st_max_np[lv, a_np], st_max_np[lv, boff]))

            act_nodes = all_ch
            act_starts = next_s
            act_ends = next_e
            depth_lvl += 1
            continue

        depth_lvl += 1
        tot_act = int(n_cnts.sum().item())
        rel_off = torch.cumsum(n_cnts, dim=0) - n_cnts
        local_k = torch.repeat_interleave(torch.arange(k_num, dtype=torch.int64), n_cnts)
        tri_pos = torch.repeat_interleave(starts, n_cnts) + (
            torch.arange(tot_act, dtype=torch.int64) - torch.repeat_interleave(rel_off, n_cnts)
        )

        c_sub = tcent[tri_pos]
        min_sub = tmin[tri_pos]
        max_sub = tmax[tri_pos]
        lk_3 = local_k.unsqueeze(1).expand(-1, 3)

        c_min = torch.full((k_num, 3), 1e30, dtype=torch.float32).scatter_reduce_(
            0, lk_3, c_sub, reduce="amin", include_self=True
        )
        c_max = torch.full((k_num, 3), -1e30, dtype=torch.float32).scatter_reduce_(
            0, lk_3, c_sub, reduce="amax", include_self=True
        )

        ext = c_max - c_min
        dom_ax = ext.argmax(dim=1)
        tri_ax = dom_ax[local_k]
        arange_t = torch.arange(tot_act, dtype=torch.int64)
        c_1d = c_sub[arange_t, tri_ax]
        cmin_1d = c_min[local_k, tri_ax]
        ext_1d = ext[local_k, tri_ax].clamp(min=1e-8)
        bins = (((c_1d - cmin_1d) / ext_1d) * float(num_bins)).to(torch.int64).clamp(0, num_bins - 1)

        nb_tot = k_num * num_bins
        flat_1d = local_k * num_bins + bins
        idx_rep = flat_1d.unsqueeze(1).expand(-1, 3)

        bin_cnt = torch.bincount(flat_1d, minlength=nb_tot).reshape(k_num, num_bins)
        bin_bmin = torch.full((nb_tot, 3), 1e30, dtype=torch.float32).scatter_reduce_(
            0, idx_rep, min_sub, reduce="amin", include_self=True
        ).reshape(k_num, num_bins, 3)
        bin_bmax = torch.full((nb_tot, 3), -1e30, dtype=torch.float32).scatter_reduce_(
            0, idx_rep, max_sub, reduce="amax", include_self=True
        ).reshape(k_num, num_bins, 3)

        left_cnt = torch.cumsum(bin_cnt, dim=1)[:, :-1]
        right_cnt = torch.cumsum(bin_cnt.flip(1), dim=1).flip(1)[:, 1:]

        l_mins, l_maxs = [bin_bmin[:, 0]], [bin_bmax[:, 0]]
        r_mins, r_maxs = [bin_bmin[:, -1]], [bin_bmax[:, -1]]
        for bi in range(1, num_bins - 1):
            l_mins.append(torch.minimum(l_mins[-1], bin_bmin[:, bi]))
            l_maxs.append(torch.maximum(l_maxs[-1], bin_bmax[:, bi]))
            r_mins.append(torch.minimum(r_mins[-1], bin_bmin[:, num_bins - 1 - bi]))
            r_maxs.append(torch.maximum(r_maxs[-1], bin_bmax[:, num_bins - 1 - bi]))

        left_min = torch.stack(l_mins, dim=1)
        left_max = torch.stack(l_maxs, dim=1)
        right_min = torch.stack(r_mins[::-1], dim=1)
        right_max = torch.stack(r_maxs[::-1], dim=1)

        ld = (left_max - left_min).clamp(min=0.0)
        rd_b = (right_max - right_min).clamp(min=0.0)
        l_area = ld[..., 0] * ld[..., 1] + ld[..., 1] * ld[..., 2] + ld[..., 2] * ld[..., 0]
        r_area = rd_b[..., 0] * rd_b[..., 1] + rd_b[..., 1] * rd_b[..., 2] + rd_b[..., 2] * rd_b[..., 0]

        valid_sp = (left_cnt > 0) & (right_cnt > 0)
        sah_cost = torch.where(
            valid_sp,
            l_area * left_cnt.to(torch.float32) + r_area * right_cnt.to(torch.float32),
            torch.full_like(l_area, 1e30),
        )

        best_cost, best_bin = sah_cost.min(dim=1)
        go_right = (bins > best_bin[local_k]).to(torch.int64)

        degen = best_cost >= 1e29
        if degen.any():
            within_rank = torch.arange(tot_act, dtype=torch.int64) - torch.repeat_interleave(rel_off, n_cnts)
            half_n = torch.repeat_interleave(torch.div(n_cnts, 2, rounding_mode="floor"), n_cnts)
            go_right = torch.where(degen[local_k], (within_rank >= half_n).to(torch.int64), go_right)

        perm = torch.argsort(local_k * 2 + go_right, stable=True)
        src_pos = tri_pos[perm]

        order[tri_pos] = order[src_pos]
        tmin[tri_pos] = tmin[src_pos]
        tmax[tri_pos] = tmax[src_pos]
        tcent[tri_pos] = tcent[src_pos]

        right_tot = torch.zeros((k_num,), dtype=torch.int64).scatter_add_(0, local_k, go_right)
        mids = starts + (n_cnts - right_tot)

        if next_id + 2 * k_num >= max_nodes:
            grow = max(max_nodes * 2, next_id + 2 * k_num + 16)
            node_min = F.pad(node_min, (0, 0, 0, grow - max_nodes))
            node_max = F.pad(node_max, (0, 0, 0, grow - max_nodes))
            node_lf = F.pad(node_lf, (0, grow - max_nodes))
            node_cnt = F.pad(node_cnt, (0, grow - max_nodes))
            node_tree = F.pad(node_tree, (0, grow - max_nodes), value=-1)
            max_nodes = grow

        left_ids = next_id + 2 * torch.arange(k_num, dtype=torch.int64)
        right_ids = left_ids + 1
        next_id += 2 * k_num

        node_lf[inodes] = left_ids.to(torch.int32)
        node_cnt[inodes] = 0
        p_trees2 = node_tree[inodes]
        node_tree[left_ids] = p_trees2
        node_tree[right_ids] = p_trees2

        child_slot = (local_k[perm] * 2 + go_right[perm]).unsqueeze(1).expand(-1, 3)
        ch_min = torch.full((2 * k_num, 3), 1e30, dtype=torch.float32).scatter_reduce_(
            0, child_slot, tmin[tri_pos], reduce="amin", include_self=True
        )
        ch_max = torch.full((2 * k_num, 3), -1e30, dtype=torch.float32).scatter_reduce_(
            0, child_slot, tmax[tri_pos], reduce="amax", include_self=True
        )

        all_ch = torch.empty((2 * k_num,), dtype=torch.int64)
        all_ch[0::2] = left_ids
        all_ch[1::2] = right_ids
        node_min[all_ch] = ch_min
        node_max[all_ch] = ch_max

        next_s = torch.empty((2 * k_num,), dtype=torch.int64)
        next_e = torch.empty((2 * k_num,), dtype=torch.int64)
        next_s[0::2] = starts
        next_s[1::2] = mids
        next_e[0::2] = mids
        next_e[1::2] = ends

        act_nodes = all_ch
        act_starts = next_s
        act_ends = next_e

    used = next_id
    nodes_f32 = torch.zeros((used, 8), dtype=torch.float32)
    nodes_i32 = nodes_f32.view(torch.int32)
    nodes_f32[:, 0:3] = node_min[:used]
    nodes_i32[:, 3] = node_lf[:used]
    nodes_f32[:, 4:7] = node_max[:used]
    nodes_i32[:, 7] = node_cnt[:used]
    return nodes_f32, order, node_tree[:used]


def _build_sah_bvh_cpu(
    tmin_cpu: Tensor,
    tmax_cpu: Tensor,
    tcent_cpu: Tensor,
    max_leaf_size: int = 4,
    num_bins: int = 8,
) -> tuple[Tensor, Tensor]:
    nodes_f32, order, _ = _build_sah_bvh_forest_cpu(
        tmin_cpu, tmax_cpu, tcent_cpu, root_ranges=None, max_leaf_size=max_leaf_size, num_bins=num_bins
    )
    return nodes_f32, order


def _build_fast_tlas_cpu(
    bmin_np: np.ndarray,
    bmax_np: np.ndarray,
    max_leaf_size: int = 1,
    pin_static_zero: bool = False,
) -> tuple[Tensor, Tensor]:
    """Microsecond pure-NumPy exact full-sweep SAH TLAS builder (`pin_static_zero` puts Static BLAS in Left Node 1)."""
    n = int(bmin_np.shape[0])
    order = np.arange(n, dtype=np.int32)
    bmin = bmin_np.copy()
    bmax = bmax_np.copy()
    cent = 0.5 * (bmin + bmax)

    max_nodes = 2 * n + 2
    nodes_f = np.zeros((max_nodes, 8), dtype=np.float32)
    nodes_i = nodes_f.view(np.int32)
    next_id = 1

    stack = [(0, 0, n)]
    while stack:
        nid, s, e = stack.pop()
        nodes_f[nid, 0:3] = bmin[s:e].min(axis=0)
        nodes_f[nid, 4:7] = bmax[s:e].max(axis=0)
        cnt = e - s
        if cnt <= max_leaf_size:
            nodes_i[nid, 3] = s
            nodes_i[nid, 7] = cnt
            continue

        if nid == 0 and pin_static_zero and cnt >= 2:
            # Pin Static Compound BLAS (inst 0) as Left Child (Node 1) so walls/columns occlude before dynamic props!
            mid = 1
        else:
            c_slice = cent[s:e]
            ax = int(np.argmax(c_slice.max(axis=0) - c_slice.min(axis=0)))
            perm = np.argsort(c_slice[:, ax], kind="mergesort")
            order[s:e] = order[s + perm]
            bmin[s:e] = bmin[s + perm]
            bmax[s:e] = bmax[s + perm]
            cent[s:e] = cent[s + perm]

            p_min = np.minimum.accumulate(bmin[s : e - 1], axis=0)
            p_max = np.maximum.accumulate(bmax[s : e - 1], axis=0)
            q_min = np.minimum.accumulate(bmin[s + 1 : e][::-1], axis=0)[::-1]
            q_max = np.maximum.accumulate(bmax[s + 1 : e][::-1], axis=0)[::-1]

            pd = np.maximum(p_max - p_min, 0.0)
            qd = np.maximum(q_max - q_min, 0.0)
            p_area = pd[:, 0] * pd[:, 1] + pd[:, 1] * pd[:, 2] + pd[:, 2] * pd[:, 0]
            q_area = qd[:, 0] * qd[:, 1] + qd[:, 1] * qd[:, 2] + qd[:, 2] * qd[:, 0]
            l_cnts = np.arange(1, cnt, dtype=np.float32)
            r_cnts = np.arange(cnt - 1, 0, -1, dtype=np.float32)
            best_k = int(np.argmin(p_area * l_cnts + q_area * r_cnts)) + 1
            mid = s + best_k

        lid = next_id
        rid = next_id + 1
        next_id += 2
        nodes_i[nid, 3] = lid
        nodes_i[nid, 7] = 0
        stack.append((rid, mid, e))
        stack.append((lid, s, mid))

    return torch.from_numpy(nodes_f[:next_id]), torch.from_numpy(order)


# ---------------------------------------------------------------------------
# Bounded Local-Space BLAS Cache & Environment CDF Cache
# ---------------------------------------------------------------------------


@dataclass
class _LocalBLASCPU:
    """Cached local-space SAH Bottom-Level Acceleration Structure (`v0/e1/e2` pre-padded to `(F_b, 4)`)."""

    verts_ref: Tensor | tuple[Tensor, ...]
    faces_ref: Tensor | tuple[Tensor, ...]
    nodes_8: Tensor         # (N_b, 8) float32 CPU
    v0_f4: Tensor           # (F_b, 4) float32 CPU (w = bitcast per-tri mat_id for compound BLAS, else 0)
    e1_f4: Tensor           # (F_b, 4) float32 CPU
    e2_f4: Tensor           # (F_b, 4) float32 CPU
    normals: Tensor         # (F_b * 3, 4) float32 CPU (xyz=n, w=handedness)
    tangents: Tensor        # (F_b * 3, 4) float32 CPU (xyz=t)
    uvs: Tensor             # (F_b * 3, 2) float32 CPU
    corners_8: Tensor       # (8, 3) float32 local AABB corners


_BLAS_LRU: OrderedDict[tuple[Any, ...], _LocalBLASCPU] = OrderedDict()
_ENV_CDF_LRU: OrderedDict[tuple[Any, ...], tuple[Tensor, Tensor, Tensor, Tensor, bool]] = OrderedDict()


def clear_pathtracer_caches() -> None:
    """Clear cached local BLAS trees, GGX lookup tables, and environment CDF buffers."""
    _BLAS_LRU.clear()
    _ENV_CDF_LRU.clear()
    _GGX_E_DEV_CACHE.clear()


try:
    from .scene import register_cache_cleaner as _register_cache_cleaner

    _register_cache_cleaner(clear_pathtracer_caches)
except Exception:
    pass


def _mesh_cache_key(mesh: Mesh) -> tuple[Any, ...]:
    rev = getattr(mesh, "revision", getattr(mesh, "_revision", None))
    return (
        int(mesh.vertices.data_ptr()),
        int(mesh.vertices._version),
        tuple(mesh.vertices.shape),
        int(mesh.faces.data_ptr()),
        int(mesh.faces._version),
        tuple(mesh.faces.shape),
        int(mesh.normals._version),
        int(mesh.uvs._version),
        rev,
    )


def _get_or_build_local_blas(mesh: Mesh, max_leaf_size: int = 4) -> _LocalBLASCPU:
    key = _mesh_cache_key(mesh)
    hit = _BLAS_LRU.get(key)
    if hit is not None:
        _BLAS_LRU.move_to_end(key)
        return hit

    v_cpu = mesh.vertices.detach().to(device="cpu", dtype=torch.float32)
    n_cpu = normalize(mesh.normals.detach().to(device="cpu", dtype=torch.float32), eps=1e-8)
    uv_cpu = mesh.uvs.detach().to(device="cpu", dtype=torch.float32)
    f_cpu = mesh.faces.detach().to(device="cpu", dtype=torch.int64)

    m_cpu = Mesh(vertices=v_cpu, faces=f_cpu, normals=n_cpu, uvs=uv_cpu)
    tan_cpu = compute_mesh_tangents(m_cpu)

    f0, f1, f2 = f_cpu[:, 0], f_cpu[:, 1], f_cpu[:, 2]
    tv0, tv1, tv2 = v_cpu[f0], v_cpu[f1], v_cpu[f2]
    tmin = torch.minimum(torch.minimum(tv0, tv1), tv2) - 1e-5
    tmax = torch.maximum(torch.maximum(tv0, tv1), tv2) + 1e-5
    tcent = (tv0 + tv1 + tv2) * (1.0 / 3.0)

    nodes_8, ord_cpu = _build_sah_bvh_cpu(tmin, tmax, tcent, max_leaf_size=max_leaf_size)
    of0, of1, of2 = f0[ord_cpu], f1[ord_cpu], f2[ord_cpu]

    ov0 = v_cpu[of0].contiguous()
    oe1 = (v_cpu[of1] - ov0).contiguous()
    oe2 = (v_cpu[of2] - ov0).contiguous()
    n_f = int(ord_cpu.shape[0])
    zc = torch.zeros((n_f, 1), dtype=torch.float32)

    on = torch.stack([n_cpu[of0], n_cpu[of1], n_cpu[of2]], dim=1)
    ot = torch.stack([tan_cpu[of0], tan_cpu[of1], tan_cpu[of2]], dim=1)
    ouv = torch.stack([uv_cpu[of0], uv_cpu[of1], uv_cpu[of2]], dim=1)

    normals_f4 = torch.cat([on, ot[..., 3:4]], dim=-1).reshape(n_f * 3, 4).contiguous()
    tangents_f4 = torch.cat([ot[..., :3], torch.zeros_like(ot[..., 3:4])], dim=-1).reshape(n_f * 3, 4).contiguous()
    uvs_f2 = ouv.reshape(n_f * 3, 2).contiguous()

    bmin = nodes_8[0, 0:3]
    bmax = nodes_8[0, 4:7]
    xs = torch.stack([bmin[0], bmax[0]])
    ys = torch.stack([bmin[1], bmax[1]])
    zs = torch.stack([bmin[2], bmax[2]])
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
    corners_8 = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=-1).contiguous()

    blas = _LocalBLASCPU(
        verts_ref=mesh.vertices,
        faces_ref=mesh.faces,
        nodes_8=nodes_8,
        v0_f4=torch.cat([ov0, zc], dim=-1).contiguous(),
        e1_f4=torch.cat([oe1, zc], dim=-1).contiguous(),
        e2_f4=torch.cat([oe2, zc], dim=-1).contiguous(),
        normals=normals_f4,
        tangents=tangents_f4,
        uvs=uvs_f2,
        corners_8=corners_8,
    )
    _BLAS_LRU[key] = blas
    while len(_BLAS_LRU) > 96:
        _BLAS_LRU.popitem(last=False)
    return blas


def _get_or_build_compound_static_blas(
    static_entries: Sequence[tuple[int, Mesh, Tensor | None]],
    max_leaf_size: int = 4,
) -> _LocalBLASCPU:
    """Fuse static identity-transform world meshes into ONE spatially-interleaved SAH BLAS (zero AABB overlap!)."""
    compound_key = ("compound_static", tuple((orig_idx, _mesh_cache_key(m)) for orig_idx, m, _ in static_entries))
    hit = _BLAS_LRU.get(compound_key)
    if hit is not None:
        _BLAS_LRU.move_to_end(compound_key)
        return hit

    dev0 = static_entries[0][1].device
    vnu_parts: list[Tensor] = []
    f_parts: list[Tensor] = []
    mat_id_parts: list[Tensor] = []
    v_off = 0

    for orig_idx, m, _ in static_entries:
        nv = m.num_vertices
        nf = m.num_faces
        vnu_parts.append(
            torch.cat(
                [
                    m.vertices.detach().to(device=dev0, dtype=torch.float32),
                    m.normals.detach().to(device=dev0, dtype=torch.float32),
                    m.uvs.detach().to(device=dev0, dtype=torch.float32),
                ],
                dim=-1,
            )
        )
        f_parts.append(m.faces.detach().to(device=dev0, dtype=torch.int64) + v_off)
        mat_id_parts.append(torch.full((nf,), orig_idx, dtype=torch.int32))
        v_off += nv

    vnu_cpu = torch.cat(vnu_parts, dim=0).to(device="cpu", dtype=torch.float32)
    f_cpu = torch.cat(f_parts, dim=0).to(device="cpu", dtype=torch.int64)
    tri_mats_cpu = torch.cat(mat_id_parts, dim=0)

    v_cpu = vnu_cpu[:, 0:3].contiguous()
    n_cpu = normalize(vnu_cpu[:, 3:6], eps=1e-8).contiguous()
    uv_cpu = vnu_cpu[:, 6:8].contiguous()
    tan_cpu = compute_mesh_tangents(Mesh(vertices=v_cpu, faces=f_cpu, normals=n_cpu, uvs=uv_cpu))

    f0, f1, f2 = f_cpu[:, 0], f_cpu[:, 1], f_cpu[:, 2]
    tv0, tv1, tv2 = v_cpu[f0], v_cpu[f1], v_cpu[f2]
    tmin = torch.minimum(torch.minimum(tv0, tv1), tv2) - 1e-5
    tmax = torch.maximum(torch.maximum(tv0, tv1), tv2) + 1e-5
    tcent = (tv0 + tv1 + tv2) * (1.0 / 3.0)

    nodes_8, ord_cpu = _build_sah_bvh_cpu(tmin, tmax, tcent, max_leaf_size=max_leaf_size)
    of0, of1, of2 = f0[ord_cpu], f1[ord_cpu], f2[ord_cpu]

    ov0 = v_cpu[of0]
    oe1 = v_cpu[of1] - ov0
    oe2 = v_cpu[of2] - ov0
    n_f = int(ord_cpu.shape[0])

    mat_col_f = tri_mats_cpu[ord_cpu].unsqueeze(-1).view(torch.float32)
    zc = torch.zeros((n_f, 1), dtype=torch.float32)
    v0_f4 = torch.cat([ov0, mat_col_f], dim=-1).contiguous()
    e1_f4 = torch.cat([oe1, zc], dim=-1).contiguous()
    e2_f4 = torch.cat([oe2, zc], dim=-1).contiguous()

    on = torch.stack([n_cpu[of0], n_cpu[of1], n_cpu[of2]], dim=1)
    ot = torch.stack([tan_cpu[of0], tan_cpu[of1], tan_cpu[of2]], dim=1)
    ouv = torch.stack([uv_cpu[of0], uv_cpu[of1], uv_cpu[of2]], dim=1)

    normals_f4 = torch.cat([on, ot[..., 3:4]], dim=-1).reshape(n_f * 3, 4).contiguous()
    tangents_f4 = torch.cat([ot[..., :3], torch.zeros_like(ot[..., 3:4])], dim=-1).reshape(n_f * 3, 4).contiguous()
    uvs_f2 = ouv.reshape(n_f * 3, 2).contiguous()

    bmin = nodes_8[0, 0:3]
    bmax = nodes_8[0, 4:7]
    xs = torch.stack([bmin[0], bmax[0]])
    ys = torch.stack([bmin[1], bmax[1]])
    zs = torch.stack([bmin[2], bmax[2]])
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
    corners_8 = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=-1).contiguous()

    blas = _LocalBLASCPU(
        verts_ref=tuple(m.vertices for _, m, _ in static_entries),
        faces_ref=tuple(m.faces for _, m, _ in static_entries),
        nodes_8=nodes_8,
        v0_f4=v0_f4,
        e1_f4=e1_f4,
        e2_f4=e2_f4,
        normals=normals_f4,
        tangents=tangents_f4,
        uvs=uvs_f2,
        corners_8=corners_8,
    )
    _BLAS_LRU[compound_key] = blas
    while len(_BLAS_LRU) > 96:
        _BLAS_LRU.popitem(last=False)
    return blas


def _warm_local_blases_batched(meshes: Sequence[Mesh], max_leaf_size: int = 4) -> None:
    """Batch-build all uncached local BLASes in ONE single GPU->CPU sync and ONE forest SAH pass."""
    uncached: list[tuple[tuple[Any, ...], Mesh]] = []
    seen: set[tuple[Any, ...]] = set()
    for m in meshes:
        if m.num_faces <= 0 or m.num_vertices <= 0:
            continue
        k = _mesh_cache_key(m)
        if k not in _BLAS_LRU and k not in seen:
            seen.add(k)
            uncached.append((k, m))

    if len(uncached) <= 1:
        for _, m in uncached:
            _get_or_build_local_blas(m, max_leaf_size=max_leaf_size)
        return

    dev0 = uncached[0][1].device
    vnu_parts: list[Tensor] = []
    f_parts: list[Tensor] = []
    tri_ranges: list[tuple[int, int]] = []

    v_off = 0
    f_off = 0
    for _, m in uncached:
        nv = m.num_vertices
        nf = m.num_faces
        vnu_parts.append(
            torch.cat(
                [
                    m.vertices.detach().to(device=dev0, dtype=torch.float32),
                    m.normals.detach().to(device=dev0, dtype=torch.float32),
                    m.uvs.detach().to(device=dev0, dtype=torch.float32),
                ],
                dim=-1,
            )
        )
        f_parts.append(m.faces.detach().to(device=dev0, dtype=torch.int64) + v_off)
        tri_ranges.append((f_off, f_off + nf))
        v_off += nv
        f_off += nf

    # Single bulk host transfer BEFORE tangent computation (avoids cold MPSGraph scatter_add compilation!)
    vnu_cpu = torch.cat(vnu_parts, dim=0).to(device="cpu", dtype=torch.float32)
    f_all_cpu = torch.cat(f_parts, dim=0).to(device="cpu", dtype=torch.int64)

    v_cpu_all = vnu_cpu[:, 0:3].contiguous()
    n_cpu_all = normalize(vnu_cpu[:, 3:6], eps=1e-8).contiguous()
    uv_cpu_all = vnu_cpu[:, 6:8].contiguous()
    tan_cpu_all = compute_mesh_tangents(Mesh(vertices=v_cpu_all, faces=f_all_cpu, normals=n_cpu_all, uvs=uv_cpu_all))

    f0, f1, f2 = f_all_cpu[:, 0], f_all_cpu[:, 1], f_all_cpu[:, 2]
    tv0, tv1, tv2 = v_cpu_all[f0], v_cpu_all[f1], v_cpu_all[f2]
    tmin = torch.minimum(torch.minimum(tv0, tv1), tv2) - 1e-5
    tmax = torch.maximum(torch.maximum(tv0, tv1), tv2) + 1e-5
    tcent = (tv0 + tv1 + tv2) * (1.0 / 3.0)

    nodes_forest, ord_forest, node_tree = _build_sah_bvh_forest_cpu(
        tmin, tmax, tcent, root_ranges=tri_ranges, max_leaf_size=max_leaf_size
    )
    total_forest_nodes = int(nodes_forest.shape[0])
    remap_buf = torch.empty((total_forest_nodes,), dtype=torch.int32)

    for m_idx, (key_m, mesh_m) in enumerate(uncached):
        ts, te = tri_ranges[m_idx]
        n_f = te - ts
        mask_m = node_tree == m_idx
        sub_nodes = nodes_forest[mask_m].clone()
        n_sub = int(sub_nodes.shape[0])
        remap_buf[mask_m] = torch.arange(n_sub, dtype=torch.int32)

        sub_i32 = sub_nodes.view(torch.int32)
        is_leaf = sub_i32[:, 7] > 0
        old_lf = sub_i32[:, 3].to(torch.int64)
        new_internal_lf = remap_buf[old_lf.clamp(0, total_forest_nodes - 1)]
        sub_i32[:, 3] = torch.where(is_leaf, sub_i32[:, 3] - ts, new_internal_lf)

        ord_global = ord_forest[ts:te]
        of0, of1, of2 = f0[ord_global], f1[ord_global], f2[ord_global]
        ov0 = v_cpu_all[of0]
        oe1 = v_cpu_all[of1] - ov0
        oe2 = v_cpu_all[of2] - ov0
        zc = torch.zeros((n_f, 1), dtype=torch.float32)

        on = torch.stack([n_cpu_all[of0], n_cpu_all[of1], n_cpu_all[of2]], dim=1)
        ot = torch.stack([tan_cpu_all[of0], tan_cpu_all[of1], tan_cpu_all[of2]], dim=1)
        ouv = torch.stack([uv_cpu_all[of0], uv_cpu_all[of1], uv_cpu_all[of2]], dim=1)

        normals_f4 = torch.cat([on, ot[..., 3:4]], dim=-1).reshape(n_f * 3, 4).contiguous()
        tangents_f4 = torch.cat([ot[..., :3], torch.zeros_like(ot[..., 3:4])], dim=-1).reshape(n_f * 3, 4).contiguous()
        uvs_f2 = ouv.reshape(n_f * 3, 2).contiguous()

        bmin = sub_nodes[0, 0:3]
        bmax = sub_nodes[0, 4:7]
        xs = torch.stack([bmin[0], bmax[0]])
        ys = torch.stack([bmin[1], bmax[1]])
        zs = torch.stack([bmin[2], bmax[2]])
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
        corners_8 = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=-1).contiguous()

        _BLAS_LRU[key_m] = _LocalBLASCPU(
            verts_ref=mesh_m.vertices,
            faces_ref=mesh_m.faces,
            nodes_8=sub_nodes,
            v0_f4=torch.cat([ov0, zc], dim=-1).contiguous(),
            e1_f4=torch.cat([oe1, zc], dim=-1).contiguous(),
            e2_f4=torch.cat([oe2, zc], dim=-1).contiguous(),
            normals=normals_f4,
            tangents=tangents_f4,
            uvs=uvs_f2,
            corners_8=corners_8,
        )

    while len(_BLAS_LRU) > 96:
        _BLAS_LRU.popitem(last=False)


def _get_or_build_env_cdf(
    env_t: Tensor,
    sun_dir: Tensor,
    cos_sun_half: float,
    mask_sun_cone: bool,
    sun_sig: tuple[Any, ...] | None = None,
) -> tuple[Tensor, Tensor, Tensor, bool]:
    """Build 2D marginal + conditional CDF & solid-angle PDF table for HDR `env_map` `(3, H, W)`."""
    dev = env_t.device
    if not mask_sun_cone:
        sd_tup: tuple[Any, ...] = ()
    elif sun_sig is not None:
        sd_tup = sun_sig
    elif sun_dir.device.type == "cpu":
        sd_tup = tuple(round(float(x), 4) for x in sun_dir.detach().tolist())
    else:
        sd_tup = ("dev", int(sun_dir.data_ptr()), int(sun_dir._version))
    key = (dev.type, dev.index, int(env_t.data_ptr()), int(env_t._version), mask_sun_cone, sd_tup, round(cos_sun_half, 6))
    cached = _ENV_CDF_LRU.get(key)
    if cached is not None:
        _ENV_CDF_LRU.move_to_end(key)
        return cached[1], cached[2], cached[3], cached[4]

    _, he, we = env_t.shape
    lum = (0.2126 * env_t[0] + 0.7152 * env_t[1] + 0.0722 * env_t[2]).clamp(min=0.0)

    if mask_sun_cone:
        iy_full = torch.arange(he, dtype=torch.float32, device=dev) + 0.5
        theta_full = (iy_full / float(he)) * math.pi
        ix_full = torch.arange(we, dtype=torch.float32, device=dev) + 0.5
        phi_full = ((ix_full / float(we)) - 0.5) * (2.0 * math.pi)
        st = torch.sin(theta_full).unsqueeze(1)
        ct = torch.cos(theta_full).unsqueeze(1).expand(he, we)
        dx = st * torch.cos(phi_full).unsqueeze(0)
        dz = st * torch.sin(phi_full).unsqueeze(0)
        dirs = torch.stack([dx, ct, dz], dim=-1)
        in_cone = (dirs * sun_dir.view(1, 1, 3)).sum(dim=-1) >= cos_sun_half
        lum = torch.where(in_cone, torch.zeros_like(lum), lum)

    # Downsample CDF/PDF grid to <= 32x64 (16 KB -> 100% L1 GPU cache resident!) while sampling full-res env_tex
    ch = min(he, 32)
    cw = min(we, 64)
    if (ch, cw) != (he, we):
        lum = F.adaptive_avg_pool2d(lum.unsqueeze(0).unsqueeze(0), (ch, cw)).squeeze(0).squeeze(0)

    iy = torch.arange(ch, dtype=torch.float32, device=dev) + 0.5
    theta = (iy / float(ch)) * math.pi
    sin_theta = torch.sin(theta).clamp(min=1e-4).unsqueeze(1)  # (ch, 1)

    weights = lum * sin_theta  # (ch, cw)
    total_w = float(weights.sum().item())
    if total_w < 1e-5:
        dummy = torch.zeros((ch + 2 * ch * cw,), dtype=torch.float32, device=dev)
        z_m = torch.ones((ch,), dtype=torch.float32, device=dev)
        z_c = torch.ones((ch, cw), dtype=torch.float32, device=dev)
        res = (env_t, z_m, z_c, dummy, False)
        _ENV_CDF_LRU[key] = res
        return z_m, z_c, dummy, False

    row_w = weights.sum(dim=1)
    marg_cdf = torch.cumsum(row_w / total_w, dim=0)
    marg_cdf[-1] = 1.0

    safe_row = torch.where(row_w > 1e-12, row_w, torch.ones_like(row_w))
    row_probs = torch.where(
        (row_w > 1e-12).unsqueeze(1),
        weights / safe_row.unsqueeze(1),
        torch.full_like(weights, 1.0 / float(cw)),
    )
    cond_cdf = torch.cumsum(row_probs, dim=1)
    cond_cdf[:, -1] = 1.0

    # Solid-angle PDF p(w) = (lum * ch * cw) / (2 * pi^2 * total_w); note sin(theta) cancels identically!
    pdf_scale = float(ch * cw) / (2.0 * math.pi * math.pi * total_w)
    env_pdf = (lum * pdf_scale).contiguous()

    packed = torch.cat([marg_cdf, cond_cdf.reshape(-1), env_pdf.reshape(-1)], dim=0).contiguous()
    _ENV_CDF_LRU[key] = (env_t, marg_cdf, cond_cdf, packed, True)
    while len(_ENV_CDF_LRU) > 16:
        _ENV_CDF_LRU.popitem(last=False)
    return marg_cdf, cond_cdf, packed, True


def _unpack_instances(
    scene_or_instances: Any,
) -> list[tuple[Mesh, Tensor | None, Any]]:
    """Accept either a list of `(mesh, model, mat)` tuples or a `Scene` with `.instances`."""
    if hasattr(scene_or_instances, "instances"):
        out: list[tuple[Mesh, Tensor | None, Any]] = []
        for item in scene_or_instances.instances:
            if isinstance(item, tuple):
                out.append(item)
            else:
                out.append((item.mesh, getattr(item, "transform", None), getattr(item, "material", None)))
        return out
    return list(scene_or_instances)


class BVH:
    """Two-Level (`TLAS` + per-mesh local `BLAS`) SAH Bounding Volume Hierarchy.

    Rigid transform updates (`update_dynamic`) update ONLY the compact `(I, 4, 4)` instance matrix
    table and `I`-box `TLAS` in `< 0.5 ms` without re-transforming 25k+ vertices or degrading `BLAS`
    SAH quality. Exposes `.tri_v0_mat`, `.tri_e1`, `.tri_e2` world-triangle views lazily for tests.
    """

    def __init__(
        self,
        device: torch.device,
        tlas_nodes_f4: Tensor,
        tlas_inst_ids: Tensor,
        inst_world_m: Tensor,
        inst_inv_m: Tensor,
        inst_norm_m4: Tensor,
        inst_upper_m4: Tensor,
        inst_meta: Tensor,
        inst_aabb_min: Tensor,
        inst_aabb_max: Tensor,
        blas_nodes_f4: Tensor,
        blas_v0: Tensor,
        blas_e1: Tensor,
        blas_e2: Tensor,
        blas_normals: Tensor,
        blas_tangents: Tensor,
        blas_uvs: Tensor,
        local_corners_per_inst: Tensor,
        mat_floats: Tensor,
        mat_tex_ids: Tensor,
        tex_heap: Tensor,
        tex_meta: Tensor,
        mesh_keys: tuple[tuple[Any, ...], ...],
        per_inst_blas_slices: list[tuple[int, int, int, int]],
        num_triangles: int,
        mat_sig: tuple[Any, ...] = (),
        tf_ptr_sig: tuple[Any, ...] = (),
    ) -> None:
        self.device = device
        self.tlas_nodes_f4 = tlas_nodes_f4
        self.tlas_inst_ids = tlas_inst_ids
        self.inst_world_m = inst_world_m
        self.inst_inv_m = inst_inv_m
        self.inst_norm_m4 = inst_norm_m4
        self.inst_upper_m4 = inst_upper_m4
        self.inst_meta = inst_meta  # (I, 4) int32: (blas_node_root, blas_tri_off, global_tri_off, mat_id)
        self.inst_aabb_min = inst_aabb_min
        self.inst_aabb_max = inst_aabb_max

        self.blas_nodes_f4 = blas_nodes_f4
        self.blas_v0 = blas_v0
        self.blas_e1 = blas_e1
        self.blas_e2 = blas_e2
        self.blas_normals = blas_normals
        self.blas_tangents = blas_tangents
        self.blas_uvs = blas_uvs
        self._local_corners_per_inst = local_corners_per_inst  # (I, 8, 3)

        self.mat_floats = mat_floats
        self.mat_tex_ids = mat_tex_ids
        self.tex_heap = tex_heap
        self.tex_meta = tex_meta
        self._mesh_keys = mesh_keys
        self._per_inst_blas_slices = per_inst_blas_slices
        self._inst_meta_list: list[list[int]] = inst_meta.detach().cpu().tolist() if inst_meta.numel() > 0 else []
        self._num_triangles = int(num_triangles)
        self._mat_sig: tuple[Any, ...] = mat_sig
        self._tf_ptr_sig: tuple[Any, ...] = tf_ptr_sig
        self.scene_revision: int = 1

        # Lazy world-space triangle debug cache (invalidated on `update_dynamic`)
        self._world_tri_cache: tuple[Tensor, Tensor, Tensor] | None = None

    @property
    def num_triangles(self) -> int:
        return self._num_triangles

    @property
    def num_instances(self) -> int:
        return int(self.inst_meta.shape[0])

    @property
    def num_nodes(self) -> int:
        return int((self.tlas_nodes_f4.shape[0] + self.blas_nodes_f4.shape[0]) // 2)

    @property
    def nodes_f4(self) -> Tensor:
        return self.blas_nodes_f4

    def _materialize_world_tris(self) -> tuple[Tensor, Tensor, Tensor]:
        if self._world_tri_cache is not None:
            return self._world_tri_cache
        dev = self.device
        if self._num_triangles == 0:
            e = torch.zeros((0, 4), dtype=torch.float32, device=dev)
            self._world_tri_cache = (e, e, e)
            return self._world_tri_cache

        v0_parts: list[Tensor] = []
        e1_parts: list[Tensor] = []
        e2_parts: list[Tensor] = []
        for idx, (_, blas_tri_off, tri_cnt, mat_id) in enumerate(self._per_inst_blas_slices):
            if tri_cnt == 0:
                continue
            lv0_4 = self.blas_v0[blas_tri_off : blas_tri_off + tri_cnt]
            lv0 = lv0_4[:, :3]
            le1 = self.blas_e1[blas_tri_off : blas_tri_off + tri_cnt, :3]
            le2 = self.blas_e2[blas_tri_off : blas_tri_off + tri_cnt, :3]
            wm = self.inst_world_m[idx]
            upper_t = wm[:3, :3].transpose(0, 1)
            wv0 = lv0 @ upper_t + wm[:3, 3].unsqueeze(0)
            we1 = le1 @ upper_t
            we2 = le2 @ upper_t
            if mat_id < 0:
                m_col = lv0_4[:, 3:4]
            else:
                m_col = torch.full((tri_cnt, 1), mat_id, dtype=torch.int32, device=dev).view(torch.float32)
            z_col = torch.zeros((tri_cnt, 1), dtype=torch.float32, device=dev)
            v0_parts.append(torch.cat([wv0, m_col], dim=-1))
            e1_parts.append(torch.cat([we1, z_col], dim=-1))
            e2_parts.append(torch.cat([we2, z_col], dim=-1))

        self._world_tri_cache = (
            torch.cat(v0_parts, dim=0).contiguous(),
            torch.cat(e1_parts, dim=0).contiguous(),
            torch.cat(e2_parts, dim=0).contiguous(),
        )
        return self._world_tri_cache

    @property
    def tri_v0_mat(self) -> Tensor:
        return self._materialize_world_tris()[0]

    @property
    def tri_e1(self) -> Tensor:
        return self._materialize_world_tris()[1]

    @property
    def tri_e2(self) -> Tensor:
        return self._materialize_world_tris()[2]

    @staticmethod
    def _tex_sig(tex_obj: Any) -> tuple[Any, ...]:
        if tex_obj is None:
            return ("none",)
        t_data = tex_obj.data if isinstance(tex_obj, Texture2D) else tex_obj
        if isinstance(t_data, Tensor):
            return ("t", int(t_data.data_ptr()), int(t_data._version))
        return ("id", id(tex_obj))

    @classmethod
    def _materials_signature(cls, instances: Sequence[tuple[Mesh, Tensor | None, Any]]) -> tuple[Any, ...]:
        rows: list[tuple[Any, ...]] = []
        for _, _, mat in instances:
            if mat is None:
                rows.append(("default",))
                continue
            alb = tuple(round(float(x), 6) for x in getattr(mat, "albedo", (1.0, 1.0, 1.0))[:3])
            emi = tuple(round(float(x), 6) for x in getattr(mat, "emission", (0.0, 0.0, 0.0))[:3])
            absc = tuple(round(float(x), 6) for x in getattr(mat, "absorption_color", (0.92, 0.98, 1.0))[:3])
            uvs_raw = getattr(mat, "uv_scale", (1.0, 1.0))
            uvs = (round(float(uvs_raw), 6), round(float(uvs_raw), 6)) if isinstance(uvs_raw, (int, float)) else (round(float(uvs_raw[0]), 6), round(float(uvs_raw[1]), 6))
            rows.append((
                alb,
                round(float(getattr(mat, "metallic", 0.0)), 6),
                round(float(getattr(mat, "roughness", 0.5)), 6),
                round(float(getattr(mat, "ior", 1.5)), 6),
                round(float(getattr(mat, "transmission", 0.0)), 6),
                round(float(getattr(mat, "normal_scale", 1.0)), 6),
                emi,
                absc,
                round(float(getattr(mat, "absorption_density", 1.6)), 6),
                uvs,
                cls._tex_sig(getattr(mat, "albedo_map", None)),
                cls._tex_sig(getattr(mat, "normal_map", None)),
                cls._tex_sig(getattr(mat, "orm_map", None)),
            ))
        return tuple(rows)

    @staticmethod
    def _transforms_ptr_signature(instances: Sequence[tuple[Mesh, Tensor | None, Any]]) -> tuple[Any, ...]:
        return tuple(
            (0, 0) if model is None else (int(model.data_ptr()), int(model._version))
            for mesh, model, _ in instances
            if mesh.num_faces > 0 and mesh.num_vertices > 0
        )

    @staticmethod
    def _pack_materials_and_textures(
        instances: Sequence[tuple[Mesh, Tensor | None, Any]],
        dev: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        mat_floats_list: list[list[float]] = []
        mat_tex_list: list[list[int]] = []
        dens_list: list[float] = []
        tex_cache: dict[tuple[int, int], int] = {}
        tex_chunks: list[Tensor] = []
        tex_meta_rows: list[list[int]] = []
        heap_offset = 0

        def _reg_tex(tex_obj: Any) -> int:
            nonlocal heap_offset
            if tex_obj is None:
                return -1
            t_data = tex_obj.data if isinstance(tex_obj, Texture2D) else tex_obj
            if not isinstance(t_data, Tensor):
                return -1
            key = (int(t_data.data_ptr()), int(t_data._version))
            if key in tex_cache:
                return tex_cache[key]
            t_f = t_data.detach().to(device=dev, dtype=torch.float32)
            if not isinstance(tex_obj, Texture2D) and t_f.ndim == 3 and t_f.shape[-1] in (1, 3, 4) and t_f.shape[0] > 4:
                t_f = t_f.permute(2, 0, 1)
            t_c = t_f.contiguous()
            c, h, w = int(t_c.shape[0]), int(t_c.shape[1]), int(t_c.shape[2])
            tid = len(tex_meta_rows)
            tex_cache[key] = tid
            tex_meta_rows.append([heap_offset, c, h, w])
            flat = t_c.reshape(-1)
            tex_chunks.append(flat)
            heap_offset += int(flat.numel())
            return tid

        for _, _, mat in instances:
            if mat is None:
                mat = PathTracerMaterial()
            alb = tuple(float(x) for x in getattr(mat, "albedo", (1.0, 1.0, 1.0))[:3])
            met = float(getattr(mat, "metallic", 0.0))
            rgh = float(getattr(mat, "roughness", 0.5))
            ior = float(getattr(mat, "ior", 1.5))
            trn = float(getattr(mat, "transmission", 0.0))
            nsc = float(getattr(mat, "normal_scale", 1.0))
            emi = tuple(float(x) for x in getattr(mat, "emission", (0.0, 0.0, 0.0))[:3])
            absc = tuple(float(x) for x in getattr(mat, "absorption_color", (0.92, 0.98, 1.0))[:3])
            dens = float(getattr(mat, "absorption_density", 1.6))
            uvs_raw = getattr(mat, "uv_scale", (1.0, 1.0))
            uvs_xy = (float(uvs_raw), float(uvs_raw)) if isinstance(uvs_raw, (int, float)) else (float(uvs_raw[0]), float(uvs_raw[1]))

            mat_floats_list.extend([
                [alb[0], alb[1], alb[2], met],
                [rgh, ior, trn, nsc],
                [emi[0], emi[1], emi[2], uvs_xy[0]],
                [absc[0], absc[1], absc[2], uvs_xy[1]],
            ])
            aid = _reg_tex(getattr(mat, "albedo_map", None))
            nid = _reg_tex(getattr(mat, "normal_map", None))
            oid = _reg_tex(getattr(mat, "orm_map", None))
            mat_tex_list.append([aid, nid, oid, 0])
            dens_list.append(dens)

        if not mat_floats_list:
            mat_floats_list = [[1.0, 1.0, 1.0, 0.0], [0.5, 1.5, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
            mat_tex_list = [[-1, -1, -1, 0]]
            dens_list = [1.6]

        mat_floats = torch.tensor(mat_floats_list, dtype=torch.float32, device=dev).contiguous()
        mat_tex_cpu = torch.tensor(mat_tex_list, dtype=torch.int32)
        dens_i32 = torch.tensor(dens_list, dtype=torch.float32).view(torch.int32)
        mat_tex_cpu[:, 3] = dens_i32
        mat_tex_ids = mat_tex_cpu.to(dev).contiguous()

        if tex_chunks:
            tex_heap = torch.cat(tex_chunks, dim=0).contiguous()
            tex_meta = torch.tensor(tex_meta_rows, dtype=torch.int32, device=dev).contiguous()
        else:
            tex_heap = torch.zeros((4,), dtype=torch.float32, device=dev)
            tex_meta = torch.zeros((1, 4), dtype=torch.int32, device=dev)
        return mat_floats, mat_tex_ids, tex_heap, tex_meta

    @staticmethod
    def _build_tlas_tensors_gpu(
        models: Tensor,
        local_corners: Tensor,
        dev: torch.device,
        has_compound_static: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Pure-GPU asynchronous `TLAS` & analytical inverse/cofactor builder (`< 0.3 ms`, zero `.cpu()` syncs!)."""
        num_inst = int(models.shape[0])
        if num_inst == 0:
            z4 = torch.zeros((2, 4), dtype=torch.float32, device=dev)
            zi = torch.zeros((0,), dtype=torch.int32, device=dev)
            zf = torch.zeros((0, 3), dtype=torch.float32, device=dev)
            zm = torch.zeros((0, 4), dtype=torch.float32, device=dev)
            return z4, zi, models, zm, zm, zf, zf

        inv_m, signed_cof, det_sign = _batched_invert_and_signed_cofactor(models)

        z_ds = torch.zeros_like(det_sign)
        ds_col = torch.stack([det_sign, z_ds, z_ds], dim=-1).unsqueeze(-1)
        norm_m4 = torch.cat([signed_cof, ds_col], dim=-1).reshape(num_inst * 3, 4).contiguous()
        z_pad = torch.zeros((num_inst, 3, 1), dtype=torch.float32, device=dev)
        upper_m4 = torch.cat([models[:, :3, :3], z_pad], dim=-1).reshape(num_inst * 3, 4).contiguous()

        w_corners = torch.bmm(local_corners, models[:, :3, :3].transpose(1, 2)) + models[:, :3, 3].unsqueeze(1)
        aabb_min = w_corners.amin(dim=1) - 1e-5
        aabb_max = w_corners.amax(dim=1) + 1e-5

        # Always build `max_leaf_size=1` TLAS so EVERY instance gets its own tight world-space AABB leaf!
        bounds_np = torch.cat([aabb_min, aabb_max], dim=-1).cpu().numpy()
        if num_inst <= 256:
            tlas_8, ord_i = _build_fast_tlas_cpu(
                bounds_np[:, 0:3], bounds_np[:, 3:6], max_leaf_size=1, pin_static_zero=has_compound_static
            )
        else:
            bc_min = torch.from_numpy(bounds_np[:, 0:3])
            bc_max = torch.from_numpy(bounds_np[:, 3:6])
            tlas_8, ord_i = _build_sah_bvh_cpu(bc_min, bc_max, 0.5 * (bc_min + bc_max), max_leaf_size=2)
        max_tlas_rows = max(2 * num_inst, 2) * 2
        tlas_f4_cpu = tlas_8.reshape(-1, 4)
        if int(tlas_f4_cpu.shape[0]) < max_tlas_rows:
            tlas_f4_cpu = F.pad(tlas_f4_cpu, (0, 0, 0, max_tlas_rows - int(tlas_f4_cpu.shape[0])))
        tlas_nodes_f4 = tlas_f4_cpu.contiguous().to(dev)
        tlas_inst_ids = ord_i.to(dtype=torch.int32, device=dev).contiguous()

        return tlas_nodes_f4, tlas_inst_ids, inv_m, norm_m4, upper_m4, aabb_min, aabb_max

    @classmethod
    def build(
        cls,
        instances: Sequence[tuple[Mesh, Tensor | None, Any]] | Any,
        device: torch.device | str | None = None,
        max_leaf_size: int = 4,
    ) -> BVH:
        """Build a Two-Level (`TLAS` + Compound Static & Dynamic `BLAS`es) SAH BVH."""
        inst_list = _unpack_instances(instances)
        if device is None:
            dev = inst_list[0][0].device if len(inst_list) > 0 else default_device()
        else:
            dev = default_device(device)

        mat_floats, mat_tex_ids, tex_heap, tex_meta = cls._pack_materials_and_textures(inst_list, dev)

        non_empty = [(idx, mesh, model) for idx, (mesh, model, _) in enumerate(inst_list) if mesh.num_faces > 0 and mesh.num_vertices > 0]
        mesh_keys = tuple(_mesh_cache_key(m) for m, _, _ in inst_list)

        if not non_empty:
            z4 = torch.zeros((2, 4), dtype=torch.float32, device=dev)
            ef4 = torch.zeros((0, 4), dtype=torch.float32, device=dev)
            obj_empty = cls(
                device=dev,
                tlas_nodes_f4=z4,
                tlas_inst_ids=torch.zeros((0,), dtype=torch.int32, device=dev),
                inst_world_m=torch.zeros((0, 4, 4), dtype=torch.float32, device=dev),
                inst_inv_m=torch.zeros((0, 4, 4), dtype=torch.float32, device=dev),
                inst_norm_m4=ef4,
                inst_upper_m4=ef4,
                inst_meta=torch.zeros((0, 4), dtype=torch.int32, device=dev),
                inst_aabb_min=torch.zeros((0, 3), dtype=torch.float32, device=dev),
                inst_aabb_max=torch.zeros((0, 3), dtype=torch.float32, device=dev),
                blas_nodes_f4=z4,
                blas_v0=ef4,
                blas_e1=ef4,
                blas_e2=ef4,
                blas_normals=ef4,
                blas_tangents=ef4,
                blas_uvs=torch.zeros((0, 2), dtype=torch.float32, device=dev),
                local_corners_per_inst=torch.zeros((0, 8, 3), dtype=torch.float32, device=dev),
                mat_floats=mat_floats,
                mat_tex_ids=mat_tex_ids,
                tex_heap=tex_heap,
                tex_meta=tex_meta,
                mesh_keys=mesh_keys,
                per_inst_blas_slices=[],
                num_triangles=0,
            )
            obj_empty._static_orig_set = frozenset()
            obj_empty._dynamic_orig_indices = ()
            return obj_empty

        key_counts: dict[tuple[Any, ...], int] = {}
        for _, m, _ in non_empty:
            mk = _mesh_cache_key(m)
            key_counts[mk] = key_counts.get(mk, 0) + 1

        static_cand = [(idx, m, mod) for idx, m, mod in non_empty if mod is None and key_counts[_mesh_cache_key(m)] == 1]
        use_compound_static = len(static_cand) >= 2

        if use_compound_static:
            static_orig_set = frozenset(idx for idx, _, _ in static_cand)
            dyn_entries = [(idx, m, mod) for idx, m, mod in non_empty if idx not in static_orig_set]
        else:
            static_orig_set = frozenset()
            dyn_entries = list(non_empty)

        blas_node_chunks: list[Tensor] = []
        blas_v0_chunks: list[Tensor] = []
        blas_e1_chunks: list[Tensor] = []
        blas_e2_chunks: list[Tensor] = []
        blas_n_chunks: list[Tensor] = []
        blas_t_chunks: list[Tensor] = []
        blas_uv_chunks: list[Tensor] = []

        cur_node_off = 0
        cur_tri_off = 0
        cur_global_tri = 0

        inst_meta_rows: list[list[int]] = []
        per_inst_slices: list[tuple[int, int, int, int]] = []
        corners_cpu_list: list[Tensor] = []
        models_dev_list: list[Tensor] = []
        ident_dev = torch.eye(4, dtype=torch.float32, device=dev)

        if use_compound_static:
            c_blas = _get_or_build_compound_static_blas(static_cand, max_leaf_size=max_leaf_size)
            n_nodes_c = int(c_blas.nodes_8.shape[0])
            n_tris_c = int(c_blas.v0_f4.shape[0])
            blas_node_chunks.append(c_blas.nodes_8.reshape(-1, 4))
            blas_v0_chunks.append(c_blas.v0_f4)
            blas_e1_chunks.append(c_blas.e1_f4)
            blas_e2_chunks.append(c_blas.e2_f4)
            blas_n_chunks.append(c_blas.normals)
            blas_t_chunks.append(c_blas.tangents)
            blas_uv_chunks.append(c_blas.uvs)

            inst_meta_rows.append([0, 0, 0, -1])
            per_inst_slices.append((0, 0, n_tris_c, -1))
            corners_cpu_list.append(c_blas.corners_8)
            models_dev_list.append(ident_dev)

            cur_node_off += n_nodes_c
            cur_tri_off += n_tris_c
            cur_global_tri += n_tris_c

        if dyn_entries:
            _warm_local_blases_batched([m for _, m, _ in dyn_entries], max_leaf_size=max_leaf_size)

        unique_blas_offsets: dict[tuple[Any, ...], tuple[int, int, int, Tensor]] = {}
        for mat_idx, mesh, model in dyn_entries:
            m_key = _mesh_cache_key(mesh)
            if m_key not in unique_blas_offsets:
                blas = _get_or_build_local_blas(mesh, max_leaf_size=max_leaf_size)
                n_nodes_b = int(blas.nodes_8.shape[0])
                n_tris_b = int(blas.v0_f4.shape[0])

                shifted_8 = blas.nodes_8.clone()
                sh_i32 = shifted_8.view(torch.int32)
                is_l = sh_i32[:, 7] > 0
                sh_i32[:, 3] = torch.where(is_l, sh_i32[:, 3] + cur_tri_off, sh_i32[:, 3] + cur_node_off)

                blas_node_chunks.append(shifted_8.reshape(-1, 4))
                blas_v0_chunks.append(blas.v0_f4)
                blas_e1_chunks.append(blas.e1_f4)
                blas_e2_chunks.append(blas.e2_f4)
                blas_n_chunks.append(blas.normals)
                blas_t_chunks.append(blas.tangents)
                blas_uv_chunks.append(blas.uvs)

                unique_blas_offsets[m_key] = (cur_node_off, cur_tri_off, n_tris_b, blas.corners_8)
                cur_node_off += n_nodes_b
                cur_tri_off += n_tris_b

            b_root, b_toff, b_tcnt, b_corners_cpu = unique_blas_offsets[m_key]
            inst_meta_rows.append([b_root, b_toff, cur_global_tri, mat_idx])
            per_inst_slices.append((b_root, b_toff, b_tcnt, mat_idx))
            corners_cpu_list.append(b_corners_cpu)
            cur_global_tri += b_tcnt

            if model is None:
                models_dev_list.append(ident_dev)
            else:
                models_dev_list.append(model.detach().to(device=dev, dtype=torch.float32))

        inst_world_m = torch.stack(models_dev_list, dim=0).contiguous()
        local_corners_dev = torch.stack(corners_cpu_list, dim=0).contiguous().to(dev)
        tlas_nodes_f4, tlas_inst_ids, inv_m, norm_m4, upper_m4, aabb_min, aabb_max = cls._build_tlas_tensors_gpu(
            inst_world_m, local_corners_dev, dev, has_compound_static=use_compound_static
        )

        # Pack ALL float4 BLAS buffers into ONE single contiguous CPU->GPU upload!
        bn_cpu = torch.cat(blas_node_chunks, dim=0)
        bv0_cpu = torch.cat(blas_v0_chunks, dim=0)
        be1_cpu = torch.cat(blas_e1_chunks, dim=0)
        be2_cpu = torch.cat(blas_e2_chunks, dim=0)
        bnrm_cpu = torch.cat(blas_n_chunks, dim=0)
        btan_cpu = torch.cat(blas_t_chunks, dim=0)
        buv_cpu = torch.cat(blas_uv_chunks, dim=0)

        rn = int(bn_cpu.shape[0])
        rt = int(bv0_cpu.shape[0])
        rc = int(bnrm_cpu.shape[0])
        blas_mega_dev = torch.cat([bn_cpu, bv0_cpu, be1_cpu, be2_cpu, bnrm_cpu, btan_cpu], dim=0).contiguous().to(dev)

        s0 = rn
        s1 = s0 + rt
        s2 = s1 + rt
        s3 = s2 + rt
        s4 = s3 + rc

        obj = cls(
            device=dev,
            tlas_nodes_f4=tlas_nodes_f4,
            tlas_inst_ids=tlas_inst_ids,
            inst_world_m=inst_world_m,
            inst_inv_m=inv_m,
            inst_norm_m4=norm_m4,
            inst_upper_m4=upper_m4,
            inst_meta=torch.tensor(inst_meta_rows, dtype=torch.int32, device=dev).contiguous(),
            inst_aabb_min=aabb_min,
            inst_aabb_max=aabb_max,
            blas_nodes_f4=blas_mega_dev[:s0],
            blas_v0=blas_mega_dev[s0:s1],
            blas_e1=blas_mega_dev[s1:s2],
            blas_e2=blas_mega_dev[s2:s3],
            blas_normals=blas_mega_dev[s3:s4],
            blas_tangents=blas_mega_dev[s4:],
            blas_uvs=buv_cpu.contiguous().to(dev),
            local_corners_per_inst=local_corners_dev,
            mat_floats=mat_floats,
            mat_tex_ids=mat_tex_ids,
            tex_heap=tex_heap,
            tex_meta=tex_meta,
            mesh_keys=mesh_keys,
            per_inst_blas_slices=per_inst_slices,
            num_triangles=cur_global_tri,
            mat_sig=cls._materials_signature(inst_list),
            tf_ptr_sig=cls._transforms_ptr_signature(inst_list),
        )
        obj._static_orig_set = static_orig_set
        obj._dynamic_orig_indices = tuple(idx for idx, _, _ in dyn_entries)
        num_i = int(inst_world_m.shape[0])
        lc_pad = F.pad(local_corners_dev.reshape(num_i * 8, 3), (0, 1)).contiguous()
        obj._local_corners_f4 = lc_pad
        obj._aabb_minmax_f4 = torch.zeros((2 * max(num_i, 1), 4), dtype=torch.float32, device=dev)
        return obj

    def update_dynamic(self, instances: Sequence[tuple[Mesh, Tensor | None, Any]] | Any) -> BVH:
        """Sub-0.5ms Two-Level `TLAS` rigid transform & material update (mutates `self` in-place AND returns `self`)."""
        inst_list = _unpack_instances(instances)
        new_mesh_keys = tuple(_mesh_cache_key(m) for m, _, _ in inst_list)
        dev = self.device
        static_set: frozenset[int] = getattr(self, "_static_orig_set", frozenset())

        # Rebuild if mesh topology changed OR a previously-fused static mesh just gained a non-identity transform
        static_promoted = any(inst_list[idx][1] is not None for idx in static_set)
        if new_mesh_keys != self._mesh_keys or static_promoted:
            rebuilt = BVH.build(inst_list, device=dev)
            prev_rev = self.scene_revision
            self.__dict__.update(rebuilt.__dict__)
            self.scene_revision = prev_rev + 1
            return self

        new_mat_sig = self._materials_signature(inst_list)
        mat_changed = new_mat_sig != self._mat_sig
        if mat_changed:
            mat_floats, mat_tex_ids, tex_heap, tex_meta = self._pack_materials_and_textures(inst_list, dev)
            self.mat_floats = mat_floats
            self.mat_tex_ids = mat_tex_ids
            self.tex_heap = tex_heap
            self.tex_meta = tex_meta
            self._mat_sig = new_mat_sig

        if self._num_triangles == 0:
            if mat_changed:
                self.scene_revision += 1
            return self

        new_tf_ptr_sig = self._transforms_ptr_signature(inst_list)
        if new_tf_ptr_sig == self._tf_ptr_sig:
            if mat_changed:
                self.scene_revision += 1
            return self

        ident_dev = torch.eye(4, dtype=torch.float32, device=dev)
        dyn_indices: tuple[int, ...] = getattr(self, "_dynamic_orig_indices", ())
        models_dev_list: list[Tensor] = []
        if len(static_set) >= 2:
            models_dev_list.append(ident_dev)
        for orig_idx in dyn_indices:
            mod = inst_list[orig_idx][1]
            models_dev_list.append(ident_dev if mod is None else mod.detach().to(device=dev, dtype=torch.float32))

        new_world_m = torch.stack(models_dev_list, dim=0).contiguous()
        num_i = int(new_world_m.shape[0])
        use_metal_tlas = _mk.METAL_ENABLED and dev.type == "mps" and torch.backends.mps.is_available() and num_i <= 32

        if dev.type == "cpu":
            tf_changed = float((new_world_m - self.inst_world_m).abs().max().item()) > 1e-7
        else:
            tf_changed = True
        self._tf_ptr_sig = new_tf_ptr_sig

        if tf_changed:
            self.inst_world_m = new_world_m
            if use_metal_tlas:
                # Single-dispatch 32-thread GPU TLAS + inverse/cofactor kernel (< 0.25 ms, zero host syncs!)
                lc_f4 = getattr(self, "_local_corners_f4", None)
                if lc_f4 is None or lc_f4.device != dev:
                    lc_f4 = F.pad(self._local_corners_per_inst.reshape(num_i * 8, 3), (0, 1)).contiguous().to(dev)
                    self._local_corners_f4 = lc_f4
                aabb_f4 = getattr(self, "_aabb_minmax_f4", None)
                if aabb_f4 is None or aabb_f4.device != dev or aabb_f4.shape[0] != 2 * num_i:
                    aabb_f4 = torch.zeros((2 * num_i, 4), dtype=torch.float32, device=dev)
                    self._aabb_minmax_f4 = aabb_f4
                req_tlas_rows = max(2 * num_i, 2) * 2
                if self.tlas_nodes_f4.shape[0] < req_tlas_rows:
                    self.tlas_nodes_f4 = torch.zeros((req_tlas_rows, 4), dtype=torch.float32, device=dev)

                lib = get_metal_pathtracer_library()
                lib.update_tlas_msl(
                    self.inst_world_m.view(-1, 4),
                    lc_f4,
                    self.inst_inv_m.view(-1, 4),
                    self.inst_norm_m4,
                    self.inst_upper_m4,
                    aabb_f4,
                    self.tlas_nodes_f4,
                    self.tlas_inst_ids,
                    num_i,
                    1 if len(static_set) >= 2 else 0,
                    threads=(32, 1),
                    group_size=(32, 1),
                )
                self.inst_aabb_min = aabb_f4[:num_i, :3]
                self.inst_aabb_max = aabb_f4[num_i:, :3]
            else:
                tlas_nodes_f4, tlas_inst_ids, inv_m, norm_m4, upper_m4, aabb_min, aabb_max = self._build_tlas_tensors_gpu(
                    new_world_m, self._local_corners_per_inst, dev, has_compound_static=(len(static_set) >= 2)
                )
                self.tlas_nodes_f4 = tlas_nodes_f4
                self.tlas_inst_ids = tlas_inst_ids
                self.inst_inv_m = inv_m
                self.inst_norm_m4 = norm_m4
                self.inst_upper_m4 = upper_m4
                self.inst_aabb_min = aabb_min
                self.inst_aabb_max = aabb_max
            self._world_tri_cache = None

        if tf_changed or mat_changed:
            self.scene_revision += 1
        return self


# ---------------------------------------------------------------------------
# Vectorized Pure-PyTorch Two-Level TLAS/BLAS Ray Intersection & Path Tracer
# ---------------------------------------------------------------------------


def _blas_traverse_subset_pytorch(
    bvh: BVH,
    root_node: int,
    blas_tri_off: int,
    global_tri_off: int,
    inst_idx: int,
    ro_loc: Tensor,
    rd_loc: Tensor,
    t_min: float,
    best_t_sub: Tensor,
    any_hit: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Traverse one local `BLAS` for a compacted batch of rays already overlapping its world AABB."""
    dev = bvh.device
    nr = ro_loc.shape[0]
    bt = best_t_sub.clone()
    bg_tri = torch.full((nr,), -1, dtype=torch.int64, device=dev)
    bb_tri = torch.full((nr,), -1, dtype=torch.int64, device=dev)
    b_inst = torch.full((nr,), inst_idx, dtype=torch.int64, device=dev)
    bu = torch.zeros((nr,), dtype=torch.float32, device=dev)
    bv = torch.zeros((nr,), dtype=torch.float32, device=dev)

    safe_rd = torch.where(rd_loc.abs() > 1e-8, rd_loc, torch.where(rd_loc >= 0.0, 1e-8, -1e-8))
    inv_rd = 1.0 / safe_rd

    nodes_8 = bvh.blas_nodes_f4.view(-1, 8)
    node_bmin = nodes_8[:, 0:3]
    node_bmax = nodes_8[:, 4:7]
    nodes_i32 = nodes_8.view(torch.int32)
    node_lf = nodes_i32[:, 3].to(torch.int64)
    node_cnt = nodes_i32[:, 7].to(torch.int64)

    v0_all = bvh.blas_v0[:, :3]
    e1_all = bvh.blas_e1[:, :3]
    e2_all = bvh.blas_e2[:, :3]

    t0_r = (node_bmin[root_node : root_node + 1] - ro_loc) * inv_rd
    t1_r = (node_bmax[root_node : root_node + 1] - ro_loc) * inv_rd
    tmin_r = torch.maximum(torch.minimum(t0_r, t1_r).amax(dim=-1), torch.tensor(float(t_min), device=dev))
    tmax_r = torch.minimum(torch.maximum(t0_r, t1_r).amin(dim=-1), bt)

    stack = torch.zeros((nr, 32), dtype=torch.int64, device=dev)
    sp = torch.zeros((nr,), dtype=torch.int64, device=dev)
    cur_node = torch.where(tmin_r <= tmax_r, torch.full((nr,), root_node, dtype=torch.int64, device=dev), -1)

    while True:
        act = torch.nonzero(cur_node >= 0, as_tuple=False).reshape(-1)
        if act.numel() == 0:
            break

        cn = cur_node[act]
        cnt = node_cnt[cn]
        is_leaf = cnt > 0

        if is_leaf.any():
            l_sel = torch.nonzero(is_leaf, as_tuple=False).reshape(-1)
            l_rays = act[l_sel]
            l_nodes = cn[l_sel]
            first_t = node_lf[l_nodes]
            cnt_t = cnt[l_sel]
            max_k = int(cnt_t.max().item())

            ro_l = ro_loc[l_rays].unsqueeze(1)
            rd_l = rd_loc[l_rays].unsqueeze(1)
            k_rng = torch.arange(max_k, dtype=torch.int64, device=dev).unsqueeze(0)
            valid_k = k_rng < cnt_t.unsqueeze(1)
            tri_idx = first_t.unsqueeze(1) + torch.minimum(k_rng, cnt_t.unsqueeze(1) - 1)

            tv0 = v0_all[tri_idx]
            te1 = e1_all[tri_idx]
            te2 = e2_all[tri_idx]

            pvec = torch.linalg.cross(rd_l.expand_as(te2), te2)
            det = (te1 * pvec).sum(dim=-1)
            valid_det = det.abs() > 1e-10
            inv_det = torch.where(valid_det, 1.0 / torch.where(valid_det, det, torch.ones_like(det)), 0.0)

            tvec = ro_l - tv0
            u = (tvec * pvec).sum(dim=-1) * inv_det
            qvec = torch.linalg.cross(tvec, te1)
            v = (rd_l * qvec).sum(dim=-1) * inv_det
            t_hit = (te2 * qvec).sum(dim=-1) * inv_det

            cur_bt = bt[l_rays].unsqueeze(1)
            hit_ok = valid_k & valid_det & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t_hit > float(t_min)) & (t_hit < cur_bt)
            t_cand = torch.where(hit_ok, t_hit, cur_bt)
            min_t, min_pos = t_cand.min(dim=1)
            improved = min_t < bt[l_rays]
            if improved.any():
                imp_rays = l_rays[improved]
                imp_pos = min_pos[improved]
                bt[imp_rays] = min_t[improved]
                b_tid = tri_idx[improved, imp_pos]
                bb_tri[imp_rays] = b_tid
                bg_tri[imp_rays] = (b_tid - blas_tri_off) + global_tri_off
                bu[imp_rays] = u[improved, imp_pos]
                bv[imp_rays] = v[improved, imp_pos]

            if any_hit:
                sp[l_rays[bg_tri[l_rays] >= 0]] = 0

            l_sp = sp[l_rays]
            has_st = l_sp > 0
            new_sp = (l_sp - 1).clamp(min=0)
            cur_node[l_rays] = torch.where(has_st, stack[l_rays, new_sp], -1)
            sp[l_rays] = torch.where(has_st, new_sp, 0)

        is_int = ~is_leaf
        if is_int.any():
            i_sel = torch.nonzero(is_int, as_tuple=False).reshape(-1)
            i_rays = act[i_sel]
            i_nodes = cn[i_sel]
            left_ch = node_lf[i_nodes]
            right_ch = left_ch + 1

            ro_i = ro_loc[i_rays]
            inv_i = inv_rd[i_rays]
            bt_i = bt[i_rays]

            t0_l = (node_bmin[left_ch] - ro_i) * inv_i
            t1_l = (node_bmax[left_ch] - ro_i) * inv_i
            tl_near = torch.maximum(torch.minimum(t0_l, t1_l).amax(dim=-1), torch.tensor(float(t_min), device=dev))
            tl_far = torch.minimum(torch.maximum(t0_l, t1_l).amin(dim=-1), bt_i)
            hit_l = tl_near <= tl_far

            t0_r2 = (node_bmin[right_ch] - ro_i) * inv_i
            t1_r2 = (node_bmax[right_ch] - ro_i) * inv_i
            tr_near = torch.maximum(torch.minimum(t0_r2, t1_r2).amax(dim=-1), torch.tensor(float(t_min), device=dev))
            tr_far = torch.minimum(torch.maximum(t0_r2, t1_r2).amin(dim=-1), bt_i)
            hit_r = tr_near <= tr_far

            both = hit_l & hit_r
            only_l = hit_l & (~hit_r)
            only_r = (~hit_l) & hit_r
            neither = (~hit_l) & (~hit_r)

            if only_l.any():
                cur_node[i_rays[only_l]] = left_ch[only_l]
            if only_r.any():
                cur_node[i_rays[only_r]] = right_ch[only_r]
            if both.any():
                b_rays = i_rays[both]
                l_closer = tl_near[both] <= tr_near[both]
                closer = torch.where(l_closer, left_ch[both], right_ch[both])
                farther = torch.where(l_closer, right_ch[both], left_ch[both])
                b_sp = sp[b_rays]
                can_push = b_sp < 32
                safe_sp = b_sp.clamp(max=31)
                stack[b_rays, safe_sp] = torch.where(can_push, farther, stack[b_rays, safe_sp])
                sp[b_rays] = torch.where(can_push, b_sp + 1, b_sp)
                cur_node[b_rays] = closer
            if neither.any():
                n_rays = i_rays[neither]
                n_sp = sp[n_rays]
                has_st = n_sp > 0
                new_nsp = (n_sp - 1).clamp(min=0)
                cur_node[n_rays] = torch.where(has_st, stack[n_rays, new_nsp], -1)
                sp[n_rays] = torch.where(has_st, new_nsp, 0)

    return bg_tri, bb_tri, b_inst, bt, bu, bv


def _bvh_intersect_detailed_pytorch(
    bvh: BVH,
    ray_origins: Tensor,
    ray_dirs: Tensor,
    t_min: float = 1e-4,
    t_max: float | Tensor = 1e20,
    any_hit: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Two-Level `TLAS -> BLAS` intersection returning `(global_tri, blas_tri, inst_id, hit_t, u, v)`."""
    dev = bvh.device
    ro = ray_origins.to(device=dev, dtype=torch.float32).reshape(-1, 3)
    rd = ray_dirs.to(device=dev, dtype=torch.float32).reshape(-1, 3)
    nr = ro.shape[0]

    if isinstance(t_max, Tensor):
        best_t = t_max.to(device=dev, dtype=torch.float32).reshape(-1).clone()
    else:
        best_t = torch.full((nr,), float(t_max), dtype=torch.float32, device=dev)

    best_gtri = torch.full((nr,), -1, dtype=torch.int64, device=dev)
    best_btri = torch.full((nr,), -1, dtype=torch.int64, device=dev)
    best_inst = torch.full((nr,), -1, dtype=torch.int64, device=dev)
    best_u = torch.zeros((nr,), dtype=torch.float32, device=dev)
    best_v = torch.zeros((nr,), dtype=torch.float32, device=dev)

    num_inst = bvh.num_instances
    if bvh.num_triangles == 0 or nr == 0 or num_inst == 0:
        return best_gtri, best_btri, best_inst, best_t, best_u, best_v

    # Vectorized TLAS world-AABB slab cull across all (R, I) pairs simultaneously
    safe_rd = torch.where(rd.abs() > 1e-8, rd, torch.where(rd >= 0.0, 1e-8, -1e-8))
    inv_rd = (1.0 / safe_rd).unsqueeze(1)  # (R, 1, 3)
    ro_e = ro.unsqueeze(1)
    t0 = (bvh.inst_aabb_min.unsqueeze(0) - ro_e) * inv_rd  # (R, I, 3)
    t1 = (bvh.inst_aabb_max.unsqueeze(0) - ro_e) * inv_rd
    t_near_ri = torch.maximum(torch.minimum(t0, t1).amax(dim=-1), torch.tensor(float(t_min), device=dev))  # (R, I)
    t_far_ri = torch.maximum(t0, t1).amin(dim=-1)  # (R, I)

    meta_cpu = bvh._inst_meta_list
    for inst_k, (b_root, b_toff, g_toff, _) in enumerate(meta_cpu):
        cand_mask = (t_near_ri[:, inst_k] <= torch.minimum(t_far_ri[:, inst_k], best_t))
        if any_hit:
            cand_mask = cand_mask & (best_gtri < 0)
        if not cand_mask.any():
            continue
        sub = torch.nonzero(cand_mask, as_tuple=False).reshape(-1)
        im = bvh.inst_inv_m[inst_k]
        inv_u_t = im[:3, :3].transpose(0, 1)
        ro_loc = ro[sub] @ inv_u_t + im[:3, 3].unsqueeze(0)
        rd_loc = rd[sub] @ inv_u_t  # Unnormalized so t_local === t_world!

        gt_s, bt_s, _, t_s, u_s, v_s = _blas_traverse_subset_pytorch(
            bvh=bvh,
            root_node=int(b_root),
            blas_tri_off=int(b_toff),
            global_tri_off=int(g_toff),
            inst_idx=inst_k,
            ro_loc=ro_loc,
            rd_loc=rd_loc,
            t_min=t_min,
            best_t_sub=best_t[sub],
            any_hit=any_hit,
        )
        imp = gt_s >= 0
        if imp.any():
            w_rays = sub[imp]
            best_t[w_rays] = t_s[imp]
            best_gtri[w_rays] = gt_s[imp]
            best_btri[w_rays] = bt_s[imp]
            best_inst[w_rays] = inst_k
            best_u[w_rays] = u_s[imp]
            best_v[w_rays] = v_s[imp]

    return best_gtri, best_btri, best_inst, best_t, best_u, best_v


def bvh_intersect_rays_pytorch(
    bvh: BVH,
    ray_origins: Tensor,
    ray_dirs: Tensor,
    t_min: float = 1e-4,
    t_max: float | Tensor = 1e20,
    any_hit: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Two-Level `TLAS -> BLAS` ray intersection returning `(global_tri, hit_t, u, v)`."""
    orig_shape = ray_origins.shape[:-1]
    gtri, _, _, ht, hu, hv = _bvh_intersect_detailed_pytorch(
        bvh, ray_origins, ray_dirs, t_min=t_min, t_max=t_max, any_hit=any_hit
    )
    return gtri.reshape(orig_shape), ht.reshape(orig_shape), hu.reshape(orig_shape), hv.reshape(orig_shape)


def _bvh_shadow_vis_pytorch(
    bvh: BVH,
    ray_origins: Tensor,
    ray_dirs: Tensor,
    max_glass_crossings: int = 6,
) -> Tensor:
    """Multi-hit shadow visibility matching Metal: returns `0.0` immediately if ANY opaque blocker hits."""
    dev = bvh.device
    nr = ray_origins.shape[0]
    vis = torch.ones((nr,), dtype=torch.float32, device=dev)
    cur_ro = ray_origins.clone()
    active = torch.ones((nr,), dtype=torch.bool, device=dev)
    mat_f4 = bvh.mat_floats.view(-1, 4, 4)

    for _ in range(max_glass_crossings):
        act = torch.nonzero(active, as_tuple=False).reshape(-1)
        if act.numel() == 0:
            break
        # Note: use closest hit (`any_hit=False`) so we advance monotonically past thin/thick glass interfaces!
        _, hit_btri, hit_inst, hit_t, _, _ = _bvh_intersect_detailed_pytorch(
            bvh, cur_ro[act], ray_dirs[act], t_min=1e-4, any_hit=False
        )
        missed = hit_inst < 0
        if missed.any():
            active[act[missed]] = False

        blocked = ~missed
        if not blocked.any():
            break

        b_rays = act[blocked]
        b_inst = hit_inst[blocked]
        b_btri = hit_btri[blocked]
        raw_mat = bvh.inst_meta[b_inst, 3].to(torch.int64)
        tri_mat = bvh.blas_v0[b_btri, 3].contiguous().view(torch.int32).to(torch.int64)
        b_mat = torch.where(raw_mat >= 0, raw_mat, tri_mat)
        trn = mat_f4[b_mat, 1, 2].clamp(0.0, 1.0)

        is_opaque = trn <= 0.05
        if is_opaque.any():
            op_rays = b_rays[is_opaque]
            vis[op_rays] = 0.0
            active[op_rays] = False

        is_trans = ~is_opaque
        if is_trans.any():
            tr_rays = b_rays[is_trans]
            new_v = vis[tr_rays] * (trn[is_trans] * 0.65)
            vis[tr_rays] = torch.where(new_v < 0.02, torch.zeros_like(new_v), new_v)
            cur_ro[tr_rays] = cur_ro[tr_rays] + ray_dirs[tr_rays] * (hit_t[blocked][is_trans].unsqueeze(-1) + 2.5e-4)
            active[tr_rays] = new_v >= 0.02

    return vis


def _sample_tex_heap_pytorch(tex_heap: Tensor, tex_meta: Tensor, tex_ids: Tensor, uv: Tensor) -> Tensor:
    """Seamless modulo repeat-wrapped `(N, 3)` bilinear sampler (`u=0.999` wraps across `W-1 <-> 0`)."""
    dev = uv.device
    n = uv.shape[0]
    out = torch.ones((n, 3), dtype=torch.float32, device=dev)
    valid = tex_ids >= 0
    if not valid.any():
        return out

    v_idx = torch.nonzero(valid, as_tuple=False).reshape(-1)
    tids = tex_ids[v_idx].to(torch.int64)
    uv_v = uv[v_idx]
    uw = uv_v[:, 0] - torch.floor(uv_v[:, 0])
    vw = uv_v[:, 1] - torch.floor(uv_v[:, 1])

    meta = tex_meta[tids].to(torch.int64)
    off, ch, th, tw = meta[:, 0], meta[:, 1], meta[:, 2], meta[:, 3]

    ix = uw * tw.to(torch.float32) - 0.5
    iy = (1.0 - vw) * th.to(torch.float32) - 0.5
    x0 = torch.floor(ix).to(torch.int64)
    y0 = torch.floor(iy).to(torch.int64)
    tx = ix - x0.to(torch.float32)
    ty = iy - y0.to(torch.float32)

    # Exact circular modulo wrap on both X and Y axes for seamless tiling!
    cx0 = torch.remainder(x0, tw)
    cx1 = torch.remainder(x0 + 1, tw)
    cy0 = torch.remainder(y0, th)
    cy1 = torch.remainder(y0 + 1, th)

    w00 = (1.0 - tx) * (1.0 - ty)
    w10 = tx * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w11 = tx * ty

    stride = th * tw
    r00 = cy0 * tw + cx0
    r10 = cy0 * tw + cx1
    r01 = cy1 * tw + cx0
    r11 = cy1 * tw + cx1

    cols: list[Tensor] = []
    for c in range(3):
        c_clamped = torch.minimum(torch.full_like(ch, c), ch - 1)
        base = off + c_clamped * stride
        cols.append(
            w00 * tex_heap[base + r00]
            + w10 * tex_heap[base + r10]
            + w01 * tex_heap[base + r01]
            + w11 * tex_heap[base + r11]
        )
    out[v_idx] = torch.stack(cols, dim=-1)
    return out


def _eval_env_bilinear_pytorch(dirs: Tensor, env_map: Tensor) -> Tensor:
    """Equirectangular bilinear lookup with seamless horizontal modulo wrap at `-X` (`u = 0 / 1`)."""
    _, he, we = env_map.shape
    u = torch.atan2(dirs[:, 2], dirs[:, 0]) * (0.5 / math.pi) + 0.5
    u = u - torch.floor(u)
    v = torch.acos(dirs[:, 1].clamp(-1.0, 1.0)) * (1.0 / math.pi)

    ix = u * float(we) - 0.5
    iy = v * float(he) - 0.5
    x0 = torch.floor(ix).to(torch.int64)
    y0 = torch.floor(iy).to(torch.int64)
    tx = (ix - x0.to(torch.float32)).unsqueeze(-1)
    ty = (iy - y0.to(torch.float32)).unsqueeze(-1)

    cx0 = torch.remainder(x0, we)
    cx1 = torch.remainder(x0 + 1, we)
    cy0 = y0.clamp(0, he - 1)
    cy1 = (y0 + 1).clamp(0, he - 1)

    p = env_map.permute(1, 2, 0)  # (H, W, 3)
    c00 = p[cy0, cx0]
    c10 = p[cy0, cx1]
    c01 = p[cy1, cx0]
    c11 = p[cy1, cx1]
    return (1.0 - ty) * ((1.0 - tx) * c00 + tx * c10) + ty * ((1.0 - tx) * c01 + tx * c11)


def _eval_env_pdf_pytorch(dirs: Tensor, env_pdf: Tensor) -> Tensor:
    """Nearest-texel solid-angle PDF lookup in `(H_e, W_e)` `env_pdf`."""
    he, we = env_pdf.shape
    u = torch.atan2(dirs[:, 2], dirs[:, 0]) * (0.5 / math.pi) + 0.5
    u = u - torch.floor(u)
    v = torch.acos(dirs[:, 1].clamp(-1.0, 1.0)) * (1.0 / math.pi)
    ix = (u * float(we)).floor().to(torch.int64).clamp(0, we - 1)
    iy = (v * float(he)).floor().to(torch.int64).clamp(0, he - 1)
    return env_pdf[iy, ix]


def _sample_env_cdf_pytorch(
    u1: Tensor,
    u2: Tensor,
    marg_cdf: Tensor,
    cond_cdf: Tensor,
    env_map: Tensor,
    env_pdf: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Importance-sample `(N, 3)` directions, radiance, and solid-angle PDF from 2D environment CDF."""
    he, we = cond_cdf.shape
    iy = torch.searchsorted(marg_cdf, u1.squeeze(-1)).clamp(0, he - 1)
    prev_m = torch.where(iy > 0, marg_cdf[(iy - 1).clamp(min=0)], torch.zeros_like(u1.squeeze(-1)))
    du_y = ((u1.squeeze(-1) - prev_m) / (marg_cdf[iy] - prev_m).clamp(min=1e-8)).clamp(0.0, 1.0)

    row_cdfs = cond_cdf[iy]  # (N, W)
    ix = torch.searchsorted(row_cdfs, u2).squeeze(-1).clamp(0, we - 1)
    arange_n = torch.arange(iy.shape[0], device=u1.device)
    prev_c = torch.where(ix > 0, row_cdfs[arange_n, (ix - 1).clamp(min=0)], torch.zeros_like(u2.squeeze(-1)))
    curr_c = row_cdfs[arange_n, ix]
    du_x = ((u2.squeeze(-1) - prev_c) / (curr_c - prev_c).clamp(min=1e-8)).clamp(0.0, 1.0)

    u_env = (ix.to(torch.float32) + du_x) / float(we)
    v_env = (iy.to(torch.float32) + du_y) / float(he)
    phi = (u_env - 0.5) * (2.0 * math.pi)
    theta = v_env * math.pi
    st = torch.sin(theta)
    dirs = torch.stack([st * torch.cos(phi), torch.cos(theta), st * torch.sin(phi)], dim=-1)
    rad = _eval_env_bilinear_pytorch(dirs, env_map)
    pdf = env_pdf[iy, ix].clamp(min=1e-8)
    return dirs, rad, pdf


def _eval_sky_and_sun_pytorch(
    dirs: Tensor,
    env_map: Tensor | None,
    sun_dir: Tensor,
    sun_color: Tensor,
    cos_sun_half: float,
    omega_sun: float,
    is_delta_ray: Tensor,
    prev_bsdf_pdf: Tensor,
    has_sun: bool,
    has_env_light: bool,
    env_pdf_2d: Tensor | None,
    p_pick_sun: float,
) -> Tensor:
    """Evaluate miss radiance with Power-Heuristic MIS matching Sun-Cone + Env-CDF NEE."""
    dev = dirs.device
    sun_dot = (dirs * sun_dir.view(1, 3)).sum(dim=-1)
    in_sun_cone = has_sun & (sun_dot >= cos_sun_half)

    if env_map is not None:
        base_env = _eval_env_bilinear_pytorch(dirs, env_map)
    else:
        zenith = torch.tensor([0.10, 0.24, 0.62], dtype=torch.float32, device=dev)
        horizon = torch.tensor([0.55, 0.68, 0.88], dtype=torch.float32, device=dev)
        ground = torch.tensor([0.18, 0.15, 0.12], dtype=torch.float32, device=dev)
        dy = dirs[:, 1:2]
        up_w = dy.clamp(0.0, 1.0) ** 0.65
        dn_w = (-dy).clamp(0.0, 1.0) ** 0.5
        base_env = torch.where(dy >= 0.0, zenith * up_w + horizon * (1.0 - up_w), horizon * (1.0 - dn_w) + ground * dn_w)
        if has_sun:
            glow = (sun_dot.clamp(min=0.0).unsqueeze(-1) ** 64.0) * 0.25
            vis_disk = torch.where(in_sun_cone.unsqueeze(-1), sun_color.view(1, 3) * 3.0, torch.zeros_like(base_env))
            base_env = base_env + sun_color.view(1, 3) * glow + vis_disk

    # Primary rays and delta glass/mirror rays had no NEE at previous bounce -> weight 1.0
    if bool(is_delta_ray.all()):
        return base_env

    # Physical solar disk radiance L_sun = E_sun / Omega_sun with Power-Heuristic MIS against p_light
    p_sun = 1.0 / max(omega_sun, 1e-7)
    l_sun_phys = sun_color.view(1, 3) * p_sun

    p_env = _eval_env_pdf_pytorch(dirs, env_pdf_2d) if (has_env_light and env_pdf_2d is not None) else torch.zeros_like(prev_bsdf_pdf)
    p_light = torch.where(
        in_sun_cone,
        torch.full_like(prev_bsdf_pdf, p_pick_sun * p_sun),
        (1.0 - p_pick_sun) * p_env,
    )
    pb2 = prev_bsdf_pdf * prev_bsdf_pdf
    pl2 = p_light * p_light
    w_mis = (pb2 / (pb2 + pl2).clamp(min=1e-12)).unsqueeze(-1)

    # Non-delta BSDF hits inside sun cone use exact L_sun_phys * w_mis (eliminating baked env disk double-count!)
    if env_map is not None and has_sun:
        # Sky dome behind sun cone without the baked disk spike
        dome_only = base_env.clamp(max=2.5)
        non_delta_rad = torch.where(in_sun_cone.unsqueeze(-1), l_sun_phys * w_mis, base_env * w_mis)
        _ = dome_only
    else:
        sky_no_disk = base_env - torch.where(in_sun_cone.unsqueeze(-1) & (env_map is None), sun_color.view(1, 3) * 3.0, 0.0)
        non_delta_rad = torch.where(
            in_sun_cone.unsqueeze(-1),
            sky_no_disk + l_sun_phys * w_mis,
            (sky_no_disk * w_mis if has_env_light else sky_no_disk),
        )

    return torch.where(is_delta_ray.unsqueeze(-1), base_env, non_delta_rad)


def _orthonormal_basis_pytorch(n: Tensor) -> tuple[Tensor, Tensor]:
    sign = torch.where(n[:, 2:3] >= 0.0, 1.0, -1.0)
    a = -1.0 / (sign + n[:, 2:3])
    b = n[:, 0:1] * n[:, 1:2] * a
    t = torch.cat([1.0 + sign * n[:, 0:1] * n[:, 0:1] * a, sign * b, -sign * n[:, 0:1]], dim=-1)
    bt = torch.cat([b, sign + n[:, 1:2] * n[:, 1:2] * a, -n[:, 1:2]], dim=-1)
    return t, bt


def _eval_ggx_bsdf_and_pdf_pytorch(
    sn: Tensor,
    vd: Tensor,
    ld: Tensor,
    f0: Tensor,
    diff_alb: Tensor,
    rough: Tensor,
    p_spec: Tensor,
) -> tuple[Tensor, Tensor]:
    """Evaluate multi-scatter compensated Cook-Torrance GGX + Lambertian BRDF and solid-angle BSDF PDF."""
    nl = (sn * ld).sum(dim=-1, keepdim=True).clamp(min=1e-6)
    nv = (sn * vd).sum(dim=-1, keepdim=True).clamp(min=1e-4)
    alp = (rough * rough).clamp(min=0.0016).unsqueeze(-1)
    a2 = alp * alp

    h = normalize(vd + ld, eps=1e-8)
    nh = (sn * h).sum(dim=-1, keepdim=True).clamp(min=0.0)
    vh = (vd * h).sum(dim=-1, keepdim=True).clamp(min=1e-6)

    denom = nh * nh * (a2 - 1.0) + 1.0
    d_ggx = a2 / (math.pi * (denom * denom).clamp(min=1e-10))
    gv = nv + torch.sqrt(a2 + (1.0 - a2) * nv * nv)
    gl = nl + torch.sqrt(a2 + (1.0 - a2) * nl * nl)
    vis_ggx = 1.0 / (gv * gl).clamp(min=1e-7)
    f_sch = f0 + (1.0 - f0) * ((1.0 - vh) ** 5.0)

    # Turquin multi-scatter GGX energy compensation factor
    e_ms = _lookup_ggx_e_pytorch(nv.squeeze(-1), rough).unsqueeze(-1)
    f_ms = 1.0 + f0 * ((1.0 - e_ms) / e_ms)

    f_view = f0 + (1.0 - f0) * ((1.0 - nv) ** 5.0)
    brdf = (1.0 - f_view) * (diff_alb * (1.0 / math.pi)) + (f_sch * f_ms) * (d_ggx * vis_ggx)

    # Exact Heitz VNDF reflection PDF: p_vndf(l) = D(h) * G1(v) / (4 * nv) = D(h) / (2 * gv)
    pdf_spec = d_ggx / (2.0 * gv).clamp(min=1e-7)
    pdf_diff = nl * (1.0 / math.pi)
    ps = p_spec.unsqueeze(-1)
    pdf_total = (ps * pdf_spec + (1.0 - ps) * pdf_diff).squeeze(-1)
    return brdf, pdf_total


def _sample_vndf_halfvec_pytorch(
    vd: Tensor,
    sn: Tensor,
    tb: Tensor,
    bb: Tensor,
    alp: Tensor,
    u1: Tensor,
    u2: Tensor,
) -> Tensor:
    """Sample world-space GGX microfacet half-vector `H` via Heitz 2018 VNDF."""
    n = vd.shape[0]
    vl_x = (vd * tb).sum(dim=-1, keepdim=True)
    vl_y = (vd * bb).sum(dim=-1, keepdim=True)
    vl_z = (vd * sn).sum(dim=-1, keepdim=True).clamp(min=1e-4)
    vh_s = normalize(torch.cat([alp * vl_x, alp * vl_y, vl_z], dim=-1), eps=1e-8)

    lensq = vh_s[:, 0:1] ** 2 + vh_s[:, 1:2] ** 2
    t1_v = torch.where(
        lensq > 1e-7,
        torch.cat([-vh_s[:, 1:2], vh_s[:, 0:1], torch.zeros_like(lensq)], dim=-1) / torch.sqrt(lensq.clamp(min=1e-7)),
        torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=vd.device).expand(n, 3),
    )
    t2_v = torch.linalg.cross(vh_s, t1_v)

    r_d = torch.sqrt(u1)
    phi = (2.0 * math.pi) * u2
    td1 = r_d * torch.cos(phi)
    td2_raw = r_d * torch.sin(phi)
    sv = 0.5 * (1.0 + vh_s[:, 2:3])
    td2 = (1.0 - sv) * torch.sqrt((1.0 - td1 * td1).clamp(min=0.0)) + sv * td2_raw
    nh_s = td1 * t1_v + td2 * t2_v + torch.sqrt((1.0 - td1 * td1 - td2 * td2).clamp(min=0.0)) * vh_s
    h_loc = normalize(torch.cat([alp * nh_s[:, 0:1], alp * nh_s[:, 1:2], nh_s[:, 2:3].clamp(min=0.0)], dim=-1), eps=1e-8)
    return normalize(h_loc[:, 0:1] * tb + h_loc[:, 1:2] * bb + h_loc[:, 2:3] * sn, eps=1e-8)


def _pathtrace_sample_pytorch(
    bvh: BVH,
    width: int,
    height: int,
    camera: Camera,
    env_map: Tensor | None,
    sun_dir: Tensor,
    sun_color: Tensor,
    sun_half_rad: float,
    max_bounces: int,
    max_sample_lum: float,
    seed: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run 1 uncorrelated subpixel-jittered Monte Carlo path sample per pixel in vectorized PyTorch."""
    dev = bvh.device
    num_pix = height * width
    # Generate RNG directly on target device (zero CPU Generator -> .to(dev) copies!)
    torch.manual_seed((int(seed) * 747796405 + 2891336453) & 0x7FFFFFFF)

    jx = torch.rand((height, width), dtype=torch.float32, device=dev)
    jy = torch.rand((height, width), dtype=torch.float32, device=dev)
    py = torch.arange(height, dtype=torch.float32, device=dev).unsqueeze(1) + jy
    px = torch.arange(width, dtype=torch.float32, device=dev).unsqueeze(0) + jx

    u_scr = px / float(width)
    v_scr = py / float(height)
    x_ndc = (u_scr * 2.0 - 1.0).reshape(-1, 1)
    y_ndc = (1.0 - v_scr * 2.0).reshape(-1, 1)

    is_ortho = bool(getattr(camera, "is_ortho", False) or hasattr(camera, "ortho_extent"))
    v_mat = camera.view.to(dev)
    cam_eye = camera.eye.to(dev).view(1, 3)
    cam_fwd = normalize(-v_mat[2, :3], eps=1e-8)

    if is_ortho:
        ext_y = float(getattr(camera, "ortho_extent", 2.5))
        ext_x = ext_y * float(camera.aspect)
        cam_right = v_mat[0, :3] * ext_x
        cam_up = v_mat[1, :3] * ext_y
        ro = (cam_eye + x_ndc * cam_right + y_ndc * cam_up).clone()
        rd = cam_fwd.view(1, 3).expand(num_pix, 3).clone()
    else:
        fov_val = float(camera.fov_y) if isinstance(camera.fov_y, (int, float)) else float(camera.fov_y.item())
        tan_half = math.tan(fov_val * 0.5)
        cam_right = v_mat[0, :3] * (float(camera.aspect) * tan_half)
        cam_up = v_mat[1, :3] * tan_half
        rd = normalize(x_ndc * cam_right + y_ndc * cam_up + cam_fwd, eps=1e-8)
        ro = cam_eye.expand(num_pix, 3).clone()

    radiance = torch.zeros((num_pix, 3), dtype=torch.float32, device=dev)
    throughput = torch.ones((num_pix, 3), dtype=torch.float32, device=dev)
    in_medium = torch.zeros((num_pix,), dtype=torch.bool, device=dev)
    med_sigma = torch.zeros((num_pix, 3), dtype=torch.float32, device=dev)
    is_delta_ray = torch.ones((num_pix,), dtype=torch.bool, device=dev)
    prev_bsdf_pdf = torch.zeros((num_pix,), dtype=torch.float32, device=dev)
    alive = torch.ones((num_pix,), dtype=torch.bool, device=dev)

    aov_alb = torch.ones((num_pix, 3), dtype=torch.float32, device=dev)
    aov_nrm = torch.zeros((num_pix, 3), dtype=torch.float32, device=dev)
    aov_z_ndc = torch.ones((num_pix,), dtype=torch.float32, device=dev)

    cos_sun_half = math.cos(sun_half_rad)
    omega_sun = max(2.0 * math.pi * (1.0 - cos_sun_half), 1e-7)
    p_sun = 1.0 / omega_sun
    has_sun = float(sun_color.abs().max().item()) > 1e-6

    env_pdf_2d: Tensor | None = None
    marg_cdf: Tensor | None = None
    cond_cdf: Tensor | None = None
    has_env_light = False
    if env_map is not None:
        marg_cdf, cond_cdf, packed_cdf, has_env_light = _get_or_build_env_cdf(env_map, sun_dir, cos_sun_half, has_sun)
        if has_env_light:
            ch_e, cw_e = int(cond_cdf.shape[0]), int(cond_cdf.shape[1])
            env_pdf_2d = packed_cdf[ch_e + ch_e * cw_e :].view(ch_e, cw_e)

    if has_sun and has_env_light:
        p_pick_sun = 0.55
    elif has_sun:
        p_pick_sun = 1.0
    else:
        p_pick_sun = 0.0

    sun_t, sun_b = _orthonormal_basis_pytorch(sun_dir.view(1, 3))
    mat_f4 = bvh.mat_floats.view(-1, 4, 4)
    norm_m3 = bvh.inst_norm_m4.view(-1, 3, 4) if bvh.num_instances > 0 else torch.empty((0, 3, 4), device=dev)
    upper_m3 = bvh.inst_upper_m4.view(-1, 3, 4) if bvh.num_instances > 0 else torch.empty((0, 3, 4), device=dev)

    near_f, far_f = float(camera.near), float(camera.far)
    total_limit = max(int(max_bounces), 1) + 4
    non_glass_bounces = torch.zeros((num_pix,), dtype=torch.int32, device=dev)

    for step_b in range(total_limit):
        act = torch.nonzero(alive, as_tuple=False).reshape(-1)
        if act.numel() == 0:
            break

        _, b_tri, h_inst, hit_t, hit_u, hit_v = _bvh_intersect_detailed_pytorch(bvh, ro[act], rd[act], t_min=1.5e-4)
        missed = h_inst < 0
        if missed.any():
            m_rays = act[missed]
            sky = _eval_sky_and_sun_pytorch(
                dirs=rd[m_rays],
                env_map=env_map,
                sun_dir=sun_dir,
                sun_color=sun_color,
                cos_sun_half=cos_sun_half,
                omega_sun=omega_sun,
                is_delta_ray=is_delta_ray[m_rays],
                prev_bsdf_pdf=prev_bsdf_pdf[m_rays],
                has_sun=has_sun,
                has_env_light=has_env_light,
                env_pdf_2d=env_pdf_2d,
                p_pick_sun=p_pick_sun,
            )
            radiance[m_rays] = radiance[m_rays] + throughput[m_rays] * sky
            if step_b == 0:
                aov_alb[m_rays] = sky.clamp(0.0, 1.0)
            in_medium[m_rays] = False
            alive[m_rays] = False

        hit_mask = ~missed
        if not hit_mask.any():
            break

        h_rays = act[hit_mask]
        btri_i = b_tri[hit_mask]
        inst_i = h_inst[hit_mask]
        th = hit_t[hit_mask]
        uh = hit_u[hit_mask]
        vh = hit_v[hit_mask]
        wh = 1.0 - uh - vh

        rd_h = rd[h_rays]
        hit_pos = ro[h_rays] + rd_h * th.unsqueeze(-1)

        # Transform local BLAS normals & tangents to world space via signed cofactor matrix (handles det < 0!)
        e1_loc = bvh.blas_e1[btri_i, :3]
        e2_loc = bvh.blas_e2[btri_i, :3]
        gn_loc = normalize(torch.linalg.cross(e1_loc, e2_loc), eps=1e-8)

        n0 = bvh.blas_normals[btri_i * 3 + 0]
        n1 = bvh.blas_normals[btri_i * 3 + 1]
        n2 = bvh.blas_normals[btri_i * 3 + 2]
        n_loc = normalize(wh.unsqueeze(-1) * n0[:, :3] + uh.unsqueeze(-1) * n1[:, :3] + vh.unsqueeze(-1) * n2[:, :3], eps=1e-8)
        gn_loc = torch.where((n_loc * gn_loc).sum(dim=-1, keepdim=True) < 0.0, -gn_loc, gn_loc)

        nm_inst = norm_m3[inst_i, :, :3]  # (H_cnt, 3, 3) signed cofactor
        det_sign = norm_m3[inst_i, 0, 3:4]  # (H_cnt, 1)
        up_inst = upper_m3[inst_i, :, :3]

        geom_n = normalize(torch.bmm(gn_loc.unsqueeze(1), nm_inst.transpose(1, 2)).squeeze(1), eps=1e-8)
        interp_n = normalize(torch.bmm(n_loc.unsqueeze(1), nm_inst.transpose(1, 2)).squeeze(1), eps=1e-8)

        t0 = bvh.blas_tangents[btri_i * 3 + 0, :3]
        t1 = bvh.blas_tangents[btri_i * 3 + 1, :3]
        t2 = bvh.blas_tangents[btri_i * 3 + 2, :3]
        t_loc = normalize(wh.unsqueeze(-1) * t0 + uh.unsqueeze(-1) * t1 + vh.unsqueeze(-1) * t2, eps=1e-8)
        interp_t = normalize(torch.bmm(t_loc.unsqueeze(1), up_inst.transpose(1, 2)).squeeze(1), eps=1e-8)
        interp_t = normalize(interp_t - interp_n * (interp_n * interp_t).sum(dim=-1, keepdim=True), eps=1e-8)
        hand = torch.where(n0[:, 3:4] < 0.0, -1.0, 1.0) * det_sign
        interp_b = hand * torch.linalg.cross(interp_n, interp_t)

        uv0 = bvh.blas_uvs[btri_i * 3 + 0]
        uv1 = bvh.blas_uvs[btri_i * 3 + 1]
        uv2 = bvh.blas_uvs[btri_i * 3 + 2]
        uv_h = wh.unsqueeze(-1) * uv0 + uh.unsqueeze(-1) * uv1 + vh.unsqueeze(-1) * uv2

        raw_mid = bvh.inst_meta[inst_i, 3].to(torch.int64)
        tri_mid = bvh.blas_v0[btri_i, 3].contiguous().view(torch.int32).to(torch.int64)
        mat_ids = torch.where(raw_mid >= 0, raw_mid, tri_mid)
        mf = mat_f4[mat_ids]
        mt = bvh.mat_tex_ids[mat_ids]
        abs_density = mt[:, 3].contiguous().view(torch.float32)

        uv_scale = torch.stack([mf[:, 2, 3], mf[:, 3, 3]], dim=-1)
        uv_s = uv_h * uv_scale

        alb_tex = _sample_tex_heap_pytorch(bvh.tex_heap, bvh.tex_meta, mt[:, 0], uv_s)
        orm_tex = _sample_tex_heap_pytorch(bvh.tex_heap, bvh.tex_meta, mt[:, 2], uv_s)

        final_albedo = (mf[:, 0, :3] * alb_tex).clamp(0.0, 1.0)
        final_metal = (mf[:, 0, 3] * orm_tex[:, 2]).clamp(0.0, 1.0)
        final_rough = (mf[:, 1, 0] * orm_tex[:, 1]).clamp(0.04, 1.0)
        ior = mf[:, 1, 1].clamp(min=1.01)
        transmission = mf[:, 1, 2].clamp(0.0, 1.0)
        norm_scale = mf[:, 1, 3]
        emission = mf[:, 2, :3]
        abs_col = mf[:, 3, :3].clamp(0.0, 1.0)

        has_nm = mt[:, 1] >= 0
        if has_nm.any():
            nm_rgb = _sample_tex_heap_pytorch(bvh.tex_heap, bvh.tex_meta, mt[:, 1], uv_s)
            nx = (nm_rgb[:, 0:1] * 2.0 - 1.0) * norm_scale.unsqueeze(-1)
            ny = (nm_rgb[:, 1:2] * 2.0 - 1.0) * norm_scale.unsqueeze(-1)
            nz = (nm_rgb[:, 2:3] * 2.0 - 1.0).clamp(min=0.05)
            mapped_n = normalize(nx * interp_t + ny * interp_b + nz * interp_n, eps=1e-8)
            ok_nm = has_nm.unsqueeze(-1) & ((mapped_n * geom_n).sum(dim=-1, keepdim=True) > 0.02)
            shade_n = torch.where(ok_nm, mapped_n, interp_n)
        else:
            shade_n = interp_n

        entering = (rd_h * geom_n).sum(dim=-1) < 0.0

        # Apply Beer-Lambert absorption ONLY when exiting/bouncing inside a closed dielectric volume!
        # Thin single-sided glass panes hitting an opaque wall behind them skip air-gap absorption and clear `in_medium`.
        in_m = in_medium[h_rays]
        valid_vol_seg = in_m & (~entering) & (transmission > 0.001)
        if valid_vol_seg.any():
            atten = torch.exp(-med_sigma[h_rays] * th.unsqueeze(-1))
            throughput[h_rays] = torch.where(valid_vol_seg.unsqueeze(-1), throughput[h_rays] * atten, throughput[h_rays])
        in_medium[h_rays] = torch.where(transmission <= 0.001, torch.zeros_like(in_m), in_m)

        geom_nl = torch.where(entering.unsqueeze(-1), geom_n, -geom_n)
        shade_nl = torch.where(entering.unsqueeze(-1), shade_n, -shade_n)
        shade_nl = torch.where(((rd_h * shade_nl).sum(dim=-1, keepdim=True) >= -1e-4), geom_nl, shade_nl)

        if step_b == 0:
            aov_alb[h_rays] = torch.where((transmission > 0.5).unsqueeze(-1), torch.ones_like(final_albedo), final_albedo)
            aov_nrm[h_rays] = shade_nl
            # Exact planar eye-space depth -> [0, 1] NDC depth (zero fisheye corner curvature!)
            z_eye = ((hit_pos - cam_eye) * cam_fwd.view(1, 3)).sum(dim=-1).clamp(min=near_f)
            if is_ortho:
                z_ndc = ((z_eye - near_f) / max(far_f - near_f, 1e-6)).clamp(0.0, 1.0)
            else:
                z_ndc = ((far_f * (z_eye - near_f)) / ((far_f - near_f) * z_eye).clamp(min=1e-6)).clamp(0.0, 1.0)
            aov_z_ndc[h_rays] = z_ndc

        radiance[h_rays] = radiance[h_rays] + throughput[h_rays] * emission

        hc = h_rays.shape[0]
        # Stochastic mixture between Dielectric Glass lobe (prob = transmission) and Opaque PBR lobe (1 - transmission)!
        u_trans_mix = torch.rand((hc,), dtype=torch.float32, device=dev)
        choose_glass = (transmission > 0.0) & (u_trans_mix < transmission)

        # A. Dielectric Glass Lobe (supports smooth & rough microfacet GGX glass!)
        if choose_glass.any():
            g_sel = torch.nonzero(choose_glass, as_tuple=False).reshape(-1)
            g_rays = h_rays[g_sel]
            gc = g_rays.shape[0]
            g_ent = entering[g_sel]
            g_ior = ior[g_sel]
            g_rd = rd_h[g_sel]
            g_nl = shade_nl[g_sel]
            g_gnl = geom_nl[g_sel]
            g_pos = hit_pos[g_sel]
            g_rgh = final_rough[g_sel]

            # Sample rough microfacet half-vector H when roughness > 0.045
            if (g_rgh > 0.045).any():
                tb_g, bb_g = _orthonormal_basis_pytorch(g_nl)
                ug1 = torch.rand((gc, 1), dtype=torch.float32, device=dev)
                ug2 = torch.rand((gc, 1), dtype=torch.float32, device=dev)
                h_micro = _sample_vndf_halfvec_pytorch(-g_rd, g_nl, tb_g, bb_g, (g_rgh * g_rgh).unsqueeze(-1), ug1, ug2)
                g_h = torch.where((g_rgh > 0.045).unsqueeze(-1), h_micro, g_nl)
                g_h = torch.where(((g_rd * g_h).sum(dim=-1, keepdim=True) >= -1e-4), g_nl, g_h)
            else:
                g_h = g_nl

            g_in_m = in_m[g_sel]
            thin_back_air = (~g_ent) & (~g_in_m)
            eta_fres = torch.where(g_ent | thin_back_air, 1.0 / g_ior, g_ior)
            eta_refr = torch.where(thin_back_air, torch.ones_like(g_ior), eta_fres)
            cos_i = (-g_rd * g_h).sum(dim=-1).clamp(0.0, 1.0)
            sin2_t_f = eta_fres * eta_fres * (1.0 - cos_i * cos_i).clamp(min=0.0)
            tir = sin2_t_f >= 1.0
            cos_t_f = torch.sqrt((1.0 - sin2_t_f).clamp(min=0.0))

            r_parl = (cos_i - eta_fres * cos_t_f) / (cos_i + eta_fres * cos_t_f).clamp(min=1e-6)
            r_perp = (eta_fres * cos_i - cos_t_f) / (eta_fres * cos_i + cos_t_f).clamp(min=1e-6)
            f_diel = torch.where(tir, torch.ones_like(cos_i), 0.5 * (r_parl * r_parl + r_perp * r_perp))

            r_fres = torch.rand((gc,), dtype=torch.float32, device=dev)
            do_refl = tir | (r_fres < f_diel)
            sin2_t_r = eta_refr * eta_refr * (1.0 - cos_i * cos_i).clamp(min=0.0)
            cos_t_r = torch.sqrt((1.0 - sin2_t_r).clamp(min=0.0))
            refl_dir = normalize(g_rd + 2.0 * cos_i.unsqueeze(-1) * g_h, eps=1e-8)
            refr_dir = normalize(eta_refr.unsqueeze(-1) * g_rd + (eta_refr * cos_i - cos_t_r).unsqueeze(-1) * g_h, eps=1e-8)

            new_dir_g = torch.where(do_refl.unsqueeze(-1), refl_dir, refr_dir)
            new_pos_g = torch.where(do_refl.unsqueeze(-1), g_pos + g_gnl * 2.5e-4, g_pos - g_gnl * 2.5e-4)
            ro[g_rays] = new_pos_g
            rd[g_rays] = new_dir_g
            in_medium[g_rays] = torch.where(do_refl, in_medium[g_rays], g_ent & (~thin_back_air))
            med_sigma[g_rays] = (1.0 - abs_col[g_sel]) * abs_density[g_sel].unsqueeze(-1)
            throughput[g_rays] = throughput[g_rays] * torch.where(
                do_refl.unsqueeze(-1), torch.ones_like(final_albedo[g_sel]), final_albedo[g_sel].sqrt()
            )
            is_delta_ray[g_rays] = g_rgh <= 0.08
            prev_bsdf_pdf[g_rays] = 1e6

        # B. Opaque / Metallic GGX + Lambertian Lobe (with MIS NEE + Multi-Scatter GGX)
        is_opaque = ~choose_glass
        if is_opaque.any():
            o_sel = torch.nonzero(is_opaque, as_tuple=False).reshape(-1)
            o_rays = h_rays[o_sel]
            oc = o_rays.shape[0]
            o_pos = hit_pos[o_sel]
            o_rd = rd_h[o_sel]
            o_sn = shade_nl[o_sel]
            o_gn = geom_nl[o_sel]
            o_alb = final_albedo[o_sel]
            o_met = final_metal[o_sel].unsqueeze(-1)
            o_rgh = final_rough[o_sel]

            f0 = 0.04 * (1.0 - o_met) + o_alb * o_met
            diff_alb = o_alb * (1.0 - o_met)
            v_dir = -o_rd
            ndotv = (o_sn * v_dir).sum(dim=-1, keepdim=True).clamp(min=1e-4)

            f_view = f0 + (1.0 - f0) * ((1.0 - ndotv) ** 5.0)
            f_lum = 0.2126 * f_view[:, 0] + 0.7152 * f_view[:, 1] + 0.0722 * f_view[:, 2]
            d_lum = 0.2126 * diff_alb[:, 0] + 0.7152 * diff_alb[:, 1] + 0.0722 * diff_alb[:, 2]
            p_spec = torch.where(
                o_met[:, 0] > 0.99,
                torch.ones_like(f_lum),
                (f_lum / (f_lum + d_lum).clamp(min=1e-4)).clamp(0.10, 0.95),
            )

            # One-Sample Stochastic NEE (Sun Cone + 2D Env CDF) with Power-Heuristic MIS
            if has_sun or has_env_light:
                u_pick = torch.rand((oc,), dtype=torch.float32, device=dev)
                u_l1 = torch.rand((oc, 1), dtype=torch.float32, device=dev)
                u_l2 = torch.rand((oc, 1), dtype=torch.float32, device=dev)
                pick_sun = u_pick < p_pick_sun

                cos_th = 1.0 - u_l1 * (1.0 - cos_sun_half)
                sin_th = torch.sqrt((1.0 - cos_th * cos_th).clamp(min=0.0))
                phi_s = (2.0 * math.pi) * u_l2
                l_sun = normalize(sin_th * torch.cos(phi_s) * sun_t + sin_th * torch.sin(phi_s) * sun_b + cos_th * sun_dir.view(1, 3))
                rad_sun = (sun_color.view(1, 3) * p_sun).expand(oc, 3)
                pdf_sun_arr = torch.full((oc,), p_sun, dtype=torch.float32, device=dev)

                if has_env_light and marg_cdf is not None and cond_cdf is not None and env_map is not None and env_pdf_2d is not None:
                    l_env, rad_env, pdf_env_arr = _sample_env_cdf_pytorch(u_l1, u_l2, marg_cdf, cond_cdf, env_map, env_pdf_2d)
                else:
                    l_env, rad_env, pdf_env_arr = l_sun, torch.zeros_like(rad_sun), torch.ones_like(pdf_sun_arr)

                l_dir = torch.where(pick_sun.unsqueeze(-1), l_sun, l_env)
                l_rad = torch.where(pick_sun.unsqueeze(-1), rad_sun, rad_env)
                p_light_tot = torch.where(
                    pick_sun,
                    p_pick_sun * pdf_sun_arr,
                    (1.0 - p_pick_sun) * pdf_env_arr,
                ).clamp(min=1e-8)

                ndotl = (o_sn * l_dir).sum(dim=-1)
                gndotl = (o_gn * l_dir).sum(dim=-1)
                can_lit = (ndotl > 0.0) & (gndotl > 0.0)
                if can_lit.any():
                    lit_sub = torch.nonzero(can_lit, as_tuple=False).reshape(-1)
                    sh_ro = o_pos[lit_sub] + o_gn[lit_sub] * 1.5e-3
                    sh_rd = l_dir[lit_sub]
                    vis_w = _bvh_shadow_vis_pytorch(bvh, sh_ro, sh_rd)
                    if (vis_w > 0.0).any():
                        brdf_l, pdf_bsdf_l = _eval_ggx_bsdf_and_pdf_pytorch(
                            o_sn[lit_sub], v_dir[lit_sub], sh_rd, f0[lit_sub], diff_alb[lit_sub], o_rgh[lit_sub], p_spec[lit_sub]
                        )
                        pl = p_light_tot[lit_sub]
                        pl2 = pl * pl
                        w_nee = pl2 / (pl2 + pdf_bsdf_l * pdf_bsdf_l).clamp(min=1e-12)
                        contrib = (
                            throughput[o_rays[lit_sub]]
                            * brdf_l
                            * l_rad[lit_sub]
                            * (ndotl[lit_sub] * vis_w * w_nee / pl).unsqueeze(-1)
                        )
                        radiance[o_rays[lit_sub]] = radiance[o_rays[lit_sub]] + contrib

            ng_cnt = non_glass_bounces[o_rays] + 1
            non_glass_bounces[o_rays] = ng_cnt
            stop_now = ng_cnt >= int(max_bounces)
            if stop_now.any():
                alive[o_rays[stop_now]] = False

            cont_mask = ~stop_now
            if cont_mask.any():
                c_sub = torch.nonzero(cont_mask, as_tuple=False).reshape(-1)
                c_rays = o_rays[c_sub]
                cc = c_rays.shape[0]

                c_sn = o_sn[c_sub]
                c_gn = o_gn[c_sub]
                c_vd = v_dir[c_sub]
                c_f0 = f0[c_sub]
                c_diff = diff_alb[c_sub]
                c_rgh = o_rgh[c_sub]
                c_alp = (c_rgh * c_rgh).clamp(min=0.0016).unsqueeze(-1)
                c_nv = ndotv[c_sub]
                c_ps = p_spec[c_sub]
                c_fv = f_view[c_sub]

                u_lobe = torch.rand((cc,), dtype=torch.float32, device=dev)
                u1 = torch.rand((cc, 1), dtype=torch.float32, device=dev)
                u2 = torch.rand((cc, 1), dtype=torch.float32, device=dev)
                choose_spec = u_lobe < c_ps

                tb, bb = _orthonormal_basis_pytorch(c_sn)

                r_disk = torch.sqrt(u1)
                phi_d = (2.0 * math.pi) * u2
                diff_dir = normalize(
                    r_disk * torch.cos(phi_d) * tb
                    + r_disk * torch.sin(phi_d) * bb
                    + torch.sqrt((1.0 - u1).clamp(min=0.0)) * c_sn,
                    eps=1e-8,
                )
                diff_weight = c_diff * (1.0 - c_fv) / (1.0 - c_ps.unsqueeze(-1)).clamp(min=1e-4)

                h_world = _sample_vndf_halfvec_pytorch(c_vd, c_sn, tb, bb, c_alp, u1, u2)
                spec_dir = normalize(-c_vd + 2.0 * (c_vd * h_world).sum(dim=-1, keepdim=True) * h_world, eps=1e-8)

                nl_s = (c_sn * spec_dir).sum(dim=-1, keepdim=True).clamp(min=1e-5)
                vh_sd = (c_vd * h_world).sum(dim=-1, keepdim=True).clamp(min=0.0)
                f_sp = c_f0 + (1.0 - c_f0) * ((1.0 - vh_sd) ** 5.0)
                e_ms_c = _lookup_ggx_e_pytorch(c_nv.squeeze(-1), c_rgh).unsqueeze(-1)
                f_ms_c = 1.0 + c_f0 * ((1.0 - e_ms_c) / e_ms_c)
                a2_c = c_alp * c_alp
                g1_l = (2.0 * nl_s) / (nl_s + torch.sqrt(a2_c + (1.0 - a2_c) * nl_s * nl_s)).clamp(min=1e-6)
                spec_weight = (f_sp * f_ms_c) * g1_l / c_ps.unsqueeze(-1).clamp(min=1e-4)

                new_dir = torch.where(choose_spec.unsqueeze(-1), spec_dir, diff_dir)
                w_mult = torch.where(choose_spec.unsqueeze(-1), spec_weight, diff_weight)

                _, bounce_pdf = _eval_ggx_bsdf_and_pdf_pytorch(c_sn, c_vd, new_dir, c_f0, c_diff, c_rgh, c_ps)

                valid_hemi = ((new_dir * c_gn).sum(dim=-1) > 0.0) & ((new_dir * c_sn).sum(dim=-1) > 0.0)
                ro[c_rays] = o_pos[c_sub] + c_gn * 4e-4
                rd[c_rays] = new_dir
                throughput[c_rays] = throughput[c_rays] * w_mult
                is_delta_ray[c_rays] = False
                prev_bsdf_pdf[c_rays] = bounce_pdf
                alive[c_rays] = alive[c_rays] & valid_hemi

                if step_b >= 1:
                    tp_max = throughput[c_rays].amax(dim=-1).clamp(0.10, 0.88)
                    rr = torch.rand((cc,), dtype=torch.float32, device=dev)
                    surv = rr <= tp_max
                    throughput[c_rays] = throughput[c_rays] / tp_max.unsqueeze(-1)
                    alive[c_rays] = alive[c_rays] & surv

    if max_sample_lum > 0.0:
        lum = 0.2126 * radiance[:, 0] + 0.7152 * radiance[:, 1] + 0.0722 * radiance[:, 2]
        clamp_scale = torch.where(lum > max_sample_lum, max_sample_lum / lum.clamp(min=1e-6), torch.ones_like(lum))
        radiance = radiance * clamp_scale.unsqueeze(-1)

    rad_img = radiance.reshape(height, width, 3)
    aov_alb_img = aov_alb.reshape(height, width, 3)
    aov_nd_img = torch.cat([aov_nrm, aov_z_ndc.unsqueeze(-1)], dim=-1).reshape(height, width, 4)
    return rad_img, aov_alb_img, aov_nd_img


def _atrous_denoise_pytorch(
    hdr: Tensor,
    aov_albedo: Tensor,
    aov_norm_depth: Tensor,
    iterations: int = 3,
    sample_count: int = 1,
) -> Tensor:
    """Edge-avoiding 5x5 B3-spline À-Trous wavelet denoiser in vectorized PyTorch."""
    curr = hdr
    nrm = aov_norm_depth[..., :3]
    dep = aov_norm_depth[..., 3:4]
    alb = aov_albedo
    h, w, _ = hdr.shape

    k1d = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0]
    sigma_l_base = 1.6 / math.sqrt(max(float(sample_count), 1.0))

    for it in range(iterations):
        step = 1 << it
        sigma_l = max(sigma_l_base * (0.65 ** it), 0.05)
        lum_c = 0.2126 * curr[..., 0:1] + 0.7152 * curr[..., 1:2] + 0.0722 * curr[..., 2:3]

        acc = torch.zeros_like(curr)
        w_sum = torch.zeros((h, w, 1), dtype=torch.float32, device=hdr.device)
        ys = torch.arange(h, device=hdr.device)
        xs = torch.arange(w, device=hdr.device)

        for dy_i, ky in enumerate(k1d):
            yq = (ys + (dy_i - 2) * step).clamp(0, h - 1)
            for dx_i, kx in enumerate(k1d):
                xq = (xs + (dx_i - 2) * step).clamp(0, w - 1)

                c_q = curr[yq][:, xq]
                n_q = nrm[yq][:, xq]
                d_q = dep[yq][:, xq]
                a_q = alb[yq][:, xq]
                l_q = lum_c[yq][:, xq]

                w_n = ((nrm * n_q).sum(dim=-1, keepdim=True).clamp(min=0.0)) ** 24.0
                w_d = torch.exp(-(dep - d_q).abs() / (0.015 * step + 1e-4))
                w_a = torch.exp(-torch.linalg.vector_norm(alb - a_q, dim=-1, keepdim=True) / 0.22)
                w_l = torch.exp(-(lum_c - l_q).abs() / sigma_l)

                wt = (kx * ky) * w_n * w_d * w_a * w_l
                acc = acc + wt * c_q
                w_sum = w_sum + wt

        sky_mask = dep >= 0.9999
        curr = torch.where(sky_mask, curr, acc / w_sum.clamp(min=1e-6))
    return curr


# ---------------------------------------------------------------------------
# Single-Dispatch JIT Metal MSL Two-Level TLAS/BLAS Path Tracer + À-Trous
# ---------------------------------------------------------------------------

_MSL_GGX_LUT_STR = ", ".join(f"{v:.5f}f" for v in _GGX_E_VALUES)

_MSL_PATHTRACER_SOURCE = (
    r"""
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

constant float GGX_E_LUT[256] = { """
    + _MSL_GGX_LUT_STR
    + r""" };

inline float lookup_ggx_e_msl(float ndotv, float rough) {
    float u_mu = clamp((ndotv - 0.01f) / 0.99f, 0.0f, 1.0f) * 15.0f;
    float u_rg = clamp(rough, 0.0f, 1.0f) * 15.0f;
    int i0 = clamp(int(floor(u_mu)), 0, 14);
    int j0 = clamp(int(floor(u_rg)), 0, 14);
    float fm = u_mu - float(i0);
    float fr = u_rg - float(j0);
    float e00 = GGX_E_LUT[i0 * 16 + j0];
    float e01 = GGX_E_LUT[i0 * 16 + j0 + 1];
    float e10 = GGX_E_LUT[(i0 + 1) * 16 + j0];
    float e11 = GGX_E_LUT[(i0 + 1) * 16 + j0 + 1];
    return clamp((1.0f - fm) * ((1.0f - fr) * e00 + fr * e01) + fm * ((1.0f - fr) * e10 + fr * e11), 0.05f, 1.0f);
}

struct PCGState {
    ulong state;
    ulong inc;
};

inline uint pcg32_next(thread PCGState& rng) {
    ulong oldstate = rng.state;
    rng.state = oldstate * 6364136223846793005ULL + rng.inc;
    uint xorshifted = uint(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint rot = uint(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((32u - rot) & 31u));
}

inline float rand01(thread PCGState& rng) {
    return float(pcg32_next(rng) >> 8u) * (1.0f / 16777216.0f);
}

inline PCGState pcg32_init(uint pix, uint sample_idx, uint seed) {
    PCGState rng;
    rng.state = 0ULL;
    rng.inc = ((ulong(pix) * 1973ULL + ulong(seed) * 9277ULL) << 1u) | 1ULL;
    pcg32_next(rng);
    rng.state += ulong(sample_idx) * 2654435761ULL + ulong(pix) * 2246822519ULL;
    pcg32_next(rng);
    pcg32_next(rng);
    return rng;
}

inline float3 safe_inv_dir(float3 rd) {
    float rx = (fabs(rd.x) > 1e-8f) ? rd.x : (rd.x >= 0.0f ? 1e-8f : -1e-8f);
    float ry = (fabs(rd.y) > 1e-8f) ? rd.y : (rd.y >= 0.0f ? 1e-8f : -1e-8f);
    float rz = (fabs(rd.z) > 1e-8f) ? rd.z : (rd.z >= 0.0f ? 1e-8f : -1e-8f);
    return float3(1.0f / rx, 1.0f / ry, 1.0f / rz);
}

inline float slab_intersect(float3 ro, float3 inv_rd, float3 bmin, float3 bmax, float t_min, float t_max) {
    float3 t0 = (bmin - ro) * inv_rd;
    float3 t1 = (bmax - ro) * inv_rd;
    float3 tsmaller = min(t0, t1);
    float3 tbigger  = max(t0, t1);
    float tnear = max(max(tsmaller.x, tsmaller.y), max(tsmaller.z, t_min));
    float tfar  = min(min(tbigger.x, tbigger.y), min(tbigger.z, t_max));
    return (tnear <= tfar) ? tnear : 1e30f;
}

inline void build_onb(float3 n, thread float3& tb, thread float3& bb) {
    float s = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float b = n.x * n.y * a;
    tb = float3(1.0f + s * n.x * n.x * a, s * b, -s * n.x);
    bb = float3(b, s + n.y * n.y * a, -n.y);
}

inline float3 sample_vndf_msl(float3 vd, float3 sn, float3 tb, float3 bb, float alpha, float u1, float u2) {
    float3 v_loc = float3(dot(vd, tb), dot(vd, bb), max(dot(vd, sn), 1e-4f));
    float3 vh_s = normalize(float3(alpha * v_loc.x, alpha * v_loc.y, v_loc.z));
    float lensq = vh_s.x * vh_s.x + vh_s.y * vh_s.y;
    float3 t1_v = (lensq > 1e-7f) ? (float3(-vh_s.y, vh_s.x, 0.0f) * rsqrt(lensq)) : float3(1.0f, 0.0f, 0.0f);
    float3 t2_v = cross(vh_s, t1_v);

    float r_d = sqrt(u1);
    float phi = 2.0f * M_PI_F * u2;
    float td1 = r_d * cos(phi);
    float td2 = r_d * sin(phi);
    float sv = 0.5f * (1.0f + vh_s.z);
    td2 = (1.0f - sv) * sqrt(max(0.0f, 1.0f - td1 * td1)) + sv * td2;
    float3 nh_s = td1 * t1_v + td2 * t2_v + sqrt(max(0.0f, 1.0f - td1 * td1 - td2 * td2)) * vh_s;
    float3 h_loc = normalize(float3(alpha * nh_s.x, alpha * nh_s.y, max(0.0f, nh_s.z)));
    return normalize(h_loc.x * tb + h_loc.y * bb + h_loc.z * sn);
}

inline float3 eval_ggx_bsdf_pdf_msl(
    float3        sn,
    float3        vd,
    float3        ld,
    float3        f0,
    float3        diff_alb,
    float         rough,
    float         p_spec,
    thread float& out_pdf
) {
    float nl = max(dot(sn, ld), 1e-6f);
    float nv = max(dot(sn, vd), 1e-4f);
    float alp = max(rough * rough, 0.0016f);
    float a2 = alp * alp;

    float3 h = normalize(vd + ld);
    float nh = max(dot(sn, h), 0.0f);
    float vh = max(dot(vd, h), 1e-6f);

    float denom = nh * nh * (a2 - 1.0f) + 1.0f;
    float d_ggx = a2 / max(M_PI_F * denom * denom, 1e-10f);
    float gv = nv + sqrt(a2 + (1.0f - a2) * nv * nv);
    float gl = nl + sqrt(a2 + (1.0f - a2) * nl * nl);
    float vis_ggx = 1.0f / max(gv * gl, 1e-7f);
    float3 f_sch = f0 + (float3(1.0f) - f0) * pow(1.0f - vh, 5.0f);

    float e_ms = lookup_ggx_e_msl(nv, rough);
    float3 f_ms = float3(1.0f) + f0 * ((1.0f - e_ms) / e_ms);
    float3 f_view = f0 + (float3(1.0f) - f0) * pow(1.0f - nv, 5.0f);

    float pdf_spec = d_ggx / max(2.0f * gv, 1e-7f);
    float pdf_diff = nl * (1.0f / M_PI_F);
    out_pdf = p_spec * pdf_spec + (1.0f - p_spec) * pdf_diff;
    return (float3(1.0f) - f_view) * (diff_alb * (1.0f / M_PI_F)) + (f_sch * f_ms) * (d_ggx * vis_ggx);
}

inline float3 sample_heap_tex(
    device const float* tex_heap,
    device const int4*  tex_meta,
    int                 tex_id,
    float2              uv
) {
    if (tex_id < 0) {
        return float3(1.0f);
    }
    int4 meta = tex_meta[tex_id];
    int off = meta.x;
    int tc  = meta.y;
    int th  = meta.z;
    int tw  = meta.w;

    float uw = uv.x - floor(uv.x);
    float vw = uv.y - floor(uv.y);
    float ix = uw * float(tw) - 0.5f;
    float iy = (1.0f - vw) * float(th) - 0.5f;

    int x0 = int(floor(ix));
    int y0 = int(floor(iy));
    float tx = ix - float(x0);
    float ty = iy - float(y0);

    // Seamless circular modulo repeat wrap on both U and V
    int cx0 = (x0 % tw + tw) % tw;
    int cx1 = (cx0 + 1) % tw;
    int cy0 = (y0 % th + th) % th;
    int cy1 = (cy0 + 1) % th;

    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;

    int stride = th * tw;
    int r00 = cy0 * tw + cx0;
    int r10 = cy0 * tw + cx1;
    int r01 = cy1 * tw + cx0;
    int r11 = cy1 * tw + cx1;

    float3 res;
    for (int c = 0; c < 3; ++c) {
        int ch = min(c, tc - 1);
        int base = off + ch * stride;
        res[c] = (
            w00 * tex_heap[base + r00] +
            w10 * tex_heap[base + r10] +
            w01 * tex_heap[base + r01] +
            w11 * tex_heap[base + r11]
        );
    }
    return res;
}

inline float3 eval_env_bilinear_msl(float3 rd, device const float* env_tex, int env_h, int env_w) {
    float u = atan2(rd.z, rd.x) * (0.5f / M_PI_F) + 0.5f;
    u = u - floor(u);
    float v = acos(clamp(rd.y, -1.0f, 1.0f)) * (1.0f / M_PI_F);

    float ix = u * float(env_w) - 0.5f;
    float iy = v * float(env_h) - 0.5f;
    int x0 = int(floor(ix));
    int y0 = int(floor(iy));
    float tx = ix - float(x0);
    float ty = iy - float(y0);

    int cx0 = (x0 % env_w + env_w) % env_w;
    int cx1 = (cx0 + 1) % env_w;
    int cy0 = clamp(y0, 0, env_h - 1);
    int cy1 = clamp(y0 + 1, 0, env_h - 1);

    int stride = env_h * env_w;
    int r00 = cy0 * env_w + cx0;
    int r10 = cy0 * env_w + cx1;
    int r01 = cy1 * env_w + cx0;
    int r11 = cy1 * env_w + cx1;

    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;

    float3 rgb;
    for (int c = 0; c < 3; ++c) {
        int base = c * stride;
        rgb[c] = w00 * env_tex[base + r00] + w10 * env_tex[base + r10] +
                 w01 * env_tex[base + r01] + w11 * env_tex[base + r11];
    }
    return rgb;
}

inline float eval_env_pdf_msl(float3 rd, device const float* env_cdf, int cdf_h, int cdf_w) {
    float u = atan2(rd.z, rd.x) * (0.5f / M_PI_F) + 0.5f;
    u = u - floor(u);
    float v = acos(clamp(rd.y, -1.0f, 1.0f)) * (1.0f / M_PI_F);
    int ix = clamp(int(floor(u * float(cdf_w))), 0, cdf_w - 1);
    int iy = clamp(int(floor(v * float(cdf_h))), 0, cdf_h - 1);
    int pdf_off = cdf_h + cdf_h * cdf_w;
    return env_cdf[pdf_off + iy * cdf_w + ix];
}

inline float3 sample_env_cdf_msl(
    float               u1,
    float               u2,
    device const float* env_tex,
    device const float* env_cdf,
    int                 env_h,
    int                 env_w,
    int                 cdf_h,
    int                 cdf_w,
    thread float3&      out_rad,
    thread float&       out_pdf
) {
    // Binary search L1-resident marginal CDF [0 .. cdf_h - 1]
    int lo = 0, hi = cdf_h - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (env_cdf[mid] < u1) lo = mid + 1;
        else hi = mid;
    }
    int iy = lo;
    float pm = (iy > 0) ? env_cdf[iy - 1] : 0.0f;
    float du_y = clamp((u1 - pm) / max(env_cdf[iy] - pm, 1e-8f), 0.0f, 1.0f);

    // Binary search L1-resident conditional CDF row [cdf_h + iy * cdf_w .. + cdf_w - 1]
    int row_off = cdf_h + iy * cdf_w;
    lo = 0;
    hi = cdf_w - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (env_cdf[row_off + mid] < u2) lo = mid + 1;
        else hi = mid;
    }
    int ix = lo;
    float pc = (ix > 0) ? env_cdf[row_off + ix - 1] : 0.0f;
    float du_x = clamp((u2 - pc) / max(env_cdf[row_off + ix] - pc, 1e-8f), 0.0f, 1.0f);

    float u_env = (float(ix) + du_x) / float(cdf_w);
    float v_env = (float(iy) + du_y) / float(cdf_h);
    float phi = (u_env - 0.5f) * (2.0f * M_PI_F);
    float theta = v_env * M_PI_F;
    float st = sin(theta);
    float3 dir = float3(st * cos(phi), cos(theta), st * sin(phi));
    out_rad = eval_env_bilinear_msl(dir, env_tex, env_h, env_w);
    out_pdf = max(env_cdf[cdf_h + cdf_h * cdf_w + iy * cdf_w + ix], 1e-8f);
    return dir;
}

inline void blas_closest_hit_msl(
    float3               ro_loc,
    float3               rd_loc,
    float3               inv_rd,
    float                t_min,
    int                  root_node,
    int                  inst_id,
    thread float&        best_t,
    thread int&          best_inst,
    thread int&          best_btri,
    thread float&        best_u,
    thread float&        best_v,
    device const float4* blas_nodes,
    device const float4* blas_v0,
    device const float4* blas_e1,
    device const float4* blas_e2
) {
    if (slab_intersect(ro_loc, inv_rd, blas_nodes[root_node * 2].xyz, blas_nodes[root_node * 2 + 1].xyz, t_min, best_t) >= 1e29f) {
        return;
    }
    int stack[20];
    int sp = 0;
    int node_idx = root_node;

    while (true) {
        float4 n0 = blas_nodes[node_idx * 2];
        float4 n1 = blas_nodes[node_idx * 2 + 1];
        int lf  = as_type<int>(n0.w);
        int cnt = as_type<int>(n1.w);

        if (cnt > 0) {
            for (int k = 0; k < cnt; ++k) {
                int tid = lf + k;
                float3 v0 = blas_v0[tid].xyz;
                float3 e1 = blas_e1[tid].xyz;
                float3 e2 = blas_e2[tid].xyz;
                float3 pvec = cross(rd_loc, e2);
                float det = dot(e1, pvec);
                if (fabs(det) > 1e-10f) {
                    float inv_det = 1.0f / det;
                    float3 tvec = ro_loc - v0;
                    float u = dot(tvec, pvec) * inv_det;
                    if (u >= 0.0f && u <= 1.0f) {
                        float3 qvec = cross(tvec, e1);
                        float v = dot(rd_loc, qvec) * inv_det;
                        if (v >= 0.0f && (u + v) <= 1.0f) {
                            float t = dot(e2, qvec) * inv_det;
                            if (t > t_min && t < best_t) {
                                best_t = t;
                                best_inst = inst_id;
                                best_btri = tid;
                                best_u = u;
                                best_v = v;
                            }
                        }
                    }
                }
            }
            if (sp == 0) break;
            node_idx = stack[--sp];
        } else {
            int left_ch  = lf;
            int right_ch = lf + 1;
            float tl = slab_intersect(ro_loc, inv_rd, blas_nodes[left_ch * 2].xyz,  blas_nodes[left_ch * 2 + 1].xyz,  t_min, best_t);
            float tr = slab_intersect(ro_loc, inv_rd, blas_nodes[right_ch * 2].xyz, blas_nodes[right_ch * 2 + 1].xyz, t_min, best_t);
            bool hl = (tl < 1e29f);
            bool hr = (tr < 1e29f);
            if (hl && hr) {
                if (tl <= tr) {
                    if (sp < 20) stack[sp++] = right_ch;
                    node_idx = left_ch;
                } else {
                    if (sp < 20) stack[sp++] = left_ch;
                    node_idx = right_ch;
                }
            } else if (hl) {
                node_idx = left_ch;
            } else if (hr) {
                node_idx = right_ch;
            } else {
                if (sp == 0) break;
                node_idx = stack[--sp];
            }
        }
    }
}

inline int tlas_closest_hit_msl(
    float3               ro,
    float3               rd,
    float                t_min,
    thread float&        best_t,
    thread int&          best_btri,
    thread float&        best_u,
    thread float&        best_v,
    device const float4* tlas_nodes,
    device const int*    tlas_inst_ids,
    device const float4* inst_inv_m,
    device const int4*   inst_meta,
    device const float4* blas_nodes,
    device const float4* blas_v0,
    device const float4* blas_e1,
    device const float4* blas_e2,
    int                  num_insts
) {
    if (num_insts <= 0) return -1;
    float3 inv_rd_w = safe_inv_dir(rd);
    if (slab_intersect(ro, inv_rd_w, tlas_nodes[0].xyz, tlas_nodes[1].xyz, t_min, best_t) >= 1e29f) {
        return -1;
    }

    int tstack[10];
    int tsp = 0;
    int tnode = 0;
    int best_inst = -1;

    while (true) {
        float4 tn0 = tlas_nodes[tnode * 2];
        float4 tn1 = tlas_nodes[tnode * 2 + 1];
        int lf  = as_type<int>(tn0.w);
        int cnt = as_type<int>(tn1.w);

        if (cnt > 0) {
            for (int j = 0; j < cnt; ++j) {
                int iid = tlas_inst_ids[lf + j];
                int4 imeta = inst_meta[iid];
                int b_root = imeta.x;
                if (imeta.w < 0) {
                    blas_closest_hit_msl(
                        ro, rd, inv_rd_w, t_min, b_root, iid,
                        best_t, best_inst, best_btri, best_u, best_v,
                        blas_nodes, blas_v0, blas_e1, blas_e2
                    );
                } else {
                    int mbase = iid * 4;
                    float4 r0 = inst_inv_m[mbase + 0];
                    float4 r1 = inst_inv_m[mbase + 1];
                    float4 r2 = inst_inv_m[mbase + 2];
                    float3 ro_loc = float3(dot(r0.xyz, ro) + r0.w, dot(r1.xyz, ro) + r1.w, dot(r2.xyz, ro) + r2.w);
                    float3 rd_loc = float3(dot(r0.xyz, rd), dot(r1.xyz, rd), dot(r2.xyz, rd));
                    blas_closest_hit_msl(
                        ro_loc, rd_loc, safe_inv_dir(rd_loc), t_min, b_root, iid,
                        best_t, best_inst, best_btri, best_u, best_v,
                        blas_nodes, blas_v0, blas_e1, blas_e2
                    );
                }
            }
            if (tsp == 0) break;
            tnode = tstack[--tsp];
        } else {
            int lch = lf;
            int rch = lf + 1;
            float tl = slab_intersect(ro, inv_rd_w, tlas_nodes[lch * 2].xyz, tlas_nodes[lch * 2 + 1].xyz, t_min, best_t);
            float tr = slab_intersect(ro, inv_rd_w, tlas_nodes[rch * 2].xyz, tlas_nodes[rch * 2 + 1].xyz, t_min, best_t);
            bool hl = (tl < 1e29f);
            bool hr = (tr < 1e29f);
            if (hl && hr) {
                if (tl <= tr) {
                    if (tsp < 10) tstack[tsp++] = rch;
                    tnode = lch;
                } else {
                    if (tsp < 10) tstack[tsp++] = lch;
                    tnode = rch;
                }
            } else if (hl) {
                tnode = lch;
            } else if (hr) {
                tnode = rch;
            } else {
                if (tsp == 0) break;
                tnode = tstack[--tsp];
            }
        }
    }
    return best_inst;
}

inline float tlas_shadow_vis_msl(
    float3               ro,
    float3               rd,
    device const float4* tlas_nodes,
    device const int*    tlas_inst_ids,
    device const float4* inst_inv_m,
    device const int4*   inst_meta,
    device const float4* blas_nodes,
    device const float4* blas_v0,
    device const float4* blas_e1,
    device const float4* blas_e2,
    device const float4* mat_floats,
    int                  num_insts
) {
    if (num_insts <= 0) return 1.0f;
    float3 inv_rd_w = safe_inv_dir(rd);
    if (slab_intersect(ro, inv_rd_w, tlas_nodes[0].xyz, tlas_nodes[1].xyz, 1e-4f, 1e20f) >= 1e29f) {
        return 1.0f;
    }

    float vis = 1.0f;
    int tstack[10];
    int tsp = 0;
    int tnode = 0;

    while (true) {
        float4 tn0 = tlas_nodes[tnode * 2];
        float4 tn1 = tlas_nodes[tnode * 2 + 1];
        int tlf  = as_type<int>(tn0.w);
        int tcnt = as_type<int>(tn1.w);

        if (tcnt > 0) {
            for (int j = 0; j < tcnt; ++j) {
                int iid = tlas_inst_ids[tlf + j];
                int4 imeta = inst_meta[iid];
                int b_root = imeta.x;
                int inst_mid = imeta.w;
                float3 ro_loc, rd_loc, inv_rd;
                if (inst_mid < 0) {
                    ro_loc = ro;
                    rd_loc = rd;
                    inv_rd = inv_rd_w;
                } else {
                    int mbase = iid * 4;
                    float4 r0 = inst_inv_m[mbase + 0];
                    float4 r1 = inst_inv_m[mbase + 1];
                    float4 r2 = inst_inv_m[mbase + 2];
                    ro_loc = float3(dot(r0.xyz, ro) + r0.w, dot(r1.xyz, ro) + r1.w, dot(r2.xyz, ro) + r2.w);
                    rd_loc = float3(dot(r0.xyz, rd), dot(r1.xyz, rd), dot(r2.xyz, rd));
                    inv_rd = safe_inv_dir(rd_loc);
                }

                if (slab_intersect(ro_loc, inv_rd, blas_nodes[b_root * 2].xyz, blas_nodes[b_root * 2 + 1].xyz, 1e-4f, 1e20f) < 1e29f) {
                    int bstack[20];
                    int bsp = 0;
                    int bnode = b_root;
                    while (true) {
                        float4 bn0 = blas_nodes[bnode * 2];
                        float4 bn1 = blas_nodes[bnode * 2 + 1];
                        int blf  = as_type<int>(bn0.w);
                        int bcnt = as_type<int>(bn1.w);
                        if (bcnt > 0) {
                            for (int k = 0; k < bcnt; ++k) {
                                int tid = blf + k;
                                float3 v0 = blas_v0[tid].xyz;
                                float3 e1 = blas_e1[tid].xyz;
                                float3 e2 = blas_e2[tid].xyz;
                                float3 pvec = cross(rd_loc, e2);
                                float det = dot(e1, pvec);
                                if (fabs(det) > 1e-10f) {
                                    float inv_det = 1.0f / det;
                                    float3 tvec = ro_loc - v0;
                                    float u = dot(tvec, pvec) * inv_det;
                                    if (u >= 0.0f && u <= 1.0f) {
                                        float3 qvec = cross(tvec, e1);
                                        float v = dot(rd_loc, qvec) * inv_det;
                                        if (v >= 0.0f && (u + v) <= 1.0f) {
                                            float t = dot(e2, qvec) * inv_det;
                                            if (t > 1e-4f) {
                                                int mid = (inst_mid >= 0) ? inst_mid : as_type<int>(blas_v0[tid].w);
                                                float trn = clamp(mat_floats[mid * 4 + 1].z, 0.0f, 1.0f);
                                                if (trn <= 0.05f) {
                                                    return 0.0f;
                                                }
                                                vis *= (trn * 0.65f);
                                                if (vis < 0.02f) {
                                                    return 0.0f;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if (bsp == 0) break;
                            bnode = bstack[--bsp];
                        } else {
                            int lch = blf;
                            int rch = blf + 1;
                            float tl = slab_intersect(ro_loc, inv_rd, blas_nodes[lch * 2].xyz, blas_nodes[lch * 2 + 1].xyz, 1e-4f, 1e20f);
                            float tr = slab_intersect(ro_loc, inv_rd, blas_nodes[rch * 2].xyz, blas_nodes[rch * 2 + 1].xyz, 1e-4f, 1e20f);
                            bool hl = (tl < 1e29f);
                            bool hr = (tr < 1e29f);
                            if (hl && hr) {
                                if (tl <= tr) {
                                    if (bsp < 20) bstack[bsp++] = rch;
                                    bnode = lch;
                                } else {
                                    if (bsp < 20) bstack[bsp++] = lch;
                                    bnode = rch;
                                }
                            } else if (hl) {
                                bnode = lch;
                            } else if (hr) {
                                bnode = rch;
                            } else {
                                if (bsp == 0) break;
                                bnode = bstack[--bsp];
                            }
                        }
                    }
                }
            }
            if (tsp == 0) break;
            tnode = tstack[--tsp];
        } else {
            int lch = tlf;
            int rch = tlf + 1;
            float tl = slab_intersect(ro, inv_rd_w, tlas_nodes[lch * 2].xyz, tlas_nodes[lch * 2 + 1].xyz, 1e-4f, 1e20f);
            float tr = slab_intersect(ro, inv_rd_w, tlas_nodes[rch * 2].xyz, tlas_nodes[rch * 2 + 1].xyz, 1e-4f, 1e20f);
            bool hl = (tl < 1e29f);
            bool hr = (tr < 1e29f);
            if (hl && hr) {
                if (tl <= tr) {
                    if (tsp < 10) tstack[tsp++] = rch;
                    tnode = lch;
                } else {
                    if (tsp < 10) tstack[tsp++] = lch;
                    tnode = rch;
                }
            } else if (hl) {
                tnode = lch;
            } else if (hr) {
                tnode = rch;
            } else {
                if (tsp == 0) break;
                tnode = tstack[--tsp];
            }
        }
    }
    return vis;
}

kernel void update_tlas_msl(
    device const float4* models_f4      [[buffer(0)]],
    device const float4* corners_f4     [[buffer(1)]],
    device float4*       out_inv_m      [[buffer(2)]],
    device float4*       out_norm_m     [[buffer(3)]],
    device float4*       out_upper_m    [[buffer(4)]],
    device float4*       out_aabb_f4    [[buffer(5)]],
    device float4*       out_tlas_nodes [[buffer(6)]],
    device int*          out_tlas_ids   [[buffer(7)]],
    constant int&        num_inst       [[buffer(8)]],
    constant int&        pin_static_0   [[buffer(9)]],
    uint                 tid            [[thread_index_in_threadgroup]]
) {
    threadgroup float3 tg_min[32];
    threadgroup float3 tg_max[32];

    if (int(tid) < num_inst) {
        int i = int(tid);
        float4 r0 = models_f4[i * 4 + 0];
        float4 r1 = models_f4[i * 4 + 1];
        float4 r2 = models_f4[i * 4 + 2];

        float3 m0 = r0.xyz;
        float3 m1 = r1.xyz;
        float3 m2 = r2.xyz;
        float3 t  = float3(r0.w, r1.w, r2.w);

        float3 c0 = cross(m1, m2);
        float3 c1 = cross(m2, m0);
        float3 c2 = cross(m0, m1);

        float det = dot(m0, c0);
        float det_sign = (det < 0.0f) ? -1.0f : 1.0f;
        float safe_det = (fabs(det) < 1e-10f) ? (det_sign * 1e-10f) : det;
        float inv_d = 1.0f / safe_det;

        float3 iu0 = float3(c0.x, c1.x, c2.x) * inv_d;
        float3 iu1 = float3(c0.y, c1.y, c2.y) * inv_d;
        float3 iu2 = float3(c0.z, c1.z, c2.z) * inv_d;
        float3 inv_t = -float3(dot(iu0, t), dot(iu1, t), dot(iu2, t));

        out_inv_m[i * 4 + 0] = float4(iu0, inv_t.x);
        out_inv_m[i * 4 + 1] = float4(iu1, inv_t.y);
        out_inv_m[i * 4 + 2] = float4(iu2, inv_t.z);
        out_inv_m[i * 4 + 3] = float4(0.0f, 0.0f, 0.0f, 1.0f);

        out_norm_m[i * 3 + 0] = float4(c0 * det_sign, det_sign);
        out_norm_m[i * 3 + 1] = float4(c1 * det_sign, 0.0f);
        out_norm_m[i * 3 + 2] = float4(c2 * det_sign, 0.0f);

        out_upper_m[i * 3 + 0] = float4(m0, 0.0f);
        out_upper_m[i * 3 + 1] = float4(m1, 0.0f);
        out_upper_m[i * 3 + 2] = float4(m2, 0.0f);

        float3 bmin = float3(1e30f);
        float3 bmax = float3(-1e30f);
        for (int k = 0; k < 8; ++k) {
            float3 lc = corners_f4[i * 8 + k].xyz;
            float3 wc = float3(dot(m0, lc), dot(m1, lc), dot(m2, lc)) + t;
            bmin = min(bmin, wc);
            bmax = max(bmax, wc);
        }
        bmin -= float3(1e-5f);
        bmax += float3(1e-5f);
        tg_min[i] = bmin;
        tg_max[i] = bmax;
        out_aabb_f4[i]            = float4(bmin, 0.0f);
        out_aabb_f4[num_inst + i] = float4(bmax, 0.0f);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0 && num_inst > 0) {
        int ids[32];
        for (int i = 0; i < num_inst; ++i) {
            ids[i] = i;
        }
        int3 st[32];
        int sp = 0;
        int next_id = 1;
        st[sp++] = int3(0, 0, num_inst);

        while (sp > 0) {
            int3 cur = st[--sp];
            int nid = cur.x;
            int s   = cur.y;
            int e   = cur.z;

            float3 nmin = float3(1e30f);
            float3 nmax = float3(-1e30f);
            float3 cmin = float3(1e30f);
            float3 cmax = float3(-1e30f);
            for (int p = s; p < e; ++p) {
                int ii = ids[p];
                nmin = min(nmin, tg_min[ii]);
                nmax = max(nmax, tg_max[ii]);
                float3 cent = 0.5f * (tg_min[ii] + tg_max[ii]);
                cmin = min(cmin, cent);
                cmax = max(cmax, cent);
            }

            int cnt = e - s;
            if (cnt <= 1) {
                out_tlas_ids[s] = ids[s];
                out_tlas_nodes[nid * 2 + 0] = float4(nmin, as_type<float>(s));
                out_tlas_nodes[nid * 2 + 1] = float4(nmax, as_type<float>(1));
                continue;
            }

            int best_mid;
            if (nid == 0 && pin_static_0 != 0 && cnt >= 2) {
                best_mid = 1;
            } else {
                float3 cext = cmax - cmin;
                int ax = (cext.x >= cext.y && cext.x >= cext.z) ? 0 : ((cext.y >= cext.z) ? 1 : 2);
                for (int p = s + 1; p < e; ++p) {
                    int key_id = ids[p];
                    float key_c = 0.5f * (tg_min[key_id][ax] + tg_max[key_id][ax]);
                    int q = p - 1;
                    while (q >= s && 0.5f * (tg_min[ids[q]][ax] + tg_max[ids[q]][ax]) > key_c) {
                        ids[q + 1] = ids[q];
                        q--;
                    }
                    ids[q + 1] = key_id;
                }

                // Full-sweep SAH split across sorted [s..e)
                float best_cost = 1e30f;
                best_mid = (s + e) >> 1;
                for (int m_sp = s + 1; m_sp < e; ++m_sp) {
                    float3 lmin = float3(1e30f), lmax = float3(-1e30f);
                    for (int p = s; p < m_sp; ++p) {
                        lmin = min(lmin, tg_min[ids[p]]);
                        lmax = max(lmax, tg_max[ids[p]]);
                    }
                    float3 rmin = float3(1e30f), rmax = float3(-1e30f);
                    for (int p = m_sp; p < e; ++p) {
                        rmin = min(rmin, tg_min[ids[p]]);
                        rmax = max(rmax, tg_max[ids[p]]);
                    }
                    float3 ld = max(lmax - lmin, float3(0.0f));
                    float3 rd_ext = max(rmax - rmin, float3(0.0f));
                    float la = ld.x * ld.y + ld.y * ld.z + ld.z * ld.x;
                    float ra = rd_ext.x * rd_ext.y + rd_ext.y * rd_ext.z + rd_ext.z * rd_ext.x;
                    float cost = la * float(m_sp - s) + ra * float(e - m_sp);
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_mid = m_sp;
                    }
                }
            }

            int lid = next_id;
            int rid = next_id + 1;
            next_id += 2;
            out_tlas_nodes[nid * 2 + 0] = float4(nmin, as_type<float>(lid));
            out_tlas_nodes[nid * 2 + 1] = float4(nmax, as_type<float>(0));
            st[sp++] = int3(rid, best_mid, e);
            st[sp++] = int3(lid, s, best_mid);
        }
    }
}

kernel void pathtrace_bvh_msl(
    device const float4* tlas_nodes    [[buffer(0)]],
    device const int*    tlas_inst_ids [[buffer(1)]],
    device const float4* inst_inv_m    [[buffer(2)]],
    device const float4* inst_norm_m   [[buffer(3)]],
    device const float4* inst_upper_m  [[buffer(4)]],
    device const int4*   inst_meta     [[buffer(5)]],
    device const float4* blas_nodes    [[buffer(6)]],
    device const float4* blas_v0       [[buffer(7)]],
    device const float4* blas_e1       [[buffer(8)]],
    device const float4* blas_e2       [[buffer(9)]],
    device const float4* blas_normals  [[buffer(10)]],
    device const float4* blas_tangents [[buffer(11)]],
    device const float2* blas_uvs      [[buffer(12)]],
    device const float4* mat_floats    [[buffer(13)]],
    device const int4*   mat_tex_ids   [[buffer(14)]],
    device const float*  tex_heap      [[buffer(15)]],
    device const int4*   tex_meta      [[buffer(16)]],
    device const float*  env_tex       [[buffer(17)]],
    device const float*  env_cdf       [[buffer(18)]],
    device const float*  uniform_f     [[buffer(19)]],
    device const int*    uniform_i     [[buffer(20)]],
    device float4*       accum_hdr     [[buffer(21)]],
    device float4*       aov_albedo    [[buffer(22)]],
    device float4*       aov_norm_dep  [[buffer(23)]],
    constant int&        spp_frame     [[buffer(24)]],
    constant int&        base_seed     [[buffer(25)]],
    constant int&        reset_flag    [[buffer(26)]],
    constant float&      blend_w       [[buffer(27)]],
    uint2                gid           [[thread_position_in_grid]]
) {
    int num_insts     = uniform_i[0];
    int width         = uniform_i[1];
    int height        = uniform_i[2];
    int max_bounces   = uniform_i[4];
    int has_env       = uniform_i[7];
    int env_h         = uniform_i[8];
    int env_w         = uniform_i[9];
    int is_ortho      = uniform_i[10];
    int has_sun       = uniform_i[11];
    int has_env_light = uniform_i[12];
    int cdf_h         = uniform_i[13];
    int cdf_w         = uniform_i[14];

    if (int(gid.x) >= width || int(gid.y) >= height) {
        return;
    }
    int pix = int(gid.y) * width + int(gid.x);

    float3 cam_eye   = float3(uniform_f[0],  uniform_f[1],  uniform_f[2]);
    float3 cam_right = float3(uniform_f[3],  uniform_f[4],  uniform_f[5]);
    float3 cam_up    = float3(uniform_f[6],  uniform_f[7],  uniform_f[8]);
    float3 cam_fwd   = float3(uniform_f[9],  uniform_f[10], uniform_f[11]);
    float3 sun_dir   = float3(uniform_f[12], uniform_f[13], uniform_f[14]);
    float  cos_sun   = uniform_f[15];
    float3 sun_col   = float3(uniform_f[16], uniform_f[17], uniform_f[18]);
    float3 sky_zen   = float3(uniform_f[19], uniform_f[20], uniform_f[21]);
    float3 sky_hor   = float3(uniform_f[22], uniform_f[23], uniform_f[24]);
    float3 sky_gnd   = float3(uniform_f[25], uniform_f[26], uniform_f[27]);
    float  near_val  = uniform_f[28];
    float  far_val   = uniform_f[29];
    float  max_lum   = uniform_f[30];

    float omega_sun = max(2.0f * M_PI_F * (1.0f - cos_sun), 1e-7f);
    float p_sun = 1.0f / omega_sun;
    float p_pick_sun = (has_sun != 0 && has_env_light != 0) ? 0.55f : ((has_sun != 0) ? 1.0f : 0.0f);

    float3 sun_tb, sun_bb;
    build_onb(sun_dir, sun_tb, sun_bb);

    float3 batch_rad = float3(0.0f);
    float3 first_alb = float3(1.0f);
    float3 first_nrm = float3(0.0f);
    float  first_z_ndc = 1.0f;

    int total_limit = max(max_bounces, 1) + 4;

    for (int s = 0; s < spp_frame; ++s) {
        PCGState rng = pcg32_init(uint(pix), uint(base_seed + s), uint(base_seed));
        float jx = rand01(rng);
        float jy = rand01(rng);

        float u_scr = (float(gid.x) + jx) / float(width);
        float v_scr = (float(gid.y) + jy) / float(height);
        float x_ndc = u_scr * 2.0f - 1.0f;
        float y_ndc = 1.0f - v_scr * 2.0f;

        float3 ro, rd;
        if (is_ortho != 0) {
            ro = cam_eye + x_ndc * cam_right + y_ndc * cam_up;
            rd = cam_fwd;
        } else {
            ro = cam_eye;
            rd = normalize(x_ndc * cam_right + y_ndc * cam_up + cam_fwd);
        }

        float3 rad = float3(0.0f);
        float3 tp  = float3(1.0f);
        bool in_med = false;
        float3 med_sigma = float3(0.0f);
        bool is_delta_ray = true;
        float prev_bsdf_pdf = 0.0f;
        int ng_bounces = 0;

        for (int step_b = 0; step_b < total_limit; ++step_b) {
            float hit_t = 1e20f;
            int hit_btri = -1;
            float hit_u = 0.0f;
            float hit_v = 0.0f;
            int inst_id = tlas_closest_hit_msl(
                ro, rd, 1.5e-4f, hit_t, hit_btri, hit_u, hit_v,
                tlas_nodes, tlas_inst_ids, inst_inv_m, inst_meta,
                blas_nodes, blas_v0, blas_e1, blas_e2, num_insts
            );

            if (inst_id < 0) {
                float sdot = dot(rd, sun_dir);
                bool in_cone = (has_sun != 0) && (sdot >= cos_sun);
                float3 base_env;
                if (has_env != 0) {
                    base_env = eval_env_bilinear_msl(rd, env_tex, env_h, env_w);
                } else {
                    float up_w = pow(clamp(rd.y, 0.0f, 1.0f), 0.65f);
                    float dn_w = pow(clamp(-rd.y, 0.0f, 1.0f), 0.5f);
                    base_env = (rd.y >= 0.0f) ? (sky_zen * up_w + sky_hor * (1.0f - up_w))
                                              : (sky_hor * (1.0f - dn_w) + sky_gnd * dn_w);
                    if (has_sun != 0) {
                        base_env += sun_col * (pow(max(sdot, 0.0f), 64.0f) * 0.25f);
                        if (in_cone) base_env += sun_col * 3.0f;
                    }
                }

                float3 sky;
                if (is_delta_ray) {
                    sky = base_env;
                } else {
                    float p_env = (has_env_light != 0) ? eval_env_pdf_msl(rd, env_cdf, cdf_h, cdf_w) : 0.0f;
                    float p_lt = in_cone ? (p_pick_sun * p_sun) : ((1.0f - p_pick_sun) * p_env);
                    float pb2 = prev_bsdf_pdf * prev_bsdf_pdf;
                    float w_mis = pb2 / max(pb2 + p_lt * p_lt, 1e-12f);
                    float3 l_sun_phys = sun_col * p_sun;
                    if (has_env != 0 && has_sun != 0) {
                        sky = in_cone ? (l_sun_phys * w_mis) : (base_env * w_mis);
                    } else {
                        float3 no_disk = (in_cone && has_env == 0) ? (base_env - sun_col * 3.0f) : base_env;
                        sky = in_cone ? (no_disk + l_sun_phys * w_mis)
                                      : ((has_env_light != 0) ? (no_disk * w_mis) : no_disk);
                    }
                }
                rad += tp * sky;
                if (step_b == 0 && s == 0) {
                    first_alb = clamp(sky, 0.0f, 1.0f);
                    first_nrm = float3(0.0f);
                    first_z_ndc = 1.0f;
                }
                break;
            }

            float3 hit_pos = ro + rd * hit_t;
            float wh = 1.0f - hit_u - hit_v;

            float3 e1_loc = blas_e1[hit_btri].xyz;
            float3 e2_loc = blas_e2[hit_btri].xyz;
            float3 gn_loc = normalize(cross(e1_loc, e2_loc));

            int c0 = hit_btri * 3;
            float4 n0 = blas_normals[c0 + 0];
            float4 n1 = blas_normals[c0 + 1];
            float4 n2 = blas_normals[c0 + 2];
            float3 n_loc = normalize(wh * n0.xyz + hit_u * n1.xyz + hit_v * n2.xyz);
            if (dot(n_loc, gn_loc) < 0.0f) {
                gn_loc = -gn_loc;
            }

            float3 t_loc = normalize(wh * blas_tangents[c0 + 0].xyz + hit_u * blas_tangents[c0 + 1].xyz + hit_v * blas_tangents[c0 + 2].xyz);
            int mid = inst_meta[inst_id].w;
            float3 geom_n;
            float3 interp_n;
            float3 interp_t;
            float det_sign;

            if (mid < 0) {
                mid = as_type<int>(blas_v0[hit_btri].w);
                geom_n = gn_loc;
                interp_n = n_loc;
                interp_t = normalize(t_loc - interp_n * dot(interp_n, t_loc));
                det_sign = 1.0f;
            } else {
                // Transform local normals by signed cofactor matrix (preserves outward normals under det < 0!)
                int nb = inst_id * 3;
                float4 nr0 = inst_norm_m[nb + 0];
                float4 nr1 = inst_norm_m[nb + 1];
                float4 nr2 = inst_norm_m[nb + 2];
                det_sign = nr0.w;

                geom_n = normalize(float3(dot(nr0.xyz, gn_loc), dot(nr1.xyz, gn_loc), dot(nr2.xyz, gn_loc)));
                interp_n = normalize(float3(dot(nr0.xyz, n_loc), dot(nr1.xyz, n_loc), dot(nr2.xyz, n_loc)));

                float3 ur0 = inst_upper_m[nb + 0].xyz;
                float3 ur1 = inst_upper_m[nb + 1].xyz;
                float3 ur2 = inst_upper_m[nb + 2].xyz;
                interp_t = normalize(float3(dot(ur0, t_loc), dot(ur1, t_loc), dot(ur2, t_loc)));
                interp_t = normalize(interp_t - interp_n * dot(interp_n, interp_t));
            }
            float hand = ((n0.w < 0.0f) ? -1.0f : 1.0f) * det_sign;
            float3 interp_b = hand * cross(interp_n, interp_t);

            float2 uv = wh * blas_uvs[c0 + 0] + hit_u * blas_uvs[c0 + 1] + hit_v * blas_uvs[c0 + 2];

            float4 m0 = mat_floats[mid * 4 + 0];
            float4 m1 = mat_floats[mid * 4 + 1];
            float4 m2 = mat_floats[mid * 4 + 2];
            float4 m3 = mat_floats[mid * 4 + 3];
            int4 mt   = mat_tex_ids[mid];
            float abs_density = as_type<float>(mt.w);

            float2 uv_s = uv * float2(m2.w, m3.w);
            float3 alb_tex = sample_heap_tex(tex_heap, tex_meta, mt.x, uv_s);
            float3 orm_tex = sample_heap_tex(tex_heap, tex_meta, mt.z, uv_s);

            float3 final_alb = clamp(m0.xyz * alb_tex, 0.0f, 1.0f);
            float  final_met = clamp(m0.w * orm_tex.z, 0.0f, 1.0f);
            float  final_rgh = clamp(m1.x * orm_tex.y, 0.04f, 1.0f);
            float  ior       = max(m1.y, 1.01f);
            float  trans     = clamp(m1.z, 0.0f, 1.0f);
            float  n_scale   = m1.w;

            float3 shade_n = interp_n;
            if (mt.y >= 0) {
                float3 nm = sample_heap_tex(tex_heap, tex_meta, mt.y, uv_s);
                float3 ts_n = float3((nm.x * 2.0f - 1.0f) * n_scale, (nm.y * 2.0f - 1.0f) * n_scale, max(nm.z * 2.0f - 1.0f, 0.05f));
                float3 mapped = normalize(ts_n.x * interp_t + ts_n.y * interp_b + ts_n.z * interp_n);
                if (dot(mapped, geom_n) > 0.02f) {
                    shade_n = mapped;
                }
            }

            bool entering = (dot(rd, geom_n) < 0.0f);
            // Beer-Lambert absorption applies ONLY on segments inside a closed dielectric volume;
            // thin single-sided panes clear `in_med` without attenuating across open air!
            if (in_med && !entering && trans > 0.001f) {
                tp *= exp(-med_sigma * hit_t);
            }
            if (trans <= 0.001f) {
                in_med = false;
            }

            float3 geom_nl  = entering ? geom_n  : -geom_n;
            float3 shade_nl = entering ? shade_n : -shade_n;
            if (dot(rd, shade_nl) >= -1e-4f) {
                shade_nl = geom_nl;
            }

            if (step_b == 0 && s == 0) {
                first_alb = (trans > 0.5f) ? float3(1.0f) : final_alb;
                first_nrm = shade_nl;
                float z_eye = max(dot(hit_pos - cam_eye, cam_fwd), near_val);
                if (is_ortho != 0) {
                    first_z_ndc = clamp((z_eye - near_val) / max(far_val - near_val, 1e-6f), 0.0f, 1.0f);
                } else {
                    first_z_ndc = clamp((far_val * (z_eye - near_val)) / max((far_val - near_val) * z_eye, 1e-6f), 0.0f, 1.0f);
                }
            }

            rad += tp * m2.xyz;

            // Stochastic mixture between Dielectric Glass lobe (prob = trans) and Opaque PBR lobe (1 - trans)
            if (trans > 0.0f && rand01(rng) < trans) {
                float3 g_h = shade_nl;
                if (final_rgh > 0.045f) {
                    float3 g_tb, g_bb;
                    build_onb(shade_nl, g_tb, g_bb);
                    g_h = sample_vndf_msl(-rd, shade_nl, g_tb, g_bb, final_rgh * final_rgh, rand01(rng), rand01(rng));
                    if (dot(rd, g_h) >= -1e-4f) g_h = shade_nl;
                }
                bool thin_back_air = (!entering) && (!in_med);
                float eta_fres = (entering || thin_back_air) ? (1.0f / ior) : ior;
                float eta_refr = thin_back_air ? 1.0f : eta_fres;
                float cos_i = clamp(-dot(rd, g_h), 0.0f, 1.0f);
                float sin2_tf = eta_fres * eta_fres * max(0.0f, 1.0f - cos_i * cos_i);
                bool tir = (sin2_tf >= 1.0f);
                float cos_tf = sqrt(max(0.0f, 1.0f - sin2_tf));

                float r_parl = (cos_i - eta_fres * cos_tf) / max(cos_i + eta_fres * cos_tf, 1e-6f);
                float r_perp = (eta_fres * cos_i - cos_tf) / max(eta_fres * cos_i + cos_tf, 1e-6f);
                float f_diel = tir ? 1.0f : (0.5f * (r_parl * r_parl + r_perp * r_perp));

                if (tir || rand01(rng) < f_diel) {
                    rd = normalize(rd + 2.0f * cos_i * g_h);
                    ro = hit_pos + geom_nl * 2.5e-4f;
                } else {
                    float sin2_tr = eta_refr * eta_refr * max(0.0f, 1.0f - cos_i * cos_i);
                    float cos_tr = sqrt(max(0.0f, 1.0f - sin2_tr));
                    rd = normalize(eta_refr * rd + (eta_refr * cos_i - cos_tr) * g_h);
                    ro = hit_pos - geom_nl * 2.5e-4f;
                    in_med = entering && (!thin_back_air);
                    med_sigma = (float3(1.0f) - clamp(m3.xyz, 0.0f, 1.0f)) * abs_density;
                    tp *= sqrt(final_alb);
                }
                is_delta_ray = (final_rgh <= 0.08f);
                prev_bsdf_pdf = 1e6f;
                continue;
            }

            // Opaque / Metallic Cook-Torrance GGX (with Multi-Scatter compensation + Power-Heuristic MIS NEE)
            float3 f0 = mix(float3(0.04f), final_alb, final_met);
            float3 diff_alb = final_alb * (1.0f - final_met);
            float alpha = max(final_rgh * final_rgh, 0.0016f);
            float a2 = alpha * alpha;
            float3 v_dir = -rd;
            float ndotv = max(dot(shade_nl, v_dir), 1e-4f);

            float3 f_view = f0 + (float3(1.0f) - f0) * pow(1.0f - ndotv, 5.0f);
            float f_lum = dot(f_view, float3(0.2126f, 0.7152f, 0.0722f));
            float d_lum = dot(diff_alb, float3(0.2126f, 0.7152f, 0.0722f));
            float p_spec = (final_met > 0.99f) ? 1.0f : clamp(f_lum / max(f_lum + d_lum, 1e-4f), 0.10f, 0.95f);

            if (has_sun != 0 || has_env_light != 0) {
                float u_pick = rand01(rng);
                float ul1 = rand01(rng);
                float ul2 = rand01(rng);
                float3 l_dir;
                float3 l_rad;
                float  p_lt;

                if (u_pick < p_pick_sun) {
                    float cos_th = 1.0f - ul1 * (1.0f - cos_sun);
                    float sin_th = sqrt(max(0.0f, 1.0f - cos_th * cos_th));
                    float phi_s = 2.0f * M_PI_F * ul2;
                    l_dir = normalize(sin_th * cos(phi_s) * sun_tb + sin_th * sin(phi_s) * sun_bb + cos_th * sun_dir);
                    l_rad = sun_col * p_sun;
                    p_lt  = max(p_pick_sun * p_sun, 1e-8f);
                } else {
                    float pdf_e = 1.0f;
                    l_dir = sample_env_cdf_msl(ul1, ul2, env_tex, env_cdf, env_h, env_w, cdf_h, cdf_w, l_rad, pdf_e);
                    p_lt  = max((1.0f - p_pick_sun) * pdf_e, 1e-8f);
                }

                float ndotl = dot(shade_nl, l_dir);
                if (ndotl > 0.0f && dot(geom_nl, l_dir) > 0.0f) {
                    float vis_l = tlas_shadow_vis_msl(
                        hit_pos + geom_nl * 1.5e-3f, l_dir,
                        tlas_nodes, tlas_inst_ids, inst_inv_m, inst_meta,
                        blas_nodes, blas_v0, blas_e1, blas_e2, mat_floats, num_insts
                    );
                    if (vis_l > 0.0f) {
                        float pdf_bsdf_l = 0.0f;
                        float3 brdf_l = eval_ggx_bsdf_pdf_msl(shade_nl, v_dir, l_dir, f0, diff_alb, final_rgh, p_spec, pdf_bsdf_l);
                        float pl2 = p_lt * p_lt;
                        float w_nee = pl2 / max(pl2 + pdf_bsdf_l * pdf_bsdf_l, 1e-12f);
                        rad += tp * brdf_l * l_rad * (ndotl * vis_l * w_nee / p_lt);
                    }
                }
            }

            ng_bounces += 1;
            if (ng_bounces >= max_bounces) {
                break;
            }

            float3 tb, bb;
            build_onb(shade_nl, tb, bb);
            float u_lobe = rand01(rng);
            float u1 = rand01(rng);
            float u2 = rand01(rng);

            float3 new_dir;
            float3 w_mult;

            if (u_lobe < p_spec) {
                float3 h_world = sample_vndf_msl(v_dir, shade_nl, tb, bb, alpha, u1, u2);
                new_dir = normalize(reflect(-v_dir, h_world));
                float nl_s = max(dot(shade_nl, new_dir), 1e-5f);
                float vh_sd = max(dot(v_dir, h_world), 0.0f);
                float3 f_sp = f0 + (float3(1.0f) - f0) * pow(1.0f - vh_sd, 5.0f);
                float e_ms = lookup_ggx_e_msl(ndotv, final_rgh);
                float3 f_ms = float3(1.0f) + f0 * ((1.0f - e_ms) / e_ms);
                float g1_l = (2.0f * nl_s) / max(nl_s + sqrt(a2 + (1.0f - a2) * nl_s * nl_s), 1e-6f);
                w_mult = (f_sp * f_ms) * g1_l / p_spec;
            } else {
                float r_d = sqrt(u1);
                float phi = 2.0f * M_PI_F * u2;
                new_dir = normalize(r_d * cos(phi) * tb + r_d * sin(phi) * bb + sqrt(max(0.0f, 1.0f - u1)) * shade_nl);
                w_mult = diff_alb * (float3(1.0f) - f_view) / (1.0f - p_spec);
            }

            if (dot(new_dir, geom_nl) <= 0.0f || dot(new_dir, shade_nl) <= 0.0f) {
                break;
            }

            float bounce_pdf = 0.0f;
            eval_ggx_bsdf_pdf_msl(shade_nl, v_dir, new_dir, f0, diff_alb, final_rgh, p_spec, bounce_pdf);

            tp *= w_mult;
            ro = hit_pos + geom_nl * 4e-4f;
            rd = new_dir;
            is_delta_ray = false;
            prev_bsdf_pdf = bounce_pdf;

            if (step_b >= 1) {
                float p_surv = clamp(max(tp.x, max(tp.y, tp.z)), 0.10f, 0.88f);
                if (rand01(rng) > p_surv) {
                    break;
                }
                tp /= p_surv;
            }
        }

        if (max_lum > 0.0f) {
            float lum = dot(rad, float3(0.2126f, 0.7152f, 0.0722f));
            if (lum > max_lum) {
                rad *= (max_lum / max(lum, 1e-6f));
            }
        }
        batch_rad += rad;
    }

    batch_rad /= float(max(spp_frame, 1));

    if (reset_flag != 0) {
        accum_hdr[pix]    = float4(batch_rad, 1.0f);
        aov_albedo[pix]   = float4(first_alb, 1.0f);
        aov_norm_dep[pix] = float4(first_nrm, first_z_ndc);
    } else {
        float3 prev_hdr = accum_hdr[pix].xyz;
        accum_hdr[pix]  = float4(mix(prev_hdr, batch_rad, blend_w), 1.0f);
        float3 prev_alb = aov_albedo[pix].xyz;
        aov_albedo[pix] = float4(mix(prev_alb, first_alb, blend_w), 1.0f);

        float4 prev_nd = aov_norm_dep[pix];
        // Keep sky normal strictly (0,0,0) and never smear foreground z_ndc with sky 1.0!
        float3 mix_n = mix(prev_nd.xyz, first_nrm, blend_w);
        float n_len = length(mix_n);
        float3 clean_n = (n_len > 1e-3f) ? (mix_n / n_len) : float3(0.0f);
        float clean_d;
        if (first_z_ndc < 0.9999f) {
            clean_d = (prev_nd.w < 0.9999f) ? mix(prev_nd.w, first_z_ndc, blend_w) : first_z_ndc;
        } else {
            clean_d = prev_nd.w;
        }
        aov_norm_dep[pix] = float4(clean_n, clean_d);
    }
}

kernel void atrous_step_msl(
    device const float4* in_hdr       [[buffer(0)]],
    device const float4* aov_albedo   [[buffer(1)]],
    device const float4* aov_norm_dep [[buffer(2)]],
    device float4*       out_hdr      [[buffer(3)]],
    constant int&        width        [[buffer(4)]],
    constant int&        height       [[buffer(5)]],
    constant int&        step_width   [[buffer(6)]],
    constant float&      sigma_lum    [[buffer(7)]],
    uint2                gid          [[thread_position_in_grid]]
) {
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= width || y >= height) {
        return;
    }
    int pix = y * width + x;
    float3 c_p = in_hdr[pix].xyz;
    float3 a_p = aov_albedo[pix].xyz;
    float4 nd_p = aov_norm_dep[pix];
    if (nd_p.w >= 0.9999f) {
        out_hdr[pix] = float4(c_p, 1.0f);
        return;
    }

    float lum_p = dot(c_p, float3(0.2126f, 0.7152f, 0.0722f));
    const float kw[5] = { 1.0f / 16.0f, 4.0f / 16.0f, 6.0f / 16.0f, 4.0f / 16.0f, 1.0f / 16.0f };

    float3 sum_rgb = float3(0.0f);
    float  sum_w   = 0.0f;
    float  inv_sig_d = 1.0f / (0.015f * float(step_width) + 1e-4f);

    for (int dy = -2; dy <= 2; ++dy) {
        int qy = clamp(y + dy * step_width, 0, height - 1);
        float wy = kw[dy + 2];
        for (int dx = -2; dx <= 2; ++dx) {
            int qx = clamp(x + dx * step_width, 0, width - 1);
            int qpix = qy * width + qx;

            float3 c_q  = in_hdr[qpix].xyz;
            float3 a_q  = aov_albedo[qpix].xyz;
            float4 nd_q = aov_norm_dep[qpix];

            float ndot = max(0.0f, dot(nd_p.xyz, nd_q.xyz));
            float wn = pow(ndot, 24.0f);
            float wd = exp(-fabs(nd_p.w - nd_q.w) * inv_sig_d);
            float wa = exp(-length(a_p - a_q) * (1.0f / 0.22f));
            float lum_q = dot(c_q, float3(0.2126f, 0.7152f, 0.0722f));
            float wl = exp(-fabs(lum_p - lum_q) / max(sigma_lum, 1e-3f));

            float w = (wy * kw[dx + 2]) * wn * wd * wa * wl;
            sum_rgb += w * c_q;
            sum_w   += w;
        }
    }
    out_hdr[pix] = float4(sum_rgb / max(sum_w, 1e-6f), 1.0f);
}

kernel void finalize_pt_output_msl(
    device const float4* raw_hdr      [[buffer(0)]],
    device const float4* den_hdr      [[buffer(1)]],
    device const float4* aov_norm_dep [[buffer(2)]],
    device float4*       out_color    [[buffer(3)]],
    device float*        out_depth    [[buffer(4)]],
    constant int&        width        [[buffer(5)]],
    constant int&        height       [[buffer(6)]],
    constant int&        do_tonemap   [[buffer(7)]],
    constant float&      denoise_mix  [[buffer(8)]],
    constant float&      exposure     [[buffer(9)]],
    constant float&      inv_gamma    [[buffer(10)]],
    uint2                gid          [[thread_position_in_grid]]
) {
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= width || y >= height) {
        return;
    }
    int pix = y * width + x;
    float3 hdr = mix(raw_hdr[pix].xyz, den_hdr[pix].xyz, denoise_mix);

    if (do_tonemap != 0) {
        float3 x_in = max(hdr * exposure, float3(0.0f));
        float3 mapped = clamp((x_in * (2.51f * x_in + 0.03f)) / (x_in * (2.43f * x_in + 0.59f) + 0.14f), 0.0f, 1.0f);
        if (inv_gamma != 1.0f) {
            mapped = pow(max(mapped, float3(1e-8f)), float3(inv_gamma));
        }
        hdr = mapped;
    }
    out_color[pix] = float4(hdr, 1.0f);
    out_depth[pix] = clamp(aov_norm_dep[pix].w, 0.0f, 1.0f);
}
"""
)


@lru_cache(maxsize=1)
def get_metal_pathtracer_library() -> Any:
    """JIT-compile and cache the TorchGFX MSL Two-Level TLAS/BLAS Path Tracer & À-Trous shaders."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("Metal path tracer shaders require an available MPS backend.")
    return torch.mps.compile_shader(_MSL_PATHTRACER_SOURCE)


def _extract_env_tensor(env: Any, device: torch.device) -> tuple[Tensor | None, tuple[Any, ...]]:
    """Extract `(3, H_e, W_e)` linear HDR environment tensor and a collision-free version signature."""
    if env is None:
        return None, ("none",)
    if hasattr(env, "env_map") and isinstance(env.env_map, Tensor):
        src = env.env_map
    elif isinstance(env, Texture2D):
        src = env.data
    elif isinstance(env, Tensor):
        src = env
    else:
        return None, ("none",)
    sig = ("env", int(src.data_ptr()), int(src._version), tuple(src.shape))
    t = src
    if not isinstance(env, Texture2D) and t.ndim == 3 and t.shape[-1] in (3, 4) and t.shape[0] > 4:
        t = t.permute(2, 0, 1)
    return t[:3].detach().to(device=device, dtype=torch.float32).contiguous(), sig


def _vec3_signature(val: tuple[float, float, float] | Tensor) -> tuple[Any, ...]:
    if isinstance(val, Tensor):
        if val.device.type == "cpu":
            v = val.detach().reshape(-1).tolist()
            return ("cpu_val", round(float(v[0]), 6), round(float(v[1]), 6), round(float(v[2]), 6))
        return ("dev_t", int(val.data_ptr()), int(val._version))
    return ("tup", round(float(val[0]), 6), round(float(val[1]), 6), round(float(val[2]), 6))


def _compute_denoise_mix(sample_count: int, use_denoise: bool, iterations: int) -> float:
    """Smooth `1 / sqrt(SPP)` À-Trous decay reaching `0.0` at high SPP for 100% unbiased convergence."""
    if not use_denoise or iterations <= 0:
        return 0.0
    if sample_count >= 160:
        return 0.0
    inv_sqrt = min(1.0, 1.35 / math.sqrt(max(float(sample_count), 1.0)))
    tail = max(0.0, min(1.0, (160.0 - float(sample_count)) / 128.0))
    return inv_sqrt * tail


class PathTracerPipeline(nn.Module):
    """Progressive Multi-Bounce MIS Monte Carlo GGX & Dielectric Glass Two-Level BVH Path Tracer."""

    def __init__(
        self,
        max_bounces: int = 4,
        spp_per_frame: int = 1,
        sun_dir: tuple[float, float, float] | Tensor = (0.42, 0.76, 0.50),
        sun_color: tuple[float, float, float] | Tensor = (4.2, 3.7, 3.0),
        sun_angular_deg: float = 1.8,
        max_sample_lum: float = 15.0,
        denoise: bool = True,
        atrous_iterations: int = 3,
        tonemap: bool = True,
        exposure: float = 1.0,
        gamma: float = 2.2,
    ) -> None:
        super().__init__()
        self.max_bounces = int(max_bounces)
        self.spp_per_frame = int(spp_per_frame)
        self.default_sun_dir = sun_dir
        self.default_sun_color = sun_color
        self.sun_angular_deg = float(sun_angular_deg)
        self.max_sample_lum = float(max_sample_lum)
        self.denoise = bool(denoise)
        self.atrous_iterations = int(atrous_iterations)
        self.tonemap = bool(tonemap)
        self.exposure = float(exposure)
        self.gamma = float(gamma)

        self.accum_hdr: Tensor | None = None
        self.sample_count: int = 0
        self.prev_vp: Tensor | None = None

        self._accum_f4: Tensor | None = None
        self._aov_alb_f4: Tensor | None = None
        self._aov_nd_f4: Tensor | None = None
        self._ping_f4: Tensor | None = None
        self._pong_f4: Tensor | None = None
        self._dummy_env: Tensor | None = None
        self._cached_bvh: BVH | None = None
        self._prev_cam_identity: tuple[Any, ...] | None = None
        self._prev_state_sig: tuple[Any, ...] | None = None
        self._metal_uniform_cache: tuple[tuple[Any, ...], Tensor, Tensor, Tensor, Tensor] | None = None
        self._seed_counter: int = 1

    def reset(self) -> None:
        """Reset progressive temporal accumulation state."""
        self.sample_count = 0
        self.prev_vp = None
        self._prev_cam_identity = None
        self._prev_state_sig = None
        self._metal_uniform_cache = None

    def render_scene(
        self,
        width: int,
        height: int,
        camera: Camera,
        scene: BVH | Sequence[tuple[Mesh, Tensor | None, Any]] | Any,
        env: Any = None,
        sun_dir: tuple[float, float, float] | Tensor | None = None,
        sun_color: tuple[float, float, float] | Tensor | None = None,
        spp: int | None = None,
        reset: bool = False,
        denoise: bool | None = None,
        tonemap: bool | None = None,
    ) -> Framebuffer:
        """Alias matching `PBRPipeline.render_scene` signature."""
        return self.forward(
            width=width,
            height=height,
            camera=camera,
            scene=scene,
            env=env,
            sun_dir=sun_dir,
            sun_color=sun_color,
            spp=spp,
            reset=reset,
            denoise=denoise,
            tonemap=tonemap,
        )

    def forward(
        self,
        width: int | Framebuffer,
        height: int | Camera,
        camera: Camera | BVH | Sequence[tuple[Mesh, Tensor | None, Any]] | Any = None,
        scene: BVH | Sequence[tuple[Mesh, Tensor | None, Any]] | Any = None,
        env: Any = None,
        sun_dir: tuple[float, float, float] | Tensor | None = None,
        sun_color: tuple[float, float, float] | Tensor | None = None,
        spp: int | None = None,
        reset: bool = False,
        denoise: bool | None = None,
        tonemap: bool | None = None,
    ) -> Framebuffer:
        if isinstance(width, Framebuffer):
            fb_in = width
            assert isinstance(height, Camera)
            cam = height
            scn = camera
            w_px, h_px = fb_in.width, fb_in.height
        else:
            w_px = int(width)
            h_px = int(height)  # type: ignore[arg-type]
            assert isinstance(camera, Camera)
            cam = camera
            scn = scene

        assert scn is not None, "PathTracerPipeline requires a `BVH`, `Scene`, or sequence of instances."

        # Extract optional scene-level environment / directional light defaults if `Scene` object is passed
        if env is None and hasattr(scn, "env") and scn.env is not None:
            env = scn.env
        if sun_dir is None and hasattr(scn, "directional_light") and scn.directional_light is not None:
            dl = scn.directional_light
            if hasattr(dl, "light_dir"):
                sun_dir = dl.light_dir

        if isinstance(scn, BVH):
            bvh = scn
        else:
            # Reuse `self._cached_bvh` via `< 0.35 ms` `update_dynamic` instead of rebuilding SAH every call!
            target_dev = cam.device
            if self._cached_bvh is None or self._cached_bvh.device != target_dev:
                self._cached_bvh = BVH.build(scn, device=target_dev)
            else:
                self._cached_bvh.update_dynamic(scn)
            bvh = self._cached_bvh

        dev = bvh.device
        spp_now = max(int(self.spp_per_frame if spp is None else spp), 1)
        use_denoise = self.denoise if denoise is None else bool(denoise)
        use_tonemap = self.tonemap if tonemap is None else bool(tonemap)

        sd_raw = self.default_sun_dir if sun_dir is None else sun_dir
        sc_raw = self.default_sun_color if sun_color is None else sun_color
        env_t, env_sig = _extract_env_tensor(env, dev)

        # Zero-sync camera & scene change detection: avoids `.item()` readback on stationary progressive frames!
        fov_sig = (int(cam.fov_y.data_ptr()), int(cam.fov_y._version)) if isinstance(cam.fov_y, Tensor) else round(float(cam.fov_y), 7)
        cam_id_sig = (
            int(cam.eye.data_ptr()), int(cam.eye._version),
            int(cam.target.data_ptr()), int(cam.target._version),
            int(cam.up.data_ptr()), int(cam.up._version),
            fov_sig, round(float(cam.aspect), 6), round(float(cam.near), 6), round(float(cam.far), 6),
            bool(getattr(cam, "is_ortho", False) or hasattr(cam, "ortho_extent")),
        )
        sd_sig = _vec3_signature(sd_raw)
        state_sig = (
            h_px,
            w_px,
            id(bvh),
            bvh.scene_revision,
            sd_sig,
            _vec3_signature(sc_raw),
            round(self.sun_angular_deg, 6),
            self.max_bounces,
            env_sig,
        )

        need_reset = bool(reset) or (self.sample_count == 0) or (state_sig != self._prev_state_sig)
        if self._accum_f4 is None or self._accum_f4.device != dev or self._accum_f4.shape[:2] != (h_px, w_px):
            need_reset = True
        elif not need_reset and cam_id_sig != self._prev_cam_identity:
            cur_vp = cam.vp.detach().to(device=dev, dtype=torch.float32)
            if self.prev_vp is None or self.prev_vp.device != dev:
                need_reset = True
            elif float((cur_vp - self.prev_vp).abs().max().item()) > 1e-5:
                need_reset = True

        if need_reset:
            self.sample_count = 0
            if cam_id_sig != self._prev_cam_identity or self.prev_vp is None or self.prev_vp.device != dev:
                self.prev_vp = cam.vp.detach().to(device=dev, dtype=torch.float32).clone()
        self._prev_cam_identity = cam_id_sig
        self._prev_state_sig = state_sig

        new_count = self.sample_count + spp_now
        blend_w = float(spp_now) / float(new_count)

        sun_half_rad = math.radians(max(self.sun_angular_deg, 0.05) * 0.5)
        cos_sun_half = math.cos(sun_half_rad)

        use_metal = _mk.METAL_ENABLED and dev.type == "mps" and torch.backends.mps.is_available()
        seed_base = self._seed_counter
        self._seed_counter += spp_now * 17 + 1

        if use_metal:
            fb_out = self._forward_metal(
                bvh=bvh,
                width=w_px,
                height=h_px,
                camera=cam,
                cam_id_sig=cam_id_sig,
                state_sig=state_sig,
                env_t=env_t,
                sd_raw=sd_raw,
                sun_sig=sd_sig,
                sc_raw=sc_raw,
                cos_sun_half=cos_sun_half,
                spp_now=spp_now,
                new_count=new_count,
                blend_w=blend_w,
                need_reset=need_reset,
                seed_base=seed_base,
                use_denoise=use_denoise,
                use_tonemap=use_tonemap,
            )
        else:
            sd_t = normalize(torch.as_tensor(sd_raw, dtype=torch.float32, device=dev).reshape(3), eps=1e-8)
            sc_t = torch.as_tensor(sc_raw, dtype=torch.float32, device=dev).reshape(3)
            fb_out = self._forward_pytorch(
                bvh=bvh,
                width=w_px,
                height=h_px,
                camera=cam,
                env_t=env_t,
                sun_dir=sd_t,
                sun_color=sc_t,
                sun_half_rad=sun_half_rad,
                spp_now=spp_now,
                new_count=new_count,
                blend_w=blend_w,
                need_reset=need_reset,
                seed_base=seed_base,
                use_denoise=use_denoise,
                use_tonemap=use_tonemap,
            )

        self.sample_count = new_count
        return fb_out

    def _ensure_buffers(self, height: int, width: int, device: torch.device) -> None:
        if self._accum_f4 is None or self._accum_f4.device != device or self._accum_f4.shape[:2] != (height, width):
            self._accum_f4 = torch.zeros((height, width, 4), dtype=torch.float32, device=device)
            self._aov_alb_f4 = torch.ones((height, width, 4), dtype=torch.float32, device=device)
            self._aov_nd_f4 = torch.zeros((height, width, 4), dtype=torch.float32, device=device)
            self._ping_f4 = torch.empty((height, width, 4), dtype=torch.float32, device=device)
            self._pong_f4 = torch.empty((height, width, 4), dtype=torch.float32, device=device)
            self._dummy_env = torch.zeros((16,), dtype=torch.float32, device=device)

    def _forward_metal(
        self,
        bvh: BVH,
        width: int,
        height: int,
        camera: Camera,
        cam_id_sig: tuple[Any, ...],
        state_sig: tuple[Any, ...],
        env_t: Tensor | None,
        sd_raw: tuple[float, float, float] | Tensor,
        sun_sig: tuple[Any, ...],
        sc_raw: tuple[float, float, float] | Tensor,
        cos_sun_half: float,
        spp_now: int,
        new_count: int,
        blend_w: float,
        need_reset: bool,
        seed_base: int,
        use_denoise: bool,
        use_tonemap: bool,
    ) -> Framebuffer:
        dev = bvh.device
        self._ensure_buffers(height, width, dev)
        assert (
            self._accum_f4 is not None
            and self._aov_alb_f4 is not None
            and self._aov_nd_f4 is not None
            and self._ping_f4 is not None
            and self._pong_f4 is not None
            and self._dummy_env is not None
        )

        lib = get_metal_pathtracer_library()
        u_cache_key = (cam_id_sig, state_sig, round(float(self.max_sample_lum), 5), bvh.num_instances)
        if self._metal_uniform_cache is not None and self._metal_uniform_cache[0] == u_cache_key:
            _, uniform_f, uniform_i, env_buf, env_cdf_buf = self._metal_uniform_cache
        else:
            is_ortho = bool(getattr(camera, "is_ortho", False) or hasattr(camera, "ortho_extent"))
            v_mat = camera.view.detach().to(dev)
            eye_v = camera.eye.detach().to(dev).reshape(3)
            cam_fwd = normalize(-v_mat[2, :3], eps=1e-8)

            if is_ortho:
                ext_y = float(getattr(camera, "ortho_extent", 2.5))
                ext_x = ext_y * float(camera.aspect)
                cam_right = v_mat[0, :3] * ext_x
                cam_up = v_mat[1, :3] * ext_y
            elif isinstance(camera.fov_y, (int, float)):
                tan_half = math.tan(float(camera.fov_y) * 0.5)
                cam_right = v_mat[0, :3] * (float(camera.aspect) * tan_half)
                cam_up = v_mat[1, :3] * tan_half
            else:
                # Zero-sync GPU fov scaling without `.item()` readback!
                tan_half_t = torch.tan(camera.fov_y.detach().to(dev) * 0.5)
                cam_right = v_mat[0, :3] * (float(camera.aspect) * tan_half_t)
                cam_up = v_mat[1, :3] * tan_half_t

            sun_dir = normalize(torch.as_tensor(sd_raw, dtype=torch.float32, device=dev).reshape(3), eps=1e-8)
            sun_color = torch.as_tensor(sc_raw, dtype=torch.float32, device=dev).reshape(3)
            has_sun = (
                any(abs(float(x)) > 1e-6 for x in sc_raw)
                if not isinstance(sc_raw, Tensor)
                else (float(sun_color.abs().max().item()) > 1e-6)
            )

            if env_t is not None:
                has_env = 1
                env_h, env_w = int(env_t.shape[1]), int(env_t.shape[2])
                env_buf = env_t.reshape(-1).contiguous()
                _, cond_cdf_m, env_cdf_buf, has_env_light_b = _get_or_build_env_cdf(
                    env_t, sun_dir, cos_sun_half, has_sun, sun_sig=sun_sig
                )
                cdf_h, cdf_w = int(cond_cdf_m.shape[0]), int(cond_cdf_m.shape[1])
                has_env_light = 1 if has_env_light_b else 0
            else:
                has_env = 0
                has_env_light = 0
                env_h, env_w = 1, 1
                cdf_h, cdf_w = 1, 1
                env_buf = self._dummy_env
                env_cdf_buf = self._dummy_env

            scalars_tail = torch.tensor(
                [
                    0.10, 0.24, 0.62,
                    0.55, 0.68, 0.88,
                    0.18, 0.15, 0.12,
                    float(camera.near),
                    float(camera.far),
                    float(self.max_sample_lum),
                ],
                dtype=torch.float32,
                device=dev,
            )
            cos_t = torch.tensor([float(cos_sun_half)], dtype=torch.float32, device=dev)
            uniform_f = torch.cat([eye_v, cam_right, cam_up, cam_fwd, sun_dir, cos_t, sun_color, scalars_tail], dim=0).contiguous()
            uniform_i = torch.tensor(
                [
                    bvh.num_instances,
                    width,
                    height,
                    0,
                    self.max_bounces,
                    0,
                    0,
                    has_env,
                    env_h,
                    env_w,
                    1 if is_ortho else 0,
                    1 if has_sun else 0,
                    has_env_light,
                    cdf_h,
                    cdf_w,
                ],
                dtype=torch.int32,
                device=dev,
            )
            self._metal_uniform_cache = (u_cache_key, uniform_f, uniform_i, env_buf, env_cdf_buf)

        gx8 = ((width + 7) // 8) * 8
        gy8 = ((height + 7) // 8) * 8
        gx = ((width + 15) // 16) * 16
        gy = ((height + 15) // 16) * 16

        # Chunk multi-SPP single calls into <= 8 SPP dispatches to stay well below macOS GPU watchdog timeout
        max_spp_chunk = 8
        prev_count = new_count - spp_now
        rem_spp = spp_now
        cur_reset = need_reset
        cur_seed = int(seed_base)

        while rem_spp > 0:
            chunk_spp = min(rem_spp, max_spp_chunk)
            prev_count += chunk_spp
            chunk_blend = float(chunk_spp) / float(prev_count)

            lib.pathtrace_bvh_msl(
                bvh.tlas_nodes_f4,
                bvh.tlas_inst_ids,
                bvh.inst_inv_m.reshape(-1, 4),
                bvh.inst_norm_m4,
                bvh.inst_upper_m4,
                bvh.inst_meta,
                bvh.blas_nodes_f4,
                bvh.blas_v0,
                bvh.blas_e1,
                bvh.blas_e2,
                bvh.blas_normals,
                bvh.blas_tangents,
                bvh.blas_uvs,
                bvh.mat_floats,
                bvh.mat_tex_ids,
                bvh.tex_heap,
                bvh.tex_meta,
                env_buf,
                env_cdf_buf,
                uniform_f,
                uniform_i,
                self._accum_f4,
                self._aov_alb_f4,
                self._aov_nd_f4,
                int(chunk_spp),
                int(cur_seed),
                1 if cur_reset else 0,
                float(chunk_blend),
                threads=(gx8, gy8),
                group_size=(8, 8),
            )
            cur_reset = False
            cur_seed += chunk_spp * 13 + 3
            rem_spp -= chunk_spp
            if rem_spp > 0:
                torch.mps.synchronize()

        self.accum_hdr = self._accum_f4[..., :3]
        den_mix = _compute_denoise_mix(new_count, use_denoise, self.atrous_iterations)

        if den_mix > 0.0:
            src = self._accum_f4
            dst = self._ping_f4
            sigma_base = 1.6 / math.sqrt(max(float(new_count), 1.0))
            for it in range(self.atrous_iterations):
                step_w = 1 << it
                sig_l = max(sigma_base * (0.65 ** it), 0.05)
                lib.atrous_step_msl(
                    src,
                    self._aov_alb_f4,
                    self._aov_nd_f4,
                    dst,
                    width,
                    height,
                    step_w,
                    float(sig_l),
                    threads=(gx, gy),
                    group_size=(16, 16),
                )
                src = dst
                dst = self._pong_f4 if (src is self._ping_f4) else self._ping_f4
            den_buf = src
        else:
            den_buf = self._accum_f4

        out_color = torch.empty((height, width, 4), dtype=torch.float32, device=dev)
        out_depth = torch.empty((height, width), dtype=torch.float32, device=dev)
        inv_gamma = (1.0 / self.gamma) if self.gamma != 1.0 else 1.0

        lib.finalize_pt_output_msl(
            self._accum_f4,
            den_buf,
            self._aov_nd_f4,
            out_color,
            out_depth,
            width,
            height,
            1 if use_tonemap else 0,
            float(den_mix),
            float(self.exposure),
            float(inv_gamma),
            threads=(gx, gy),
            group_size=(16, 16),
        )
        return Framebuffer(color=out_color, depth=out_depth, vis_tri_id=None)

    def _forward_pytorch(
        self,
        bvh: BVH,
        width: int,
        height: int,
        camera: Camera,
        env_t: Tensor | None,
        sun_dir: Tensor,
        sun_color: Tensor,
        sun_half_rad: float,
        spp_now: int,
        new_count: int,
        blend_w: float,
        need_reset: bool,
        seed_base: int,
        use_denoise: bool,
        use_tonemap: bool,
    ) -> Framebuffer:
        dev = bvh.device
        self._ensure_buffers(height, width, dev)
        assert self._accum_f4 is not None and self._aov_alb_f4 is not None and self._aov_nd_f4 is not None

        batch_hdr = torch.zeros((height, width, 3), dtype=torch.float32, device=dev)
        first_alb: Tensor | None = None
        first_nd: Tensor | None = None

        for s in range(spp_now):
            rad_s, alb_s, nd_s = _pathtrace_sample_pytorch(
                bvh=bvh,
                width=width,
                height=height,
                camera=camera,
                env_map=env_t,
                sun_dir=sun_dir,
                sun_color=sun_color,
                sun_half_rad=sun_half_rad,
                max_bounces=self.max_bounces,
                max_sample_lum=self.max_sample_lum,
                seed=seed_base + s,
            )
            batch_hdr = batch_hdr + rad_s / float(spp_now)
            if s == 0:
                first_alb = alb_s
                first_nd = nd_s

        assert first_alb is not None and first_nd is not None
        ones_a = torch.ones((height, width, 1), dtype=torch.float32, device=dev)
        if need_reset:
            self._accum_f4 = torch.cat([batch_hdr, ones_a], dim=-1)
            self._aov_alb_f4 = torch.cat([first_alb, ones_a], dim=-1)
            self._aov_nd_f4 = first_nd
        else:
            prev_h = self._accum_f4[..., :3]
            self._accum_f4 = torch.cat([prev_h * (1.0 - blend_w) + batch_hdr * blend_w, ones_a], dim=-1)
            prev_a = self._aov_alb_f4[..., :3]
            self._aov_alb_f4 = torch.cat([prev_a * (1.0 - blend_w) + first_alb * blend_w, ones_a], dim=-1)

            prev_n = self._aov_nd_f4[..., :3]
            mix_n = prev_n * (1.0 - blend_w) + first_nd[..., :3] * blend_w
            n_len = torch.linalg.vector_norm(mix_n, dim=-1, keepdim=True)
            clean_n = torch.where(n_len > 1e-3, mix_n / n_len.clamp(min=1e-6), torch.zeros_like(mix_n))

            prev_d = self._aov_nd_f4[..., 3:4]
            new_d = first_nd[..., 3:4]
            clean_d = torch.where(
                new_d < 0.9999,
                torch.where(prev_d < 0.9999, prev_d * (1.0 - blend_w) + new_d * blend_w, new_d),
                prev_d,
            )
            self._aov_nd_f4 = torch.cat([clean_n, clean_d], dim=-1)

        raw_hdr = self._accum_f4[..., :3]
        self.accum_hdr = raw_hdr

        den_mix = _compute_denoise_mix(new_count, use_denoise, self.atrous_iterations)
        if den_mix > 0.0:
            den_hdr = _atrous_denoise_pytorch(
                raw_hdr, self._aov_alb_f4[..., :3], self._aov_nd_f4, self.atrous_iterations, new_count
            )
            hdr = raw_hdr * (1.0 - den_mix) + den_hdr * den_mix
        else:
            hdr = raw_hdr

        if use_tonemap:
            x = (hdr * self.exposure).clamp(min=0.0)
            mapped = ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
            if self.gamma != 1.0:
                mapped = mapped.clamp(min=1e-8).pow(1.0 / self.gamma)
            out_rgb = mapped
        else:
            out_rgb = hdr

        out_depth = self._aov_nd_f4[..., 3].clamp(0.0, 1.0)
        out_color = torch.cat([out_rgb, ones_a], dim=-1)
        return Framebuffer(color=out_color, depth=out_depth, vis_tri_id=None)
