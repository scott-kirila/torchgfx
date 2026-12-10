"""Active-ray-compacted SDF sphere-tracing engine, CSG combinators, shadows, and AO."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import torch
from torch import Tensor

from .math3d import normalize


# ---------------------------------------------------------------------------
# Signed Distance Field (SDF) Primitives & CSG Combinators
# ---------------------------------------------------------------------------


def sd_sphere(p: Tensor, radius: float | Tensor = 1.0) -> Tensor:
    """Signed distance to a sphere of `radius` centered at origin."""
    return torch.linalg.vector_norm(p, dim=-1) - radius


def sd_box(p: Tensor, half_extents: tuple[float, float, float] | Tensor = (0.5, 0.5, 0.5)) -> Tensor:
    """Exact signed distance to an axis-aligned box with `half_extents`."""
    b = torch.as_tensor(half_extents, dtype=p.dtype, device=p.device)
    q = p.abs() - b
    outside = torch.linalg.vector_norm(q.clamp(min=0.0), dim=-1)
    inside = torch.maximum(q[..., 0], torch.maximum(q[..., 1], q[..., 2])).clamp(max=0.0)
    return outside + inside


def sd_torus(p: Tensor, major_r: float = 1.0, minor_r: float = 0.3) -> Tensor:
    """Signed distance to a horizontal XZ torus around the Y axis."""
    qx = torch.linalg.vector_norm(p[..., [0, 2]], dim=-1) - major_r
    q = torch.stack([qx, p[..., 1]], dim=-1)
    return torch.linalg.vector_norm(q, dim=-1) - minor_r


def sd_plane(p: Tensor, normal: tuple[float, float, float] = (0.0, 1.0, 0.0), offset: float = 0.0) -> Tensor:
    """Signed distance to plane dot(p, normal) + offset = 0."""
    n = normalize(torch.as_tensor(normal, dtype=p.dtype, device=p.device))
    return (p * n).sum(dim=-1) + offset


def sd_capsule(
    p: Tensor,
    a: tuple[float, float, float] | Tensor,
    b: tuple[float, float, float] | Tensor,
    radius: float = 0.2,
) -> Tensor:
    """Signed distance to a capsule segment from `a` to `b`."""
    at = torch.as_tensor(a, dtype=p.dtype, device=p.device)
    bt = torch.as_tensor(b, dtype=p.dtype, device=p.device)
    pa = p - at
    ba = bt - at
    h = ((pa * ba).sum(dim=-1) / (ba * ba).sum().clamp(min=1e-8)).clamp(0.0, 1.0)
    return torch.linalg.vector_norm(pa - h.unsqueeze(-1) * ba, dim=-1) - radius


def op_union(d1: Tensor, d2: Tensor) -> Tensor:
    return torch.minimum(d1, d2)


def op_subtract(d_base: Tensor, d_cut: Tensor) -> Tensor:
    """Subtract `d_cut` from `d_base`."""
    return torch.maximum(d_base, -d_cut)


def op_intersect(d1: Tensor, d2: Tensor) -> Tensor:
    return torch.maximum(d1, d2)


def op_smooth_union(d1: Tensor, d2: Tensor, k: float | Tensor = 0.35) -> Tensor:
    """Quadratic polynomial smooth minimum (metaball blending)."""
    h = (0.5 + 0.5 * (d2 - d1) / k).clamp(0.0, 1.0)
    return d2 * (1.0 - h) + d1 * h - k * h * (1.0 - h)


def op_twist_y(p: Tensor, strength: float | Tensor = 1.0) -> Tensor:
    """Domain-warp `p` by twisting around the Y axis proportionally to p.y."""
    angle = p[..., 1] * strength
    c, s = torch.cos(angle), torch.sin(angle)
    x = c * p[..., 0] - s * p[..., 2]
    z = s * p[..., 0] + c * p[..., 2]
    return torch.stack([x, p[..., 1], z], dim=-1)


# ---------------------------------------------------------------------------
# SDF Normals, Soft Shadows, Ambient Occlusion & Active-Compacted Raymarcher
# ---------------------------------------------------------------------------


def calc_sdf_normal(sdf_fn: Callable[[Tensor], Tensor], p: Tensor, eps: float = 1e-3) -> Tensor:
    """Compute surface normals via the 4-tap tetrahedron gradient formula (33% fewer taps than central diff)."""
    dev, dt = p.device, p.dtype
    k0 = torch.tensor([1.0, -1.0, -1.0], dtype=dt, device=dev)
    k1 = torch.tensor([-1.0, -1.0, 1.0], dtype=dt, device=dev)
    k2 = torch.tensor([-1.0, 1.0, -1.0], dtype=dt, device=dev)
    k3 = torch.tensor([1.0, 1.0, 1.0], dtype=dt, device=dev)
    grad = (
        k0 * sdf_fn(p + eps * k0).unsqueeze(-1)
        + k1 * sdf_fn(p + eps * k1).unsqueeze(-1)
        + k2 * sdf_fn(p + eps * k2).unsqueeze(-1)
        + k3 * sdf_fn(p + eps * k3).unsqueeze(-1)
    )
    return normalize(grad)


def calc_soft_shadow(
    sdf_fn: Callable[[Tensor], Tensor],
    ro: Tensor,
    rd: Tensor,
    mint: float = 0.03,
    maxt: float = 8.0,
    sharpness: float = 10.0,
    steps: int = 20,
) -> Tensor:
    """March towards a directional light to estimate soft penumbra shadow factor in [0, 1]."""
    res = torch.ones(ro.shape[:-1], dtype=ro.dtype, device=ro.device)
    t = torch.full_like(res, mint)
    for _ in range(steps):
        h = sdf_fn(ro + t.unsqueeze(-1) * rd)
        res = torch.minimum(res, (sharpness * h / t.clamp(min=1e-4)).clamp(0.0, 1.0))
        t = (t + h.clamp(0.02, 0.45)).clamp(max=maxt)
    return res.clamp(0.0, 1.0)


def calc_ao(sdf_fn: Callable[[Tensor], Tensor], p: Tensor, n: Tensor, steps: int = 5) -> Tensor:
    """Fast 5-tap SDF ambient occlusion in [0, 1] (1.0 = unoccluded)."""
    occ = torch.zeros(p.shape[:-1], dtype=p.dtype, device=p.device)
    weight = 1.0
    for i in range(steps):
        h = 0.02 + 0.11 * float(i) / max(steps - 1, 1)
        d = sdf_fn(p + h * n)
        occ = occ + (h - d).clamp(min=0.0) * weight
        weight *= 0.72
    return (1.0 - 2.5 * occ).clamp(0.0, 1.0)


@dataclass
class RayHitBatch:
    """Compact sphere-tracing output over an (H, W) or (N,) ray grid."""

    hit_mask: Tensor      # (H, W) bool
    t: Tensor             # (H, W) float32 ray distance
    hit_pos: Tensor       # (N_hit, 3) float32 world positions of hits
    hit_dirs: Tensor      # (N_hit, 3) float32 ray directions of hits
    hit_normals: Tensor   # (N_hit, 3) float32 surface normals at hits
    hit_indices: Tensor   # (N_hit,) int64 flat indices into (H * W)


def sphere_trace(
    sdf_fn: Callable[[Tensor], Tensor],
    ray_origins: Tensor,
    ray_dirs: Tensor,
    near: float = 0.1,
    max_dist: float = 30.0,
    max_steps: int = 72,
    hit_eps: float = 1.5e-3,
    differentiable: bool = False,
    compact_interval: int = 8,
) -> RayHitBatch:
    """Sphere-trace an SDF with batched active-ray compaction.

    Executes `compact_interval` pure async GPU march steps per compaction check to avoid
    per-iteration GPU->CPU pipeline synchronization stalls on Metal (MPS) and CUDA.
    """
    orig_shape = ray_origins.shape[:-1]
    dev = ray_origins.device
    ro = ray_origins.reshape(-1, 3)
    rd = ray_dirs.reshape(-1, 3)
    num_rays = ro.shape[0]

    t_all = torch.full((num_rays,), float(near), dtype=torch.float32, device=dev)
    hit_all = torch.zeros((num_rays,), dtype=torch.bool, device=dev)
    active_idx = torch.arange(num_rays, dtype=torch.int64, device=dev)

    with torch.no_grad():
        ro_det, rd_det = ro.detach(), rd.detach()
        step = 0
        while step < max_steps and active_idx.numel() > 0:
            sub_steps = min(compact_interval, max_steps - step)
            ro_act = ro_det[active_idx]
            rd_act = rd_det[active_idx]
            t_curr = t_all[active_idx]
            done_local = torch.zeros_like(t_curr, dtype=torch.bool)
            hit_local = torch.zeros_like(t_curr, dtype=torch.bool)

            for _ in range(sub_steps):
                pts = ro_act + t_curr.unsqueeze(-1) * rd_act
                d = sdf_fn(pts)
                newly_hit = (~done_local) & (d < hit_eps)
                hit_local = hit_local | newly_hit
                t_curr = torch.where(done_local | newly_hit, t_curr, t_curr + d)
                done_local = hit_local | (t_curr > max_dist)

            t_all[active_idx] = t_curr
            hit_all[active_idx] = hit_local
            active_idx = active_idx[~done_local]
            step += sub_steps

    hit_indices = torch.nonzero(hit_all, as_tuple=False).squeeze(-1)
    if hit_indices.numel() == 0:
        empty3 = torch.empty((0, 3), dtype=torch.float32, device=dev)
        return RayHitBatch(
            hit_mask=hit_all.reshape(*orig_shape),
            t=t_all.reshape(*orig_shape),
            hit_pos=empty3,
            hit_dirs=empty3,
            hit_normals=empty3,
            hit_indices=hit_indices,
        )

    hit_ro = ro[hit_indices]
    hit_rd = rd[hit_indices]
    t_hit = t_all[hit_indices]

    if differentiable:
        # Implicit-surface differentiation (1-step Newton projection at sdf(p) = 0)
        p_raw = hit_ro + t_hit.unsqueeze(-1) * hit_rd
        n_det = calc_sdf_normal(sdf_fn, p_raw.detach())
        denom = (n_det * hit_rd).sum(dim=-1)
        denom_safe = torch.where(denom.abs() < 1e-4, torch.full_like(denom, -1e-4), denom)
        t_hit = t_hit - sdf_fn(p_raw) / denom_safe
        t_all = t_all.scatter(0, hit_indices, t_hit)

    hit_pos = hit_ro + t_hit.unsqueeze(-1) * hit_rd
    hit_normals = calc_sdf_normal(sdf_fn, hit_pos)

    return RayHitBatch(
        hit_mask=hit_all.reshape(*orig_shape),
        t=t_all.reshape(*orig_shape),
        hit_pos=hit_pos,
        hit_dirs=hit_rd,
        hit_normals=hit_normals,
        hit_indices=hit_indices,
    )
