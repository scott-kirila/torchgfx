"""Differentiable 3D math, matrix transforms, and Camera utilities.

Conventions (WebGPU / Vulkan / Metal style):
- Right-handed world & view coordinates: +X right, +Y up, +Z out of screen (camera looks down -Z).
- Clip / NDC depth: zero-to-one [0.0, 1.0] where 0.0 is the near plane and 1.0 is the far plane.
- Screen coordinates: (0, 0) is top-left, (W, H) is bottom-right; pixel (px, py) center is (px + 0.5, py + 0.5).
- Front-facing triangles have counter-clockwise (CCW) winding in 3D / NDC.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence
import torch
from torch import Tensor


def _needs_grad(*vals: object) -> bool:
    """Return True when autograd is enabled and any input Tensor requires gradients."""
    return torch.is_grad_enabled() and any(isinstance(v, Tensor) and v.requires_grad for v in vals)


def _has_accel_tensor(*vals: object) -> bool:
    """Return True when any input is already an accelerator (MPS/CUDA) Tensor (avoiding CPU syncs)."""
    return any(isinstance(v, Tensor) and v.device.type != "cpu" for v in vals)


def _resolve_device(device: torch.device | str | None, *vals: object) -> torch.device | str | None:
    if device is not None:
        return device
    for v in vals:
        if isinstance(v, Tensor):
            return v.device
    return None


def _extract_scalar(v: Tensor | float | int) -> float:
    return float(v.item()) if isinstance(v, Tensor) else float(v)


def _extract_vec3(v: Tensor | Sequence[float]) -> tuple[float, float, float]:
    if isinstance(v, Tensor):
        flat = v.detach().reshape(-1)
        return float(flat[0].item()), float(flat[1].item()), float(flat[2].item())
    return float(v[0]), float(v[1]), float(v[2])


def normalize(v: Tensor, eps: float = 1e-8) -> Tensor:
    """Normalize vectors along their last dimension safely for autograd."""
    norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp(min=eps)
    return v / norm


def reflect(incident: Tensor, normal: Tensor) -> Tensor:
    """Reflect incident vector I around unit normal N: I - 2 * dot(I, N) * N."""
    dot = (incident * normal).sum(dim=-1, keepdim=True)
    return incident - 2.0 * dot * normal


def transform_homogeneous(points: Tensor, matrix: Tensor) -> Tensor:
    """Transform (..., 3) or (..., 4) points by a (4, 4) matrix, returning (..., 4) clip coords."""
    if points.shape[-1] == 3:
        ones = torch.ones_like(points[..., :1])
        pts4 = torch.cat([points, ones], dim=-1)
    else:
        pts4 = points
    return pts4 @ matrix.transpose(-1, -2)


def transform_points(points: Tensor, matrix: Tensor) -> Tensor:
    """Transform (..., 3) affine points by a (4, 4) matrix, returning (..., 3)."""
    pts4 = transform_homogeneous(points, matrix)
    w = pts4[..., 3:4]
    w_safe = torch.where(w.abs() < 1e-8, torch.ones_like(w), w)
    return pts4[..., :3] / w_safe


def cofactor_normal_matrix(model: Tensor) -> Tensor:
    """Compute singular-safe, reflection-accurate (..., 3, 3) normal matrix: det_sign * cofactor(M[:3, :3]).

    Unlike `torch.linalg.inv(M[:3, :3]).T`, this never crashes or falls back to CPU on singular
    scale matrices (`det == 0`), preserves full autograd, and multiplies by `sign(det)` (`-1` when
    `det < 0`, `+1` otherwise) so mirrored transforms (`scale((-1, 1, 1))`) keep outward normals.
    """
    m = model[..., :3, :3]
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]

    c00 = m11 * m22 - m12 * m21
    c01 = -(m10 * m22 - m12 * m20)
    c02 = m10 * m21 - m11 * m20

    c10 = -(m01 * m22 - m02 * m21)
    c11 = m00 * m22 - m02 * m20
    c12 = -(m00 * m21 - m01 * m20)

    c20 = m01 * m12 - m02 * m11
    c21 = -(m00 * m12 - m02 * m10)
    c22 = m00 * m11 - m01 * m10

    det = m00 * c00 + m01 * c01 + m02 * c02
    det_sign = torch.where(det < 0.0, -torch.ones_like(det), torch.ones_like(det))

    r0 = torch.stack([c00, c01, c02], dim=-1)
    r1 = torch.stack([c10, c11, c12], dim=-1)
    r2 = torch.stack([c20, c21, c22], dim=-1)
    cof = torch.stack([r0, r1, r2], dim=-2)
    return cof * det_sign.unsqueeze(-1).unsqueeze(-1)


def clip_triangles_homogeneous(
    clip_pos: Tensor,
    faces: Tensor,
    varyings: dict[str, Tensor] | None = None,
    w_eps: float = 1e-6,
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Differentiable Sutherland-Hodgman near-plane triangle clipper against `z_clip >= 0` (`w > w_eps`).

    Returns `(out_clip_pos, out_faces, out_varyings)`:
    - Zero-copy fast path when all referenced vertices already satisfy `z_clip >= 0` and `w > w_eps`.
    - Rejects triangles completely behind the near plane (`0` vertices inside).
    - Splits straddling `1-in` triangles into `1` CCW triangle and `2-in` triangles into `2` CCW
      triangles using exact homogeneous edge interpolation `t = z0 / (z0 - z1)`.
    """
    out_varyings: dict[str, Tensor] = dict(varyings) if varyings is not None else {}
    if faces.numel() == 0:
        return clip_pos, faces, out_varyings

    v_in = (clip_pos[:, 2] >= 0.0) & (clip_pos[:, 3] > w_eps)
    f_in = v_in[faces]
    in_count = f_in.sum(dim=-1)

    if bool((in_count == 3).all()):
        return clip_pos, faces, out_varyings

    mask_1 = in_count == 1
    mask_2 = in_count == 2
    has_1 = bool(mask_1.any())
    has_2 = bool(mask_2.any())

    if not has_1 and not has_2:
        kept_faces = faces[in_count == 3]
        return clip_pos, kept_faces, out_varyings

    z_all = clip_pos[:, 2]
    num_verts = int(clip_pos.shape[0])
    face_chunks: list[Tensor] = [faces[in_count == 3]]
    src0_chunks: list[Tensor] = []
    src1_chunks: list[Tensor] = []
    t_chunks: list[Tensor] = []
    next_vid = num_verts

    def _edge_t(i0: Tensor, i1: Tensor) -> Tensor:
        z0 = z_all[i0]
        z1 = z_all[i1]
        denom = z0 - z1
        safe_denom = torch.where(denom.abs() < 1e-12, torch.full_like(denom, 1e-12), denom)
        return (z0 / safe_denom).clamp(0.0, 1.0)

    if has_1:
        f1 = faces[mask_1]
        m1 = f_in[mask_1]
        idx0 = m1.to(torch.int64).argmax(dim=-1)
        a1 = f1.gather(1, idx0.unsqueeze(1)).squeeze(1)
        b1 = f1.gather(1, ((idx0 + 1) % 3).unsqueeze(1)).squeeze(1)
        c1 = f1.gather(1, ((idx0 + 2) % 3).unsqueeze(1)).squeeze(1)

        k1 = int(a1.shape[0])
        t_ab1 = _edge_t(a1, b1)
        t_ac1 = _edge_t(a1, c1)

        src0_chunks.extend([a1, a1])
        src1_chunks.extend([b1, c1])
        t_chunks.extend([t_ab1, t_ac1])

        dev_f = faces.device
        id_ab1 = torch.arange(next_vid, next_vid + k1, dtype=faces.dtype, device=dev_f)
        id_ac1 = torch.arange(next_vid + k1, next_vid + 2 * k1, dtype=faces.dtype, device=dev_f)
        next_vid += 2 * k1
        face_chunks.append(torch.stack([a1, id_ab1, id_ac1], dim=-1))

    if has_2:
        f2 = faces[mask_2]
        m2 = f_in[mask_2]
        out_idx = (~m2).to(torch.int64).argmax(dim=-1)
        a2 = f2.gather(1, ((out_idx + 1) % 3).unsqueeze(1)).squeeze(1)
        b2 = f2.gather(1, ((out_idx + 2) % 3).unsqueeze(1)).squeeze(1)
        c2 = f2.gather(1, out_idx.unsqueeze(1)).squeeze(1)

        k2 = int(a2.shape[0])
        t_bc2 = _edge_t(b2, c2)
        t_ac2 = _edge_t(a2, c2)

        src0_chunks.extend([b2, a2])
        src1_chunks.extend([c2, c2])
        t_chunks.extend([t_bc2, t_ac2])

        dev_f = faces.device
        id_bc2 = torch.arange(next_vid, next_vid + k2, dtype=faces.dtype, device=dev_f)
        id_ac2 = torch.arange(next_vid + k2, next_vid + 2 * k2, dtype=faces.dtype, device=dev_f)
        next_vid += 2 * k2
        face_chunks.append(torch.stack([a2, b2, id_bc2], dim=-1))
        face_chunks.append(torch.stack([a2, id_bc2, id_ac2], dim=-1))

    src0 = torch.cat(src0_chunks, dim=0)
    src1 = torch.cat(src1_chunks, dim=0)
    t_all = torch.cat(t_chunks, dim=0)

    p0 = clip_pos[src0]
    p1 = clip_pos[src1]
    new_clip = p0 + t_all.unsqueeze(-1) * (p1 - p0)
    z_new = new_clip[:, 2:3]
    z_clamped = z_new.clamp(min=0.0)
    z_safe = z_new + (z_clamped - z_new).detach() if z_new.requires_grad else z_clamped
    new_clip = torch.cat([new_clip[:, :2], z_safe, new_clip[:, 3:4]], dim=-1)

    out_clip = torch.cat([clip_pos, new_clip], dim=0)
    out_faces = torch.cat(face_chunks, dim=0)

    if varyings is not None:
        m_new = int(t_all.shape[0])
        for k, v_tensor in varyings.items():
            t_view = t_all.view(m_new, *([1] * (v_tensor.ndim - 1)))
            v0 = v_tensor[src0]
            v1 = v_tensor[src1]
            out_varyings[k] = torch.cat([v_tensor, v0 + t_view * (v1 - v0)], dim=0)

    if out_faces.numel() > 0:
        valid_w = (out_clip[out_faces, 3] > w_eps).all(dim=-1)
        if not bool(valid_w.all()):
            out_faces = out_faces[valid_w]

    return out_clip, out_faces, out_varyings


def transform_directions(dirs: Tensor, matrix: Tensor) -> Tensor:
    """Transform (..., 3) direction/normal vectors by the upper-left (3, 3) of a (4, 4) matrix."""
    return dirs @ matrix[..., :3, :3].transpose(-1, -2)


def translate(offset: Tensor | tuple[float, float, float], device: torch.device | str | None = None) -> Tensor:
    """Build a differentiable (4, 4) translation matrix."""
    if not _needs_grad(offset):
        dev = _resolve_device(device, offset)
        if not _has_accel_tensor(offset):
            tx, ty, tz = _extract_vec3(offset)
            return torch.tensor(
                [
                    [1.0, 0.0, 0.0, tx],
                    [0.0, 1.0, 0.0, ty],
                    [0.0, 0.0, 1.0, tz],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=torch.float32,
                device=dev,
            )
        t_acc = torch.as_tensor(offset, dtype=torch.float32, device=dev)
        mat = torch.eye(4, dtype=torch.float32, device=t_acc.device)
        mat[:3, 3] = t_acc[:3]
        return mat

    t = torch.as_tensor(offset, dtype=torch.float32, device=device)
    dev = t.device
    z = torch.zeros((), dtype=torch.float32, device=dev)
    o = torch.ones((), dtype=torch.float32, device=dev)
    r0 = torch.stack([o, z, z, t[0]])
    r1 = torch.stack([z, o, z, t[1]])
    r2 = torch.stack([z, z, o, t[2]])
    r3 = torch.stack([z, z, z, o])
    return torch.stack([r0, r1, r2, r3])


def scale(factors: Tensor | tuple[float, float, float] | float, device: torch.device | str | None = None) -> Tensor:
    """Build a differentiable (4, 4) scale matrix."""
    if not _needs_grad(factors):
        dev = _resolve_device(device, factors)
        if not _has_accel_tensor(factors):
            if isinstance(factors, (int, float)):
                sx = sy = sz = float(factors)
            elif isinstance(factors, Tensor) and factors.ndim == 0:
                sx = sy = sz = float(factors.item())
            else:
                sx, sy, sz = _extract_vec3(factors)  # type: ignore[arg-type]
            return torch.tensor(
                [
                    [sx, 0.0, 0.0, 0.0],
                    [0.0, sy, 0.0, 0.0],
                    [0.0, 0.0, sz, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=torch.float32,
                device=dev,
            )
        s_acc = torch.as_tensor(factors, dtype=torch.float32, device=dev)
        if s_acc.ndim == 0:
            s_acc = s_acc.expand(3)
        mat = torch.eye(4, dtype=torch.float32, device=s_acc.device)
        mat.diagonal()[:3].copy_(s_acc[:3])
        return mat

    if isinstance(factors, (int, float)):
        factors = (float(factors), float(factors), float(factors))
    s = torch.as_tensor(factors, dtype=torch.float32, device=device)
    if s.ndim == 0:
        s = s.expand(3)
    dev = s.device
    z = torch.zeros((), dtype=torch.float32, device=dev)
    o = torch.ones((), dtype=torch.float32, device=dev)
    r0 = torch.stack([s[0], z, z, z])
    r1 = torch.stack([z, s[1], z, z])
    r2 = torch.stack([z, z, s[2], z])
    r3 = torch.stack([z, z, z, o])
    return torch.stack([r0, r1, r2, r3])


def rotate_axis_angle(
    axis: Tensor | tuple[float, float, float],
    angle_rad: Tensor | float,
    device: torch.device | str | None = None,
) -> Tensor:
    """Build a differentiable (4, 4) rotation matrix via Rodrigues' formula."""
    if not _needs_grad(axis, angle_rad) and not _has_accel_tensor(axis, angle_rad):
        dev = _resolve_device(device, axis, angle_rad)
        ax_x, ax_y, ax_z = _extract_vec3(axis)
        norm = max(math.sqrt(ax_x * ax_x + ax_y * ax_y + ax_z * ax_z), 1e-8)
        ux, uy, uz = ax_x / norm, ax_y / norm, ax_z / norm
        ang_f = _extract_scalar(angle_rad)
        c = math.cos(ang_f)
        s = math.sin(ang_f)
        omc = 1.0 - c
        return torch.tensor(
            [
                [c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s, 0.0],
                [uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s, 0.0],
                [uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
            device=dev,
        )

    ax = torch.as_tensor(axis, dtype=torch.float32, device=device)
    dev = ax.device
    ang = torch.as_tensor(angle_rad, dtype=torch.float32, device=dev)
    u = normalize(ax)
    ux, uy, uz = u[0], u[1], u[2]
    c = torch.cos(ang)
    s = torch.sin(ang)
    omc = 1.0 - c
    z = torch.zeros((), dtype=torch.float32, device=dev)
    o = torch.ones((), dtype=torch.float32, device=dev)

    r0 = torch.stack([c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s, z])
    r1 = torch.stack([uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s, z])
    r2 = torch.stack([uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc, z])
    r3 = torch.stack([z, z, z, o])
    return torch.stack([r0, r1, r2, r3])


def euler_to_matrix(
    angles_xyz: Tensor | tuple[float, float, float],
    device: torch.device | str | None = None,
) -> Tensor:
    """Build a differentiable (4, 4) rotation matrix from XYZ Euler angles (radians)."""
    if not _needs_grad(angles_xyz) and not _has_accel_tensor(angles_xyz):
        dev = _resolve_device(device, angles_xyz)
        ax, ay, az = _extract_vec3(angles_xyz)
        cx, sx = math.cos(ax), math.sin(ax)
        cy, sy = math.cos(ay), math.sin(ay)
        cz, sz = math.cos(az), math.sin(az)
        return torch.tensor(
            [
                [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx, 0.0],
                [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx, 0.0],
                [-sy, cy * sx, cy * cx, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
            device=dev,
        )

    ang = torch.as_tensor(angles_xyz, dtype=torch.float32, device=device)
    dev = ang.device
    rx = rotate_axis_angle((1.0, 0.0, 0.0), ang[0], device=dev)
    ry = rotate_axis_angle((0.0, 1.0, 0.0), ang[1], device=dev)
    rz = rotate_axis_angle((0.0, 0.0, 1.0), ang[2], device=dev)
    return rz @ ry @ rx


def look_at(
    eye: Tensor | tuple[float, float, float],
    target: Tensor | tuple[float, float, float] = (0.0, 0.0, 0.0),
    up: Tensor | tuple[float, float, float] = (0.0, 1.0, 0.0),
    device: torch.device | str | None = None,
) -> Tensor:
    """Build a differentiable right-handed (4, 4) view matrix."""
    if not _needs_grad(eye, target, up) and not _has_accel_tensor(eye, target, up):
        dev = _resolve_device(device, eye, target, up)
        ex, ey, ez = _extract_vec3(eye)
        tgx, tgy, tgz = _extract_vec3(target)
        upx, upy, upz = _extract_vec3(up)

        fx, fy, fz = tgx - ex, tgy - ey, tgz - ez
        fn = max(math.sqrt(fx * fx + fy * fy + fz * fz), 1e-8)
        fx, fy, fz = fx / fn, fy / fn, fz / fn
        zx, zy, zz = -fx, -fy, -fz

        un = max(math.sqrt(upx * upx + upy * upy + upz * upz), 1e-8)
        unx, uny, unz = upx / un, upy / un, upz / un
        if abs(fx * unx + fy * uny + fz * unz) > 0.999:
            if abs(fy) > 0.9:
                upx, upy, upz = 0.0, 0.0, (-1.0 if fy < 0.0 else 1.0)
            else:
                upx, upy, upz = 0.0, 1.0, 0.0
        else:
            upx, upy, upz = unx, uny, unz

        cx = fy * upz - fz * upy
        cy = fz * upx - fx * upz
        cz = fx * upy - fy * upx
        cn = max(math.sqrt(cx * cx + cy * cy + cz * cz), 1e-8)
        xx, xy, xz = cx / cn, cy / cn, cz / cn

        yx = zy * xz - zz * xy
        yy = zz * xx - zx * xz
        yz = zx * xy - zy * xx

        tx = -(xx * ex + xy * ey + xz * ez)
        ty = -(yx * ex + yy * ey + yz * ez)
        tz = -(zx * ex + zy * ey + zz * ez)

        return torch.tensor(
            [
                [xx, xy, xz, tx],
                [yx, yy, yz, ty],
                [zx, zy, zz, tz],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
            device=dev,
        )

    eye_t = torch.as_tensor(eye, dtype=torch.float32, device=device)
    dev = eye_t.device
    target_t = torch.as_tensor(target, dtype=torch.float32, device=dev)
    up_t = torch.as_tensor(up, dtype=torch.float32, device=dev)

    forward = normalize(target_t - eye_t)
    up_norm = normalize(up_t)
    collinear = torch.abs(torch.dot(forward, up_norm)) > 0.999
    alt_z = torch.where(
        forward[1] < 0.0,
        torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=dev),
        torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=dev),
    )
    alt_y = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev)
    alt_up = torch.where(torch.abs(forward[1]) > 0.9, alt_z, alt_y)
    safe_up = torch.where(collinear, alt_up, up_norm)

    z_axis = -forward
    x_axis = normalize(torch.linalg.cross(forward, safe_up))
    y_axis = torch.linalg.cross(z_axis, x_axis)

    tx = -torch.dot(x_axis, eye_t)
    ty = -torch.dot(y_axis, eye_t)
    tz = -torch.dot(z_axis, eye_t)

    z = torch.zeros((), dtype=torch.float32, device=dev)
    o = torch.ones((), dtype=torch.float32, device=dev)

    r0 = torch.cat([x_axis, tx.unsqueeze(0)])
    r1 = torch.cat([y_axis, ty.unsqueeze(0)])
    r2 = torch.cat([z_axis, tz.unsqueeze(0)])
    r3 = torch.stack([z, z, z, o])
    return torch.stack([r0, r1, r2, r3])


def perspective(
    fov_y_rad: Tensor | float,
    aspect: float,
    near: float = 0.1,
    far: float = 100.0,
    device: torch.device | str | None = None,
) -> Tensor:
    """Build a differentiable right-handed perspective projection matrix with [0, 1] NDC depth."""
    if not _needs_grad(fov_y_rad, aspect, near, far) and not _has_accel_tensor(fov_y_rad, aspect, near, far):
        dev = _resolve_device(device, fov_y_rad, aspect, near, far)
        fov_f = _extract_scalar(fov_y_rad)
        asp_f = _extract_scalar(aspect)
        n_f = _extract_scalar(near)
        fa_f = _extract_scalar(far)
        f = 1.0 / math.tan(fov_f * 0.5)
        inv_nf = 1.0 / (n_f - fa_f)
        return torch.tensor(
            [
                [f / asp_f, 0.0, 0.0, 0.0],
                [0.0, f, 0.0, 0.0],
                [0.0, 0.0, fa_f * inv_nf, (n_f * fa_f) * inv_nf],
                [0.0, 0.0, -1.0, 0.0],
            ],
            dtype=torch.float32,
            device=dev,
        )

    fov = torch.as_tensor(fov_y_rad, dtype=torch.float32, device=device)
    dev = fov.device
    f = 1.0 / torch.tan(fov * 0.5)
    asp = torch.as_tensor(aspect, dtype=torch.float32, device=dev)
    n = torch.as_tensor(near, dtype=torch.float32, device=dev)
    fa = torch.as_tensor(far, dtype=torch.float32, device=dev)

    z = torch.zeros((), dtype=torch.float32, device=dev)
    neg_o = torch.tensor(-1.0, dtype=torch.float32, device=dev)

    r0 = torch.stack([f / asp, z, z, z])
    r1 = torch.stack([z, f, z, z])
    r2 = torch.stack([z, z, fa / (n - fa), (n * fa) / (n - fa)])
    r3 = torch.stack([z, z, neg_o, z])
    return torch.stack([r0, r1, r2, r3])


@dataclass
class Camera:
    """Unified camera shared across RasterPipeline and RayPipeline for exact depth alignment."""

    eye: Tensor
    target: Tensor
    up: Tensor
    fov_y: float = math.radians(50.0)
    aspect: float = 1.0
    near: float = 0.1
    far: float = 50.0

    @classmethod
    def create(
        cls,
        eye: tuple[float, float, float] | Tensor = (0.0, 1.5, 4.0),
        target: tuple[float, float, float] | Tensor = (0.0, 0.0, 0.0),
        up: tuple[float, float, float] | Tensor = (0.0, 1.0, 0.0),
        fov_deg: float = 50.0,
        aspect: float = 4.0 / 3.0,
        near: float = 0.1,
        far: float = 50.0,
        device: torch.device | str | None = None,
    ) -> Camera:
        can_cache_tuples = not _needs_grad(eye, target, up) and not _has_accel_tensor(eye, target, up)
        cached_xyz = (_extract_vec3(eye), _extract_vec3(target), _extract_vec3(up)) if can_cache_tuples else None

        eye_t = eye if isinstance(eye, Tensor) else torch.tensor(eye, dtype=torch.float32, device=device)
        dev = eye_t.device
        target_t = target if isinstance(target, Tensor) else torch.tensor(target, dtype=torch.float32, device=dev)
        up_t = up if isinstance(up, Tensor) else torch.tensor(up, dtype=torch.float32, device=dev)
        cam = cls(
            eye=eye_t,
            target=target_t,
            up=up_t,
            fov_y=math.radians(fov_deg),
            aspect=aspect,
            near=near,
            far=far,
        )
        if cached_xyz is not None:
            exyz, txyz, uxyz = cached_xyz
            cam._tuple_cache = (  # type: ignore[attr-defined]
                eye_t,
                eye_t._version,
                exyz,
                target_t,
                target_t._version,
                txyz,
                up_t,
                up_t._version,
                uxyz,
            )
        return cam

    @property
    def device(self) -> torch.device:
        return self.eye.device

    @property
    def is_ortho(self) -> bool:
        return hasattr(self, "ortho_extent")

    @property
    def view(self) -> Tensor:
        tc = getattr(self, "_tuple_cache", None)
        if tc is not None:
            et, ev, exyz, tt, tv, txyz, ut, uv, uxyz = tc
            if (
                self.eye is et
                and not et.requires_grad
                and et._version == ev
                and self.target is tt
                and not tt.requires_grad
                and tt._version == tv
                and self.up is ut
                and not ut.requires_grad
                and ut._version == uv
            ):
                return look_at(exyz, txyz, uxyz, device=self.device)
        return look_at(self.eye, self.target, self.up, device=self.device)

    @property
    def proj(self) -> Tensor:
        return perspective(self.fov_y, self.aspect, self.near, self.far, device=self.device)

    @staticmethod
    def _field_matches(curr: object, ref: object, ver: int | None) -> bool:
        if isinstance(curr, Tensor):
            return curr is ref and not curr.requires_grad and curr._version == ver
        return type(curr) is type(ref) and curr == ref

    @staticmethod
    def _field_ver(val: object) -> int | None:
        return val._version if isinstance(val, Tensor) else None

    @property
    def vp(self) -> Tensor:
        fields = (self.eye, self.target, self.up, self.fov_y, self.aspect, self.near, self.far)
        if type(self) is Camera and not _needs_grad(*fields):
            cached = getattr(self, "_vp_cache", None)
            if cached is not None:
                refs, vers, cached_dev, cached_vp = cached
                if cached_dev == self.device and all(
                    self._field_matches(c, r, v) for c, r, v in zip(fields, refs, vers)
                ):
                    return cached_vp
            vp_mat = self.proj @ self.view
            vers_now = tuple(self._field_ver(f) for f in fields)
            # Hold strong references to current tensor fields so CPython GC cannot reuse
            # their object addresses while cached, and track _version for in-place mutations.
            self._vp_cache = (fields, vers_now, self.device, vp_mat)  # type: ignore[attr-defined]
            return vp_mat
        return self.proj @ self.view

    def mvp(self, model: Tensor | None = None) -> Tensor:
        if model is None:
            return self.vp
        return self.vp @ model

    def generate_rays(self, height: int, width: int) -> tuple[Tensor, Tensor, Tensor]:
        """Generate world-space pinhole rays (origins, dirs, screen_uv) matching raster pixel centers.

        Returns:
            ray_origins: (H, W, 3)
            ray_dirs: (H, W, 3) unit vectors
            screen_uv: (H, W, 2) in [0, 1]
        """
        dev = self.device
        py = torch.arange(height, dtype=torch.float32, device=dev) + 0.5
        px = torch.arange(width, dtype=torch.float32, device=dev) + 0.5
        gy, gx = torch.meshgrid(py, px, indexing="ij")

        u = gx / float(width)
        v = gy / float(height)
        x_ndc = u * 2.0 - 1.0
        y_ndc = 1.0 - v * 2.0

        if isinstance(self.fov_y, (int, float)):
            tan_half: float | Tensor = math.tan(float(self.fov_y) * 0.5)
        else:
            fov_t = torch.as_tensor(self.fov_y, dtype=torch.float32, device=dev)
            tan_half = torch.tan(fov_t * 0.5)
        vx = x_ndc * self.aspect * tan_half
        vy = y_ndc * tan_half
        vz = -torch.ones_like(vx)
        dir_view = normalize(torch.stack([vx, vy, vz], dim=-1))

        # View matrix upper-left 3x3 maps world -> view; its transpose maps view -> world
        v_mat = self.view
        rot_world_from_view = v_mat[:3, :3].transpose(0, 1)
        ray_dirs = normalize(dir_view @ rot_world_from_view.transpose(0, 1))
        ray_origins = self.eye.view(1, 1, 3).expand(height, width, 3)
        screen_uv = torch.stack([u, v], dim=-1)
        return ray_origins, ray_dirs, screen_uv

    def world_to_ndc_depth(self, world_points: Tensor) -> Tensor:
        """Project (..., 3) world hit points to [0, 1] NDC depth matching RasterPipeline."""
        clip = transform_homogeneous(world_points, self.vp)
        w = clip[..., 3].clamp(min=1e-7)
        return clip[..., 2] / w

    def linearize_depth(self, ndc_depth: Tensor) -> Tensor:
        """Map `[0, 1]` NDC depth back to linear eye-space distance in `[near, far]`."""
        d_clamped = ndc_depth.clamp(0.0, 1.0)
        d = ndc_depth + (d_clamped - ndc_depth).detach() if ndc_depth.requires_grad else d_clamped
        if self.is_ortho:
            return self.near + d * (self.far - self.near)
        denom = (self.far - d * (self.far - self.near)).clamp(min=1e-6)
        return (self.near * self.far) / denom
