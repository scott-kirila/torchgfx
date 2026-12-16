"""PyTorch-native 3D Gaussian Splatting resource, tile-binned EWA compositor, and trainer.

Integrates seamlessly with TorchGFX's unified `Camera` / `OrthographicCamera` and `[0.0, 1.0]`
NDC depth `Framebuffer`, enabling mutual hybrid depth occlusion against rasterized triangle
meshes and raymarched SDFs, standard binary `.ply` I/O, local-frame Spherical Harmonics
(degrees `0..3`), differentiable expected depth rendering, 3-stage GPU prefix-sum tile binning
on Metal MPS, and full end-to-end `.backward()` inverse 3DGS optimization with adaptive
density control (`GaussianTrainer`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from . import metal_kernels as _mk
from .device import default_device
from .math3d import Camera, normalize, transform_homogeneous, transform_points
from .resources import Framebuffer, Mesh, Texture2D, sample2d
from .unified import UnifiedBuffer, as_cpu_alias

# Standard real Spherical Harmonics basis normalization constants (degrees 0..3)
_SH_C0 = 0.28209479177387814
_SH_C1 = 0.4886025119029199
_SH_C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
_SH_C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)

_VALID_SH_BASES = (1, 4, 9, 16)
_BASES_TO_SH_DEGREE = {1: 0, 4: 1, 9: 2, 16: 3}

_PLY_TYPE_MAP = {
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
    "uchar": "u1",
    "uint8": "u1",
    "char": "i1",
    "int8": "i1",
    "ushort": "u2",
    "uint16": "u2",
    "short": "i2",
    "int16": "i2",
    "uint": "u4",
    "uint32": "u4",
    "int": "i4",
    "int32": "i4",
}


def quat_to_rotmat(quats: Tensor) -> Tensor:
    """Convert `(..., 4)` `(w, x, y, z)` quaternions into normalized `(..., 3, 3)` rotation matrices."""
    q = normalize(quats, eps=1e-8)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r0 = torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1)
    r1 = torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1)
    r2 = torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1)
    return torch.stack([r0, r1, r2], dim=-2)


def compute_cov3d(scales: Tensor, quats: Tensor) -> Tensor:
    """Compute `(N, 3, 3)` symmetric 3D covariance `Sigma_3d = R @ diag(s^2) @ R^T`."""
    rot = quat_to_rotmat(quats)
    rs = rot * scales.unsqueeze(-2)  # (N, 3, 3) == R @ diag(s)
    return rs @ rs.transpose(-1, -2)


def _normals_to_quats(normals: Tensor) -> Tensor:
    """Construct unit `(N, 4)` `(w, x, y, z)` quaternions rotating `+Z (0, 0, 1)` onto `normals`."""
    n = normalize(normals, eps=1e-8)
    nx, ny, nz = n[:, 0], n[:, 1], n[:, 2]
    q_reg = torch.stack([1.0 + nz, -ny, nx, torch.zeros_like(nz)], dim=-1)
    anti = (nz < -0.9999).unsqueeze(-1)
    q_anti = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=normals.dtype, device=normals.device).expand_as(q_reg)
    return normalize(torch.where(anti, q_anti, q_reg), eps=1e-8)


def _logit(p: Tensor | float, eps: float = 1e-5, device: torch.device | None = None) -> Tensor:
    t = torch.as_tensor(p, dtype=torch.float32, device=device).clamp(eps, 1.0 - eps)
    return torch.log(t / (1.0 - t))


def _is_ortho_camera(camera: Camera) -> bool:
    """Return True if `camera` uses orthographic projection (`is_ortho` or `ortho_extent`)."""
    return bool(getattr(camera, "is_ortho", False) or hasattr(camera, "ortho_extent"))


def _local_view_dirs(
    world_pts: Tensor,
    camera_pos: Tensor,
    model: Tensor | None = None,
) -> Tensor:
    """Compute `(M, 3)` unit view directions (camera -> splat) rotated into the cloud's local frame."""
    cam_t = camera_pos.to(device=world_pts.device, dtype=torch.float32).view(1, 3)
    dirs = normalize(world_pts - cam_t, eps=1e-8)
    if model is not None:
        m_mat = model.to(device=world_pts.device, dtype=torch.float32)
        upper = m_mat[:3, :3]
        r_cols = upper / torch.linalg.vector_norm(upper, dim=0, keepdim=True).clamp(min=1e-8)
        dirs = normalize(dirs @ r_cols, eps=1e-8)
    return dirs


def _eval_sh_raw(colors: Tensor, dirs: Tensor | None) -> Tensor:
    """Evaluate raw `(M, 3)` Spherical Harmonics RGB (degrees `0..3`) with `colors[:, 0, :]` as DC linear RGB."""
    if colors.ndim == 2:
        return colors

    k = int(colors.shape[1])
    raw_rgb = colors[:, 0, :]
    if k <= 1 or dirs is None:
        return raw_rgb

    x = dirs[:, 0:1]
    y = dirs[:, 1:2]
    z = dirs[:, 2:3]
    raw_rgb = raw_rgb + _SH_C1 * (-y * colors[:, 1, :] + z * colors[:, 2, :] - x * colors[:, 3, :])

    if k > 4:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        raw_rgb = raw_rgb + (
            _SH_C2[0] * xy * colors[:, 4, :]
            + _SH_C2[1] * yz * colors[:, 5, :]
            + _SH_C2[2] * (2.0 * zz - xx - yy) * colors[:, 6, :]
            + _SH_C2[3] * xz * colors[:, 7, :]
            + _SH_C2[4] * (xx - yy) * colors[:, 8, :]
        )
        if k > 9:
            raw_rgb = raw_rgb + (
                _SH_C3[0] * y * (3.0 * xx - yy) * colors[:, 9, :]
                + _SH_C3[1] * xy * z * colors[:, 10, :]
                + _SH_C3[2] * y * (4.0 * zz - xx - yy) * colors[:, 11, :]
                + _SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * colors[:, 12, :]
                + _SH_C3[4] * x * (4.0 * zz - xx - yy) * colors[:, 13, :]
                + _SH_C3[5] * z * (xx - yy) * colors[:, 14, :]
                + _SH_C3[6] * x * (xx - 3.0 * yy) * colors[:, 15, :]
            )
    return raw_rgb


class GaussianCloud(nn.Module):
    """3D Gaussian Splatting primitive container (`nn.Module`).

    Attributes:
        means3d: `(N, 3)` 3D Gaussian centers in local/world space.
        log_scales: `(N, 3)` log standard deviations (`scales = exp(log_scales).clamp(1e-4, 5.0)`).
        quats: `(N, 4)` `(w, x, y, z)` rotation quaternions (normalized to unit length on evaluation).
        logit_opacities: `(N, 1)` pre-sigmoid opacities (`opacities = sigmoid(logit_opacities)`).
        colors: `(N, 3)` linear/HDR RGB colors, OR `(N, K, 3)` Spherical Harmonics for
            `K in {1, 4, 9, 16}` (degrees `0..3`), where `colors[:, 0, :]` stores base DC linear RGB
            and `colors[:, 1:, :]` stores higher-order directional SH coefficients in cloud-local space.
    """

    def __init__(
        self,
        means3d: Tensor,
        log_scales: Tensor,
        quats: Tensor,
        logit_opacities: Tensor,
        colors: Tensor,
        trainable: bool = False,
        sh_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        assert means3d.ndim == 2 and means3d.shape[1] == 3, f"Expected means3d (N, 3), got {tuple(means3d.shape)}"
        n = means3d.shape[0]
        assert log_scales.shape == (n, 3), f"Expected log_scales ({n}, 3), got {tuple(log_scales.shape)}"
        assert quats.shape == (n, 4), f"Expected quats ({n}, 4), got {tuple(quats.shape)}"
        if logit_opacities.ndim == 1 and logit_opacities.shape[0] == n:
            logit_opacities = logit_opacities.unsqueeze(-1)
        assert logit_opacities.shape == (n, 1), f"Expected logit_opacities ({n}, 1), got {tuple(logit_opacities.shape)}"

        valid_color = (colors.shape == (n, 3)) or (
            colors.ndim == 3 and colors.shape[0] == n and colors.shape[2] == 3 and colors.shape[1] in _VALID_SH_BASES
        )
        assert valid_color, (
            f"Expected colors ({n}, 3) or SH ({n}, K, 3) with K in {_VALID_SH_BASES}, got {tuple(colors.shape)}"
        )

        if sh_dtype is None:
            color_dtype = torch.float16 if colors.dtype == torch.float16 else torch.float32
        else:
            assert sh_dtype in (torch.float32, torch.float16), f"Unsupported sh_dtype {sh_dtype}"
            color_dtype = sh_dtype

        self._trainable = bool(trainable)
        self._means2d_grad_hook: Callable[[Tensor, Tensor, int, int], None] | None = None

        raw_tensors = {
            "means3d": (means3d, torch.float32),
            "log_scales": (log_scales, torch.float32),
            "quats": (quats, torch.float32),
            "logit_opacities": (logit_opacities, torch.float32),
            "colors": (colors, color_dtype),
        }
        for name, (raw, target_dt) in raw_tensors.items():
            clean = raw.detach().to(dtype=target_dt).contiguous()
            if self._trainable:
                setattr(self, name, nn.Parameter(clean))
            else:
                self.register_buffer(name, clean)

    @property
    def trainable(self) -> bool:
        return self._trainable

    @property
    def sh_degree(self) -> int:
        if self.colors.ndim == 2:
            return 0
        return _BASES_TO_SH_DEGREE[int(self.colors.shape[1])]

    @property
    def sh_dtype(self) -> torch.dtype:
        return self.colors.dtype

    @property
    def num_points(self) -> int:
        return int(self.means3d.shape[0])

    def __len__(self) -> int:
        return self.num_points

    @property
    def device(self) -> torch.device:
        return self.means3d.device

    @property
    def scales(self) -> Tensor:
        """Activated 3D principal standard deviations clamped to `[1e-4, 5.0]`."""
        return torch.exp(self.log_scales).clamp(1e-4, 5.0)

    @property
    def opacities(self) -> Tensor:
        """Activated per-Gaussian opacities `(N, 1)` in `(0, 1)`."""
        return torch.sigmoid(self.logit_opacities)

    @property
    def normalized_quats(self) -> Tensor:
        """Unit `(N, 4)` `(w, x, y, z)` quaternions."""
        return normalize(self.quats, eps=1e-8)

    def rotation_matrices(self) -> Tensor:
        """Return `(N, 3, 3)` rotation matrices from unit quaternions."""
        return quat_to_rotmat(self.quats)

    def covariances3d(self, scale_modifier: float = 1.0) -> Tensor:
        """Return `(N, 3, 3)` 3D covariance matrices `Sigma_3d = R @ diag(s^2) @ R^T`."""
        s = (self.scales * float(scale_modifier)).clamp(1e-4, 5.0)
        return compute_cov3d(s, self.quats)

    def evaluate_colors(
        self,
        camera_pos: Tensor | None = None,
        world_means: Tensor | None = None,
        model: Tensor | None = None,
        indices: Tensor | None = None,
    ) -> Tensor:
        """Evaluate non-negative `(M, 3)` linear/HDR RGB colors (supporting SH degrees `0..3`).

        When `model` is provided, world-space `view_dir = normalize(world_means - camera_pos)` is
        rotated into the cloud's local frame via the normalized columns of `model[:3, :3]` before
        evaluating higher-order Spherical Harmonics. Clamped-negative values receive zero gradient
        via `F.relu(raw_rgb)`.
        """
        cols = self.colors if indices is None else self.colors[indices]
        if cols.dtype != torch.float32:
            cols = cols.to(dtype=torch.float32)
        if cols.ndim == 2 or cols.shape[1] <= 1 or camera_pos is None:
            raw_rgb = cols if cols.ndim == 2 else cols[:, 0, :]
            return F.relu(raw_rgb)

        if world_means is not None:
            if indices is not None and world_means.shape[0] == self.num_points and indices.shape[0] != self.num_points:
                pts = world_means[indices]
            elif indices is not None and world_means.shape[0] == self.num_points:
                pts = world_means[indices]
            else:
                pts = world_means
        else:
            local_pts = self.means3d if indices is None else self.means3d[indices]
            if model is not None:
                m_mat = model.to(device=local_pts.device, dtype=torch.float32)
                pts = transform_points(local_pts, m_mat)
            else:
                pts = local_pts

        dirs = _local_view_dirs(pts, camera_pos, model=model)
        raw_rgb = _eval_sh_raw(cols, dirs)
        return F.relu(raw_rgb)

    @classmethod
    def concat(cls, clouds: Sequence[GaussianCloud], trainable: bool = False) -> GaussianCloud:
        """Concatenate multiple `GaussianCloud` instances into a single cloud."""
        assert len(clouds) > 0, "Cannot concatenate an empty sequence of GaussianClouds."
        has_sh = any(c.colors.ndim == 3 for c in clouds)
        max_k = max((int(c.colors.shape[1]) if c.colors.ndim == 3 else 1) for c in clouds)
        target_col_dt = (
            torch.float16 if all(c.colors.dtype == torch.float16 for c in clouds) else torch.float32
        )
        cols: list[Tensor] = []
        for c in clouds:
            c_col = c.colors.detach().to(dtype=target_col_dt)
            if has_sh:
                c_3d = c_col.unsqueeze(1) if c_col.ndim == 2 else c_col
                if c_3d.shape[1] < max_k:
                    pad = torch.zeros((c.num_points, max_k - c_3d.shape[1], 3), dtype=target_col_dt, device=c.device)
                    c_3d = torch.cat([c_3d, pad], dim=1)
                cols.append(c_3d)
            else:
                cols.append(c_col)

        means = torch.cat([c.means3d.detach() for c in clouds], dim=0)
        lscales = torch.cat([c.log_scales.detach() for c in clouds], dim=0)
        quats = torch.cat([c.quats.detach() for c in clouds], dim=0)
        lopac = torch.cat([c.logit_opacities.detach() for c in clouds], dim=0)
        cat_cols = torch.cat(cols, dim=0)

        if not trainable:
            means = means.detach().clone()
            lscales = lscales.detach().clone()
            quats = quats.detach().clone()
            lopac = lopac.detach().clone()
            cat_cols = cat_cols.detach().clone()

        return cls(
            means3d=means,
            log_scales=lscales,
            quats=quats,
            logit_opacities=lopac,
            colors=cat_cols,
            trainable=trainable,
        )

    @classmethod
    def from_mesh(
        cls,
        mesh: Mesh,
        num_points: int | None = None,
        samples_per_area: float | None = None,
        albedo_tex: Texture2D | Tensor | None = None,
        base_color: tuple[float, float, float] | Tensor | None = None,
        opacity: float = 0.85,
        scale_factor: float = 1.15,
        normal_offset: float = 0.0,
        sh_degree: int = 0,
        trainable: bool = False,
        seed: int | None = 42,
        device: torch.device | str | None = None,
    ) -> GaussianCloud:
        """Barycentrically sample surface-aligned 3D Gaussians across mesh triangles."""
        assert sh_degree in (0, 1, 2, 3), f"Expected sh_degree in (0, 1, 2, 3), got {sh_degree}"
        dev = mesh.device if device is None else default_device(device)

        m_verts = mesh.vertices.detach()
        if m_verts.device != dev:
            m_verts = m_verts.to(dev)
        m_faces = mesh.faces.detach()
        if m_faces.device != dev:
            m_faces = m_faces.to(dev)
        m_normals = mesh.normals.detach()
        if m_normals.device != dev:
            m_normals = m_normals.to(dev)
        m_uvs = mesh.uvs.detach()
        if m_uvs.device != dev:
            m_uvs = m_uvs.to(dev)
        m_colors = None
        if mesh.colors is not None:
            m_colors = mesh.colors.detach()
            if m_colors.device != dev:
                m_colors = m_colors.to(dev)

        v0 = m_verts[m_faces[:, 0]]
        v1 = m_verts[m_faces[:, 1]]
        v2 = m_verts[m_faces[:, 2]]
        cross = torch.linalg.cross(v1 - v0, v2 - v0)
        areas = 0.5 * torch.linalg.vector_norm(cross, dim=-1)
        total_area = float(areas.sum().item())

        if samples_per_area is not None:
            n_pts = max(1, int(round(total_area * float(samples_per_area))))
        else:
            n_pts = int(num_points) if num_points is not None else 2048

        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(int(seed))

        probs = areas.detach().cpu() + 1e-12
        face_idx = torch.multinomial(probs, n_pts, replacement=True, generator=gen).to(dev)

        u1 = torch.rand((n_pts, 1), generator=gen, dtype=torch.float32).to(dev)
        u2 = torch.rand((n_pts, 1), generator=gen, dtype=torch.float32).to(dev)
        sqrt_u1 = torch.sqrt(u1)
        w0 = 1.0 - sqrt_u1
        w1 = sqrt_u1 * (1.0 - u2)
        w2 = sqrt_u1 * u2

        f = m_faces[face_idx]
        means = w0 * m_verts[f[:, 0]] + w1 * m_verts[f[:, 1]] + w2 * m_verts[f[:, 2]]
        norms = normalize(w0 * m_normals[f[:, 0]] + w1 * m_normals[f[:, 1]] + w2 * m_normals[f[:, 2]])
        uvs = w0 * m_uvs[f[:, 0]] + w1 * m_uvs[f[:, 1]] + w2 * m_uvs[f[:, 2]]

        if normal_offset != 0.0:
            means = means + float(normal_offset) * norms

        # Determine per-splat color from texture, vertex colors, base_color, or UV/normal palette
        rgb = torch.ones((n_pts, 3), dtype=torch.float32, device=dev)
        has_explicit_color = False
        if m_colors is not None:
            rgb = rgb * (w0 * m_colors[f[:, 0]] + w1 * m_colors[f[:, 1]] + w2 * m_colors[f[:, 2]])
            has_explicit_color = True
        if albedo_tex is not None:
            # Never call albedo_tex.to(dev) in-place on a caller's Texture2D nn.Module!
            raw_tex = albedo_tex.data if isinstance(albedo_tex, Texture2D) else albedo_tex
            tex_dev = raw_tex.detach()
            if tex_dev.device != dev or tex_dev.dtype != torch.float32:
                tex_dev = tex_dev.to(device=dev, dtype=torch.float32)
            sampled = sample2d(tex_dev, uvs)
            rgb = rgb * sampled[:, :3].detach()
            has_explicit_color = True
        if base_color is not None:
            bc = torch.as_tensor(base_color, dtype=torch.float32, device=dev).detach().view(1, 3)
            rgb = rgb * bc
            has_explicit_color = True
        if not has_explicit_color:
            u_wrap = uvs[:, 0:1] - torch.floor(uvs[:, 0:1])
            v_wrap = uvs[:, 1:2] - torch.floor(uvs[:, 1:2])
            uv_pal = torch.cat(
                [0.35 + 0.60 * u_wrap, 0.30 + 0.55 * (1.0 - v_wrap), 0.45 + 0.50 * (0.5 + 0.5 * norms[:, 1:2])],
                dim=-1,
            )
            rgb = uv_pal

        # Surface-tangent anisotropic surfel scales based on mean inter-point spacing
        spacing = math.sqrt(max(total_area, 1e-4) / (math.pi * max(n_pts, 1))) * float(scale_factor)
        s_tan = max(spacing, 2e-3)
        s_norm = max(spacing * 0.35, 1e-3)
        scales = torch.tensor([s_tan, s_tan, s_norm], dtype=torch.float32, device=dev).view(1, 3).expand(n_pts, 3)
        log_scales = torch.log(scales.clone())

        quats = _normals_to_quats(norms)
        logit_opac = _logit(opacity, device=dev).view(1, 1).expand(n_pts, 1).clone()

        if sh_degree >= 1:
            num_bases = (int(sh_degree) + 1) ** 2
            sh = torch.zeros((n_pts, num_bases, 3), dtype=torch.float32, device=dev)
            sh[:, 0, :] = rgb
            colors = sh
        else:
            colors = rgb

        return cls(
            means3d=means,
            log_scales=log_scales,
            quats=quats,
            logit_opacities=logit_opac,
            colors=colors,
            trainable=trainable,
        )

    @classmethod
    def nebula_spiral(
        cls,
        num_points: int = 2500,
        radius: float = 2.5,
        arms: int = 3,
        thickness: float = 0.32,
        sh_degree: int = 1,
        trainable: bool = False,
        seed: int | None = 42,
        device: torch.device | str | None = None,
    ) -> GaussianCloud:
        """Generate an HDR glowing multi-arm spiral galaxy / crystal cloud with tangent-aligned splats."""
        assert sh_degree in (0, 1, 2, 3), f"Expected sh_degree in (0, 1, 2, 3), got {sh_degree}"
        dev = default_device(device)
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(int(seed))

        n = int(num_points)
        u_rad = torch.rand((n,), generator=gen, dtype=torch.float32)
        r_norm = u_rad ** 0.78  # [0, 1]
        r_inner = min(0.46, float(radius) * 0.25)
        r = r_inner + (float(radius) - r_inner) * r_norm

        arm_id = torch.randint(0, max(int(arms), 1), (n,), generator=gen)
        arm_offset = arm_id.to(torch.float32) * (2.0 * math.pi / max(int(arms), 1))
        twist = 3.6 * r_norm
        ang_jitter = torch.randn((n,), generator=gen, dtype=torch.float32) * (0.14 + 0.10 * (1.0 - r_norm))
        theta = arm_offset + twist + ang_jitter

        wave_y = 0.42 * torch.sin(theta * 1.5 - r_norm * 2.4) * (0.35 + 0.65 * r_norm)
        y_jitter = torch.randn((n,), generator=gen, dtype=torch.float32) * (
            float(thickness) * (0.28 + 0.45 * (1.0 - 0.5 * r_norm))
        )
        x = r * torch.cos(theta)
        z = r * torch.sin(theta)
        y = wave_y + y_jitter
        means = torch.stack([x, y, z], dim=-1).to(dev)

        tang_angle = theta + 1.22
        tx = torch.cos(tang_angle)
        tz = torch.sin(tang_angle)
        ty = 0.25 * torch.cos(theta * 1.5)
        tang_dir = normalize(torch.stack([tx, ty, tz], dim=-1).to(dev))
        quats = _normals_to_quats(tang_dir)

        is_star = (torch.rand((n,), generator=gen) < 0.26).to(dev)
        r_dev = r_norm.to(dev)
        neb_tan = 0.022 + 0.032 * (1.0 - 0.30 * r_dev)
        neb_perp = 0.010 + 0.014 * (1.0 - 0.35 * r_dev)
        star_s = 0.009 + 0.005 * torch.rand((n,), generator=gen, dtype=torch.float32).to(dev)

        sx = torch.where(is_star, star_s, neb_perp)
        sy = torch.where(is_star, star_s, neb_perp * 0.85)
        sz = torch.where(is_star, star_s * 1.35, neb_tan * 1.85)
        log_scales = torch.log(torch.stack([sx, sy, sz], dim=-1).clamp(min=1e-4))

        c_core = torch.tensor([1.95, 0.82, 0.20], dtype=torch.float32, device=dev)
        c_mid_a = torch.tensor([1.55, 0.20, 1.28], dtype=torch.float32, device=dev)
        c_mid_b = torch.tensor([0.12, 1.25, 2.05], dtype=torch.float32, device=dev)
        c_star = torch.tensor([2.30, 2.15, 2.60], dtype=torch.float32, device=dev)

        arm_phase = arm_id.to(dev, dtype=torch.float32) / max(float(arms) - 1.0, 1.0)
        arm_mix = (0.5 + 0.5 * torch.sin(arm_phase * math.pi + r_dev * 2.6)).unsqueeze(-1)
        arm_col = arm_mix * c_mid_a + (1.0 - arm_mix) * c_mid_b
        core_w = ((1.0 - r_dev).clamp(0.0, 1.0) ** 2.1).unsqueeze(-1)
        base_rgb = core_w * c_core + (1.0 - core_w) * arm_col
        rgb = torch.where(is_star.unsqueeze(-1), 0.45 * base_rgb + 0.65 * c_star, base_rgb)

        opac = torch.where(
            is_star,
            torch.full((n,), 0.84, dtype=torch.float32, device=dev),
            (0.16 + 0.20 * (1.0 - 0.45 * r_dev)).clamp(0.10, 0.42),
        )
        logit_opac = _logit(opac).unsqueeze(-1)

        if sh_degree >= 1:
            num_bases = (int(sh_degree) + 1) ** 2
            sh = torch.zeros((n, num_bases, 3), dtype=torch.float32, device=dev)
            sh[:, 0, :] = rgb
            sh[:, 1, :] = torch.tensor([0.18, -0.10, 0.24], device=dev)
            sh[:, 2, :] = torch.tensor([-0.12, 0.20, 0.16], device=dev)
            sh[:, 3, :] = torch.tensor([0.22, 0.08, -0.18], device=dev)
            colors = sh
        else:
            colors = rgb

        return cls(
            means3d=means,
            log_scales=log_scales,
            quats=quats,
            logit_opacities=logit_opac,
            colors=colors,
            trainable=trainable,
        )

    @classmethod
    def random_cloud(
        cls,
        num_points: int = 512,
        bounds: float | tuple[float, float, float] = 1.0,
        scale_mean: float = 0.075,
        opacity: float = 0.45,
        sh_degree: int = 0,
        trainable: bool = False,
        seed: int | None = 42,
        device: torch.device | str | None = None,
        sh_dtype: torch.dtype = torch.float32,
    ) -> GaussianCloud:
        """Create a uniform random 3D Gaussian cloud (ideal initialization for inverse splatting)."""
        assert sh_degree in (0, 1, 2, 3), f"Expected sh_degree in (0, 1, 2, 3), got {sh_degree}"
        assert sh_dtype in (torch.float32, torch.float16), f"Unsupported sh_dtype {sh_dtype}"
        dev = default_device(device)
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(int(seed))

        n = int(num_points)
        if isinstance(bounds, (int, float)):
            b = torch.tensor([float(bounds)] * 3, dtype=torch.float32)
        else:
            b = torch.tensor(list(bounds), dtype=torch.float32)

        means = ((torch.rand((n, 3), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * b).to(dev)
        jitter = 0.85 + 0.30 * torch.rand((n, 3), generator=gen, dtype=torch.float32)
        scales = (float(scale_mean) * jitter).clamp(1e-4, 5.0).to(dev)
        log_scales = torch.log(scales)

        raw_q = torch.randn((n, 4), generator=gen, dtype=torch.float32).to(dev)
        quats = normalize(raw_q, eps=1e-8)

        logit_opac = _logit(opacity, device=dev).view(1, 1).expand(n, 1).clone()
        rgb = (0.35 + 0.30 * torch.rand((n, 3), generator=gen, dtype=torch.float32)).to(device=dev, dtype=sh_dtype)

        if sh_degree >= 1:
            num_bases = (int(sh_degree) + 1) ** 2
            sh = torch.zeros((n, num_bases, 3), dtype=sh_dtype, device=dev)
            sh[:, 0, :] = rgb
            colors = sh
        else:
            colors = rgb

        return cls(
            means3d=means,
            log_scales=log_scales,
            quats=quats,
            logit_opacities=logit_opac,
            colors=colors,
            trainable=trainable,
            sh_dtype=sh_dtype,
        )

    def save_ply(self, path: str | Path) -> Path:
        """Save Gaussian cloud in standard Inria 3DGS binary little-endian `.ply` format.

        Follows the standard Inria 3DGS schema:
        - `x, y, z` (`means3d`), `nx, ny, nz` (zeros)
        - `f_dc_0, f_dc_1, f_dc_2` where `f_dc = (dc_rgb - 0.5) / C0` (`C0 = 0.2820947918`)
        - `f_rest_0 .. f_rest_{3*(K-1)-1}` in channel-grouped `(3, K - 1)` Inria layout (`R_1..R_{K-1}, G_*, B_*`)
        - `opacity` (`logit_opacities`)
        - `scale_0, scale_1, scale_2` (`log_scales`)
        - `rot_0, rot_1, rot_2, rot_3` (`quats` `(w, x, y, z)`)
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        n = self.num_points

        xyz = as_cpu_alias(self.means3d, sync=True).to(torch.float32).numpy()
        normals = np.zeros((n, 3), dtype=np.float32)

        cols_cpu = as_cpu_alias(self.colors, sync=False).to(torch.float32)
        if cols_cpu.ndim == 2:
            base_rgb = cols_cpu
            rest_flat = np.empty((n, 0), dtype=np.float32)
        else:
            base_rgb = cols_cpu[:, 0, :]
            k = int(cols_cpu.shape[1])
            if k > 1:
                rest_flat = cols_cpu[:, 1:, :].transpose(1, 2).contiguous().view(n, 3 * (k - 1)).numpy()
            else:
                rest_flat = np.empty((n, 0), dtype=np.float32)

        f_dc = ((base_rgb - 0.5) / _SH_C0).numpy()
        opac = as_cpu_alias(self.logit_opacities, sync=False).to(torch.float32).numpy()
        scales = as_cpu_alias(self.log_scales, sync=False).to(torch.float32).numpy()
        rots = as_cpu_alias(self.quats, sync=False).to(torch.float32).numpy()

        n_rest = int(rest_flat.shape[1])
        prop_names = (
            ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
            + [f"f_rest_{i}" for i in range(n_rest)]
            + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        )
        header_lines = [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {n}",
            *[f"property float {nm}" for nm in prop_names],
            "end_header\n",
        ]
        header_bytes = "\n".join(header_lines).encode("ascii")

        if n > 0:
            packed = np.concatenate([xyz, normals, f_dc, rest_flat, opac, scales, rots], axis=1).astype("<f4", copy=False)
            payload = packed.tobytes()
        else:
            payload = b""

        with open(out_path, "wb") as f:
            f.write(header_bytes)
            f.write(payload)
        return out_path

    @classmethod
    def load_ply(
        cls,
        path: str | Path,
        trainable: bool = False,
        device: torch.device | str | None = None,
        sh_dtype: torch.dtype = torch.float32,
    ) -> GaussianCloud:
        """Load a `GaussianCloud` from a standard 3DGS `.ply` file directly into unified GPU memory on Apple Silicon."""
        assert sh_dtype in (torch.float32, torch.float16), f"Unsupported sh_dtype {sh_dtype}"
        in_path = Path(path)
        dev = default_device(device)

        fmt = "binary_little_endian"
        n_verts = 0
        in_vertex_elem = False
        vertex_props: list[tuple[str, str]] = []

        with open(in_path, "rb") as f:
            first = f.readline().strip()
            if first != b"ply":
                raise ValueError(f"Invalid PLY magic header in {in_path}: {first!r}")

            while True:
                raw_line = f.readline()
                if not raw_line:
                    raise ValueError(f"Unexpected EOF before end_header in {in_path}")
                line = raw_line.decode("ascii", errors="replace").strip()
                if not line or line.startswith("comment"):
                    continue
                if line == "end_header":
                    break
                parts = line.split()
                if parts[0] == "format" and len(parts) >= 2:
                    fmt = parts[1]
                elif parts[0] == "element" and len(parts) >= 3:
                    in_vertex_elem = parts[1] == "vertex"
                    if in_vertex_elem:
                        n_verts = int(parts[2])
                elif parts[0] == "property" and in_vertex_elem and len(parts) >= 3:
                    ptype, pname = parts[1], parts[2]
                    if ptype not in _PLY_TYPE_MAP:
                        raise ValueError(f"Unsupported PLY property type {ptype!r} for {pname!r}")
                    vertex_props.append((pname, _PLY_TYPE_MAP[ptype]))

            if fmt == "binary_little_endian":
                endian = "<"
            elif fmt == "binary_big_endian":
                endian = ">"
            elif fmt == "ascii":
                endian = ""
            else:
                raise ValueError(f"Unsupported PLY format {fmt!r} in {in_path}")

            prop_names = {nm for nm, _ in vertex_props}
            if n_verts == 0:
                return cls(
                    means3d=torch.empty((0, 3), dtype=torch.float32, device=dev),
                    log_scales=torch.empty((0, 3), dtype=torch.float32, device=dev),
                    quats=torch.empty((0, 4), dtype=torch.float32, device=dev),
                    logit_opacities=torch.empty((0, 1), dtype=torch.float32, device=dev),
                    colors=torch.empty((0, 3), dtype=sh_dtype, device=dev),
                    trainable=trainable,
                    sh_dtype=sh_dtype,
                )

            if endian:
                dtype = np.dtype([(nm, endian + dt) for nm, dt in vertex_props])
                buf = f.read(n_verts * dtype.itemsize)
                if len(buf) < n_verts * dtype.itemsize:
                    raise ValueError(f"Truncated PLY binary vertex payload in {in_path}")
                verts = np.frombuffer(buf, dtype=dtype, count=n_verts)
            else:
                dtype = np.dtype([(nm, "<" + dt) for nm, dt in vertex_props])
                rows = [f.readline().decode("ascii").split() for _ in range(n_verts)]
                verts = np.zeros((n_verts,), dtype=dtype)
                for col_i, (nm, _) in enumerate(vertex_props):
                    verts[nm] = [float(r[col_i]) for r in rows]

        # Populate unified GPU buffers directly in-place on CPU without intermediate `.to(dev)` staging copies
        b_means = UnifiedBuffer.empty((n_verts, 3), dtype=torch.float32, device=dev)
        m_np = b_means.numpy
        m_np[:, 0] = verts["x"]
        m_np[:, 1] = verts["y"]
        m_np[:, 2] = verts["z"]

        b_scales = UnifiedBuffer.empty((n_verts, 3), dtype=torch.float32, device=dev)
        s_np = b_scales.numpy
        s_np[:, 0] = verts["scale_0"]
        s_np[:, 1] = verts["scale_1"]
        s_np[:, 2] = verts["scale_2"]

        b_rots = UnifiedBuffer.empty((n_verts, 4), dtype=torch.float32, device=dev)
        r_np = b_rots.numpy
        r_np[:, 0] = verts["rot_0"]
        r_np[:, 1] = verts["rot_1"]
        r_np[:, 2] = verts["rot_2"]
        r_np[:, 3] = verts["rot_3"]

        b_opac = UnifiedBuffer.empty((n_verts, 1), dtype=torch.float32, device=dev)
        if "opacity" in prop_names:
            b_opac.numpy[:, 0] = verts["opacity"]
        else:
            b_opac.numpy[:, 0] = float(_logit(0.85).item())

        rest_names = sorted(
            [nm for nm in prop_names if nm.startswith("f_rest_")],
            key=lambda s: int(s.split("_")[-1]),
        )
        np_col_dt = np.float16 if sh_dtype == torch.float16 else np.float32
        if len(rest_names) == 0:
            b_cols = UnifiedBuffer.empty((n_verts, 3), dtype=sh_dtype, device=dev)
            c_np = b_cols.numpy
            c_np[:, 0] = (verts["f_dc_0"].astype(np.float32, copy=False) * _SH_C0 + 0.5).astype(np_col_dt, copy=False)
            c_np[:, 1] = (verts["f_dc_1"].astype(np.float32, copy=False) * _SH_C0 + 0.5).astype(np_col_dt, copy=False)
            c_np[:, 2] = (verts["f_dc_2"].astype(np.float32, copy=False) * _SH_C0 + 0.5).astype(np_col_dt, copy=False)
        else:
            n_rest = len(rest_names)
            if n_rest % 3 != 0:
                raise ValueError(f"Expected multiple of 3 f_rest_* properties, got {n_rest}")
            k_extra = n_rest // 3
            keep_extra = k_extra if (1 + k_extra) in _VALID_SH_BASES else max(
                b - 1 for b in _VALID_SH_BASES if (b - 1) <= k_extra
            )
            if keep_extra == 0:
                b_cols = UnifiedBuffer.empty((n_verts, 3), dtype=sh_dtype, device=dev)
                c_np = b_cols.numpy
                c_np[:, 0] = (verts["f_dc_0"].astype(np.float32, copy=False) * _SH_C0 + 0.5).astype(np_col_dt, copy=False)
                c_np[:, 1] = (verts["f_dc_1"].astype(np.float32, copy=False) * _SH_C0 + 0.5).astype(np_col_dt, copy=False)
                c_np[:, 2] = (verts["f_dc_2"].astype(np.float32, copy=False) * _SH_C0 + 0.5).astype(np_col_dt, copy=False)
            else:
                b_cols = UnifiedBuffer.empty((n_verts, 1 + keep_extra, 3), dtype=sh_dtype, device=dev)
                c_np = b_cols.numpy
                c_np[:, 0, 0] = (verts["f_dc_0"].astype(np.float32, copy=False) * _SH_C0 + 0.5).astype(np_col_dt, copy=False)
                c_np[:, 0, 1] = (verts["f_dc_1"].astype(np.float32, copy=False) * _SH_C0 + 0.5).astype(np_col_dt, copy=False)
                c_np[:, 0, 2] = (verts["f_dc_2"].astype(np.float32, copy=False) * _SH_C0 + 0.5).astype(np_col_dt, copy=False)
                for ch in range(3):
                    base_rest = ch * k_extra
                    for j in range(keep_extra):
                        c_np[:, 1 + j, ch] = verts[rest_names[base_rest + j]].astype(np_col_dt, copy=False)

        return cls(
            means3d=b_means.commit_cpu_writes(),
            log_scales=b_scales.commit_cpu_writes(),
            quats=b_rots.commit_cpu_writes(),
            logit_opacities=b_opac.commit_cpu_writes(),
            colors=b_cols.commit_cpu_writes(),
            trainable=trainable,
            sh_dtype=sh_dtype,
        )


@dataclass
class ProjectedSplats:
    """Differentiable 2D EWA projected Gaussian splat batch for visible frustum primitives."""

    active_ids: Tensor       # (N_vis,) int64 indices into original GaussianCloud
    means2d: Tensor          # (N_vis, 2) screen pixel coordinates (sx, sy)
    z_view: Tensor           # (N_vis,) view-space Z (<= -near)
    z_ndc: Tensor            # (N_vis,) [0.0, 1.0] NDC depth matching RasterPipeline & RayPipeline
    cov2d: Tensor            # (N_vis, 2, 2) dilated 2D screen-space covariance Sigma_2d
    inv_cov2d: Tensor        # (N_vis, 2, 2) inverse 2D conic inv_Sigma_2d
    radii: Tensor            # (N_vis,) 3 * sqrt(lambda_max) bounding radius in pixels
    rx: Tensor               # (N_vis,) tight X axis-aligned half-extent radius in pixels
    ry: Tensor               # (N_vis,) tight Y axis-aligned half-extent radius in pixels
    opacities: Tensor        # (N_vis,) activated opacities in (0, 1)
    rgbs: Tensor             # (N_vis, 3) evaluated view-dependent linear/HDR RGB


def compute_ewa_jacobian(
    means_view: Tensor,
    camera: Camera,
    width: int,
    height: int,
    clamp_fov: bool = True,
) -> Tensor:
    """Compute `(M, 2, 3)` EWA screen-projection Jacobian `d(sx, sy) / d(x_view, y_view, z_view)`.

    Supports both perspective `Camera` (`J_z != 0`) and `OrthographicCamera` (`J_z = 0`, exact
    linear projection Jacobian `[[0.5 * W * proj[0, 0], 0, 0], [0, -0.5 * H * proj[1, 1], 0]]`).
    """
    dev = means_view.device
    p_mat = camera.proj.to(device=dev, dtype=means_view.dtype)
    hw = 0.5 * float(width)
    hh = 0.5 * float(height)
    zeros = torch.zeros_like(means_view[:, 0])

    if _is_ortho_camera(camera):
        fx_o = (hw * p_mat[0, 0]).expand_as(zeros)
        fy_o = (-hh * p_mat[1, 1]).expand_as(zeros)
        j0 = torch.stack([fx_o, zeros, zeros], dim=-1)
        j1 = torch.stack([zeros, fy_o, zeros], dim=-1)
        return torch.stack([j0, j1], dim=-2)

    p00 = p_mat[0, 0].clamp(min=1e-6)
    p11 = p_mat[1, 1].clamp(min=1e-6)
    fx = hw * p00
    fy = hh * p11

    d = (-means_view[:, 2]).clamp(min=float(camera.near))
    inv_d = 1.0 / d
    inv_d2 = inv_d * inv_d

    if clamp_fov:
        lim_x = 1.3 / p00
        lim_y = 1.3 / p11
        center_x, center_y = p_mat[0, 2] / p00, p_mat[1, 2] / p11
        tx = (means_view[:, 0] * inv_d).clamp(center_x - lim_x, center_x + lim_x) * d
        ty = (means_view[:, 1] * inv_d).clamp(center_y - lim_y, center_y + lim_y) * d
    else:
        tx = means_view[:, 0]
        ty = means_view[:, 1]

    j0 = torch.stack([fx * inv_d, zeros, fx * tx * inv_d2], dim=-1)
    j1 = torch.stack([zeros, -fy * inv_d, -fy * ty * inv_d2], dim=-1)
    return torch.stack([j0, j1], dim=-2)


def _empty_projected_splats(dev: torch.device) -> ProjectedSplats:
    empty_i = torch.empty((0,), dtype=torch.int64, device=dev)
    empty_f = torch.empty((0,), dtype=torch.float32, device=dev)
    return ProjectedSplats(
        active_ids=empty_i,
        means2d=torch.empty((0, 2), dtype=torch.float32, device=dev),
        z_view=empty_f,
        z_ndc=empty_f,
        cov2d=torch.empty((0, 2, 2), dtype=torch.float32, device=dev),
        inv_cov2d=torch.empty((0, 2, 2), dtype=torch.float32, device=dev),
        radii=empty_f,
        rx=empty_f,
        ry=empty_f,
        opacities=empty_f,
        rgbs=torch.empty((0, 3), dtype=torch.float32, device=dev),
    )


def project_gaussians(
    cloud: GaussianCloud,
    camera: Camera,
    width: int,
    height: int,
    model: Tensor | None = None,
    low_pass_eps: float = 0.3,
    opacity_scale: float = 1.0,
    scale_modifier: float = 1.0,
) -> ProjectedSplats:
    """Differentiably project 3D Gaussians to 2D screen space via perspective or orthographic EWA Jacobian."""
    dev = cloud.device
    if cloud.num_points == 0:
        return _empty_projected_splats(dev)

    v_mat = camera.view.to(dev)
    p_mat = camera.proj.to(dev)
    if model is not None:
        m_mat: Tensor | None = model.to(dev)
        eff_view = v_mat @ m_mat
    else:
        m_mat = None
        eff_view = v_mat

    is_ortho = _is_ortho_camera(camera)
    means_view = transform_points(cloud.means3d, eff_view)  # (N, 3)
    clip = transform_homogeneous(means_view, p_mat)          # (N, 4)
    if is_ortho:
        ndc = clip[:, :3]
    else:
        w_clip = clip[:, 3].clamp(min=1e-7)
        ndc = clip[:, :3] / w_clip.unsqueeze(-1)
    z_ndc = ndc[:, 2]

    in_depth = (-means_view[:, 2] >= float(camera.near)) & (z_ndc >= 0.0) & (z_ndc <= 1.0)
    cand_ids = torch.nonzero(in_depth, as_tuple=False).reshape(-1)
    if cand_ids.numel() == 0:
        return _empty_projected_splats(dev)

    mv = means_view[cand_ids]
    ndc_c = ndc[cand_ids]
    z_ndc_c = z_ndc[cand_ids]

    hw, hh = 0.5 * float(width), 0.5 * float(height)
    sx = (ndc_c[:, 0] + 1.0) * hw
    sy = (1.0 - ndc_c[:, 1]) * hh

    jac = compute_ewa_jacobian(mv, camera, width, height, clamp_fov=True)  # (M, 2, 3)

    scales_c = (torch.exp(cloud.log_scales[cand_ids]) * float(scale_modifier)).clamp(1e-4, 5.0)
    quats_c = cloud.quats[cand_ids]
    sigma_3d = compute_cov3d(scales_c, quats_c)  # (M, 3, 3)

    w_rot = eff_view[:3, :3]  # (3, 3) linear world/local -> view transform
    jw = jac @ w_rot.unsqueeze(0)  # (M, 2, 3)
    cov2d_raw = jw @ sigma_3d @ jw.transpose(-1, -2)

    eps = float(low_pass_eps)
    cov_xx = cov2d_raw[:, 0, 0] + eps
    cov_xy = 0.5 * (cov2d_raw[:, 0, 1] + cov2d_raw[:, 1, 0])
    cov_yy = cov2d_raw[:, 1, 1] + eps

    det = (cov_xx * cov_yy - cov_xy * cov_xy).clamp(min=1e-6)
    inv_det = 1.0 / det
    conic_xx = cov_yy * inv_det
    conic_xy = -cov_xy * inv_det
    conic_yy = cov_xx * inv_det

    mid = 0.5 * (cov_xx + cov_yy)
    half_diff = 0.5 * (cov_xx - cov_yy)
    disc = torch.sqrt(half_diff * half_diff + cov_xy * cov_xy + 1e-8)
    lambda_max = (mid + disc).clamp(min=eps)

    max_radius_px = float(max(width, height))
    radii = torch.ceil(3.0 * torch.sqrt(lambda_max)).clamp(max=max_radius_px)
    rx = torch.ceil(4.25 * torch.sqrt(cov_xx.clamp(min=eps))).clamp(max=max_radius_px)
    ry = torch.ceil(4.25 * torch.sqrt(cov_yy.clamp(min=eps))).clamp(max=max_radius_px)

    on_screen = (
        (sx + rx >= 0.0)
        & (sx - rx < float(width))
        & (sy + ry >= 0.0)
        & (sy - ry < float(height))
    )
    keep = torch.nonzero(on_screen, as_tuple=False).reshape(-1)
    if keep.numel() == 0:
        return _empty_projected_splats(dev)

    vis_ids = cand_ids[keep]
    cxx_k, cxy_k, cyy_k = cov_xx[keep], cov_xy[keep], cov_yy[keep]
    ixx_k, ixy_k, iyy_k = conic_xx[keep], conic_xy[keep], conic_yy[keep]

    cov2d = torch.stack(
        [torch.stack([cxx_k, cxy_k], dim=-1), torch.stack([cxy_k, cyy_k], dim=-1)],
        dim=-2,
    )
    inv_cov2d = torch.stack(
        [torch.stack([ixx_k, ixy_k], dim=-1), torch.stack([ixy_k, iyy_k], dim=-1)],
        dim=-2,
    )

    # Evaluate SH colors ONLY on visible frustum-culled splats [vis_ids]
    vis_rgbs = cloud.evaluate_colors(camera_pos=camera.eye, model=m_mat, indices=vis_ids)
    opac = (torch.sigmoid(cloud.logit_opacities[vis_ids, 0]) * float(opacity_scale)).clamp(0.0, 1.0)
    means2d_vis = torch.stack([sx[keep], sy[keep]], dim=-1)

    grad_hook = getattr(cloud, "_means2d_grad_hook", None)
    if grad_hook is not None and torch.is_grad_enabled() and means2d_vis.requires_grad:
        means2d_vis.register_hook(lambda g, ids=vis_ids, w=width, h=height: grad_hook(ids, g, w, h))

    return ProjectedSplats(
        active_ids=vis_ids,
        means2d=means2d_vis,
        z_view=mv[keep, 2],
        z_ndc=z_ndc_c[keep],
        cov2d=cov2d,
        inv_cov2d=inv_cov2d,
        radii=radii[keep],
        rx=rx[keep],
        ry=ry[keep],
        opacities=opac,
        rgbs=vis_rgbs,
    )


def _expand_tile_splat_pairs(
    num_splats: int,
    tx0: Tensor,
    tx1: Tensor,
    ty0: Tensor,
    ty1: Tensor,
    num_tx: int,
) -> tuple[Tensor, Tensor]:
    """Expand per-splat tile AABBs (already ordered front-to-back) into flat `(splat_rank, tile_id)` arrays."""
    dev = tx0.device
    nx = (tx1 - tx0 + 1).clamp(min=0)
    ny = (ty1 - ty0 + 1).clamp(min=0)
    n_tiles = nx * ny

    offsets = torch.cumsum(n_tiles, dim=0) - n_tiles
    ranks = torch.arange(num_splats, dtype=torch.int64, device=dev)
    packed = torch.stack([offsets, nx, tx0, ty0, ranks], dim=-1)
    rep = torch.repeat_interleave(packed, n_tiles, dim=0)
    total_pairs = int(rep.shape[0])
    if total_pairs == 0:
        empty = torch.empty((0,), dtype=torch.int64, device=dev)
        return empty, empty

    local_idx = torch.arange(total_pairs, dtype=torch.int64, device=dev) - rep[:, 0]
    rep_nx = rep[:, 1]
    pair_tx = rep[:, 2] + torch.remainder(local_idx, rep_nx)
    pair_ty = rep[:, 3] + torch.div(local_idx, rep_nx, rounding_mode="floor")
    pair_tile = pair_ty * num_tx + pair_tx
    pair_rank = rep[:, 4]
    return pair_rank, pair_tile


# ---------------------------------------------------------------------------
# Zero-Sync 3-Stage Prefix-Sum Tile-Binned JIT Metal (16, 16) Fast Path (MPS)
# ---------------------------------------------------------------------------

_MSL_SPLAT_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

template<typename ColorT>
inline float3 load_sh_coeff(device const ColorT* colors, long cb, int k) {
    long off = cb + long(k) * 3;
    return float3(float(colors[off + 0]), float(colors[off + 1]), float(colors[off + 2]));
}

template<typename ColorT, typename OutRgbT>
inline void project_splats_impl(
    device const float*   means3d,
    device const float*   log_scales,
    device const float4*  quats,
    device const float*   logit_opacities,
    device const ColorT*  colors,
    device const float*   eff_view,
    device const float*   proj,
    device const float*   model_mat,
    device const float*   cam_eye,
    device float*         out_depth_keys,
    device short4*        out_boxes,
    device float4*        out_splat_a,
    device float4*        out_splat_b,
    device OutRgbT*       out_splat_rgb,
    int                   num_points,
    int                   width,
    int                   height,
    int                   num_tx,
    int                   num_ty,
    int                   sh_bases,
    int                   has_model,
    int                   is_ortho,
    float                 near_val,
    float                 low_pass_eps,
    float                 opacity_scale,
    float                 scale_modifier,
    int                   tile_size,
    uint                  gid
) {
    if (int(gid) >= num_points) {
        return;
    }

    long b3 = long(gid) * 3;
    float3 p_local = float3(means3d[b3 + 0], means3d[b3 + 1], means3d[b3 + 2]);

    float xv = p_local.x * eff_view[0]  + p_local.y * eff_view[1]  + p_local.z * eff_view[2]  + eff_view[3];
    float yv = p_local.x * eff_view[4]  + p_local.y * eff_view[5]  + p_local.z * eff_view[6]  + eff_view[7];
    float zv = p_local.x * eff_view[8]  + p_local.y * eff_view[9]  + p_local.z * eff_view[10] + eff_view[11];
    float wv = p_local.x * eff_view[12] + p_local.y * eff_view[13] + p_local.z * eff_view[14] + eff_view[15];
    if (fabs(wv) >= 1e-8f && wv != 1.0f) {
        float inv_wv = 1.0f / wv;
        xv *= inv_wv;
        yv *= inv_wv;
        zv *= inv_wv;
    }

    float xc = xv * proj[0]  + yv * proj[1]  + zv * proj[2]  + proj[3];
    float yc = xv * proj[4]  + yv * proj[5]  + zv * proj[6]  + proj[7];
    float zc = xv * proj[8]  + yv * proj[9]  + zv * proj[10] + proj[11];
    float wc = (is_ortho != 0) ? 1.0f : max(xv * proj[12] + yv * proj[13] + zv * proj[14] + proj[15], 1e-7f);
    float inv_wc = 1.0f / wc;
    float ndc_x = xc * inv_wc;
    float ndc_y = yc * inv_wc;
    float z_ndc = zc * inv_wc;

    if (!(-zv >= near_val && z_ndc >= 0.0f && z_ndc <= 1.0f)) {
        out_depth_keys[gid] = 2.0f;
        out_boxes[gid] = short4(1, 0, 1, 0);
        return;
    }

    float hw = 0.5f * float(width);
    float hh = 0.5f * float(height);
    float sx = (ndc_x + 1.0f) * hw;
    float sy = (1.0f - ndc_y) * hh;

    float3 w_row0 = float3(eff_view[0], eff_view[1], eff_view[2]);
    float3 w_row1 = float3(eff_view[4], eff_view[5], eff_view[6]);
    float3 w_row2 = float3(eff_view[8], eff_view[9], eff_view[10]);

    float3 jw0;
    float3 jw1;
    if (is_ortho != 0) {
        jw0 = (hw * proj[0]) * w_row0;
        jw1 = (-hh * proj[5]) * w_row1;
    } else {
        float p00 = max(proj[0], 1e-6f);
        float p11 = max(proj[5], 1e-6f);
        float fx = hw * p00;
        float fy = hh * p11;
        float lim_x = 1.3f / p00;
        float lim_y = 1.3f / p11;

        float d = max(-zv, near_val);
        float inv_d = 1.0f / d;
        float inv_d2 = inv_d * inv_d;
        float tx = clamp(xv * inv_d, proj[2] / p00 - lim_x, proj[2] / p00 + lim_x) * d;
        float ty = clamp(yv * inv_d, proj[6] / p11 - lim_y, proj[6] / p11 + lim_y) * d;

        jw0 = (fx * inv_d) * w_row0 + (fx * tx * inv_d2) * w_row2;
        jw1 = (-fy * inv_d) * w_row1 + (-fy * ty * inv_d2) * w_row2;
    }

    float3 ls = float3(log_scales[b3 + 0], log_scales[b3 + 1], log_scales[b3 + 2]);
    float3 s = clamp(exp(ls) * scale_modifier, 1e-4f, 5.0f);

    float4 q_raw = quats[gid];
    float q_len = max(length(q_raw), 1e-8f);
    float qw = q_raw.x / q_len;
    float qx = q_raw.y / q_len;
    float qy = q_raw.z / q_len;
    float qz = q_raw.w / q_len;

    float3 r_col0 = float3(
        1.0f - 2.0f * (qy * qy + qz * qz),
        2.0f * (qx * qy + qw * qz),
        2.0f * (qx * qz - qw * qy)
    ) * s.x;
    float3 r_col1 = float3(
        2.0f * (qx * qy - qw * qz),
        1.0f - 2.0f * (qx * qx + qz * qz),
        2.0f * (qy * qz + qw * qx)
    ) * s.y;
    float3 r_col2 = float3(
        2.0f * (qx * qz + qw * qy),
        2.0f * (qy * qz - qw * qx),
        1.0f - 2.0f * (qx * qx + qy * qy)
    ) * s.z;

    float u0 = dot(jw0, r_col0);
    float u1 = dot(jw0, r_col1);
    float u2 = dot(jw0, r_col2);
    float v0 = dot(jw1, r_col0);
    float v1 = dot(jw1, r_col1);
    float v2 = dot(jw1, r_col2);

    float cov_xx = (u0 * u0 + u1 * u1 + u2 * u2) + low_pass_eps;
    float cov_xy = (u0 * v0 + u1 * v1 + u2 * v2);
    float cov_yy = (v0 * v0 + v1 * v1 + v2 * v2) + low_pass_eps;

    float max_rad = float(max(width, height));
    float rx = min(ceil(4.25f * sqrt(max(cov_xx, low_pass_eps))), max_rad);
    float ry = min(ceil(4.25f * sqrt(max(cov_yy, low_pass_eps))), max_rad);

    if (!(sx + rx >= 0.0f && sx - rx < float(width) &&
          sy + ry >= 0.0f && sy - ry < float(height))) {
        out_depth_keys[gid] = 2.0f;
        out_boxes[gid] = short4(1, 0, 1, 0);
        return;
    }

    float det = max(cov_xx * cov_yy - cov_xy * cov_xy, 1e-6f);
    float inv_det = 1.0f / det;
    float conic_xx = cov_yy * inv_det;
    float conic_xy = -cov_xy * inv_det;
    float conic_yy = cov_xx * inv_det;

    float inv_ts = 1.0f / float(tile_size);
    int tx0 = clamp(int(floor((sx - rx) * inv_ts)), 0, num_tx - 1);
    int tx1 = clamp(int(floor((sx + rx) * inv_ts)), 0, num_tx - 1);
    int ty0 = clamp(int(floor((sy - ry) * inv_ts)), 0, num_ty - 1);
    int ty1 = clamp(int(floor((sy + ry) * inv_ts)), 0, num_ty - 1);

    float logit_o = logit_opacities[gid];
    float sig_o = 1.0f / (1.0f + exp(-logit_o));
    float opac = clamp(sig_o * opacity_scale, 0.0f, 1.0f);

    float3 rgb;
    if (sh_bases <= 1) {
        rgb = max(float3(float(colors[b3 + 0]), float(colors[b3 + 1]), float(colors[b3 + 2])), float3(0.0f));
    } else {
        long cb = long(gid) * long(sh_bases * 3);
        float3 acc = load_sh_coeff(colors, cb, 0);

        float3 wpt = p_local;
        if (has_model != 0) {
            float wx = p_local.x * model_mat[0]  + p_local.y * model_mat[1]  + p_local.z * model_mat[2]  + model_mat[3];
            float wy = p_local.x * model_mat[4]  + p_local.y * model_mat[5]  + p_local.z * model_mat[6]  + model_mat[7];
            float wz = p_local.x * model_mat[8]  + p_local.y * model_mat[9]  + p_local.z * model_mat[10] + model_mat[11];
            float ww = p_local.x * model_mat[12] + p_local.y * model_mat[13] + p_local.z * model_mat[14] + model_mat[15];
            wpt = (fabs(ww) >= 1e-8f && ww != 1.0f) ? (float3(wx, wy, wz) / ww) : float3(wx, wy, wz);
        }
        float3 cam_p = float3(cam_eye[0], cam_eye[1], cam_eye[2]);
        float3 diff = wpt - cam_p;
        float3 dir = diff / max(length(diff), 1e-8f);
        if (has_model != 0) {
            float3 mc0 = float3(model_mat[0], model_mat[4], model_mat[8]);
            float3 mc1 = float3(model_mat[1], model_mat[5], model_mat[9]);
            float3 mc2 = float3(model_mat[2], model_mat[6], model_mat[10]);
            mc0 /= max(length(mc0), 1e-8f);
            mc1 /= max(length(mc1), 1e-8f);
            mc2 /= max(length(mc2), 1e-8f);
            float3 ldir = float3(dot(dir, mc0), dot(dir, mc1), dot(dir, mc2));
            dir = ldir / max(length(ldir), 1e-8f);
        }

        float x = dir.x;
        float y = dir.y;
        float z = dir.z;
        acc += 0.4886025119f * (
            -y * load_sh_coeff(colors, cb, 1)
            + z * load_sh_coeff(colors, cb, 2)
            - x * load_sh_coeff(colors, cb, 3)
        );

        if (sh_bases >= 9) {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            acc += (
                1.0925484306f * xy * load_sh_coeff(colors, cb, 4)
                - 1.0925484306f * yz * load_sh_coeff(colors, cb, 5)
                + 0.3153915653f * (2.0f * zz - xx - yy) * load_sh_coeff(colors, cb, 6)
                - 1.0925484306f * xz * load_sh_coeff(colors, cb, 7)
                + 0.5462742153f * (xx - yy) * load_sh_coeff(colors, cb, 8)
            );
            if (sh_bases >= 16) {
                acc += (
                    -0.5900435899f * y * (3.0f * xx - yy) * load_sh_coeff(colors, cb, 9)
                    + 2.8906114426f * xy * z * load_sh_coeff(colors, cb, 10)
                    - 0.4570457995f * y * (4.0f * zz - xx - yy) * load_sh_coeff(colors, cb, 11)
                    + 0.3731763326f * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * load_sh_coeff(colors, cb, 12)
                    - 0.4570457995f * x * (4.0f * zz - xx - yy) * load_sh_coeff(colors, cb, 13)
                    + 1.4453057213f * z * (xx - yy) * load_sh_coeff(colors, cb, 14)
                    - 0.5900435899f * x * (xx - 3.0f * yy) * load_sh_coeff(colors, cb, 15)
                );
            }
        }
        rgb = max(acc, float3(0.0f));
    }

    out_depth_keys[gid] = z_ndc;
    out_boxes[gid]      = short4(short(tx0), short(tx1), short(ty0), short(ty1));
    out_splat_a[gid]    = float4(sx, sy, conic_xx, conic_xy);
    out_splat_b[gid]    = float4(conic_yy, opac, z_ndc, 0.0f);
    out_splat_rgb[gid]  = OutRgbT(float4(rgb, 0.0f));
}

#define DEFINE_PROJECT_KERNEL(NAME, COL_T, RGB_T)                                           \
kernel void NAME(                                                                            \
    device const float*  means3d         [[buffer(0)]],                                      \
    device const float*  log_scales      [[buffer(1)]],                                      \
    device const float4* quats           [[buffer(2)]],                                      \
    device const float*  logit_opacities [[buffer(3)]],                                      \
    device const COL_T*  colors          [[buffer(4)]],                                      \
    device const float*  eff_view        [[buffer(5)]],                                      \
    device const float*  proj            [[buffer(6)]],                                      \
    device const float*  model_mat       [[buffer(7)]],                                      \
    device const float*  cam_eye         [[buffer(8)]],                                      \
    device float*        out_depth_keys  [[buffer(9)]],                                      \
    device short4*       out_boxes       [[buffer(10)]],                                     \
    device float4*       out_splat_a     [[buffer(11)]],                                     \
    device float4*       out_splat_b     [[buffer(12)]],                                     \
    device RGB_T*        out_splat_rgb   [[buffer(13)]],                                     \
    constant int&        num_points      [[buffer(14)]],                                     \
    constant int&        width           [[buffer(15)]],                                     \
    constant int&        height          [[buffer(16)]],                                     \
    constant int&        num_tx          [[buffer(17)]],                                     \
    constant int&        num_ty          [[buffer(18)]],                                     \
    constant int&        sh_bases        [[buffer(19)]],                                     \
    constant int&        has_model       [[buffer(20)]],                                     \
    constant int&        is_ortho        [[buffer(21)]],                                     \
    constant float&      near_val        [[buffer(22)]],                                     \
    constant float&      low_pass_eps    [[buffer(23)]],                                     \
    constant float&      opacity_scale   [[buffer(24)]],                                     \
    constant float&      scale_modifier  [[buffer(25)]],                                     \
    constant int&        tile_size       [[buffer(26)]],                                     \
    uint                 gid             [[thread_position_in_grid]]                         \
) {                                                                                          \
    project_splats_impl<COL_T, RGB_T>(                                                       \
        means3d, log_scales, quats, logit_opacities, colors,                                 \
        eff_view, proj, model_mat, cam_eye,                                                  \
        out_depth_keys, out_boxes, out_splat_a, out_splat_b, out_splat_rgb,                  \
        num_points, width, height, num_tx, num_ty, sh_bases, has_model, is_ortho,            \
        near_val, low_pass_eps, opacity_scale, scale_modifier, tile_size, gid                \
    );                                                                                       \
}

DEFINE_PROJECT_KERNEL(project_splats_msl,       float, float4)
DEFINE_PROJECT_KERNEL(project_splats_f16c_msl,  half,  float4)
DEFINE_PROJECT_KERNEL(project_splats_f16r_msl,  float, half4)
DEFINE_PROJECT_KERNEL(project_splats_f16cr_msl, half,  half4)

template<typename ColorT>
inline void store_sh_grad(device ColorT* d_colors, long cb, int k, float3 v) {
    long off = cb + long(k) * 3;
    d_colors[off + 0] = ColorT(v.x);
    d_colors[off + 1] = ColorT(v.y);
    d_colors[off + 2] = ColorT(v.z);
}

template<typename ColorT>
inline void project_splats_backward_impl(
    device const float*   means3d,
    device const float*   log_scales,
    device const float4*  quats,
    device const float*   logit_opacities,
    device const ColorT*  colors,
    device const float*   eff_view,
    device const float*   proj,
    device const float*   model_mat,
    device const float*   cam_eye,
    device const float*   depth_keys,
    device const float4*  d_splat_a,
    device const float4*  d_splat_b,
    device const float4*  d_splat_rgb,
    device float*         d_means3d,
    device float*         d_log_scales,
    device float4*        d_quats,
    device float*         d_logit_opacities,
    device ColorT*        d_colors,
    constant const long*  pi,
    constant const float* pf,
    uint                  gid
) {
    // pi: [0]=num_points, [1]=width, [2]=height, [3]=sh_bases, [4]=has_model, [5]=is_ortho
    // pf: [0]=near_val, [1]=low_pass_eps, [2]=opacity_scale, [3]=scale_modifier
    int num_points = int(pi[0]);
    if (int(gid) >= num_points) {
        return;
    }
    int width      = int(pi[1]);
    int height     = int(pi[2]);
    int sh_bases   = int(pi[3]);
    int has_model  = int(pi[4]);
    int is_ortho   = int(pi[5]);

    float near_val       = pf[0];
    float low_pass_eps   = pf[1];
    float opacity_scale  = pf[2];
    float scale_modifier = pf[3];

    long b3 = long(gid) * 3;
    int col_stride = (sh_bases > 1) ? (sh_bases * 3) : 3;
    long cb = long(gid) * long(col_stride);

    if (depth_keys[gid] > 1.0f) {
        d_means3d[b3 + 0] = 0.0f;
        d_means3d[b3 + 1] = 0.0f;
        d_means3d[b3 + 2] = 0.0f;
        d_log_scales[b3 + 0] = 0.0f;
        d_log_scales[b3 + 1] = 0.0f;
        d_log_scales[b3 + 2] = 0.0f;
        d_quats[gid] = float4(0.0f);
        d_logit_opacities[gid] = 0.0f;
        for (int i = 0; i < col_stride; ++i) {
            d_colors[cb + i] = ColorT(0.0f);
        }
        return;
    }

    float4 ga = d_splat_a[gid];
    float4 gb = d_splat_b[gid];
    float3 grgb = d_splat_rgb[gid].xyz;

    float d_sx    = ga.x;
    float d_sy    = ga.y;
    float d_cxx   = ga.z;
    float d_cxy   = ga.w;
    float d_cyy   = gb.x;
    float d_opac  = gb.y;
    float d_z_ndc = gb.z;

    // 1. Recompute forward view / clip coordinates
    float3 p_local = float3(means3d[b3 + 0], means3d[b3 + 1], means3d[b3 + 2]);
    float xv_raw = p_local.x * eff_view[0]  + p_local.y * eff_view[1]  + p_local.z * eff_view[2]  + eff_view[3];
    float yv_raw = p_local.x * eff_view[4]  + p_local.y * eff_view[5]  + p_local.z * eff_view[6]  + eff_view[7];
    float zv_raw = p_local.x * eff_view[8]  + p_local.y * eff_view[9]  + p_local.z * eff_view[10] + eff_view[11];
    float wv_raw = p_local.x * eff_view[12] + p_local.y * eff_view[13] + p_local.z * eff_view[14] + eff_view[15];
    bool div_wv = (fabs(wv_raw) >= 1e-8f && wv_raw != 1.0f);
    float inv_wv = div_wv ? (1.0f / wv_raw) : 1.0f;
    float xv = xv_raw * inv_wv;
    float yv = yv_raw * inv_wv;
    float zv = zv_raw * inv_wv;

    float xc = xv * proj[0]  + yv * proj[1]  + zv * proj[2]  + proj[3];
    float yc = xv * proj[4]  + yv * proj[5]  + zv * proj[6]  + proj[7];
    float zc = xv * proj[8]  + yv * proj[9]  + zv * proj[10] + proj[11];
    float wc_raw = xv * proj[12] + yv * proj[13] + zv * proj[14] + proj[15];
    float wc = (is_ortho != 0) ? 1.0f : max(wc_raw, 1e-7f);
    float inv_wc = 1.0f / wc;
    float ndc_x = xc * inv_wc;
    float ndc_y = yc * inv_wc;
    float z_ndc = zc * inv_wc;

    float hw = 0.5f * float(width);
    float hh = 0.5f * float(height);

    // 2. Opacity backward
    float logit_o = logit_opacities[gid];
    float sig_o = 1.0f / (1.0f + exp(-logit_o));
    float raw_opac = sig_o * opacity_scale;
    float d_raw_opac = (raw_opac > 0.0f && raw_opac < 1.0f) ? d_opac : 0.0f;
    d_logit_opacities[gid] = d_raw_opac * opacity_scale * sig_o * (1.0f - sig_o);

    // 3. SH / color backward + view-direction gradient into p_local
    float3 d_p_sh = float3(0.0f);
    if (sh_bases <= 1) {
        float3 c0 = float3(float(colors[cb + 0]), float(colors[cb + 1]), float(colors[cb + 2]));
        float3 d_acc = select(float3(0.0f), grgb, c0 > 0.0f);
        d_colors[cb + 0] = ColorT(d_acc.x);
        d_colors[cb + 1] = ColorT(d_acc.y);
        d_colors[cb + 2] = ColorT(d_acc.z);
    } else {
        float3 wpt = p_local;
        float ww = 1.0f;
        bool div_ww = false;
        if (has_model != 0) {
            float wx = p_local.x * model_mat[0]  + p_local.y * model_mat[1]  + p_local.z * model_mat[2]  + model_mat[3];
            float wy = p_local.x * model_mat[4]  + p_local.y * model_mat[5]  + p_local.z * model_mat[6]  + model_mat[7];
            float wz = p_local.x * model_mat[8]  + p_local.y * model_mat[9]  + p_local.z * model_mat[10] + model_mat[11];
            ww = p_local.x * model_mat[12] + p_local.y * model_mat[13] + p_local.z * model_mat[14] + model_mat[15];
            div_ww = (fabs(ww) >= 1e-8f && ww != 1.0f);
            wpt = div_ww ? (float3(wx, wy, wz) / ww) : float3(wx, wy, wz);
        }
        float3 cam_p = float3(cam_eye[0], cam_eye[1], cam_eye[2]);
        float3 diff = wpt - cam_p;
        float diff_len = length(diff);
        float diff_denom = max(diff_len, 1e-8f);
        float3 dir_w = diff / diff_denom;
        float3 dir = dir_w;

        float3 mc0 = float3(1.0f, 0.0f, 0.0f);
        float3 mc1 = float3(0.0f, 1.0f, 0.0f);
        float3 mc2 = float3(0.0f, 0.0f, 1.0f);
        float ldir_len = 1.0f;
        if (has_model != 0) {
            mc0 = float3(model_mat[0], model_mat[4], model_mat[8]);
            mc1 = float3(model_mat[1], model_mat[5], model_mat[9]);
            mc2 = float3(model_mat[2], model_mat[6], model_mat[10]);
            mc0 /= max(length(mc0), 1e-8f);
            mc1 /= max(length(mc1), 1e-8f);
            mc2 /= max(length(mc2), 1e-8f);
            float3 ldir = float3(dot(dir_w, mc0), dot(dir_w, mc1), dot(dir_w, mc2));
            ldir_len = length(ldir);
            dir = ldir / max(ldir_len, 1e-8f);
        }

        float x = dir.x;
        float y = dir.y;
        float z = dir.z;
        float xx = x * x, yy = y * y, zz = z * z;
        float xy = x * y, yz = y * z, xz = x * z;

        float3 c0 = load_sh_coeff(colors, cb, 0);
        float3 c1 = load_sh_coeff(colors, cb, 1);
        float3 c2 = load_sh_coeff(colors, cb, 2);
        float3 c3 = load_sh_coeff(colors, cb, 3);
        float3 acc = c0 + 0.4886025119f * (-y * c1 + z * c2 - x * c3);

        float3 c4 = 0, c5 = 0, c6 = 0, c7 = 0, c8 = 0;
        float3 c9 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0, c14 = 0, c15 = 0;
        if (sh_bases >= 9) {
            c4 = load_sh_coeff(colors, cb, 4);
            c5 = load_sh_coeff(colors, cb, 5);
            c6 = load_sh_coeff(colors, cb, 6);
            c7 = load_sh_coeff(colors, cb, 7);
            c8 = load_sh_coeff(colors, cb, 8);
            acc += (
                1.0925484306f * xy * c4
                - 1.0925484306f * yz * c5
                + 0.3153915653f * (2.0f * zz - xx - yy) * c6
                - 1.0925484306f * xz * c7
                + 0.5462742153f * (xx - yy) * c8
            );
            if (sh_bases >= 16) {
                c9  = load_sh_coeff(colors, cb, 9);
                c10 = load_sh_coeff(colors, cb, 10);
                c11 = load_sh_coeff(colors, cb, 11);
                c12 = load_sh_coeff(colors, cb, 12);
                c13 = load_sh_coeff(colors, cb, 13);
                c14 = load_sh_coeff(colors, cb, 14);
                c15 = load_sh_coeff(colors, cb, 15);
                acc += (
                    -0.5900435899f * y * (3.0f * xx - yy) * c9
                    + 2.8906114426f * xy * z * c10
                    - 0.4570457995f * y * (4.0f * zz - xx - yy) * c11
                    + 0.3731763326f * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * c12
                    - 0.4570457995f * x * (4.0f * zz - xx - yy) * c13
                    + 1.4453057213f * z * (xx - yy) * c14
                    - 0.5900435899f * x * (xx - 3.0f * yy) * c15
                );
            }
        }

        float3 d_acc = select(float3(0.0f), grgb, acc > 0.0f);
        store_sh_grad(d_colors, cb, 0, d_acc);
        store_sh_grad(d_colors, cb, 1, (-0.4886025119f * y) * d_acc);
        store_sh_grad(d_colors, cb, 2, ( 0.4886025119f * z) * d_acc);
        store_sh_grad(d_colors, cb, 3, (-0.4886025119f * x) * d_acc);

        float dx_sh = -0.4886025119f * dot(d_acc, c3);
        float dy_sh = -0.4886025119f * dot(d_acc, c1);
        float dz_sh =  0.4886025119f * dot(d_acc, c2);

        if (sh_bases >= 9) {
            store_sh_grad(d_colors, cb, 4, ( 1.0925484306f * xy) * d_acc);
            store_sh_grad(d_colors, cb, 5, (-1.0925484306f * yz) * d_acc);
            store_sh_grad(d_colors, cb, 6, ( 0.3153915653f * (2.0f * zz - xx - yy)) * d_acc);
            store_sh_grad(d_colors, cb, 7, (-1.0925484306f * xz) * d_acc);
            store_sh_grad(d_colors, cb, 8, ( 0.5462742153f * (xx - yy)) * d_acc);

            float g4 = dot(d_acc, c4);
            float g5 = dot(d_acc, c5);
            float g6 = dot(d_acc, c6);
            float g7 = dot(d_acc, c7);
            float g8 = dot(d_acc, c8);
            dx_sh += 1.0925484306f * y * g4 + 0.3153915653f * (-2.0f * x) * g6 - 1.0925484306f * z * g7 + 0.5462742153f * (2.0f * x) * g8;
            dy_sh += 1.0925484306f * x * g4 - 1.0925484306f * z * g5 + 0.3153915653f * (-2.0f * y) * g6 + 0.5462742153f * (-2.0f * y) * g8;
            dz_sh += -1.0925484306f * y * g5 + 0.3153915653f * (4.0f * z) * g6 - 1.0925484306f * x * g7;

            if (sh_bases >= 16) {
                store_sh_grad(d_colors, cb, 9,  (-0.5900435899f * y * (3.0f * xx - yy)) * d_acc);
                store_sh_grad(d_colors, cb, 10, ( 2.8906114426f * xy * z) * d_acc);
                store_sh_grad(d_colors, cb, 11, (-0.4570457995f * y * (4.0f * zz - xx - yy)) * d_acc);
                store_sh_grad(d_colors, cb, 12, ( 0.3731763326f * z * (2.0f * zz - 3.0f * xx - 3.0f * yy)) * d_acc);
                store_sh_grad(d_colors, cb, 13, (-0.4570457995f * x * (4.0f * zz - xx - yy)) * d_acc);
                store_sh_grad(d_colors, cb, 14, ( 1.4453057213f * z * (xx - yy)) * d_acc);
                store_sh_grad(d_colors, cb, 15, (-0.5900435899f * x * (xx - 3.0f * yy)) * d_acc);

                float g9  = dot(d_acc, c9);
                float g10 = dot(d_acc, c10);
                float g11 = dot(d_acc, c11);
                float g12 = dot(d_acc, c12);
                float g13 = dot(d_acc, c13);
                float g14 = dot(d_acc, c14);
                float g15 = dot(d_acc, c15);

                dx_sh += -0.5900435899f * (6.0f * xy) * g9
                       +  2.8906114426f * yz * g10
                       -  0.4570457995f * (-2.0f * xy) * g11
                       +  0.3731763326f * (-6.0f * xz) * g12
                       -  0.4570457995f * (4.0f * zz - 3.0f * xx - yy) * g13
                       +  1.4453057213f * (2.0f * xz) * g14
                       -  0.5900435899f * (3.0f * xx - 3.0f * yy) * g15;

                dy_sh += -0.5900435899f * (3.0f * xx - 3.0f * yy) * g9
                       +  2.8906114426f * xz * g10
                       -  0.4570457995f * (4.0f * zz - xx - 3.0f * yy) * g11
                       +  0.3731763326f * (-6.0f * yz) * g12
                       -  0.4570457995f * (-2.0f * xy) * g13
                       +  1.4453057213f * (-2.0f * yz) * g14
                       -  0.5900435899f * (-6.0f * xy) * g15;

                dz_sh +=  2.8906114426f * xy * g10
                       -  0.4570457995f * (8.0f * yz) * g11
                       +  0.3731763326f * (6.0f * zz - 3.0f * xx - 3.0f * yy) * g12
                       -  0.4570457995f * (8.0f * xz) * g13
                       +  1.4453057213f * (xx - yy) * g14;
            }
        }

        float3 d_dir = float3(dx_sh, dy_sh, dz_sh);
        float3 d_dir_w = d_dir;
        if (has_model != 0) {
            float3 d_ldir = (ldir_len >= 1e-8f) ? ((d_dir - dot(d_dir, dir) * dir) / ldir_len) : (d_dir / 1e-8f);
            d_dir_w = d_ldir.x * mc0 + d_ldir.y * mc1 + d_ldir.z * mc2;
        }
        float3 d_wpt = (diff_len >= 1e-8f) ? ((d_dir_w - dot(d_dir_w, dir_w) * dir_w) / diff_len) : (d_dir_w / 1e-8f);
        if (has_model != 0) {
            float inv_ww = div_ww ? (1.0f / ww) : 1.0f;
            float3 d_wxyz = d_wpt * inv_ww;
            float d_ww = div_ww ? (-dot(d_wpt, wpt) * inv_ww) : 0.0f;
            d_p_sh.x = d_wxyz.x * model_mat[0] + d_wxyz.y * model_mat[4] + d_wxyz.z * model_mat[8]  + d_ww * model_mat[12];
            d_p_sh.y = d_wxyz.x * model_mat[1] + d_wxyz.y * model_mat[5] + d_wxyz.z * model_mat[9]  + d_ww * model_mat[13];
            d_p_sh.z = d_wxyz.x * model_mat[2] + d_wxyz.y * model_mat[6] + d_wxyz.z * model_mat[10] + d_ww * model_mat[14];
        } else {
            d_p_sh = d_wpt;
        }
    }

    // 4. EWA Jacobian & 2D covariance forward + backward
    float3 w_row0 = float3(eff_view[0], eff_view[1], eff_view[2]);
    float3 w_row1 = float3(eff_view[4], eff_view[5], eff_view[6]);
    float3 w_row2 = float3(eff_view[8], eff_view[9], eff_view[10]);

    float3 jw0, jw1;
    float p00 = 1.0f, p11 = 1.0f, fx = 0.0f, fy = 0.0f;
    float d_depth = 1.0f, inv_d = 1.0f, inv_d2 = 1.0f;
    float ux = 0.0f, uy = 0.0f, tx_c = 0.0f, ty_c = 0.0f;
    float cx_lo = 0.0f, cx_hi = 0.0f, cy_lo = 0.0f, cy_hi = 0.0f;

    if (is_ortho != 0) {
        jw0 = (hw * proj[0]) * w_row0;
        jw1 = (-hh * proj[5]) * w_row1;
    } else {
        p00 = max(proj[0], 1e-6f);
        p11 = max(proj[5], 1e-6f);
        fx = hw * p00;
        fy = hh * p11;
        float lim_x = 1.3f / p00;
        float lim_y = 1.3f / p11;
        cx_lo = proj[2] / p00 - lim_x;
        cx_hi = proj[2] / p00 + lim_x;
        cy_lo = proj[6] / p11 - lim_y;
        cy_hi = proj[6] / p11 + lim_y;

        d_depth = max(-zv, near_val);
        inv_d = 1.0f / d_depth;
        inv_d2 = inv_d * inv_d;
        ux = xv * inv_d;
        uy = yv * inv_d;
        tx_c = clamp(ux, cx_lo, cx_hi);
        ty_c = clamp(uy, cy_lo, cy_hi);
        float tx = tx_c * d_depth;
        float ty = ty_c * d_depth;

        jw0 = (fx * inv_d) * w_row0 + (fx * tx * inv_d2) * w_row2;
        jw1 = (-fy * inv_d) * w_row1 + (-fy * ty * inv_d2) * w_row2;
    }

    float3 ls = float3(log_scales[b3 + 0], log_scales[b3 + 1], log_scales[b3 + 2]);
    float3 raw_s = exp(ls) * scale_modifier;
    float3 s = clamp(raw_s, 1e-4f, 5.0f);

    float4 q_raw = quats[gid];
    float q_norm = length(q_raw);
    float q_len = max(q_norm, 1e-8f);
    float qw = q_raw.x / q_len;
    float qx = q_raw.y / q_len;
    float qy = q_raw.z / q_len;
    float qz = q_raw.w / q_len;

    float3 R0 = float3(1.0f - 2.0f * (qy * qy + qz * qz), 2.0f * (qx * qy + qw * qz), 2.0f * (qx * qz - qw * qy));
    float3 R1 = float3(2.0f * (qx * qy - qw * qz), 1.0f - 2.0f * (qx * qx + qz * qz), 2.0f * (qy * qz + qw * qx));
    float3 R2 = float3(2.0f * (qx * qz + qw * qy), 2.0f * (qy * qz - qw * qx), 1.0f - 2.0f * (qx * qx + qy * qy));

    float3 r_col0 = R0 * s.x;
    float3 r_col1 = R1 * s.y;
    float3 r_col2 = R2 * s.z;

    float u0 = dot(jw0, r_col0);
    float u1 = dot(jw0, r_col1);
    float u2 = dot(jw0, r_col2);
    float v0 = dot(jw1, r_col0);
    float v1 = dot(jw1, r_col1);
    float v2 = dot(jw1, r_col2);

    float cov_xx = (u0 * u0 + u1 * u1 + u2 * u2) + low_pass_eps;
    float cov_xy = (u0 * v0 + u1 * v1 + u2 * v2);
    float cov_yy = (v0 * v0 + v1 * v1 + v2 * v2) + low_pass_eps;

    float det_raw = cov_xx * cov_yy - cov_xy * cov_xy;
    float det = max(det_raw, 1e-6f);
    float inv_det = 1.0f / det;

    float d_inv_det = d_cxx * cov_yy - d_cxy * cov_xy + d_cyy * cov_xx;
    float d_det = (det_raw > 1e-6f) ? (-d_inv_det * inv_det * inv_det) : 0.0f;
    float d_cov_xx = d_cyy * inv_det + d_det * cov_yy;
    float d_cov_yy = d_cxx * inv_det + d_det * cov_xx;
    float d_cov_xy = -d_cxy * inv_det - 2.0f * d_det * cov_xy;

    float d_u0 = 2.0f * d_cov_xx * u0 + d_cov_xy * v0;
    float d_u1 = 2.0f * d_cov_xx * u1 + d_cov_xy * v1;
    float d_u2 = 2.0f * d_cov_xx * u2 + d_cov_xy * v2;
    float d_v0 = 2.0f * d_cov_yy * v0 + d_cov_xy * u0;
    float d_v1 = 2.0f * d_cov_yy * v1 + d_cov_xy * u1;
    float d_v2 = 2.0f * d_cov_yy * v2 + d_cov_xy * u2;

    float3 d_jw0 = d_u0 * r_col0 + d_u1 * r_col1 + d_u2 * r_col2;
    float3 d_jw1 = d_v0 * r_col0 + d_v1 * r_col1 + d_v2 * r_col2;

    float3 d_r_col0 = d_u0 * jw0 + d_v0 * jw1;
    float3 d_r_col1 = d_u1 * jw0 + d_v1 * jw1;
    float3 d_r_col2 = d_u2 * jw0 + d_v2 * jw1;

    // Scales backward
    float3 d_s = float3(dot(d_r_col0, R0), dot(d_r_col1, R1), dot(d_r_col2, R2));
    d_log_scales[b3 + 0] = (raw_s.x > 1e-4f && raw_s.x < 5.0f) ? (d_s.x * raw_s.x) : 0.0f;
    d_log_scales[b3 + 1] = (raw_s.y > 1e-4f && raw_s.y < 5.0f) ? (d_s.y * raw_s.y) : 0.0f;
    d_log_scales[b3 + 2] = (raw_s.z > 1e-4f && raw_s.z < 5.0f) ? (d_s.z * raw_s.z) : 0.0f;

    // Quaternion backward
    float3 dR0 = d_r_col0 * s.x;
    float3 dR1 = d_r_col1 * s.y;
    float3 dR2 = d_r_col2 * s.z;
    float d_qw = 2.0f * (dR0.y * qz - dR0.z * qy - dR1.x * qz + dR1.z * qx + dR2.x * qy - dR2.y * qx);
    float d_qx = 2.0f * (dR0.y * qy + dR0.z * qz + dR1.x * qy - 2.0f * dR1.y * qx + dR1.z * qw + dR2.x * qz - dR2.y * qw - 2.0f * dR2.z * qx);
    float d_qy = 2.0f * (-2.0f * dR0.x * qy + dR0.y * qx - dR0.z * qw + dR1.x * qx + dR1.z * qz + dR2.x * qw + dR2.y * qz - 2.0f * dR2.z * qy);
    float d_qz = 2.0f * (-2.0f * dR0.x * qz + dR0.y * qw + dR0.z * qx - dR1.x * qw - 2.0f * dR1.y * qz + dR1.z * qy + dR2.x * qx + dR2.y * qy);
    float4 dq_u = float4(d_qw, d_qx, d_qy, d_qz);
    float4 q_u = float4(qw, qx, qy, qz);
    d_quats[gid] = (q_norm >= 1e-8f) ? ((dq_u - dot(dq_u, q_u) * q_u) / q_norm) : (dq_u / 1e-8f);

    // 5. View-space (xv, yv, zv) backward from EWA Jacobian + screen projection
    float d_xv = 0.0f;
    float d_yv = 0.0f;
    float d_zv = 0.0f;

    if (is_ortho == 0) {
        float g00 = dot(d_jw0, w_row0);
        float g02 = dot(d_jw0, w_row2);
        float g11 = dot(d_jw1, w_row1);
        float g12 = dot(d_jw1, w_row2);

        float d_tx_c = g02 * (fx * inv_d);
        float d_ty_c = g12 * (-fy * inv_d);
        float d_inv_d = g00 * fx + g02 * (fx * tx_c) + g11 * (-fy) + g12 * (-fy * ty_c);

        if (ux > cx_lo && ux < cx_hi) {
            d_xv += d_tx_c * inv_d;
            d_inv_d += d_tx_c * xv;
        }
        if (uy > cy_lo && uy < cy_hi) {
            d_yv += d_ty_c * inv_d;
            d_inv_d += d_ty_c * yv;
        }
        float d_d = -d_inv_d * inv_d2;
        if (-zv > near_val) {
            d_zv += -d_d;
        }
    }

    float d_ndc_x = d_sx * hw;
    float d_ndc_y = -d_sy * hh;
    float d_xc = d_ndc_x * inv_wc;
    float d_yc = d_ndc_y * inv_wc;
    float d_zc = d_z_ndc * inv_wc;
    float d_wc = (is_ortho == 0 && wc_raw > 1e-7f)
        ? (-(d_ndc_x * ndc_x + d_ndc_y * ndc_y + d_z_ndc * z_ndc) * inv_wc)
        : 0.0f;

    d_xv += d_xc * proj[0] + d_yc * proj[4] + d_zc * proj[8]  + d_wc * proj[12];
    d_yv += d_xc * proj[1] + d_yc * proj[5] + d_zc * proj[9]  + d_wc * proj[13];
    d_zv += d_xc * proj[2] + d_yc * proj[6] + d_zc * proj[10] + d_wc * proj[14];

    float d_xv_r = d_xv * inv_wv;
    float d_yv_r = d_yv * inv_wv;
    float d_zv_r = d_zv * inv_wv;
    float d_wv_r = div_wv ? (-(d_xv * xv + d_yv * yv + d_zv * zv) * inv_wv) : 0.0f;

    float d_px = d_xv_r * eff_view[0] + d_yv_r * eff_view[4] + d_zv_r * eff_view[8]  + d_wv_r * eff_view[12] + d_p_sh.x;
    float d_py = d_xv_r * eff_view[1] + d_yv_r * eff_view[5] + d_zv_r * eff_view[9]  + d_wv_r * eff_view[13] + d_p_sh.y;
    float d_pz = d_xv_r * eff_view[2] + d_yv_r * eff_view[6] + d_zv_r * eff_view[10] + d_wv_r * eff_view[14] + d_p_sh.z;

    d_means3d[b3 + 0] = d_px;
    d_means3d[b3 + 1] = d_py;
    d_means3d[b3 + 2] = d_pz;
}

#define DEFINE_PROJECT_BWD_KERNEL(NAME, COL_T)                                              \
kernel void NAME(                                                                            \
    device const float*   means3d           [[buffer(0)]],                                   \
    device const float*   log_scales        [[buffer(1)]],                                   \
    device const float4*  quats             [[buffer(2)]],                                   \
    device const float*   logit_opacities   [[buffer(3)]],                                   \
    device const COL_T*   colors            [[buffer(4)]],                                   \
    device const float*   eff_view          [[buffer(5)]],                                   \
    device const float*   proj              [[buffer(6)]],                                   \
    device const float*   model_mat         [[buffer(7)]],                                   \
    device const float*   cam_eye           [[buffer(8)]],                                   \
    device const float*   depth_keys        [[buffer(9)]],                                   \
    device const float4*  d_splat_a         [[buffer(10)]],                                  \
    device const float4*  d_splat_b         [[buffer(11)]],                                  \
    device const float4*  d_splat_rgb       [[buffer(12)]],                                  \
    device float*         d_means3d         [[buffer(13)]],                                  \
    device float*         d_log_scales      [[buffer(14)]],                                  \
    device float4*        d_quats           [[buffer(15)]],                                  \
    device float*         d_logit_opacities [[buffer(16)]],                                  \
    device COL_T*         d_colors          [[buffer(17)]],                                  \
    constant const long*  pi                [[buffer(18)]],                                  \
    constant const float* pf                [[buffer(19)]],                                  \
    uint                  gid               [[thread_position_in_grid]]                      \
) {                                                                                          \
    project_splats_backward_impl<COL_T>(                                                     \
        means3d, log_scales, quats, logit_opacities, colors,                                 \
        eff_view, proj, model_mat, cam_eye, depth_keys,                                      \
        d_splat_a, d_splat_b, d_splat_rgb,                                                   \
        d_means3d, d_log_scales, d_quats, d_logit_opacities, d_colors,                       \
        pi, pf, gid                                                                          \
    );                                                                                       \
}

DEFINE_PROJECT_BWD_KERNEL(project_splats_backward_msl,      float)
DEFINE_PROJECT_BWD_KERNEL(project_splats_backward_f16c_msl, half)

kernel void count_tile_chunks_msl(
    device const long*   depth_order       [[buffer(0)]],
    device const float*  depth_keys        [[buffer(1)]],
    device const short4* boxes             [[buffer(2)]],
    device atomic_int*   tile_chunk_counts [[buffer(3)]],
    constant int&        num_points        [[buffer(4)]],
    constant int&        num_tx            [[buffer(5)]],
    constant int&        num_chunks        [[buffer(6)]],
    constant int&        chunk_size        [[buffer(7)]],
    uint                 gid               [[thread_position_in_grid]]
) {
    int rank = int(gid);
    if (rank >= num_points) {
        return;
    }
    uint splat_id = uint(depth_order[rank]);
    if (depth_keys[splat_id] > 1.0f) {
        return;
    }
    short4 box = boxes[splat_id];
    int tx0 = int(box.x);
    int tx1 = int(box.y);
    int ty0 = int(box.z);
    int ty1 = int(box.w);
    if (tx0 > tx1 || ty0 > ty1) {
        return;
    }
    int g = rank / chunk_size;
    for (int ty = ty0; ty <= ty1; ++ty) {
        int row_base = ty * num_tx;
        for (int tx = tx0; tx <= tx1; ++tx) {
            int idx = (row_base + tx) * num_chunks + g;
            atomic_fetch_add_explicit(&tile_chunk_counts[idx], 1, memory_order_relaxed);
        }
    }
}

kernel void scatter_tile_chunks_msl(
    device const long*   depth_order     [[buffer(0)]],
    device const float*  depth_keys      [[buffer(1)]],
    device const short4* boxes           [[buffer(2)]],
    device int*          tile_chunk_rem  [[buffer(3)]],
    device const int*    incl_offsets    [[buffer(4)]],
    device int*          tile_splat_list [[buffer(5)]],
    constant int&        num_points      [[buffer(6)]],
    constant int&        num_tx          [[buffer(7)]],
    constant int&        num_chunks      [[buffer(8)]],
    constant int&        chunk_size      [[buffer(9)]],
    constant int&        max_pairs       [[buffer(10)]],
    uint                 tid             [[thread_position_in_threadgroup]],
    uint                 tgid            [[threadgroup_position_in_grid]]
) {
    threadgroup uint   tg_splat_id[256];
    threadgroup short4 tg_box[256];

    int g = int(tgid);
    if (g >= num_chunks) {
        return;
    }
    int lane = int(tid);
    int r_start = g * chunk_size;
    int r_end = min(r_start + chunk_size, num_points);

    for (int sub = r_start; sub < r_end; sub += 256) {
        int batch_len = min(256, r_end - sub);
        for (int i = lane; i < batch_len; i += 32) {
            uint sid = uint(depth_order[sub + i]);
            tg_splat_id[i] = sid;
            tg_box[i] = (depth_keys[sid] <= 1.0f) ? boxes[sid] : short4(1, 0, 1, 0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (batch_len > 0 && tg_box[0].x > tg_box[0].y) {
            break;
        }

        for (int k = 0; k < batch_len; ++k) {
            short4 box = tg_box[k];
            int tx0 = int(box.x);
            int tx1 = int(box.y);
            if (tx0 > tx1) {
                continue;
            }
            int ty0 = int(box.z);
            int ty1 = int(box.w);
            int sid = int(tg_splat_id[k]);

            for (int ty = ty0; ty <= ty1; ++ty) {
                int row_base = ty * num_tx;
                int first_rem = (tx0 + ty * 13) & 31;
                int delta = (lane - first_rem) & 31;
                for (int tx = tx0 + delta; tx <= tx1; tx += 32) {
                    int idx = (row_base + tx) * num_chunks + g;
                    int rem = tile_chunk_rem[idx];
                    int slot = incl_offsets[idx] - rem;
                    tile_chunk_rem[idx] = rem - 1;
                    if (slot >= 0 && slot < max_pairs) {
                        tile_splat_list[slot] = sid;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template<int TILE_SIZE, bool SAVE_GRAD_STATE, typename RgbT>
inline void composite_splat_tiles_impl(
    device const int*    tile_splat_list,
    device const int*    incl_or_ends,
    device const float4* splat_a,
    device const float4* splat_b,
    device const RgbT*   splat_rgb,
    device const float4* fb_color,
    device const float*  fb_depth,
    device float4*       out_color,
    device float*        out_depth,
    device float*        out_final_T,
    device int*          out_last_contrib,
    int                  width,
    int                  height,
    int                  num_tx,
    int                  num_chunks,
    int                  max_pairs,
    int                  depth_test,
    int                  write_depth,
    float                depth_alpha_thresh,
    uint2                gid,
    uint2                tid,
    uint2                tgid,
    uint                 simd_lane,
    uint                 simd_gid,
    uint                 num_simds,
    threadgroup atomic_uint* tg_alive,
    threadgroup float*       tg_simd_max,
    threadgroup float*       tg_stop_depth,
    threadgroup float4*      shared_a,
    threadgroup float4*      shared_b,
    threadgroup RgbT*        shared_rgb
) {
    constexpr uint BATCH = uint(TILE_SIZE * TILE_SIZE);
    uint tid_linear = tid.y * uint(TILE_SIZE) + tid.x;
    int px_i = int(gid.x);
    int py_i = int(gid.y);
    bool in_bounds = (px_i < width) && (py_i < height);
    int pix = py_i * width + px_i;

    int tile_id = int(tgid.y) * num_tx + int(tgid.x);
    int raw_start;
    int raw_end;
    if (SAVE_GRAD_STATE) {
        raw_start = (tile_id == 0) ? 0 : incl_or_ends[tile_id - 1];
        raw_end   = incl_or_ends[tile_id];
    } else {
        raw_start = (tile_id == 0) ? 0 : incl_or_ends[tile_id * num_chunks - 1];
        raw_end   = incl_or_ends[(tile_id + 1) * num_chunks - 1];
    }
    int t_start = clamp(raw_start, 0, max_pairs);
    int t_end   = clamp(raw_end, t_start, max_pairs);

    if (t_start == t_end) {
        if (in_bounds) {
            out_color[pix] = fb_color[pix];
            if (write_depth != 0) {
                out_depth[pix] = fb_depth[pix];
            }
            if (SAVE_GRAD_STATE) {
                out_final_T[pix] = 1.0f;
                out_last_contrib[pix] = -1;
            }
        }
        return;
    }

    float px = float(px_i) + 0.5f;
    float py = float(py_i) + 0.5f;
    float fb_d = in_bounds ? fb_depth[pix] : 1.0f;
    float cur_out_d = fb_d;
    float stop_depth = 1.0f;

    if (depth_test != 0) {
        float lane_max = simd_max(in_bounds ? fb_d : 0.0f);
        if (simd_lane == 0u) {
            tg_simd_max[simd_gid] = lane_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid_linear == 0u) {
            float tmax = tg_simd_max[0];
            for (uint s = 1u; s < num_simds; ++s) {
                tmax = max(tmax, tg_simd_max[s]);
            }
            *tg_stop_depth = min(tmax, 1.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stop_depth = *tg_stop_depth;
    }

    constexpr float T_STOP = SAVE_GRAD_STATE ? 1e-4f : 1e-5f;
    float3 acc_rgb = float3(0.0f);
    float acc_depth = 0.0f;
    float T = 1.0f;
    int my_last = -1;

    for (int base = t_start; base < t_end; base += int(BATCH)) {
        uint batch_count = uint(min(int(BATCH), t_end - base));
        if (tid_linear < batch_count) {
            uint sid = uint(tile_splat_list[base + int(tid_linear)]);
            shared_a[tid_linear]   = splat_a[sid];
            shared_b[tid_linear]   = splat_b[sid];
            shared_rgb[tid_linear] = splat_rgb[sid];
        }
        if (base + int(BATCH) < t_end && tid_linear == 0u) {
            atomic_store_explicit(tg_alive, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (shared_b[0].z > stop_depth) {
            break;
        }

        if (in_bounds && T > T_STOP) {
            for (uint k = 0u; k < batch_count; ++k) {
                float4 sb = shared_b[k];
                if (depth_test == 0 || sb.z <= fb_d) {
                    float4 sa = shared_a[k];
                    float dx = px - sa.x;
                    float dy = py - sa.y;
                    float raw_power = -0.5f * (sa.z * (dx * dx) + 2.0f * sa.w * (dx * dy) + sb.x * (dy * dy));
                    if (raw_power >= -9.0f) {
                        float power = min(raw_power, 0.0f);
                        float alpha = clamp(sb.y * exp(power), 0.0f, 1.0f - 1e-6f);
                        float w = T * alpha;
                        acc_rgb += w * float3(shared_rgb[k].xyz);
                        if (write_depth == 2) {
                            acc_depth += w * sb.z;
                        }
                        float one_m_a = 1.0f - alpha;
                        T *= one_m_a;
                        if (SAVE_GRAD_STATE) {
                            my_last = base + int(k);
                        }
                        if (write_depth == 1 && alpha >= depth_alpha_thresh) {
                            cur_out_d = min(cur_out_d, sb.z);
                        }
                        if (T <= T_STOP) {
                            break;
                        }
                    }
                }
            }
        }

        if (base + int(BATCH) < t_end) {
            bool any_lane_alive = simd_any(in_bounds && T > 1e-4f);
            if (simd_lane == 0u && any_lane_alive) {
                atomic_store_explicit(tg_alive, 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (atomic_load_explicit(tg_alive, memory_order_relaxed) == 0u) {
                break;
            }
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (in_bounds) {
        float4 bg = fb_color[pix];
        float3 final_rgb = acc_rgb + T * bg.xyz;
        float final_a = (1.0f - T) + T * bg.w;
        out_color[pix] = float4(final_rgb, final_a);
        if (write_depth == 1) {
            out_depth[pix] = cur_out_d;
        } else if (write_depth == 2) {
            out_depth[pix] = acc_depth + T * fb_d;
        }
        if (SAVE_GRAD_STATE) {
            out_final_T[pix] = T;
            out_last_contrib[pix] = my_last;
        }
    }
}

#define DEFINE_COMPOSITE_INF_KERNEL(NAME, TS, BATCH_N, RGB_T)                               \
kernel void NAME(                                                                            \
    device const int*    tile_splat_list    [[buffer(0)]],                                   \
    device const int*    incl_offsets       [[buffer(1)]],                                   \
    device const float4* splat_a            [[buffer(2)]],                                   \
    device const float4* splat_b            [[buffer(3)]],                                   \
    device const RGB_T*  splat_rgb          [[buffer(4)]],                                   \
    device const float4* fb_color           [[buffer(5)]],                                   \
    device const float*  fb_depth           [[buffer(6)]],                                   \
    device float4*       out_color          [[buffer(7)]],                                   \
    device float*        out_depth          [[buffer(8)]],                                   \
    constant int&        width              [[buffer(9)]],                                   \
    constant int&        height             [[buffer(10)]],                                  \
    constant int&        num_tx             [[buffer(11)]],                                  \
    constant int&        num_chunks         [[buffer(12)]],                                  \
    constant int&        max_pairs          [[buffer(13)]],                                  \
    constant int&        depth_test         [[buffer(14)]],                                  \
    constant int&        write_depth        [[buffer(15)]],                                  \
    constant float&      depth_alpha_thresh [[buffer(16)]],                                  \
    uint2                gid                [[thread_position_in_grid]],                     \
    uint2                tid                [[thread_position_in_threadgroup]],              \
    uint2                tgid               [[threadgroup_position_in_grid]],                \
    uint                 simd_lane          [[thread_index_in_simdgroup]],                   \
    uint                 simd_gid           [[simdgroup_index_in_threadgroup]],              \
    uint                 num_simds          [[simdgroups_per_threadgroup]]                   \
) {                                                                                          \
    threadgroup atomic_uint tg_alive;                                                        \
    threadgroup float       tg_simd_max[16];                                                 \
    threadgroup float       tg_stop_depth;                                                   \
    threadgroup float4      shared_a[BATCH_N];                                               \
    threadgroup float4      shared_b[BATCH_N];                                               \
    threadgroup RGB_T       shared_rgb[BATCH_N];                                             \
    composite_splat_tiles_impl<TS, false, RGB_T>(                                            \
        tile_splat_list, incl_offsets, splat_a, splat_b, splat_rgb,                          \
        fb_color, fb_depth, out_color, out_depth, nullptr, nullptr,                          \
        width, height, num_tx, num_chunks, max_pairs, depth_test, write_depth,               \
        depth_alpha_thresh, gid, tid, tgid, simd_lane, simd_gid, num_simds,                  \
        &tg_alive, tg_simd_max, &tg_stop_depth, shared_a, shared_b, shared_rgb               \
    );                                                                                       \
}

#define DEFINE_COMPOSITE_FWD_GRAD_KERNEL(NAME, TS, BATCH_N, RGB_T)                          \
kernel void NAME(                                                                            \
    device const int*     tile_splat_list  [[buffer(0)]],                                    \
    device const int*     tile_ends        [[buffer(1)]],                                    \
    device const float4*  splat_a          [[buffer(2)]],                                    \
    device const float4*  splat_b          [[buffer(3)]],                                    \
    device const RGB_T*   splat_rgb        [[buffer(4)]],                                    \
    device const float4*  fb_color         [[buffer(5)]],                                    \
    device const float*   fb_depth         [[buffer(6)]],                                    \
    device float4*        out_color        [[buffer(7)]],                                    \
    device float*         out_depth        [[buffer(8)]],                                    \
    device float*         out_final_T      [[buffer(9)]],                                    \
    device int*           out_last_contrib [[buffer(10)]],                                   \
    constant const long*  pi               [[buffer(11)]],                                   \
    constant const float* pf               [[buffer(12)]],                                   \
    uint2                 gid              [[thread_position_in_grid]],                      \
    uint2                 tid              [[thread_position_in_threadgroup]],               \
    uint2                 tgid             [[threadgroup_position_in_grid]],                 \
    uint                  simd_lane        [[thread_index_in_simdgroup]],                    \
    uint                  simd_gid         [[simdgroup_index_in_threadgroup]],               \
    uint                  num_simds        [[simdgroups_per_threadgroup]]                    \
) {                                                                                          \
    threadgroup atomic_uint tg_alive;                                                        \
    threadgroup float       tg_simd_max[16];                                                 \
    threadgroup float       tg_stop_depth;                                                   \
    threadgroup float4      shared_a[BATCH_N];                                               \
    threadgroup float4      shared_b[BATCH_N];                                               \
    threadgroup RGB_T       shared_rgb[BATCH_N];                                             \
    composite_splat_tiles_impl<TS, true, RGB_T>(                                             \
        tile_splat_list, tile_ends, splat_a, splat_b, splat_rgb,                             \
        fb_color, fb_depth, out_color, out_depth, out_final_T, out_last_contrib,             \
        int(pi[0]), int(pi[1]), int(pi[2]), 1, int(pi[3]), int(pi[4]), int(pi[5]), pf[0],    \
        gid, tid, tgid, simd_lane, simd_gid, num_simds,                                      \
        &tg_alive, tg_simd_max, &tg_stop_depth, shared_a, shared_b, shared_rgb               \
    );                                                                                       \
}

DEFINE_COMPOSITE_INF_KERNEL(composite_splat_tiles_msl,           16, 256, float4)
DEFINE_COMPOSITE_INF_KERNEL(composite_splat_tiles_8_msl,          8,  64, float4)
DEFINE_COMPOSITE_INF_KERNEL(composite_splat_tiles_fp16_16_msl,   16, 256, half4)
DEFINE_COMPOSITE_INF_KERNEL(composite_splat_tiles_fp16_8_msl,     8,  64, half4)

DEFINE_COMPOSITE_FWD_GRAD_KERNEL(composite_splat_fwd_grad_16_msl,      16, 256, float4)
DEFINE_COMPOSITE_FWD_GRAD_KERNEL(composite_splat_fwd_grad_8_msl,        8,  64, float4)
DEFINE_COMPOSITE_FWD_GRAD_KERNEL(composite_splat_fwd_grad_fp16_16_msl, 16, 256, half4)
DEFINE_COMPOSITE_FWD_GRAD_KERNEL(composite_splat_fwd_grad_fp16_8_msl,   8,  64, half4)

template<int TILE_SIZE, typename RgbT>
inline void composite_splat_bwd_impl(
    device const int*     tile_splat_list,
    device const int*     tile_ends,
    device const float4*  splat_a,
    device const float4*  splat_b,
    device const RgbT*    splat_rgb,
    device const float4*  fb_color,
    device const float*   fb_depth,
    device const float*   final_T_buf,
    device const int*     last_contrib_buf,
    device const float4*  grad_out_color,
    device const float*   grad_out_depth,
    device atomic_float*  d_splat_a,
    device atomic_float*  d_splat_b,
    device atomic_float*  d_splat_rgb,
    device float4*        grad_fb_color,
    device float*         grad_fb_depth,
    constant const long*  pi,
    uint2                 gid,
    uint2                 tid,
    uint2                 tgid,
    uint                  simd_lane,
    uint                  simd_gid,
    uint                  num_simds,
    threadgroup int*      tg_simd_max,
    threadgroup int*      tg_max_last,
    threadgroup int*      shared_sid,
    threadgroup float4*   shared_a,
    threadgroup float4*   shared_b,
    threadgroup RgbT*     shared_rgb
) {
    // pi: [0]=W, [1]=H, [2]=num_tx, [3]=max_pairs, [4]=depth_test,
    //     [5]=has_grad_c, [6]=has_grad_d, [7]=need_fb_c_grad, [8]=need_fb_d_grad
    constexpr uint BATCH = uint(TILE_SIZE * TILE_SIZE);
    int width          = int(pi[0]);
    int height         = int(pi[1]);
    int num_tx         = int(pi[2]);
    int max_pairs      = int(pi[3]);
    int depth_test     = int(pi[4]);
    int has_grad_c     = int(pi[5]);
    int has_grad_d     = int(pi[6]);
    int need_fb_c_grad = int(pi[7]);
    int need_fb_d_grad = int(pi[8]);

    uint tid_linear = tid.y * uint(TILE_SIZE) + tid.x;
    int px_i = int(gid.x);
    int py_i = int(gid.y);
    bool in_bounds = (px_i < width) && (py_i < height);
    int pix = py_i * width + px_i;

    float T = in_bounds ? final_T_buf[pix] : 1.0f;
    int my_last = in_bounds ? last_contrib_buf[pix] : -1;
    float4 g_col = (in_bounds && has_grad_c != 0) ? grad_out_color[pix] : float4(0.0f);
    float3 g_rgb = g_col.xyz;
    float g_a = g_col.w;
    float g_d = (in_bounds && has_grad_d != 0) ? grad_out_depth[pix] : 0.0f;

    if (in_bounds) {
        if (need_fb_c_grad != 0) {
            grad_fb_color[pix] = T * g_col;
        }
        if (need_fb_d_grad != 0) {
            grad_fb_depth[pix] = T * g_d;
        }
    }

    int tile_id = int(tgid.y) * num_tx + int(tgid.x);
    int raw_start = (tile_id == 0) ? 0 : tile_ends[tile_id - 1];
    int raw_end   = tile_ends[tile_id];
    int t_start   = clamp(raw_start, 0, max_pairs);
    int t_end     = clamp(raw_end, t_start, max_pairs);
    if (t_start == t_end) {
        return;
    }

    int lane_max = simd_max(my_last);
    if (simd_lane == 0u) {
        tg_simd_max[simd_gid] = lane_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid_linear == 0u) {
        int tmax = tg_simd_max[0];
        for (uint s = 1u; s < num_simds; ++s) {
            tmax = max(tmax, tg_simd_max[s]);
        }
        *tg_max_last = min(tmax, t_end - 1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int max_last = *tg_max_last;
    if (max_last < t_start) {
        return;
    }

    float px = float(px_i) + 0.5f;
    float py = float(py_i) + 0.5f;
    float4 bg = in_bounds ? fb_color[pix] : float4(0.0f);
    float fb_d = in_bounds ? fb_depth[pix] : 1.0f;

    float3 accum_rgb = bg.xyz;
    float accum_a = bg.w;
    float accum_d = fb_d;

    for (int batch_end = max_last + 1; batch_end > t_start; batch_end -= int(BATCH)) {
        int batch_start = max(t_start, batch_end - int(BATCH));
        int batch_len = batch_end - batch_start;
        if (int(tid_linear) < batch_len) {
            int sid = tile_splat_list[batch_start + int(tid_linear)];
            shared_sid[tid_linear] = sid;
            shared_a[tid_linear]   = splat_a[sid];
            shared_b[tid_linear]   = splat_b[sid];
            shared_rgb[tid_linear] = splat_rgb[sid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int k = batch_len - 1; k >= 0; --k) {
            int global_j = batch_start + k;
            float4 sa = shared_a[k];
            float4 sb = shared_b[k];
            float dx = px - sa.x;
            float dy = py - sa.y;
            float raw_power = -0.5f * (sa.z * (dx * dx) + 2.0f * sa.w * (dx * dy) + sb.x * (dy * dy));
            bool hit = in_bounds && (global_j <= my_last) && (depth_test == 0 || sb.z <= fb_d) && (raw_power >= -9.0f);

            float d_sx = 0.0f, d_sy = 0.0f, d_cxx = 0.0f, d_cxy = 0.0f;
            float d_cyy = 0.0f, d_opac = 0.0f, d_z = 0.0f;
            float d_r = 0.0f, d_g = 0.0f, d_b = 0.0f;

            if (hit) {
                float power = min(raw_power, 0.0f);
                float G = exp(power);
                float raw_alpha = sb.y * G;
                float alpha = clamp(raw_alpha, 0.0f, 1.0f - 1e-6f);
                float one_m_a = 1.0f - alpha;
                T = T / one_m_a;

                float w = T * alpha;
                float3 sc = float3(shared_rgb[k].xyz);
                d_r = w * g_rgb.x;
                d_g = w * g_rgb.y;
                d_b = w * g_rgb.z;
                if (has_grad_d != 0) {
                    d_z = w * g_d;
                }

                float d_alpha = T * (
                    dot(g_rgb, sc - accum_rgb)
                    + g_a * (1.0f - accum_a)
                    + ((has_grad_d != 0) ? (g_d * (sb.z - accum_d)) : 0.0f)
                );

                accum_rgb = alpha * sc + one_m_a * accum_rgb;
                accum_a   = alpha + one_m_a * accum_a;
                if (has_grad_d != 0) {
                    accum_d = alpha * sb.z + one_m_a * accum_d;
                }

                bool alpha_active = (raw_alpha > 0.0f) && (raw_alpha < (1.0f - 1e-6f));
                float d_raw_alpha = alpha_active ? d_alpha : 0.0f;
                d_opac = d_raw_alpha * G;
                float d_power = (raw_power <= 0.0f) ? (d_raw_alpha * alpha) : 0.0f;
                d_sx  = d_power * (sa.z * dx + sa.w * dy);
                d_sy  = d_power * (sa.w * dx + sb.x * dy);
                d_cxx = -0.5f * d_power * dx * dx;
                d_cxy = -d_power * dx * dy;
                d_cyy = -0.5f * d_power * dy * dy;
            }

            if (simd_any(hit)) {
                float s_sx   = simd_sum(d_sx);
                float s_sy   = simd_sum(d_sy);
                float s_cxx  = simd_sum(d_cxx);
                float s_cxy  = simd_sum(d_cxy);
                float s_cyy  = simd_sum(d_cyy);
                float s_opac = simd_sum(d_opac);
                float s_r    = simd_sum(d_r);
                float s_g    = simd_sum(d_g);
                float s_b    = simd_sum(d_b);
                float s_z    = (has_grad_d != 0) ? simd_sum(d_z) : 0.0f;
                if (simd_lane == 0u) {
                    long b4 = long(shared_sid[k]) * 4;
                    if (s_sx   != 0.0f) atomic_fetch_add_explicit(&d_splat_a[b4 + 0], s_sx,   memory_order_relaxed);
                    if (s_sy   != 0.0f) atomic_fetch_add_explicit(&d_splat_a[b4 + 1], s_sy,   memory_order_relaxed);
                    if (s_cxx  != 0.0f) atomic_fetch_add_explicit(&d_splat_a[b4 + 2], s_cxx,  memory_order_relaxed);
                    if (s_cxy  != 0.0f) atomic_fetch_add_explicit(&d_splat_a[b4 + 3], s_cxy,  memory_order_relaxed);
                    if (s_cyy  != 0.0f) atomic_fetch_add_explicit(&d_splat_b[b4 + 0], s_cyy,  memory_order_relaxed);
                    if (s_opac != 0.0f) atomic_fetch_add_explicit(&d_splat_b[b4 + 1], s_opac, memory_order_relaxed);
                    if (has_grad_d != 0 && s_z != 0.0f) {
                        atomic_fetch_add_explicit(&d_splat_b[b4 + 2], s_z, memory_order_relaxed);
                    }
                    if (s_r != 0.0f) atomic_fetch_add_explicit(&d_splat_rgb[b4 + 0], s_r, memory_order_relaxed);
                    if (s_g != 0.0f) atomic_fetch_add_explicit(&d_splat_rgb[b4 + 1], s_g, memory_order_relaxed);
                    if (s_b != 0.0f) atomic_fetch_add_explicit(&d_splat_rgb[b4 + 2], s_b, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define DEFINE_COMPOSITE_BWD_KERNEL(NAME, TS, BATCH_N, RGB_T)                               \
kernel void NAME(                                                                            \
    device const int*     tile_splat_list  [[buffer(0)]],                                    \
    device const int*     tile_ends        [[buffer(1)]],                                    \
    device const float4*  splat_a          [[buffer(2)]],                                    \
    device const float4*  splat_b          [[buffer(3)]],                                    \
    device const RGB_T*   splat_rgb        [[buffer(4)]],                                    \
    device const float4*  fb_color         [[buffer(5)]],                                    \
    device const float*   fb_depth         [[buffer(6)]],                                    \
    device const float*   final_T_buf      [[buffer(7)]],                                    \
    device const int*     last_contrib_buf [[buffer(8)]],                                    \
    device const float4*  grad_out_color   [[buffer(9)]],                                    \
    device const float*   grad_out_depth   [[buffer(10)]],                                   \
    device atomic_float*  d_splat_a        [[buffer(11)]],                                   \
    device atomic_float*  d_splat_b        [[buffer(12)]],                                   \
    device atomic_float*  d_splat_rgb      [[buffer(13)]],                                   \
    device float4*        grad_fb_color    [[buffer(14)]],                                   \
    device float*         grad_fb_depth    [[buffer(15)]],                                   \
    constant const long*  pi               [[buffer(16)]],                                   \
    uint2                 gid              [[thread_position_in_grid]],                      \
    uint2                 tid              [[thread_position_in_threadgroup]],               \
    uint2                 tgid             [[threadgroup_position_in_grid]],                 \
    uint                  simd_lane        [[thread_index_in_simdgroup]],                    \
    uint                  simd_gid         [[simdgroup_index_in_threadgroup]],               \
    uint                  num_simds        [[simdgroups_per_threadgroup]]                    \
) {                                                                                          \
    threadgroup int    tg_simd_max[16];                                                      \
    threadgroup int    tg_max_last;                                                          \
    threadgroup int    shared_sid[BATCH_N];                                                  \
    threadgroup float4 shared_a[BATCH_N];                                                    \
    threadgroup float4 shared_b[BATCH_N];                                                    \
    threadgroup RGB_T  shared_rgb[BATCH_N];                                                  \
    composite_splat_bwd_impl<TS, RGB_T>(                                                     \
        tile_splat_list, tile_ends, splat_a, splat_b, splat_rgb,                             \
        fb_color, fb_depth, final_T_buf, last_contrib_buf,                                   \
        grad_out_color, grad_out_depth, d_splat_a, d_splat_b, d_splat_rgb,                   \
        grad_fb_color, grad_fb_depth, pi,                                                    \
        gid, tid, tgid, simd_lane, simd_gid, num_simds,                                      \
        tg_simd_max, &tg_max_last, shared_sid, shared_a, shared_b, shared_rgb                \
    );                                                                                       \
}

DEFINE_COMPOSITE_BWD_KERNEL(composite_splat_bwd_16_msl,      16, 256, float4)
DEFINE_COMPOSITE_BWD_KERNEL(composite_splat_bwd_8_msl,        8,  64, float4)
DEFINE_COMPOSITE_BWD_KERNEL(composite_splat_bwd_fp16_16_msl, 16, 256, half4)
DEFINE_COMPOSITE_BWD_KERNEL(composite_splat_bwd_fp16_8_msl,   8,  64, half4)
"""


@lru_cache(maxsize=1)
def get_metal_splat_library() -> Any:
    """JIT-compile and cache the TorchGFX MSL 3-stage tile-binned EWA Gaussian Splatting shaders."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("Metal splat shaders require an available MPS backend.")
    return torch.mps.compile_shader(_MSL_SPLAT_SOURCE)


class _SplatMetalScratch:
    """Grow-only per-process MPS scratch buffers for zero-allocation 3-stage Metal EWA splatting."""

    def __init__(self) -> None:
        self.pt_capacity: int = 0
        self.tc_capacity: int = 0
        self.pair_capacity: int = 0
        self.depth_keys: Tensor | None = None
        self.boxes: Tensor | None = None
        self.splat_a: Tensor | None = None
        self.splat_b: Tensor | None = None
        self.splat_rgb: Tensor | None = None
        self.splat_rgb_f16: Tensor | None = None
        self.dummy_f: Tensor | None = None
        self.tile_chunk_counts: Tensor | None = None
        self.incl_offsets: Tensor | None = None
        self.tile_splat_list: Tensor | None = None

    def ensure(
        self,
        num_points: int,
        num_tiles: int,
        num_chunks: int,
        device: torch.device,
        use_fp16_rgb: bool = False,
        alloc_pair_buf: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None, int]:
        if self.depth_keys is None or self.depth_keys.device != device or self.pt_capacity < num_points:
            cap = max(4096, 1 << (max(num_points, 1) - 1).bit_length())
            self.pt_capacity = cap
            self.depth_keys = torch.empty((cap,), dtype=torch.float32, device=device)
            self.boxes = torch.empty((cap, 4), dtype=torch.int16, device=device)
            self.splat_a = torch.empty((cap, 4), dtype=torch.float32, device=device)
            self.splat_b = torch.empty((cap, 4), dtype=torch.float32, device=device)
            self.splat_rgb = None
            self.splat_rgb_f16 = None
            self.dummy_f = torch.zeros((16,), dtype=torch.float32, device=device)

        if use_fp16_rgb:
            if self.splat_rgb_f16 is None or self.splat_rgb_f16.device != device:
                self.splat_rgb_f16 = torch.empty((self.pt_capacity, 4), dtype=torch.float16, device=device)
            rgb_buf = self.splat_rgb_f16[:num_points]
        else:
            if self.splat_rgb is None or self.splat_rgb.device != device:
                self.splat_rgb = torch.empty((self.pt_capacity, 4), dtype=torch.float32, device=device)
            rgb_buf = self.splat_rgb[:num_points]

        tc_need = max(1, num_tiles * num_chunks)
        if self.tile_chunk_counts is None or self.tile_chunk_counts.device != device or self.tc_capacity < tc_need:
            tc_cap = max(16384, 1 << (tc_need - 1).bit_length())
            self.tc_capacity = tc_cap
            self.tile_chunk_counts = torch.empty((tc_cap,), dtype=torch.int32, device=device)
            self.incl_offsets = torch.empty((tc_cap,), dtype=torch.int32, device=device)

        if alloc_pair_buf:
            pair_need = max(524_288, num_points * 32, num_tiles * 512)
            if self.tile_splat_list is None or self.tile_splat_list.device != device or self.pair_capacity < pair_need:
                p_cap = 1 << (pair_need - 1).bit_length()
                self.pair_capacity = p_cap
                self.tile_splat_list = torch.empty((p_cap,), dtype=torch.int32, device=device)

        assert (
            self.depth_keys is not None
            and self.boxes is not None
            and self.splat_a is not None
            and self.splat_b is not None
            and self.dummy_f is not None
            and self.tile_chunk_counts is not None
            and self.incl_offsets is not None
        )
        return (
            self.depth_keys[:num_points],
            self.boxes[:num_points],
            self.splat_a[:num_points],
            self.splat_b[:num_points],
            rgb_buf,
            self.dummy_f,
            self.tile_chunk_counts[:tc_need],
            self.incl_offsets[:tc_need],
            self.tile_splat_list,
            self.pair_capacity,
        )

    def ensure_pair_list(self, pair_need: int, device: torch.device) -> tuple[Tensor, int]:
        need = max(1, int(pair_need))
        if self.tile_splat_list is None or self.tile_splat_list.device != device or self.pair_capacity < need:
            p_cap = max(65536, 1 << (need - 1).bit_length())
            self.pair_capacity = p_cap
            self.tile_splat_list = torch.empty((p_cap,), dtype=torch.int32, device=device)
        assert self.tile_splat_list is not None
        return self.tile_splat_list, self.pair_capacity

    def ensure_tile_chunks(
        self,
        num_tiles: int,
        num_chunks: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        tc_need = max(1, num_tiles * num_chunks)
        if self.tile_chunk_counts is None or self.tile_chunk_counts.device != device or self.tc_capacity < tc_need:
            tc_cap = max(16384, 1 << (tc_need - 1).bit_length())
            self.tc_capacity = tc_cap
            self.tile_chunk_counts = torch.empty((tc_cap,), dtype=torch.int32, device=device)
            self.incl_offsets = torch.empty((tc_cap,), dtype=torch.int32, device=device)
        assert self.tile_chunk_counts is not None and self.incl_offsets is not None
        return self.tile_chunk_counts[:tc_need], self.incl_offsets[:tc_need]

    def clear(self) -> None:
        self.pt_capacity = 0
        self.tc_capacity = 0
        self.pair_capacity = 0
        self.depth_keys = None
        self.boxes = None
        self.splat_a = None
        self.splat_b = None
        self.splat_rgb = None
        self.splat_rgb_f16 = None
        self.dummy_f = None
        self.tile_chunk_counts = None
        self.incl_offsets = None
        self.tile_splat_list = None


_SPLAT_SCRATCH = _SplatMetalScratch()


def clear_splat_caches() -> None:
    """Release grow-only Metal MPS splat scratch buffers."""
    _SPLAT_SCRATCH.clear()


def _needs_splat_autograd(
    fb: Framebuffer,
    cloud: GaussianCloud,
    camera: Camera,
    model: Tensor | None,
) -> bool:
    """Return True if PyTorch autograd is enabled and any splat/camera/framebuffer input requires grad."""
    if not torch.is_grad_enabled():
        return False
    fov_y = getattr(camera, "fov_y", None)
    ortho_ext = getattr(camera, "ortho_extent", None)
    return bool(
        cloud.means3d.requires_grad
        or cloud.log_scales.requires_grad
        or cloud.quats.requires_grad
        or cloud.logit_opacities.requires_grad
        or cloud.colors.requires_grad
        or fb.color.requires_grad
        or fb.depth.requires_grad
        or camera.eye.requires_grad
        or camera.target.requires_grad
        or camera.up.requires_grad
        or (isinstance(fov_y, Tensor) and fov_y.requires_grad)
        or (isinstance(ortho_ext, Tensor) and ortho_ext.requires_grad)
        or (model is not None and model.requires_grad)
    )


def _camera_or_model_needs_grad(camera: Camera, model: Tensor | None) -> bool:
    if not torch.is_grad_enabled():
        return False
    fov_y = getattr(camera, "fov_y", None)
    ortho_ext = getattr(camera, "ortho_extent", None)
    return bool(
        camera.view.requires_grad
        or camera.proj.requires_grad
        or camera.eye.requires_grad
        or camera.target.requires_grad
        or camera.up.requires_grad
        or (isinstance(fov_y, Tensor) and fov_y.requires_grad)
        or (isinstance(ortho_ext, Tensor) and ortho_ext.requires_grad)
        or (model is not None and model.requires_grad)
    )


def _can_use_metal_splat(
    fb: Framebuffer,
    cloud: GaussianCloud,
    camera: Camera,
    model: Tensor | None,
    tile_size: int,
) -> bool:
    """Return True when the zero-sync MPS Metal EWA splatting inference pipeline can be used safely."""
    if not (_mk.METAL_ENABLED and fb.device.type == "mps" and cloud.device == fb.device and tile_size in (8, 16)):
        return False
    if _needs_splat_autograd(fb, cloud, camera, model):
        return False
    return True


def _can_use_metal_splat_autograd(
    fb: Framebuffer,
    cloud: GaussianCloud,
    tile_size: int,
) -> bool:
    """Return True when the fused Metal forward+backward 3DGS autograd pipeline can be used on MPS."""
    return bool(
        _mk.METAL_ENABLED
        and fb.device.type == "mps"
        and cloud.device == fb.device
        and tile_size in (8, 16)
        and torch.backends.mps.is_available()
    )


class _MetalProjectSplatsFn(torch.autograd.Function):
    """Fused Metal EWA projection + SH evaluation with exact register-only backward pass (zero atomics)."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        means3d: Tensor,
        log_scales: Tensor,
        quats: Tensor,
        logit_opacities: Tensor,
        colors: Tensor,
        eff_view: Tensor,
        proj_c: Tensor,
        m_c: Tensor,
        eye_c: Tensor,
        width: int,
        height: int,
        tile_size: int,
        sh_bases: int,
        has_model: int,
        is_ortho: int,
        near_val: float,
        low_pass_eps: float,
        opacity_scale: float,
        scale_modifier: float,
        use_fp16_rgb: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        dev = means3d.device
        n_pts = int(means3d.shape[0])
        num_tx = (width + tile_size - 1) // tile_size
        num_ty = (height + tile_size - 1) // tile_size

        means_c = means3d.detach().contiguous()
        lscales_c = log_scales.detach().contiguous()
        quats_c = quats.detach().contiguous()
        lopac_c = logit_opacities.detach().contiguous()
        colors_c = colors.detach().contiguous()
        col_f16 = colors_c.dtype == torch.float16
        rgb_dt = torch.float16 if use_fp16_rgb else torch.float32

        depth_keys = torch.empty((n_pts,), dtype=torch.float32, device=dev)
        boxes = torch.empty((n_pts, 4), dtype=torch.int16, device=dev)
        splat_a = torch.empty((n_pts, 4), dtype=torch.float32, device=dev)
        splat_b = torch.empty((n_pts, 4), dtype=torch.float32, device=dev)
        splat_rgb = torch.empty((n_pts, 4), dtype=rgb_dt, device=dev)

        lib = get_metal_splat_library()
        if col_f16 and use_fp16_rgb:
            proj_k = lib.project_splats_f16cr_msl
        elif col_f16:
            proj_k = lib.project_splats_f16c_msl
        elif use_fp16_rgb:
            proj_k = lib.project_splats_f16r_msl
        else:
            proj_k = lib.project_splats_msl

        proj_threads = ((n_pts + 255) // 256) * 256
        proj_k(
            means_c,
            lscales_c,
            quats_c,
            lopac_c,
            colors_c,
            eff_view,
            proj_c,
            m_c,
            eye_c,
            depth_keys,
            boxes,
            splat_a,
            splat_b,
            splat_rgb,
            n_pts,
            width,
            height,
            num_tx,
            num_ty,
            sh_bases,
            has_model,
            is_ortho,
            float(near_val),
            float(low_pass_eps),
            float(opacity_scale),
            float(scale_modifier),
            int(tile_size),
            threads=proj_threads,
            group_size=256,
        )

        ctx.mark_non_differentiable(depth_keys, boxes)
        ctx.save_for_backward(
            means_c,
            lscales_c,
            quats_c,
            lopac_c,
            colors_c,
            eff_view,
            proj_c,
            m_c,
            eye_c,
            depth_keys,
        )
        ctx.meta = (
            n_pts,
            width,
            height,
            sh_bases,
            has_model,
            is_ortho,
            float(near_val),
            float(low_pass_eps),
            float(opacity_scale),
            float(scale_modifier),
            colors.shape,
            logit_opacities.shape,
        )
        return splat_a, splat_b, splat_rgb, depth_keys, boxes

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        d_splat_a: Tensor | None,
        d_splat_b: Tensor | None,
        d_splat_rgb: Tensor | None,
        _d_depth_keys: Tensor | None,
        _d_boxes: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        (
            means_c,
            lscales_c,
            quats_c,
            lopac_c,
            colors_c,
            eff_view,
            proj_c,
            m_c,
            eye_c,
            depth_keys,
        ) = ctx.saved_tensors
        (
            n_pts,
            width,
            height,
            sh_bases,
            has_model,
            is_ortho,
            near_val,
            low_pass_eps,
            opacity_scale,
            scale_modifier,
            colors_shape,
            lopac_shape,
        ) = ctx.meta

        dev = means_c.device
        ga = torch.zeros((n_pts, 4), dtype=torch.float32, device=dev) if d_splat_a is None else d_splat_a.contiguous()
        gb = torch.zeros((n_pts, 4), dtype=torch.float32, device=dev) if d_splat_b is None else d_splat_b.contiguous()
        if d_splat_rgb is None:
            grgb = torch.zeros((n_pts, 4), dtype=torch.float32, device=dev)
        else:
            grgb = d_splat_rgb.to(dtype=torch.float32).contiguous()

        d_means3d = torch.empty((n_pts, 3), dtype=torch.float32, device=dev)
        d_log_scales = torch.empty((n_pts, 3), dtype=torch.float32, device=dev)
        d_quats = torch.empty((n_pts, 4), dtype=torch.float32, device=dev)
        d_lopac = torch.empty((n_pts,), dtype=torch.float32, device=dev)
        d_colors = torch.empty(colors_shape, dtype=colors_c.dtype, device=dev)

        lib = get_metal_splat_library()
        bwd_k = lib.project_splats_backward_f16c_msl if colors_c.dtype == torch.float16 else lib.project_splats_backward_msl
        proj_threads = ((n_pts + 255) // 256) * 256
        pi_list = [n_pts, width, height, sh_bases, has_model, is_ortho]
        pf_list = [near_val, low_pass_eps, opacity_scale, scale_modifier]
        bwd_k(
            means_c,
            lscales_c,
            quats_c,
            lopac_c,
            colors_c,
            eff_view,
            proj_c,
            m_c,
            eye_c,
            depth_keys,
            ga,
            gb,
            grgb,
            d_means3d,
            d_log_scales,
            d_quats,
            d_lopac,
            d_colors,
            pi_list,
            pf_list,
            threads=proj_threads,
            group_size=256,
        )
        return (
            d_means3d if ctx.needs_input_grad[0] else None,
            d_log_scales if ctx.needs_input_grad[1] else None,
            d_quats if ctx.needs_input_grad[2] else None,
            d_lopac.view(lopac_shape) if ctx.needs_input_grad[3] else None,
            d_colors if ctx.needs_input_grad[4] else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _MetalCompositeSplatsFn(torch.autograd.Function):
    """Threadgroup-cached forward & numerically stable back-to-front SIMD-reduced Metal 3DGS compositor."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        splat_a: Tensor,
        splat_b: Tensor,
        splat_rgb: Tensor,
        fb_color: Tensor,
        fb_depth: Tensor,
        tile_splat_list: Tensor,
        tile_ends: Tensor,
        width: int,
        height: int,
        tile_size: int,
        max_pairs: int,
        depth_test: int,
        write_depth: int,
        depth_alpha_thresh: float,
    ) -> tuple[Tensor, Tensor]:
        dev = splat_a.device
        num_tx = (width + tile_size - 1) // tile_size
        num_ty = (height + tile_size - 1) // tile_size

        sa_c = splat_a.detach().contiguous()
        sb_c = splat_b.detach().contiguous()
        srgb_c = splat_rgb.detach().contiguous()
        fb_col_c = fb_color.detach().contiguous()
        fb_dep_c = fb_depth.detach().contiguous()

        out_color = torch.empty((height, width, 4), dtype=torch.float32, device=dev)
        if write_depth != 0:
            out_depth = torch.empty((height, width), dtype=torch.float32, device=dev)
            out_depth_buf = out_depth
        else:
            out_depth = fb_depth
            out_depth_buf = torch.zeros((4,), dtype=torch.float32, device=dev)

        final_T = torch.empty((height, width), dtype=torch.float32, device=dev)
        last_contrib = torch.empty((height, width), dtype=torch.int32, device=dev)

        lib = get_metal_splat_library()
        rgb_f16 = srgb_c.dtype == torch.float16
        if rgb_f16:
            kernel = lib.composite_splat_fwd_grad_fp16_16_msl if tile_size == 16 else lib.composite_splat_fwd_grad_fp16_8_msl
        else:
            kernel = lib.composite_splat_fwd_grad_16_msl if tile_size == 16 else lib.composite_splat_fwd_grad_8_msl
        pi_list = [width, height, num_tx, max_pairs, depth_test, write_depth]
        pf_list = [float(depth_alpha_thresh)]
        kernel(
            tile_splat_list,
            tile_ends,
            sa_c,
            sb_c,
            srgb_c,
            fb_col_c,
            fb_dep_c,
            out_color,
            out_depth_buf,
            final_T,
            last_contrib,
            pi_list,
            pf_list,
            threads=(num_tx * tile_size, num_ty * tile_size),
            group_size=(tile_size, tile_size),
        )

        if write_depth != 2:
            ctx.mark_non_differentiable(out_depth)
        ctx.save_for_backward(
            tile_splat_list,
            tile_ends,
            sa_c,
            sb_c,
            srgb_c,
            fb_col_c,
            fb_dep_c,
            final_T,
            last_contrib,
        )
        ctx.meta = (width, height, num_tx, num_ty, tile_size, max_pairs, depth_test, write_depth)
        return out_color, out_depth

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out_color: Tensor | None,
        grad_out_depth: Tensor | None,
    ) -> tuple[Tensor | None, ...]:
        (
            tile_splat_list,
            tile_ends,
            sa_c,
            sb_c,
            srgb_c,
            fb_col_c,
            fb_dep_c,
            final_T,
            last_contrib,
        ) = ctx.saved_tensors
        width, height, num_tx, num_ty, tile_size, max_pairs, depth_test, write_depth = ctx.meta
        dev = sa_c.device

        dummy_f = torch.zeros((4,), dtype=torch.float32, device=dev)
        has_grad_c = 1 if grad_out_color is not None else 0
        has_grad_d = 1 if (write_depth == 2 and grad_out_depth is not None) else 0
        g_col_buf = grad_out_color.contiguous() if has_grad_c else dummy_f
        g_dep_buf = grad_out_depth.contiguous() if has_grad_d else dummy_f

        d_splat_a = torch.zeros_like(sa_c)
        d_splat_b = torch.zeros_like(sb_c)
        d_splat_rgb = torch.zeros(srgb_c.shape, dtype=torch.float32, device=dev)

        need_fb_c = 1 if ctx.needs_input_grad[3] else 0
        need_fb_d = 1 if (write_depth == 2 and ctx.needs_input_grad[4]) else 0
        grad_fb_color = torch.empty((height, width, 4), dtype=torch.float32, device=dev) if need_fb_c else dummy_f
        grad_fb_depth = torch.empty((height, width), dtype=torch.float32, device=dev) if need_fb_d else dummy_f

        lib = get_metal_splat_library()
        rgb_f16 = srgb_c.dtype == torch.float16
        if rgb_f16:
            kernel = lib.composite_splat_bwd_fp16_16_msl if tile_size == 16 else lib.composite_splat_bwd_fp16_8_msl
        else:
            kernel = lib.composite_splat_bwd_16_msl if tile_size == 16 else lib.composite_splat_bwd_8_msl
        pi_list = [
            width,
            height,
            num_tx,
            max_pairs,
            depth_test,
            has_grad_c,
            has_grad_d,
            need_fb_c,
            need_fb_d,
        ]
        kernel(
            tile_splat_list,
            tile_ends,
            sa_c,
            sb_c,
            srgb_c,
            fb_col_c,
            fb_dep_c,
            final_T,
            last_contrib,
            g_col_buf,
            g_dep_buf,
            d_splat_a,
            d_splat_b,
            d_splat_rgb,
            grad_fb_color,
            grad_fb_depth,
            pi_list,
            threads=(num_tx * tile_size, num_ty * tile_size),
            group_size=(tile_size, tile_size),
        )
        return (
            d_splat_a if ctx.needs_input_grad[0] else None,
            d_splat_b if ctx.needs_input_grad[1] else None,
            (d_splat_rgb.to(dtype=srgb_c.dtype) if rgb_f16 else d_splat_rgb) if ctx.needs_input_grad[2] else None,
            grad_fb_color if need_fb_c else None,
            grad_fb_depth if need_fb_d else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _choose_num_chunks(num_points: int, num_tiles: int) -> int:
    """Scale tile-binning chunks with point count (up to 1024 threadgroups, <= 8 MB scratch)."""
    max_tc_elems = 2_097_152  # 8 MB for int32 counts / offsets
    max_chunks = max(16, min(1024, max_tc_elems // max(num_tiles, 1)))
    return min(max(1, (num_points + 127) // 128), max_chunks)


def _bin_metal_splat_tiles(
    depth_keys: Tensor,
    boxes: Tensor,
    width: int,
    height: int,
    tile_size: int,
) -> tuple[Tensor, Tensor, int]:
    """GPU depth sort + 3-stage prefix-sum tile binning returning owned `(tile_splat_list, tile_ends, num_pairs)`."""
    dev = depth_keys.device
    n_pts = int(depth_keys.shape[0])
    num_tx = (width + tile_size - 1) // tile_size
    num_ty = (height + tile_size - 1) // tile_size
    num_tiles = num_tx * num_ty
    num_chunks = _choose_num_chunks(n_pts, num_tiles)
    chunk_size = (n_pts + num_chunks - 1) // num_chunks

    lib = get_metal_splat_library()
    tile_chunk_counts, incl_offsets = _SPLAT_SCRATCH.ensure_tile_chunks(num_tiles, num_chunks, dev)

    depth_order = torch.argsort(depth_keys)
    if not depth_order.is_contiguous():
        depth_order = depth_order.contiguous()

    proj_threads = ((n_pts + 255) // 256) * 256
    tile_chunk_counts.zero_()
    lib.count_tile_chunks_msl(
        depth_order,
        depth_keys,
        boxes,
        tile_chunk_counts,
        n_pts,
        num_tx,
        num_chunks,
        chunk_size,
        threads=proj_threads,
        group_size=256,
    )

    torch.cumsum(tile_chunk_counts, dim=0, dtype=torch.int32, out=incl_offsets)
    tile_ends = incl_offsets[num_chunks - 1 :: num_chunks].clone().contiguous()
    num_pairs = int(tile_ends[-1].item()) if num_tiles > 0 else 0
    if num_pairs == 0:
        return torch.empty((1,), dtype=torch.int32, device=dev), tile_ends, 0

    tile_splat_list = torch.empty((num_pairs,), dtype=torch.int32, device=dev)
    lib.scatter_tile_chunks_msl(
        depth_order,
        depth_keys,
        boxes,
        tile_chunk_counts,
        incl_offsets,
        tile_splat_list,
        n_pts,
        num_tx,
        num_chunks,
        chunk_size,
        num_pairs,
        threads=num_chunks * 32,
        group_size=32,
    )
    return tile_splat_list, tile_ends, num_pairs


def _forward_metal_splat_autograd(
    fb: Framebuffer,
    cloud: GaussianCloud,
    camera: Camera,
    model: Tensor | None,
    tile_size: int,
    opacity_scale: float,
    scale_modifier: float,
    low_pass_eps: float,
    depth_test: bool,
    depth_write: bool,
    render_depth: bool,
    depth_alpha_threshold: float,
    use_fp16_rgb: bool = False,
) -> Framebuffer:
    """Fused Metal forward+backward 3DGS pipeline on MPS supporting full RGBA, depth occlusion & expected depth."""
    dev = fb.device
    n_pts = cloud.num_points
    if n_pts == 0:
        return fb

    height, width = fb.height, fb.width
    use_expected_depth = render_depth or depth_write
    write_d_flag = 2 if use_expected_depth else 0

    if not _camera_or_model_needs_grad(camera, model):
        v_mat = camera.view.detach().to(device=dev, dtype=torch.float32)
        p_mat = camera.proj.detach().to(device=dev, dtype=torch.float32)
        dummy_f = torch.zeros((16,), dtype=torch.float32, device=dev)
        if model is not None:
            m_c = model.detach().to(device=dev, dtype=torch.float32).contiguous()
            eff_view = (v_mat @ m_c).contiguous()
            has_model = 1
        else:
            m_c = dummy_f
            eff_view = v_mat.contiguous()
            has_model = 0
        proj_c = p_mat.contiguous()
        eye_c = camera.eye.detach().to(device=dev, dtype=torch.float32).contiguous()

        sh_bases = int(cloud.colors.shape[1]) if cloud.colors.ndim == 3 else 0
        is_ortho = 1 if _is_ortho_camera(camera) else 0

        splat_a, splat_b, splat_rgb, depth_keys, boxes = _MetalProjectSplatsFn.apply(
            cloud.means3d,
            cloud.log_scales,
            cloud.quats,
            cloud.logit_opacities,
            cloud.colors,
            eff_view,
            proj_c,
            m_c,
            eye_c,
            width,
            height,
            tile_size,
            sh_bases,
            has_model,
            is_ortho,
            float(camera.near),
            float(low_pass_eps),
            float(opacity_scale),
            float(scale_modifier),
            bool(use_fp16_rgb),
        )

        grad_hook = getattr(cloud, "_means2d_grad_hook", None)
        if grad_hook is not None and torch.is_grad_enabled() and splat_a.requires_grad:
            def _on_splat_a_grad(g_a: Tensor, dk: Tensor = depth_keys, w: int = width, h: int = height) -> None:
                vis_ids = torch.nonzero(dk <= 1.0, as_tuple=False).reshape(-1)
                if vis_ids.numel() > 0:
                    grad_hook(vis_ids, g_a[vis_ids, :2], w, h)

            splat_a.register_hook(_on_splat_a_grad)
    else:
        # Camera or model requires grad: run differentiable PyTorch projection then fused Metal compositor
        proj = project_gaussians(
            cloud=cloud,
            camera=camera,
            width=width,
            height=height,
            model=model,
            low_pass_eps=low_pass_eps,
            opacity_scale=opacity_scale,
            scale_modifier=scale_modifier,
        )
        n_vis = int(proj.active_ids.numel())
        if n_vis == 0:
            return fb

        conic = proj.inv_cov2d
        z_pad = torch.zeros((n_vis, 1), dtype=torch.float32, device=dev)
        splat_a = torch.cat([proj.means2d, conic[:, 0, 0:1], conic[:, 0, 1:2]], dim=-1)
        splat_b = torch.cat([conic[:, 1, 1:2], proj.opacities.unsqueeze(-1), proj.z_ndc.unsqueeze(-1), z_pad], dim=-1)
        splat_rgb = torch.cat([proj.rgbs, z_pad], dim=-1)
        if use_fp16_rgb:
            splat_rgb = splat_rgb.to(dtype=torch.float16)

        with torch.no_grad():
            num_tx = (width + tile_size - 1) // tile_size
            num_ty = (height + tile_size - 1) // tile_size
            sx_det = proj.means2d[:, 0].detach()
            sy_det = proj.means2d[:, 1].detach()
            max_rad = float(max(width, height))
            rx_det = proj.rx.detach().clamp(max=max_rad)
            ry_det = proj.ry.detach().clamp(max=max_rad)
            inv_ts = 1.0 / float(tile_size)
            tx0 = torch.floor((sx_det - rx_det) * inv_ts).clamp(0, num_tx - 1).to(torch.int16)
            tx1 = torch.floor((sx_det + rx_det) * inv_ts).clamp(0, num_tx - 1).to(torch.int16)
            ty0 = torch.floor((sy_det - ry_det) * inv_ts).clamp(0, num_ty - 1).to(torch.int16)
            ty1 = torch.floor((sy_det + ry_det) * inv_ts).clamp(0, num_ty - 1).to(torch.int16)
            boxes = torch.stack([tx0, tx1, ty0, ty1], dim=-1).contiguous()
            depth_keys = proj.z_ndc.detach().contiguous()

    with torch.no_grad():
        tile_splat_list, tile_ends, num_pairs = _bin_metal_splat_tiles(depth_keys, boxes, width, height, tile_size)

    if num_pairs == 0:
        return fb

    out_color, out_depth = _MetalCompositeSplatsFn.apply(
        splat_a,
        splat_b,
        splat_rgb,
        fb.color,
        fb.depth,
        tile_splat_list,
        tile_ends,
        width,
        height,
        tile_size,
        num_pairs,
        1 if depth_test else 0,
        write_d_flag,
        float(depth_alpha_threshold),
    )
    return Framebuffer(color=out_color, depth=out_depth, vis_tri_id=fb.vis_tri_id)


def _forward_metal_splat(
    fb: Framebuffer,
    cloud: GaussianCloud,
    camera: Camera,
    model: Tensor | None,
    tile_size: int,
    opacity_scale: float,
    scale_modifier: float,
    low_pass_eps: float,
    depth_test: bool,
    depth_write: bool,
    render_depth: bool,
    depth_alpha_threshold: float,
    use_fp16_rgb: bool = False,
) -> Framebuffer:
    """Zero-sync 3-stage Metal EWA projection -> GPU prefix-sum tile binning -> tile compositing."""
    dev = fb.device
    n_pts = cloud.num_points
    if n_pts == 0:
        return fb

    height, width = fb.height, fb.width
    num_tx = (width + tile_size - 1) // tile_size
    num_ty = (height + tile_size - 1) // tile_size
    num_tiles = num_tx * num_ty
    num_chunks = _choose_num_chunks(n_pts, num_tiles)
    chunk_size = (n_pts + num_chunks - 1) // num_chunks

    lib = get_metal_splat_library()
    dynamic_pair_alloc = n_pts > 500_000
    (
        depth_keys,
        boxes,
        splat_a,
        splat_b,
        splat_rgb,
        dummy_f,
        tile_chunk_counts,
        incl_offsets,
        tile_splat_list,
        max_pairs,
    ) = _SPLAT_SCRATCH.ensure(
        n_pts,
        num_tiles,
        num_chunks,
        dev,
        use_fp16_rgb=use_fp16_rgb,
        alloc_pair_buf=not dynamic_pair_alloc,
    )

    v_mat = camera.view
    if v_mat.device != dev:
        v_mat = v_mat.to(dev)
    p_mat = camera.proj
    if p_mat.device != dev:
        p_mat = p_mat.to(dev)

    if model is not None:
        m_mat = model.detach()
        if m_mat.device != dev or m_mat.dtype != torch.float32:
            m_mat = m_mat.to(device=dev, dtype=torch.float32)
        m_c = m_mat if m_mat.is_contiguous() else m_mat.contiguous()
        eff_view = (v_mat @ m_c).detach().contiguous()
        has_model = 1
    else:
        m_c = dummy_f
        eff_view = v_mat.detach()
        if not eff_view.is_contiguous():
            eff_view = eff_view.contiguous()
        has_model = 0

    proj_c = p_mat.detach()
    if not proj_c.is_contiguous():
        proj_c = proj_c.contiguous()

    eye_t = camera.eye.detach()
    if eye_t.device != dev or eye_t.dtype != torch.float32:
        eye_t = eye_t.to(device=dev, dtype=torch.float32)
    eye_c = eye_t if eye_t.is_contiguous() else eye_t.contiguous()

    means_c = cloud.means3d.detach()
    means_c = means_c if means_c.is_contiguous() else means_c.contiguous()
    lscales_c = cloud.log_scales.detach()
    lscales_c = lscales_c if lscales_c.is_contiguous() else lscales_c.contiguous()
    quats_c = cloud.quats.detach()
    quats_c = quats_c if quats_c.is_contiguous() else quats_c.contiguous()
    lopac_c = cloud.logit_opacities.detach()
    lopac_c = lopac_c if lopac_c.is_contiguous() else lopac_c.contiguous()
    colors_c = cloud.colors.detach()
    colors_c = colors_c if colors_c.is_contiguous() else colors_c.contiguous()

    sh_bases = int(colors_c.shape[1]) if colors_c.ndim == 3 else 0
    is_ortho = 1 if _is_ortho_camera(camera) else 0

    # Stage 1: EWA projection + SH evaluation + GPU depth sort
    col_f16 = colors_c.dtype == torch.float16
    if col_f16 and use_fp16_rgb:
        proj_k = lib.project_splats_f16cr_msl
    elif col_f16:
        proj_k = lib.project_splats_f16c_msl
    elif use_fp16_rgb:
        proj_k = lib.project_splats_f16r_msl
    else:
        proj_k = lib.project_splats_msl

    proj_threads = ((n_pts + 255) // 256) * 256
    proj_k(
        means_c,
        lscales_c,
        quats_c,
        lopac_c,
        colors_c,
        eff_view,
        proj_c,
        m_c,
        eye_c,
        depth_keys,
        boxes,
        splat_a,
        splat_b,
        splat_rgb,
        n_pts,
        width,
        height,
        num_tx,
        num_ty,
        sh_bases,
        has_model,
        is_ortho,
        float(camera.near),
        float(low_pass_eps),
        float(opacity_scale),
        float(scale_modifier),
        int(tile_size),
        threads=proj_threads,
        group_size=256,
    )

    depth_order = torch.argsort(depth_keys)
    if not depth_order.is_contiguous():
        depth_order = depth_order.contiguous()

    # Stage 2: Exact order-preserving GPU count -> 1D cumsum -> zero-atomic per-tile ordered scatter
    tile_chunk_counts.zero_()
    lib.count_tile_chunks_msl(
        depth_order,
        depth_keys,
        boxes,
        tile_chunk_counts,
        n_pts,
        num_tx,
        num_chunks,
        chunk_size,
        threads=proj_threads,
        group_size=256,
    )

    torch.cumsum(tile_chunk_counts, dim=0, dtype=torch.int32, out=incl_offsets)

    if dynamic_pair_alloc:
        actual_pairs = int(incl_offsets[num_tiles * num_chunks - 1].item()) if num_tiles > 0 else 0
        if actual_pairs == 0:
            return fb
        tile_splat_list, max_pairs = _SPLAT_SCRATCH.ensure_pair_list(actual_pairs, dev)
    assert tile_splat_list is not None

    lib.scatter_tile_chunks_msl(
        depth_order,
        depth_keys,
        boxes,
        tile_chunk_counts,
        incl_offsets,
        tile_splat_list,
        n_pts,
        num_tx,
        num_chunks,
        chunk_size,
        max_pairs,
        threads=num_chunks * 32,
        group_size=32,
    )

    # Stage 3: Cooperative per-tile front-to-back alpha & depth compositing
    fb_col_c = fb.color.detach()
    fb_col_c = fb_col_c if fb_col_c.is_contiguous() else fb_col_c.contiguous()
    fb_dep_c = fb.depth.detach()
    fb_dep_c = fb_dep_c if fb_dep_c.is_contiguous() else fb_dep_c.contiguous()

    out_color = torch.empty((height, width, 4), dtype=torch.float32, device=dev)
    if render_depth:
        out_depth = torch.empty((height, width), dtype=torch.float32, device=dev)
        out_depth_buf = out_depth
        write_d_flag = 2
    elif depth_write:
        out_depth = torch.empty((height, width), dtype=torch.float32, device=dev)
        out_depth_buf = out_depth
        write_d_flag = 1
    else:
        out_depth = fb.depth
        out_depth_buf = dummy_f
        write_d_flag = 0

    if use_fp16_rgb:
        comp_kernel = lib.composite_splat_tiles_fp16_16_msl if tile_size == 16 else lib.composite_splat_tiles_fp16_8_msl
    else:
        comp_kernel = lib.composite_splat_tiles_msl if tile_size == 16 else lib.composite_splat_tiles_8_msl
    comp_kernel(
        tile_splat_list,
        incl_offsets,
        splat_a,
        splat_b,
        splat_rgb,
        fb_col_c,
        fb_dep_c,
        out_color,
        out_depth_buf,
        width,
        height,
        num_tx,
        num_chunks,
        max_pairs,
        1 if depth_test else 0,
        write_d_flag,
        float(depth_alpha_threshold),
        threads=(num_tx * tile_size, num_ty * tile_size),
        group_size=(tile_size, tile_size),
    )

    return Framebuffer(color=out_color, depth=out_depth, vis_tri_id=fb.vis_tri_id)


class SplatPipeline(nn.Module):
    """Tile-binned (`16x16`) front-to-back 3D Gaussian Splatting alpha compositor.

    Supports exact `[0.0, 1.0]` NDC depth occlusion against opaque meshes or SDFs already
    in `Framebuffer` (`z_ndc <= fb.depth`), optional frontmost opaque depth writes (`depth_write=True`),
    differentiable expected depth compositing (`render_depth=True`), and full end-to-end PyTorch
    `autograd` differentiability across all Gaussian attributes.
    """

    def __init__(
        self,
        tile_size: int = 16,
        depth_test: bool = True,
        depth_write: bool = False,
        depth_alpha_threshold: float = 0.5,
        low_pass_eps: float = 0.3,
        slab_size: int = 64,
        render_depth: bool = False,
        precision: Literal["fp32", "fp16"] = "fp32",
    ) -> None:
        super().__init__()
        assert precision in ("fp32", "fp16"), f"Expected precision in ('fp32', 'fp16'), got {precision!r}"
        self.tile_size = int(tile_size)
        self.depth_test = bool(depth_test)
        self.depth_write = bool(depth_write)
        self.depth_alpha_threshold = float(depth_alpha_threshold)
        self.low_pass_eps = float(low_pass_eps)
        self.slab_size = int(slab_size)
        self.render_depth = bool(render_depth)
        self.precision: Literal["fp32", "fp16"] = precision

    def forward(
        self,
        fb: Framebuffer,
        cloud: GaussianCloud,
        camera: Camera,
        model: Tensor | None = None,
        opacity_scale: float = 1.0,
        scale_modifier: float = 1.0,
        render_depth: bool | None = None,
    ) -> Framebuffer:
        want_expected_depth = self.render_depth if render_depth is None else bool(render_depth)
        use_fp16_rgb = self.precision == "fp16"

        if _can_use_metal_splat(fb, cloud, camera, model, self.tile_size):
            return _forward_metal_splat(
                fb=fb,
                cloud=cloud,
                camera=camera,
                model=model,
                tile_size=self.tile_size,
                opacity_scale=opacity_scale,
                scale_modifier=scale_modifier,
                low_pass_eps=self.low_pass_eps,
                depth_test=self.depth_test,
                depth_write=self.depth_write,
                render_depth=want_expected_depth,
                depth_alpha_threshold=self.depth_alpha_threshold,
                use_fp16_rgb=use_fp16_rgb,
            )

        if _can_use_metal_splat_autograd(fb, cloud, self.tile_size):
            return _forward_metal_splat_autograd(
                fb=fb,
                cloud=cloud,
                camera=camera,
                model=model,
                tile_size=self.tile_size,
                opacity_scale=opacity_scale,
                scale_modifier=scale_modifier,
                low_pass_eps=self.low_pass_eps,
                depth_test=self.depth_test,
                depth_write=self.depth_write,
                render_depth=want_expected_depth,
                depth_alpha_threshold=self.depth_alpha_threshold,
                use_fp16_rgb=use_fp16_rgb,
            )

        dev = fb.device
        height, width = fb.height, fb.width
        any_grad = _needs_splat_autograd(fb, cloud, camera, model)
        use_expected_depth = want_expected_depth or (self.depth_write and any_grad)

        proj = project_gaussians(
            cloud=cloud,
            camera=camera,
            width=width,
            height=height,
            model=model,
            low_pass_eps=self.low_pass_eps,
            opacity_scale=opacity_scale,
            scale_modifier=scale_modifier,
        )
        n_vis = int(proj.active_ids.numel())
        if n_vis == 0:
            return fb

        # 1. Sort visible splats globally front-to-back by NDC depth once
        depth_order = torch.argsort(proj.z_ndc)
        means2d = proj.means2d[depth_order]
        z_ndc = proj.z_ndc[depth_order]
        inv_cov = proj.inv_cov2d[depth_order]
        rx = proj.rx[depth_order]
        ry = proj.ry[depth_order]
        opac = proj.opacities[depth_order]
        rgbs = proj.rgbs[depth_order]

        conic_xx = inv_cov[:, 0, 0]
        conic_xy = inv_cov[:, 0, 1]
        conic_yy = inv_cov[:, 1, 1]

        # 2. Bin front-to-back splats into screen tiles (with capped pixel radii)
        ts = self.tile_size
        tile_pixels = ts * ts
        num_tx = (width + ts - 1) // ts
        num_ty = (height + ts - 1) // ts
        num_tiles = num_tx * num_ty

        max_radius_px = float(max(width, height))
        sx_det = means2d[:, 0].detach()
        sy_det = means2d[:, 1].detach()
        rx_det = rx.detach().clamp(max=max_radius_px)
        ry_det = ry.detach().clamp(max=max_radius_px)

        tx0 = torch.div((sx_det - rx_det).floor().to(torch.int64), ts, rounding_mode="floor").clamp(0, num_tx - 1)
        tx1 = torch.div((sx_det + rx_det).floor().to(torch.int64), ts, rounding_mode="floor").clamp(0, num_tx - 1)
        ty0 = torch.div((sy_det - ry_det).floor().to(torch.int64), ts, rounding_mode="floor").clamp(0, num_ty - 1)
        ty1 = torch.div((sy_det + ry_det).floor().to(torch.int64), ts, rounding_mode="floor").clamp(0, num_ty - 1)

        pair_rank, pair_tile = _expand_tile_splat_pairs(n_vis, tx0, tx1, ty0, ty1, num_tx)
        num_pairs = int(pair_rank.numel())
        if num_pairs == 0:
            return fb

        stride = n_vis + 1
        if num_tiles * stride < 2_000_000_000:
            sort_key = pair_tile.to(torch.int32) * int(stride) + pair_rank.to(torch.int32)
        else:
            sort_key = pair_tile * stride + pair_rank
        pair_order = torch.argsort(sort_key)
        sorted_tile = pair_tile[pair_order]
        sorted_rank = pair_rank[pair_order]

        # 3. Extract active tile spans `(unique_tiles, tile_starts, counts)`
        is_new = torch.ones((num_pairs,), dtype=torch.bool, device=dev)
        if num_pairs > 1:
            is_new[1:] = sorted_tile[1:] != sorted_tile[:-1]
        tile_starts = torch.nonzero(is_new, as_tuple=False).reshape(-1)
        unique_tiles = sorted_tile[tile_starts]
        tile_ends = torch.cat(
            [tile_starts[1:], torch.tensor([num_pairs], dtype=torch.int64, device=dev)],
            dim=0,
        )
        counts = tile_ends - tile_starts
        num_active = int(unique_tiles.numel())
        max_k = int(counts.max().item())

        # 4. Prepare per-active-tile pixel centers `(px + 0.5, py + 0.5)` and tiled `fb.depth`
        ly = torch.arange(ts, dtype=torch.int64, device=dev)
        lx = torch.arange(ts, dtype=torch.int64, device=dev)
        gly, glx = torch.meshgrid(ly, lx, indexing="ij")
        glx_flat = glx.reshape(1, tile_pixels)
        gly_flat = gly.reshape(1, tile_pixels)

        act_tx = torch.remainder(unique_tiles, num_tx).unsqueeze(1)
        act_ty = torch.div(unique_tiles, num_tx, rounding_mode="floor").unsqueeze(1)
        px_i = act_tx * ts + glx_flat  # (A, P)
        py_i = act_ty * ts + gly_flat  # (A, P)
        tile_in_bounds = (px_i < width) & (py_i < height)

        tile_px = px_i.to(torch.float32) + 0.5  # (A, P)
        tile_py = py_i.to(torch.float32) + 0.5  # (A, P)

        pad_h = num_ty * ts - height
        pad_w = num_tx * ts - width
        if pad_h > 0 or pad_w > 0:
            padded_depth = F.pad(fb.depth, (0, pad_w, 0, pad_h), value=1.0)
        else:
            padded_depth = fb.depth
        all_tiled_depth = (
            padded_depth.view(num_ty, ts, num_tx, ts)
            .permute(0, 2, 1, 3)
            .reshape(num_tiles, tile_pixels)
        )
        tile_fb_depth = all_tiled_depth[unique_tiles]  # (A, P)

        # 5. Front-to-back slab alpha compositing with transmittance early-termination
        tile_acc_rgb_flat = torch.zeros((num_active, tile_pixels * 3), dtype=torch.float32, device=dev)
        tile_acc_depth = (
            torch.zeros((num_active, tile_pixels), dtype=torch.float32, device=dev) if use_expected_depth else None
        )
        tile_T = torch.ones((num_active, tile_pixels), dtype=torch.float32, device=dev)
        tile_alive = torch.ones((num_active,), dtype=torch.bool, device=dev)
        tile_out_depth = tile_fb_depth.clone() if (self.depth_write and not use_expected_depth) else tile_fb_depth

        slab = self.slab_size
        all_tile_ids = torch.arange(num_active, dtype=torch.int64, device=dev)
        for k_start in range(0, max_k, slab):
            if k_start == 0:
                active_a = all_tile_ids
            else:
                active_a = torch.nonzero((counts > k_start) & tile_alive, as_tuple=False).reshape(-1)
                if active_a.numel() == 0:
                    break

            a_s = int(active_a.shape[0])
            counts_s = counts[active_a].unsqueeze(1)  # (A_s, 1)
            starts_s = tile_starts[active_a].unsqueeze(1)  # (A_s, 1)
            b_eff = min(slab, max_k - k_start)

            local_k = k_start + torch.arange(b_eff, dtype=torch.int64, device=dev).unsqueeze(0)  # (1, B_eff)
            valid_slot = local_k < counts_s  # (A_s, B_eff)
            safe_idx = starts_s + torch.minimum(local_k, counts_s - 1)
            splat_idx = sorted_rank[safe_idx]  # (A_s, B_eff)

            mx = means2d[splat_idx, 0].unsqueeze(-1)  # (A_s, B_eff, 1)
            my = means2d[splat_idx, 1].unsqueeze(-1)
            cxx = conic_xx[splat_idx].unsqueeze(-1)
            cxy = conic_xy[splat_idx].unsqueeze(-1)
            cyy = conic_yy[splat_idx].unsqueeze(-1)
            op_s = opac[splat_idx].unsqueeze(-1)
            sz = z_ndc[splat_idx].unsqueeze(-1)
            srgb = rgbs[splat_idx]  # (A_s, B_eff, 3)

            px_s = tile_px[active_a].unsqueeze(1)  # (A_s, 1, P)
            py_s = tile_py[active_a].unsqueeze(1)
            dx = px_s - mx
            dy = py_s - my
            raw_power = -0.5 * (cxx * (dx * dx) + 2.0 * cxy * (dx * dy) + cyy * (dy * dy))
            in_ellipse = raw_power >= -9.0
            power = raw_power.clamp(min=-9.0, max=0.0)
            raw_alpha = (op_s * torch.exp(power)).clamp(0.0, 1.0 - 1e-6)

            mask = valid_slot.unsqueeze(-1) & tile_in_bounds[active_a].unsqueeze(1) & in_ellipse
            if self.depth_test:
                mask = mask & (sz <= tile_fb_depth[active_a].unsqueeze(1))
            alpha = torch.where(mask, raw_alpha, torch.zeros_like(raw_alpha))  # (A_s, B_eff, P)

            log_1ma = torch.log(1.0 - alpha)
            if b_eff > 1:
                zeros_first = torch.zeros((a_s, 1, tile_pixels), dtype=torch.float32, device=dev)
                excl_log_1ma = torch.cat([zeros_first, torch.cumsum(log_1ma[:, :-1, :], dim=1)], dim=1)
                slab_T = torch.exp(excl_log_1ma)
            else:
                slab_T = torch.ones((a_s, 1, tile_pixels), dtype=torch.float32, device=dev)

            t_in = tile_T[active_a]  # (A_s, P)
            weights = (t_in.unsqueeze(1) * slab_T) * alpha  # (A_s, B_eff, P)

            slab_rgb = torch.bmm(weights.transpose(1, 2), srgb).reshape(a_s, tile_pixels * 3)
            new_t_s = t_in * torch.exp(log_1ma.sum(dim=1))

            idx_rgb = active_a.unsqueeze(1).expand(-1, tile_pixels * 3)
            tile_acc_rgb_flat = tile_acc_rgb_flat.scatter_add(0, idx_rgb, slab_rgb)

            idx_p = active_a.unsqueeze(1).expand(-1, tile_pixels)
            tile_T = tile_T.scatter(0, idx_p, new_t_s)

            if tile_acc_depth is not None:
                slab_depth = (weights * sz).sum(dim=1)  # (A_s, P)
                tile_acc_depth = tile_acc_depth.scatter_add(0, idx_p, slab_depth)
            elif self.depth_write:
                cur_d = tile_out_depth[active_a]
                opaque_hit = alpha.detach() >= self.depth_alpha_threshold
                cand_d = torch.where(opaque_hit, sz.detach().expand_as(alpha), cur_d.unsqueeze(1))
                min_d = torch.minimum(cur_d, cand_d.amin(dim=1))
                tile_out_depth = tile_out_depth.scatter(0, idx_p, min_d)

            still_alive = new_t_s.detach().amax(dim=1) > 1e-4
            tile_alive = tile_alive.scatter(0, active_a, still_alive)

        # 6. Untile back to (H, W) image space and blend over `fb.color` / `fb.depth`
        full_rgb_flat = torch.zeros((num_tiles, tile_pixels * 3), dtype=torch.float32, device=dev).scatter(
            0, unique_tiles.unsqueeze(1).expand(-1, tile_pixels * 3), tile_acc_rgb_flat
        )
        full_T = torch.ones((num_tiles, tile_pixels), dtype=torch.float32, device=dev).scatter(
            0, unique_tiles.unsqueeze(1).expand(-1, tile_pixels), tile_T
        )

        splat_rgb = (
            full_rgb_flat.view(num_ty, num_tx, ts, ts, 3)
            .permute(0, 2, 1, 3, 4)
            .reshape(num_ty * ts, num_tx * ts, 3)[:height, :width]
        )
        t_final = (
            full_T.view(num_ty, num_tx, ts, ts)
            .permute(0, 2, 1, 3)
            .reshape(num_ty * ts, num_tx * ts)[:height, :width]
        )

        t_col = t_final.unsqueeze(-1)
        out_rgb = splat_rgb + t_col * fb.color[..., :3]
        out_a = (1.0 - t_col) + t_col * fb.color[..., 3:4]
        out_color = torch.cat([out_rgb, out_a], dim=-1)

        if tile_acc_depth is not None:
            full_acc_depth = torch.zeros((num_tiles, tile_pixels), dtype=torch.float32, device=dev).scatter(
                0, unique_tiles.unsqueeze(1).expand(-1, tile_pixels), tile_acc_depth
            )
            splat_depth = (
                full_acc_depth.view(num_ty, num_tx, ts, ts)
                .permute(0, 2, 1, 3)
                .reshape(num_ty * ts, num_tx * ts)[:height, :width]
            )
            out_depth = splat_depth + t_final * fb.depth
        elif self.depth_write:
            full_depth = all_tiled_depth.scatter(
                0, unique_tiles.unsqueeze(1).expand(-1, tile_pixels), tile_out_depth
            )
            out_depth = (
                full_depth.view(num_ty, num_tx, ts, ts)
                .permute(0, 2, 1, 3)
                .reshape(num_ty * ts, num_tx * ts)[:height, :width]
            )
        else:
            out_depth = fb.depth

        return Framebuffer(color=out_color, depth=out_depth, vis_tri_id=fb.vis_tri_id)


# ---------------------------------------------------------------------------
# Adaptive Density Control & Parameter-Group Adam Optimizer (`GaussianTrainer`)
# ---------------------------------------------------------------------------


class GaussianTrainer:
    """Adaptive Density Control (clone, split, prune, opacity reset) & Adam manager for 3DGS.

    Automatically hooks 2D screen-space mean gradients (`means2d`) during forward/backward
    passes on `cloud`, accumulating resolution-normalized 2D gradient norms and visibility
    counts (`grad_accum`, `denom`) across multi-view batches while preserving per-Gaussian
    Adam `exp_avg` / `exp_avg_sq` momentum buffers across dynamic topology changes.
    """

    _PARAM_NAMES = ("means3d", "colors", "logit_opacities", "log_scales", "quats")

    def __init__(
        self,
        cloud: GaussianCloud,
        lr_means: float = 1.6e-3,
        lr_colors: float = 2.5e-3,
        lr_opacities: float = 5.0e-2,
        lr_scales: float = 5.0e-3,
        lr_quats: float = 1.0e-3,
        eps: float = 1e-15,
    ) -> None:
        if not cloud.trainable:
            raise ValueError("GaussianTrainer requires a GaussianCloud initialized with trainable=True.")
        self.cloud = cloud
        col_eps = max(float(eps), 1e-4) if cloud.colors.dtype == torch.float16 else float(eps)
        self.optimizer = torch.optim.Adam(
            [
                {"name": "means3d", "params": [cloud.means3d], "lr": float(lr_means)},
                {"name": "colors", "params": [cloud.colors], "lr": float(lr_colors), "eps": col_eps},
                {"name": "logit_opacities", "params": [cloud.logit_opacities], "lr": float(lr_opacities)},
                {"name": "log_scales", "params": [cloud.log_scales], "lr": float(lr_scales)},
                {"name": "quats", "params": [cloud.quats], "lr": float(lr_quats)},
            ],
            eps=float(eps),
        )
        self.grad_accum = torch.zeros((cloud.num_points,), dtype=torch.float32, device=cloud.device)
        self.denom = torch.zeros((cloud.num_points,), dtype=torch.float32, device=cloud.device)
        self.cloud._means2d_grad_hook = self._on_means2d_grad

    def _reset_grad_stats(self) -> None:
        n = self.cloud.num_points
        dev = self.cloud.device
        self.grad_accum = torch.zeros((n,), dtype=torch.float32, device=dev)
        self.denom = torch.zeros((n,), dtype=torch.float32, device=dev)

    def _on_means2d_grad(self, vis_ids: Tensor, grad_means2d: Tensor, width: int, height: int) -> None:
        with torch.no_grad():
            if self.grad_accum.shape[0] != self.cloud.num_points or self.grad_accum.device != self.cloud.device:
                self._reset_grad_stats()
            g = grad_means2d.detach()
            # Convert pixel-space dL/d(sx, sy) into NDC-space dL/d(ndc_x, ndc_y) for resolution invariance
            gx = g[:, 0] * (0.5 * float(width))
            gy = g[:, 1] * (0.5 * float(height))
            gnorm = torch.sqrt(gx * gx + gy * gy + 1e-16)
            ids = vis_ids.detach()
            self.grad_accum.index_add_(0, ids, gnorm)
            self.denom.index_add_(0, ids, torch.ones_like(gnorm))

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        self.optimizer.step()

    def average_grad_norms(self) -> Tensor:
        """Return `(N,)` mean 2D screen-space position gradient norm per Gaussian."""
        if self.grad_accum.shape[0] != self.cloud.num_points:
            self._reset_grad_stats()
        return self.grad_accum / self.denom.clamp(min=1.0)

    def _cat_tensors_to_optimizer(self, extension_dict: dict[str, Tensor]) -> None:
        n_new = int(extension_dict["means3d"].shape[0])
        if n_new == 0:
            return
        for group in self.optimizer.param_groups:
            name = group["name"]
            old_param = group["params"][0]
            ext = extension_dict[name].detach().to(device=old_param.device, dtype=old_param.dtype)
            new_param = nn.Parameter(torch.cat([old_param.detach(), ext], dim=0).contiguous())

            if old_param in self.optimizer.state:
                st = self.optimizer.state.pop(old_param)
                st["exp_avg"] = torch.cat([st["exp_avg"], torch.zeros_like(ext)], dim=0)
                st["exp_avg_sq"] = torch.cat([st["exp_avg_sq"], torch.zeros_like(ext)], dim=0)
                if "max_exp_avg_sq" in st:
                    st["max_exp_avg_sq"] = torch.cat([st["max_exp_avg_sq"], torch.zeros_like(ext)], dim=0)
                self.optimizer.state[new_param] = st

            group["params"][0] = new_param
            setattr(self.cloud, name, new_param)

        dev = self.cloud.device
        zeros_1d = torch.zeros((n_new,), dtype=torch.float32, device=dev)
        self.grad_accum = torch.cat([self.grad_accum, zeros_1d], dim=0)
        self.denom = torch.cat([self.denom, zeros_1d], dim=0)

    def _prune_optimizer(self, keep_mask: Tensor) -> None:
        if not bool(keep_mask.any()):
            keep_mask = keep_mask.clone()
            best_idx = int(torch.argmax(self.cloud.logit_opacities.detach()[:, 0]).item())
            keep_mask[best_idx] = True

        for group in self.optimizer.param_groups:
            name = group["name"]
            old_param = group["params"][0]
            new_param = nn.Parameter(old_param.detach()[keep_mask].contiguous())

            if old_param in self.optimizer.state:
                st = self.optimizer.state.pop(old_param)
                st["exp_avg"] = st["exp_avg"][keep_mask].contiguous()
                st["exp_avg_sq"] = st["exp_avg_sq"][keep_mask].contiguous()
                if "max_exp_avg_sq" in st:
                    st["max_exp_avg_sq"] = st["max_exp_avg_sq"][keep_mask].contiguous()
                self.optimizer.state[new_param] = st

            group["params"][0] = new_param
            setattr(self.cloud, name, new_param)

        self.grad_accum = self.grad_accum[keep_mask]
        self.denom = self.denom[keep_mask]

    def _replace_param_in_optimizer(self, target_name: str, new_tensor: Tensor) -> None:
        for group in self.optimizer.param_groups:
            if group["name"] != target_name:
                continue
            old_param = group["params"][0]
            new_param = nn.Parameter(new_tensor.detach().to(device=old_param.device, dtype=old_param.dtype).contiguous())
            if old_param in self.optimizer.state:
                st = self.optimizer.state.pop(old_param)
                st["exp_avg"] = torch.zeros_like(new_param)
                st["exp_avg_sq"] = torch.zeros_like(new_param)
                if "max_exp_avg_sq" in st:
                    st["max_exp_avg_sq"] = torch.zeros_like(new_param)
                self.optimizer.state[new_param] = st
            group["params"][0] = new_param
            setattr(self.cloud, target_name, new_param)
            break

    @torch.no_grad()
    def densify_and_clone(
        self,
        grad_threshold: float = 2e-4,
        max_scale: float = 0.05,
        grads: Tensor | None = None,
    ) -> int:
        """Clone under-reconstructed small Gaussians (`grad >= grad_threshold` and `max(scale) <= max_scale`)."""
        avg_grads = self.average_grad_norms() if grads is None else grads
        max_s = self.cloud.scales.detach().amax(dim=-1)
        sel = (avg_grads >= float(grad_threshold)) & (max_s <= float(max_scale))
        n_clone = int(sel.sum().item())
        if n_clone == 0:
            return 0

        self._cat_tensors_to_optimizer(
            {
                "means3d": self.cloud.means3d.detach()[sel],
                "colors": self.cloud.colors.detach()[sel],
                "logit_opacities": self.cloud.logit_opacities.detach()[sel],
                "log_scales": self.cloud.log_scales.detach()[sel],
                "quats": self.cloud.quats.detach()[sel],
            }
        )
        return n_clone

    @torch.no_grad()
    def densify_and_split(
        self,
        grad_threshold: float = 2e-4,
        max_scale: float = 0.05,
        n_split: int = 2,
        grads: Tensor | None = None,
    ) -> int:
        """Split over-reconstructed large Gaussians (`grad >= grad_threshold` and `max(scale) > max_scale`)."""
        k = max(int(n_split), 2)
        n_curr = self.cloud.num_points
        if grads is None:
            avg_grads = self.average_grad_norms()
        elif grads.shape[0] < n_curr:
            pad = torch.zeros((n_curr - grads.shape[0],), dtype=torch.float32, device=self.cloud.device)
            avg_grads = torch.cat([grads, pad], dim=0)
        else:
            avg_grads = grads[:n_curr]

        scales_all = self.cloud.scales.detach()
        max_s = scales_all.amax(dim=-1)
        sel = (avg_grads >= float(grad_threshold)) & (max_s > float(max_scale))
        n_sel = int(sel.sum().item())
        if n_sel == 0:
            return 0

        stds = scales_all[sel].repeat(k, 1)  # (k * n_sel, 3)
        samples = torch.randn_like(stds) * stds
        rots = quat_to_rotmat(self.cloud.quats.detach()[sel]).repeat(k, 1, 1)
        offsets = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1)
        new_means = self.cloud.means3d.detach()[sel].repeat(k, 1) + offsets

        shrunk_scales = (scales_all[sel] / (0.8 * float(k))).clamp(min=1e-4)
        new_log_scales = torch.log(shrunk_scales).repeat(k, 1)
        new_quats = self.cloud.quats.detach()[sel].repeat(k, 1)
        new_opac = self.cloud.logit_opacities.detach()[sel].repeat(k, 1)

        sel_cols = self.cloud.colors.detach()[sel]
        new_cols = sel_cols.repeat(k, 1, 1) if sel_cols.ndim == 3 else sel_cols.repeat(k, 1)

        self._cat_tensors_to_optimizer(
            {
                "means3d": new_means,
                "colors": new_cols,
                "logit_opacities": new_opac,
                "log_scales": new_log_scales,
                "quats": new_quats,
            }
        )

        # Prune the original oversized parent Gaussians while keeping existing + newly split children
        child_keep = torch.ones((k * n_sel,), dtype=torch.bool, device=self.cloud.device)
        keep_mask = torch.cat([~sel, child_keep], dim=0)
        self._prune_optimizer(keep_mask)
        return n_sel

    @torch.no_grad()
    def prune(
        self,
        min_opacity: float = 0.005,
        max_world_scale: float | None = None,
    ) -> int:
        """Prune transparent (`opacity < min_opacity`) and optionally oversized (`max(scale) > max_world_scale`) splats."""
        op = self.cloud.opacities.detach()[:, 0]
        prune_mask = op < float(min_opacity)
        if max_world_scale is not None:
            prune_mask = prune_mask | (self.cloud.scales.detach().amax(dim=-1) > float(max_world_scale))

        keep_mask = ~prune_mask
        if not bool(keep_mask.any()):
            best_idx = int(torch.argmax(self.cloud.logit_opacities.detach()[:, 0]).item())
            keep_mask = keep_mask.clone()
            keep_mask[best_idx] = True

        n_pruned = int((~keep_mask).sum().item())
        if n_pruned > 0:
            self._prune_optimizer(keep_mask)
        return n_pruned

    @torch.no_grad()
    def densify_and_prune(
        self,
        grad_threshold: float = 2e-4,
        max_scale: float = 0.05,
        min_opacity: float = 0.005,
        max_world_scale: float | None = None,
        n_split: int = 2,
    ) -> dict[str, int]:
        """Run full 3DGS adaptive density step (clone -> split -> prune) and clear accumulated 2D gradient stats."""
        grads = self.average_grad_norms().clone()
        n_cloned = self.densify_and_clone(grad_threshold=grad_threshold, max_scale=max_scale, grads=grads)
        n_split_parents = self.densify_and_split(
            grad_threshold=grad_threshold,
            max_scale=max_scale,
            n_split=n_split,
            grads=grads,
        )
        n_pruned = self.prune(min_opacity=min_opacity, max_world_scale=max_world_scale)
        self._reset_grad_stats()
        return {
            "cloned": n_cloned,
            "split": n_split_parents,
            "pruned": n_pruned,
            "num_points": self.cloud.num_points,
        }

    @torch.no_grad()
    def reset_opacity(self, max_opacity: float = 0.01) -> None:
        """Clamp all Gaussian opacities to at most `max_opacity` and reset opacity Adam momentum."""
        cur_opac = self.cloud.opacities.detach()
        clamped = torch.minimum(cur_opac, torch.full_like(cur_opac, float(max_opacity)))
        new_logits = _logit(clamped, device=self.cloud.device)
        self._replace_param_in_optimizer("logit_opacities", new_logits)
