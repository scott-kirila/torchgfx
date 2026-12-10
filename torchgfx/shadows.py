"""First-class Shadow Mapping system for TorchGFX (Hybrid Mesh + SDF casters, Texel-Snapped Frustums & 9-tap PCF).

Matches TorchGFX conventions 100%:
- Right-handed world & view space (+X right, +Y up, camera/light looks down -Z).
- Zero-to-one [0.0, 1.0] NDC depth (z_view = -near -> 0.0, z_view = -far -> 1.0).
- Screen space (0, 0) top-left, pixel (px, py) center at (px + 0.5, py + 0.5).
- Functional Framebuffer & ShadowMap outputs preserving PyTorch autograd.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Literal, Sequence
import weakref
import torch
from torch import Tensor
import torch.nn as nn

from . import metal_kernels as _mk
from .device import default_device
from .math3d import (
    Camera,
    look_at,
    normalize,
    transform_homogeneous,
    transform_points,
)
from .pipeline import RasterPipeline
from .raymarch import calc_sdf_normal
from .resources import Framebuffer, Mesh, Texture2D, sample2d
from .shader import RayShader, Shader

_LIVE_SHADOW_PASSES: "weakref.WeakSet[ShadowMapPass]" = weakref.WeakSet()


def clear_shadow_caches() -> None:
    """Clear all cached shadow-pass topology and scratch buffers across live `ShadowMapPass` instances."""
    for sp in list(_LIVE_SHADOW_PASSES):
        sp._clear_caches()


def _any_requires_grad(*vals: Any) -> bool:
    if not torch.is_grad_enabled():
        return False
    for v in vals:
        if isinstance(v, Tensor) and v.requires_grad:
            return True
    return False


def _has_accel_tensor(*vals: Any) -> bool:
    return any(isinstance(v, Tensor) and v.device.type != "cpu" for v in vals)


def _scalar_float(v: Tensor | float | int) -> float:
    return float(v.item()) if isinstance(v, Tensor) else float(v)


def orthographic(
    left: Tensor | float = -4.0,
    right: Tensor | float = 4.0,
    bottom: Tensor | float = -4.0,
    top: Tensor | float = 4.0,
    near: Tensor | float = 0.5,
    far: Tensor | float = 20.0,
    device: torch.device | str | None = None,
) -> Tensor:
    """Build a differentiable (4, 4) right-handed orthographic projection matrix with [0, 1] NDC depth.

    Maps:
        x_view in [left, right] -> x_clip in [-1.0, +1.0]
        y_view in [bottom, top] -> y_clip in [-1.0, +1.0]
        z_view = -near          -> z_clip = 0.0
        z_view = -far           -> z_clip = 1.0
        w_clip                  = 1.0
    """
    dev = device
    if dev is None:
        for val in (left, right, bottom, top, near, far):
            if isinstance(val, Tensor):
                dev = val.device
                break

    if not _any_requires_grad(left, right, bottom, top, near, far) and not _has_accel_tensor(
        left, right, bottom, top, near, far
    ):
        lf = _scalar_float(left)
        rf = _scalar_float(right)
        bf = _scalar_float(bottom)
        tf = _scalar_float(top)
        nf = _scalar_float(near)
        ff = _scalar_float(far)
        inv_rl = 1.0 / (rf - lf)
        inv_tb = 1.0 / (tf - bf)
        inv_nf = 1.0 / (nf - ff)
        return torch.tensor(
            [
                [2.0 * inv_rl, 0.0, 0.0, -(rf + lf) * inv_rl],
                [0.0, 2.0 * inv_tb, 0.0, -(tf + bf) * inv_tb],
                [0.0, 0.0, inv_nf, nf * inv_nf],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
            device=dev,
        )

    l = torch.as_tensor(left, dtype=torch.float32, device=dev)
    dev = l.device
    r = torch.as_tensor(right, dtype=torch.float32, device=dev)
    b = torch.as_tensor(bottom, dtype=torch.float32, device=dev)
    t = torch.as_tensor(top, dtype=torch.float32, device=dev)
    n = torch.as_tensor(near, dtype=torch.float32, device=dev)
    f = torch.as_tensor(far, dtype=torch.float32, device=dev)

    z = torch.zeros((), dtype=torch.float32, device=dev)
    o = torch.ones((), dtype=torch.float32, device=dev)

    inv_rl = 1.0 / (r - l)
    inv_tb = 1.0 / (t - b)
    inv_nf = 1.0 / (n - f)  # n - f < 0 when far > near

    r0 = torch.stack([2.0 * inv_rl, z, z, -(r + l) * inv_rl])
    r1 = torch.stack([z, 2.0 * inv_tb, z, -(t + b) * inv_tb])
    r2 = torch.stack([z, z, inv_nf, n * inv_nf])
    r3 = torch.stack([z, z, z, o])
    return torch.stack([r0, r1, r2, r3])


@dataclass
class OrthographicCamera(Camera):
    """Orthographic Camera subclass compatible with both RasterPipeline and RayPipeline."""

    ortho_extent: float = 4.0

    @property
    def is_ortho(self) -> bool:
        return True

    @property
    def proj(self) -> Tensor:
        ext = self.ortho_extent
        half_w = ext * self.aspect
        half_h = ext
        return orthographic(-half_w, half_w, -half_h, half_h, self.near, self.far, device=self.device)

    def generate_rays(self, height: int, width: int) -> tuple[Tensor, Tensor, Tensor]:
        """Generate parallel world-space orthographic rays matching raster pixel centers."""
        dev = self.device
        py = torch.arange(height, dtype=torch.float32, device=dev) + 0.5
        px = torch.arange(width, dtype=torch.float32, device=dev) + 0.5
        gy, gx = torch.meshgrid(py, px, indexing="ij")

        u = gx / float(width)
        v = gy / float(height)
        x_ndc = u * 2.0 - 1.0
        y_ndc = 1.0 - v * 2.0

        half_w = self.ortho_extent * self.aspect
        half_h = self.ortho_extent
        vx = x_ndc * half_w
        vy = y_ndc * half_h

        v_mat = self.view
        x_axis = v_mat[0, :3]
        y_axis = v_mat[1, :3]
        z_axis = v_mat[2, :3]  # +z_view points toward eye; rays march down -z_view

        ray_origins = (
            self.eye.view(1, 1, 3)
            + vx.unsqueeze(-1) * x_axis.view(1, 1, 3)
            + vy.unsqueeze(-1) * y_axis.view(1, 1, 3)
        )
        ray_dirs = normalize(-z_axis).view(1, 1, 3).expand(height, width, 3)
        screen_uv = torch.stack([u, v], dim=-1)
        return ray_origins, ray_dirs, screen_uv


class _FitToCameraDescriptor:
    """Allows `DirectionalShadowLight.fit_to_camera(...)` to be called on either the class or an instance."""

    def __get__(self, instance: DirectionalShadowLight | None, owner: type[DirectionalShadowLight]) -> Callable[..., DirectionalShadowLight]:
        if instance is None:
            return lambda camera, light_dir=(0.55, 0.78, 0.45), max_distance=18.0, resolution=1024, margin=2.0, device=None: owner._fit_to_camera_impl(
                camera=camera,
                light_dir=light_dir,
                max_distance=max_distance,
                resolution=resolution,
                margin=margin,
                device=device,
            )

        def _bound(
            camera: Camera,
            light_dir: Tensor | tuple[float, float, float] | None = None,
            max_distance: float = 18.0,
            resolution: int = 1024,
            margin: float = 2.0,
            device: torch.device | str | None = None,
        ) -> DirectionalShadowLight:
            eff_ld = instance.light_dir if light_dir is None else light_dir
            eff_dev = instance.device if device is None else device
            return owner._fit_to_camera_impl(
                camera=camera,
                light_dir=eff_ld,
                max_distance=max_distance,
                resolution=resolution,
                margin=margin,
                device=eff_dev,
            )

        return _bound


class DirectionalShadowLight:
    """Directional light source with orthographic shadow frustum, texel snapping, and ray generation.

    Convention: `light_dir` points FROM the scene target TOWARDS the light source,
    matching `BlinnPhongShader` and `calc_soft_shadow`.
    """

    def __init__(
        self,
        light_dir: Tensor | tuple[float, float, float] = (0.55, 0.78, 0.45),
        target: Tensor | tuple[float, float, float] = (0.0, 0.0, 0.0),
        ortho_extent: Tensor | float = 4.0,
        distance: Tensor | float = 8.0,
        near: Tensor | float = 0.5,
        far: Tensor | float = 20.0,
        up: Tensor | tuple[float, float, float] | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        dev = device
        if dev is None:
            for val in (light_dir, target, ortho_extent, distance, near, far, up):
                if isinstance(val, Tensor):
                    dev = val.device
                    break
        if dev is None:
            dev = default_device()

        can_cache_cpu = not _any_requires_grad(
            light_dir, target, ortho_extent, distance, near, far, up
        ) and not _has_accel_tensor(light_dir, target, ortho_extent, distance, near, far, up)

        self._cpu_tuple_meta: tuple[Any, ...] | None = None
        self._matrix_cache: tuple[Any, Tensor, Tensor, Tensor, Tensor, Tensor] | None = None

        if can_cache_cpu:
            ld_raw = (
                (float(light_dir[0].item()), float(light_dir[1].item()), float(light_dir[2].item()))
                if isinstance(light_dir, Tensor)
                else (float(light_dir[0]), float(light_dir[1]), float(light_dir[2]))
            )
            ln = max(math.sqrt(ld_raw[0] ** 2 + ld_raw[1] ** 2 + ld_raw[2] ** 2), 1e-8)
            ld_unit = (ld_raw[0] / ln, ld_raw[1] / ln, ld_raw[2] / ln)
            tgt_xyz = (
                (float(target[0].item()), float(target[1].item()), float(target[2].item()))
                if isinstance(target, Tensor)
                else (float(target[0]), float(target[1]), float(target[2]))
            )
            if up is not None:
                up_xyz = (
                    (float(up[0].item()), float(up[1].item()), float(up[2].item()))
                    if isinstance(up, Tensor)
                    else (float(up[0]), float(up[1]), float(up[2]))
                )
            else:
                up_xyz = (0.0, 0.0, -1.0) if abs(ld_unit[1]) > 0.99 else (0.0, 1.0, 0.0)

            self.light_dir = torch.tensor(ld_unit, dtype=torch.float32, device=dev)
            self.target = torch.tensor(tgt_xyz, dtype=torch.float32, device=dev)
            self._explicit_up = torch.tensor(up_xyz, dtype=torch.float32, device=dev) if up is not None else None
            self._cpu_tuple_meta = (
                self.light_dir,
                self.light_dir._version,
                ld_unit,
                self.target,
                self.target._version,
                tgt_xyz,
                up_xyz,
            )
        else:
            ld = light_dir if isinstance(light_dir, Tensor) else torch.tensor(light_dir, dtype=torch.float32, device=dev)
            dev = ld.device
            self.light_dir = normalize(ld.to(dtype=torch.float32, device=dev))
            self.target = (
                target.to(dtype=torch.float32, device=dev)
                if isinstance(target, Tensor)
                else torch.tensor(target, dtype=torch.float32, device=dev)
            )
            self._explicit_up = (
                up.to(dtype=torch.float32, device=dev)
                if isinstance(up, Tensor)
                else (torch.tensor(up, dtype=torch.float32, device=dev) if up is not None else None)
            )

        self.ortho_extent = ortho_extent
        self.distance = distance
        self.near = near
        self.far = far

    @classmethod
    def create(
        cls,
        light_dir: Tensor | tuple[float, float, float] = (0.55, 0.78, 0.45),
        target: Tensor | tuple[float, float, float] = (0.0, 0.0, 0.0),
        ortho_extent: Tensor | float = 4.0,
        distance: Tensor | float = 8.0,
        near: Tensor | float = 0.5,
        far: Tensor | float = 20.0,
        up: Tensor | tuple[float, float, float] | None = None,
        device: torch.device | str | None = None,
    ) -> DirectionalShadowLight:
        return cls(
            light_dir=light_dir,
            target=target,
            ortho_extent=ortho_extent,
            distance=distance,
            near=near,
            far=far,
            up=up,
            device=device,
        )

    @classmethod
    def _fit_to_camera_impl(
        cls,
        camera: Camera,
        light_dir: Tensor | tuple[float, float, float] = (0.55, 0.78, 0.45),
        max_distance: float = 18.0,
        resolution: int = 1024,
        margin: float = 2.0,
        device: torch.device | str | None = None,
    ) -> DirectionalShadowLight:
        """Fit a rotation-invariant, texel-grid-snapped orthographic shadow frustum to a `Camera` slice.

        Guarantees zero sub-texel shadow swimming/crawling under camera translation or rotation:
        1. Computes the 8 world-space frustum slice corners `[camera.near, min(camera.far, max_distance)]`.
        2. Bounds the slice with a quantized bounding sphere (`ortho_extent`), keeping world texel size
           `texel_size = 2 * ortho_extent / resolution` invariant to camera rotation and translation.
        3. Projects the sphere center onto a fixed world-origin light basis `(lx, ly, lz)` and snaps
           `(cx, cy, cz)` to exact integer multiples of `texel_size`.
        """
        dev = camera.device if device is None else torch.device(device)
        cpu = torch.device("cpu")

        if isinstance(light_dir, Tensor):
            ld_cpu = normalize(light_dir.detach().to(device=cpu, dtype=torch.float32))
            ld_xyz = (float(ld_cpu[0].item()), float(ld_cpu[1].item()), float(ld_cpu[2].item()))
        else:
            lx0, ly0, lz0 = float(light_dir[0]), float(light_dir[1]), float(light_dir[2])
            ln = max(math.sqrt(lx0 * lx0 + ly0 * ly0 + lz0 * lz0), 1e-8)
            ld_xyz = (lx0 / ln, ly0 / ln, lz0 / ln)

        up_xyz = (0.0, 0.0, -1.0) if abs(ld_xyz[1]) > 0.99 else (0.0, 1.0, 0.0)
        origin_view = look_at(ld_xyz, (0.0, 0.0, 0.0), up_xyz, device=cpu)
        l_x = origin_view[0, :3]
        l_y = origin_view[1, :3]
        l_z = origin_view[2, :3]  # +ld_xyz

        cam_v_cpu = camera.view.detach().to(device=cpu, dtype=torch.float32)
        cam_eye_cpu = camera.eye.detach().to(device=cpu, dtype=torch.float32)
        cam_x = cam_v_cpu[0, :3]
        cam_y = cam_v_cpu[1, :3]
        cam_fwd = -cam_v_cpu[2, :3]

        z_near = float(camera.near.detach().item()) if isinstance(camera.near, Tensor) else float(camera.near)
        cam_far = float(camera.far.detach().item()) if isinstance(camera.far, Tensor) else float(camera.far)
        z_far = max(z_near + 0.1, min(cam_far, float(max_distance)))
        asp = float(camera.aspect.detach().item()) if isinstance(camera.aspect, Tensor) else float(camera.aspect)

        is_ortho_cam = bool(getattr(camera, "is_ortho", False) or hasattr(camera, "ortho_extent"))
        if is_ortho_cam:
            o_ext = float(getattr(camera, "ortho_extent", 4.0))
            hh_n = hh_f = o_ext
            hw_n = hw_f = o_ext * asp
        else:
            fov_f = float(camera.fov_y.detach().item()) if isinstance(camera.fov_y, Tensor) else float(camera.fov_y)
            tan_half = math.tan(fov_f * 0.5)
            hh_n = z_near * tan_half
            hw_n = hh_n * asp
            hh_f = z_far * tan_half
            hw_f = hh_f * asp

        c_near = cam_eye_cpu + z_near * cam_fwd
        c_far = cam_eye_cpu + z_far * cam_fwd
        corners = torch.stack(
            [
                c_near - hw_n * cam_x - hh_n * cam_y,
                c_near + hw_n * cam_x - hh_n * cam_y,
                c_near - hw_n * cam_x + hh_n * cam_y,
                c_near + hw_n * cam_x + hh_n * cam_y,
                c_far - hw_f * cam_x - hh_f * cam_y,
                c_far + hw_f * cam_x - hh_f * cam_y,
                c_far - hw_f * cam_x + hh_f * cam_y,
                c_far + hw_f * cam_x + hh_f * cam_y,
            ],
            dim=0,
        )  # (8, 3)

        # Analytic circumcenter along camera forward axis minimizes sphere radius and depends ONLY on
        # (z_near, z_far, fov, aspect), so radius is 100% invariant to camera translation and rotation!
        r_n2 = hw_n * hw_n + hh_n * hh_n
        r_f2 = hw_f * hw_f + hh_f * hh_f
        dz = max(z_far - z_near, 1e-4)
        z_center = 0.5 * (z_near + z_far) + (r_f2 - r_n2) / (2.0 * dz)
        z_center = max(z_near, min(z_far, z_center))
        sphere_center = cam_eye_cpu + z_center * cam_fwd

        max_rad = float(torch.linalg.vector_norm(corners - sphere_center.unsqueeze(0), dim=-1).max().item())
        # Quantize radius to 1/64th unit to avoid float32 boundary rounding flips
        ortho_ext = max(0.5, math.ceil((max_rad + 0.02) * 64.0) / 64.0)

        res_i = max(int(resolution), 1)
        texel_size = (2.0 * ortho_ext) / float(res_i)

        cx = float(torch.dot(sphere_center, l_x).item())
        cy = float(torch.dot(sphere_center, l_y).item())
        cz = float(torch.dot(sphere_center, l_z).item())

        cx_snap = math.floor(cx / texel_size + 0.5) * texel_size
        cy_snap = math.floor(cy / texel_size + 0.5) * texel_size
        cz_snap = math.floor(cz / texel_size + 0.5) * texel_size

        snapped_target = cx_snap * l_x + cy_snap * l_y + cz_snap * l_z
        tgt_tuple = (
            float(snapped_target[0].item()),
            float(snapped_target[1].item()),
            float(snapped_target[2].item()),
        )

        pad = max(float(margin), 0.5)
        near_val = 0.5
        dist_val = ortho_ext + pad + near_val
        far_val = near_val + 2.0 * (ortho_ext + pad)

        return cls(
            light_dir=ld_xyz,
            target=tgt_tuple,
            ortho_extent=ortho_ext,
            distance=dist_val,
            near=near_val,
            far=far_val,
            up=up_xyz,
            device=dev,
        )

    fit_to_camera = _FitToCameraDescriptor()

    @property
    def device(self) -> torch.device:
        return self.light_dir.device

    def _valid_cpu_meta(self) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]] | None:
        meta = self._cpu_tuple_meta
        if meta is None:
            return None
        ldt, ldv, ld_unit, tgt, tgv, tgt_xyz, up_xyz = meta
        if (
            self.light_dir is ldt
            and not ldt.requires_grad
            and ldt._version == ldv
            and self.target is tgt
            and not tgt.requires_grad
            and tgt._version == tgv
            and self._explicit_up is None
        ):
            return ld_unit, tgt_xyz, up_xyz
        return None

    def _cached_transforms(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None:
        if _any_requires_grad(
            self.light_dir, self.target, self.ortho_extent, self.distance, self.near, self.far, self._explicit_up
        ):
            return None
        if not all(isinstance(x, (int, float)) for x in (self.ortho_extent, self.distance, self.near, self.far)):
            return None

        # Store direct tensor references (not raw `id()`) in cache tuple so GC address reuse can never collide!
        key = (
            self.light_dir._version,
            self.target._version,
            self._explicit_up._version if isinstance(self._explicit_up, Tensor) else 0,
            float(self.ortho_extent),  # type: ignore[arg-type]
            float(self.distance),  # type: ignore[arg-type]
            float(self.near),  # type: ignore[arg-type]
            float(self.far),  # type: ignore[arg-type]
            self.device.type,
            self.device.index,
        )
        mc = self._matrix_cache
        if mc is not None:
            (prev_refs, prev_key), e_c, u_c, v_c, p_c, vp_c = mc
            if (
                prev_key == key
                and prev_refs[0] is self.light_dir
                and prev_refs[1] is self.target
                and prev_refs[2] is self._explicit_up
            ):
                return e_c, u_c, v_c, p_c, vp_c

        dev = self.device
        ext_f = float(self.ortho_extent)  # type: ignore[arg-type]
        dist_f = float(self.distance)  # type: ignore[arg-type]
        near_f = float(self.near)  # type: ignore[arg-type]
        far_f = float(self.far)  # type: ignore[arg-type]

        cmeta = self._valid_cpu_meta()
        if cmeta is not None:
            ld_unit, tgt_xyz, up_xyz = cmeta
            eye_xyz = (
                tgt_xyz[0] + ld_unit[0] * dist_f,
                tgt_xyz[1] + ld_unit[1] * dist_f,
                tgt_xyz[2] + ld_unit[2] * dist_f,
            )
            eye_t = torch.tensor(eye_xyz, dtype=torch.float32, device=dev)
            up_t = torch.tensor(up_xyz, dtype=torch.float32, device=dev)
            v_mat = look_at(eye_xyz, tgt_xyz, up_xyz, device=dev)
        else:
            eye_t = self.target + self.light_dir * dist_f
            if self._explicit_up is not None:
                up_t = self._explicit_up
            else:
                world_up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev)
                alt_up = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=dev)
                up_t = torch.where(torch.abs(torch.dot(self.light_dir, world_up)) > 0.99, alt_up, world_up)
            v_mat = look_at(eye_t, self.target, up_t, device=dev)

        p_mat = orthographic(-ext_f, ext_f, -ext_f, ext_f, near_f, far_f, device=dev)
        vp_mat = p_mat @ v_mat
        refs = (self.light_dir, self.target, self._explicit_up)
        self._matrix_cache = ((refs, key), eye_t, up_t, v_mat, p_mat, vp_mat)
        return eye_t, up_t, v_mat, p_mat, vp_mat

    @property
    def eye(self) -> Tensor:
        ct = self._cached_transforms()
        if ct is not None:
            return ct[0]
        dist = torch.as_tensor(self.distance, dtype=torch.float32, device=self.device)
        return self.target + self.light_dir * dist

    @property
    def up(self) -> Tensor:
        ct = self._cached_transforms()
        if ct is not None:
            return ct[1]
        if self._explicit_up is not None:
            return self._explicit_up
        dev = self.device
        world_up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev)
        alt_up = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=dev)
        collinear = torch.abs(torch.dot(self.light_dir, world_up)) > 0.99
        return torch.where(collinear, alt_up, world_up)

    @property
    def view(self) -> Tensor:
        ct = self._cached_transforms()
        if ct is not None:
            return ct[2]
        return look_at(self.eye, self.target, self.up, device=self.device)

    @property
    def proj(self) -> Tensor:
        ct = self._cached_transforms()
        if ct is not None:
            return ct[3]
        ext = torch.as_tensor(self.ortho_extent, dtype=torch.float32, device=self.device)
        return orthographic(-ext, ext, -ext, ext, self.near, self.far, device=self.device)

    @property
    def light_vp(self) -> Tensor:
        ct = self._cached_transforms()
        if ct is not None:
            return ct[4]
        return self.proj @ self.view

    @property
    def vp(self) -> Tensor:
        return self.light_vp

    def mvp(self, model: Tensor | None = None) -> Tensor:
        if model is None:
            return self.light_vp
        return self.light_vp @ model

    def to_camera(self) -> OrthographicCamera:
        """Convert this directional shadow light into an `OrthographicCamera` (`Camera` subclass)."""
        ext = float(self.ortho_extent.detach().item()) if isinstance(self.ortho_extent, Tensor) else float(self.ortho_extent)
        near_f = float(self.near.detach().item()) if isinstance(self.near, Tensor) else float(self.near)
        far_f = float(self.far.detach().item()) if isinstance(self.far, Tensor) else float(self.far)
        return OrthographicCamera(
            eye=self.eye,
            target=self.target,
            up=self.up,
            aspect=1.0,
            near=near_f,
            far=far_f,
            ortho_extent=ext,
        )

    def generate_rays(self, height: int, width: int) -> tuple[Tensor, Tensor, Tensor]:
        """Generate parallel world-space light rays `(ray_origins, ray_dirs, screen_uv)` matching raster pixels."""
        dev = self.device
        py = torch.arange(height, dtype=torch.float32, device=dev) + 0.5
        px = torch.arange(width, dtype=torch.float32, device=dev) + 0.5
        gy, gx = torch.meshgrid(py, px, indexing="ij")

        u = gx / float(width)
        v = gy / float(height)
        x_ndc = u * 2.0 - 1.0
        y_ndc = 1.0 - v * 2.0

        ext = torch.as_tensor(self.ortho_extent, dtype=torch.float32, device=dev)
        vx = x_ndc * ext
        vy = y_ndc * ext

        v_mat = self.view
        x_axis = v_mat[0, :3]
        y_axis = v_mat[1, :3]

        ray_origins = (
            self.eye.view(1, 1, 3)
            + vx.unsqueeze(-1) * x_axis.view(1, 1, 3)
            + vy.unsqueeze(-1) * y_axis.view(1, 1, 3)
        )
        ray_dirs = (-self.light_dir).view(1, 1, 3).expand(height, width, 3)
        screen_uv = torch.stack([u, v], dim=-1)
        return ray_origins, ray_dirs, screen_uv

    def world_to_ndc_depth(self, world_points: Tensor) -> Tensor:
        """Project `(..., 3)` world positions into `[0, 1]` light-space NDC depth."""
        clip = transform_homogeneous(world_points, self.light_vp)
        w = clip[..., 3].clamp(min=1e-7)
        return clip[..., 2] / w


@dataclass
class ShadowMap:
    """Directional shadow map container holding `(S, S)` [0, 1] depth and light transform.

    Attributes:
        depth: (S, S) float32 depth tensor in [0.0, 1.0] (1.0 = unoccluded / far plane).
        light_vp: (4, 4) float32 light view-projection matrix.
        light_dir: (3,) float32 normalized direction towards the light.
        texture: Texture2D wrapping `(1, S, S)` depth for hardware-style UV sampling.
    """

    depth: Tensor
    light_vp: Tensor
    light_dir: Tensor
    texture: Texture2D | None = None

    def __post_init__(self) -> None:
        if self.depth.ndim == 3 and self.depth.shape[0] == 1:
            self.depth = self.depth.squeeze(0)
        assert self.depth.ndim == 2, f"Expected (S, S) shadow depth tensor, got {tuple(self.depth.shape)}"
        self.light_dir = normalize(self.light_dir)
        if self.texture is None:
            self.texture = Texture2D(self.depth.unsqueeze(0), trainable=False)

    @property
    def resolution(self) -> int:
        return int(self.depth.shape[0])

    @property
    def height(self) -> int:
        return int(self.depth.shape[0])

    @property
    def width(self) -> int:
        return int(self.depth.shape[1])

    @property
    def device(self) -> torch.device:
        return self.depth.device


class DepthOnlyShader(Shader):
    """Minimal depth-pass raster shader projecting vertices into light clip space."""

    def metal_shader_type(self) -> int:
        return 2

    def vertex(self, mesh: Mesh, **uniforms) -> tuple[Tensor, dict[str, Tensor]]:
        if "mvp" in uniforms:
            mvp: Tensor = uniforms["mvp"]
        else:
            light_vp: Tensor = uniforms["light_vp"]
            model: Tensor | None = uniforms.get("model")
            mvp = light_vp @ model if model is not None else light_vp

        if not _any_requires_grad(mesh.vertices, mvp):
            clip = mesh.vertices @ mvp[:, :3].transpose(0, 1) + mvp[:, 3]
            if _mk.METAL_ENABLED and clip.device.type == "mps":
                return clip, {"ndc_z": clip[:, 2:3]}
            w_safe = clip[:, 3:4].clamp(min=1e-7)
            return clip, {"ndc_z": clip[:, 2:3] / w_safe}

        clip = transform_homogeneous(mesh.vertices, mvp)
        w_safe = clip[:, 3:4].clamp(min=1e-7)
        return clip, {"ndc_z": clip[:, 2:3] / w_safe}

    def fragment(self, varyings: dict[str, Tensor], **uniforms) -> Tensor:
        z = varyings["ndc_z"].clamp(0.0, 1.0)
        return torch.cat([z, z, z, torch.ones_like(z)], dim=-1)


BoundsSpec = (
    tuple[tuple[float, float, float] | Tensor, tuple[float, float, float] | Tensor]
    | float
    | Tensor
    | None
)
SdfCasterSpec = (
    Callable[[Tensor], Tensor]
    | RayShader
    | tuple[Callable[[Tensor], Tensor] | RayShader, BoundsSpec]
)


def _parse_bounds(bounds: BoundsSpec, device: torch.device) -> tuple[Tensor, Tensor] | None:
    if bounds is None:
        return None
    if isinstance(bounds, (int, float)):
        r = float(bounds)
        b_max = torch.tensor([r, r, r], dtype=torch.float32, device=device)
        return -b_max, b_max
    if isinstance(bounds, Tensor):
        if bounds.ndim == 0:
            r = bounds.to(dtype=torch.float32, device=device)
            b_max = torch.stack([r, r, r])
            return -b_max, b_max
        if bounds.shape == (3,):
            b_max = bounds.to(dtype=torch.float32, device=device).abs()
            return -b_max, b_max
        if bounds.shape == (2, 3):
            b = bounds.to(dtype=torch.float32, device=device)
            return b[0], b[1]
    if isinstance(bounds, (tuple, list)) and len(bounds) == 2:
        b0 = torch.as_tensor(bounds[0], dtype=torch.float32, device=device)
        b1 = torch.as_tensor(bounds[1], dtype=torch.float32, device=device)
        return torch.minimum(b0, b1), torch.maximum(b0, b1)
    raise ValueError(f"Unsupported SDF bounds specification: {bounds!r}")


class ShadowMapPass(nn.Module):
    """Hybrid shadow map render pass writing both triangle meshes and SDF casters into one `[0, 1]` depth map."""

    def __init__(
        self,
        resolution: int = 1024,
        cull: Literal["back", "front", "none"] = "none",
        mode: Literal["hard", "soft"] = "hard",
        sdf_max_steps: int = 64,
        sdf_hit_eps: float = 1.5e-3,
        differentiable_sdf: bool = False,
    ) -> None:
        super().__init__()
        self.resolution = resolution
        self.sdf_max_steps = sdf_max_steps
        self.sdf_hit_eps = sdf_hit_eps
        self.differentiable_sdf = differentiable_sdf
        self.depth_shader = DepthOnlyShader()
        self.raster_pipe = RasterPipeline(
            shader=self.depth_shader,
            cull=cull,
            mode=mode,
            depth_test=True,
            depth_write=True,
        )
        self._empty_attr_cache: tuple[torch.device, Tensor, Tensor] | None = None
        # Bounded 8-entry LRU list of `(weakrefs_tuple, meta_key_tuple, merged_faces_tensor)`
        self._faces_lru: list[tuple[tuple[weakref.ReferenceType[Tensor], ...], tuple[Any, ...], Tensor]] = []
        _LIVE_SHADOW_PASSES.add(self)

    def _clear_caches(self) -> None:
        self._empty_attr_cache = None
        self._faces_lru.clear()

    def _get_fast_fb(self, res: int, dev: torch.device) -> tuple[Framebuffer, Tensor, Tensor]:
        ec = self._empty_attr_cache
        if ec is None or ec[0] != dev:
            empty_n = torch.empty((0, 3), dtype=torch.float32, device=dev)
            empty_uv = torch.empty((0, 2), dtype=torch.float32, device=dev)
            self._empty_attr_cache = (dev, empty_n, empty_uv)
        else:
            _, empty_n, empty_uv = ec
        # Fresh per-call color & depth buffers so in-place downstream mutations can never corrupt subsequent passes
        clear_c = torch.ones((res, res, 4), dtype=torch.float32, device=dev)
        depth = torch.ones((res, res), dtype=torch.float32, device=dev)
        return Framebuffer(color=clear_c, depth=depth, vis_tri_id=None), empty_n, empty_uv

    def _lookup_or_build_merged_faces(self, parsed_meshes: list[Mesh], dev: torch.device) -> Tensor:
        meta_key = (
            dev.type,
            dev.index,
            *[
                (
                    int(m.vertices.shape[0]),
                    int(m.faces.shape[0]),
                    int(m.faces._version),
                    int(getattr(m, "_revision", 0)),
                )
                for m in parsed_meshes
            ],
        )
        for idx, (wrefs, k, cached_faces) in enumerate(self._faces_lru):
            if k == meta_key and len(wrefs) == len(parsed_meshes):
                if all(wr() is m.faces for wr, m in zip(wrefs, parsed_meshes)):
                    if idx != len(self._faces_lru) - 1:
                        entry = self._faces_lru.pop(idx)
                        self._faces_lru.append(entry)
                    return cached_faces

        faces_list: list[Tensor] = []
        v_off = 0
        for m in parsed_meshes:
            faces_list.append(m.faces.clone() if v_off == 0 else (m.faces + v_off))
            v_off += int(m.vertices.shape[0])
        merged_faces = torch.cat(faces_list, dim=0)

        wrefs_new = tuple(weakref.ref(m.faces) for m in parsed_meshes)
        if len(self._faces_lru) >= 8:
            self._faces_lru.pop(0)
        self._faces_lru.append((wrefs_new, meta_key, merged_faces))
        return merged_faces

    def _unpack_sdf_caster(
        self,
        sdf_caster: SdfCasterSpec,
    ) -> tuple[Callable[[Tensor], Tensor] | RayShader, BoundsSpec]:
        if isinstance(sdf_caster, tuple) and len(sdf_caster) == 2:
            return sdf_caster
        return sdf_caster, getattr(sdf_caster, "sdf_bounds", None)  # type: ignore[return-value]

    def _resolve_sdf_caster(
        self,
        sdf_caster: SdfCasterSpec,
        device: torch.device,
        sdf_uniforms: dict,
    ) -> tuple[Callable[[Tensor], Tensor], tuple[Tensor, Tensor] | None]:
        caster_obj, bounds_raw = self._unpack_sdf_caster(sdf_caster)
        if isinstance(caster_obj, RayShader):
            shader_ref = caster_obj
            sdf_fn: Callable[[Tensor], Tensor] = lambda p: shader_ref.sdf(p, **sdf_uniforms)
        else:
            sdf_fn = caster_obj

        return sdf_fn, _parse_bounds(bounds_raw, device)

    def _march_sdf_depth_nosync(
        self,
        base_depth: Tensor,
        light: DirectionalShadowLight,
        sdf_fn: Callable[[Tensor], Tensor],
        bounds: tuple[Tensor, Tensor] | None,
    ) -> Tensor:
        """Zero-sync MPS sphere tracer for arbitrary Python `sdf_fn` casters (no `.item()` or `nonzero()`)."""
        height, width = int(base_depth.shape[0]), int(base_depth.shape[1])
        dev = base_depth.device
        near_t = (
            light.near.detach().to(device=dev, dtype=torch.float32)
            if isinstance(light.near, Tensor)
            else torch.tensor(float(light.near), dtype=torch.float32, device=dev)
        )
        far_t = (
            light.far.detach().to(device=dev, dtype=torch.float32)
            if isinstance(light.far, Tensor)
            else torch.tensor(float(light.far), dtype=torch.float32, device=dev)
        )

        ro, rd, _ = light.generate_rays(height, width)
        ro_flat = ro.reshape(-1, 3)
        rd_flat = rd.reshape(-1, 3)

        if bounds is not None:
            b_min, b_max = bounds
            pos_eps = torch.full_like(rd_flat, 1e-8)
            neg_eps = torch.full_like(rd_flat, -1e-8)
            safe_rd = torch.where(rd_flat.abs() < 1e-8, torch.where(rd_flat >= 0.0, pos_eps, neg_eps), rd_flat)
            inv_rd = 1.0 / safe_rd
            t0 = (b_min - ro_flat) * inv_rd
            t1 = (b_max - ro_flat) * inv_rd
            t_curr = torch.maximum(torch.minimum(t0, t1).amax(dim=-1), near_t)
            t_max = torch.minimum(torch.maximum(t0, t1).amin(dim=-1), far_t)
            done = t_max < t_curr
        else:
            num_rays = ro_flat.shape[0]
            t_curr = near_t.expand(num_rays).clone()
            t_max = far_t.expand(num_rays)
            done = torch.zeros((num_rays,), dtype=torch.bool, device=dev)

        hit = torch.zeros_like(done)
        with torch.no_grad():
            for _ in range(self.sdf_max_steps):
                pts = ro_flat + t_curr.unsqueeze(-1) * rd_flat
                d = sdf_fn(pts)
                newly_hit = (~done) & (d < self.sdf_hit_eps)
                hit = hit | newly_hit
                t_curr = torch.where(done | newly_hit, t_curr, t_curr + d)
                done = done | hit | (t_curr > t_max)

            hit_pos = ro_flat + t_curr.unsqueeze(-1) * rd_flat
            vp = light.light_vp
            clip_z = hit_pos @ vp[2, :3] + vp[2, 3]
            clip_w = (hit_pos @ vp[3, :3] + vp[3, 3]).clamp(min=1e-7)
            ndc_z = (clip_z / clip_w).clamp(0.0, 1.0).reshape(height, width)
            hit_2d = hit.reshape(height, width)
            return torch.where(hit_2d, torch.minimum(base_depth, ndc_z), base_depth)

    def _march_sdf_depth(
        self,
        base_depth: Tensor,
        light: DirectionalShadowLight,
        sdf_fn: Callable[[Tensor], Tensor],
        bounds: tuple[Tensor, Tensor] | None,
    ) -> Tensor:
        height, width = int(base_depth.shape[0]), int(base_depth.shape[1])
        dev = base_depth.device
        near_f = float(light.near.detach().item()) if isinstance(light.near, Tensor) else float(light.near)
        far_f = float(light.far.detach().item()) if isinstance(light.far, Tensor) else float(light.far)

        if bounds is not None:
            b_min, b_max = bounds
            corners = torch.stack(
                [
                    torch.stack([b_min[0], b_min[1], b_min[2]]),
                    torch.stack([b_max[0], b_min[1], b_min[2]]),
                    torch.stack([b_min[0], b_max[1], b_min[2]]),
                    torch.stack([b_max[0], b_max[1], b_min[2]]),
                    torch.stack([b_min[0], b_min[1], b_max[2]]),
                    torch.stack([b_max[0], b_min[1], b_max[2]]),
                    torch.stack([b_min[0], b_max[1], b_max[2]]),
                    torch.stack([b_max[0], b_max[1], b_max[2]]),
                ],
                dim=0,
            )
            clip_c = transform_homogeneous(corners, light.light_vp)
            ndc_c = clip_c[:, :3] / clip_c[:, 3:4].clamp(min=1e-7)
            sx_c = (ndc_c[:, 0] + 1.0) * (0.5 * float(width))
            sy_c = (1.0 - ndc_c[:, 1]) * (0.5 * float(height))
            px0 = max(0, int(torch.floor(sx_c.min()).item()) - 1)
            px1 = min(width - 1, int(torch.ceil(sx_c.max()).item()) + 1)
            py0 = max(0, int(torch.floor(sy_c.min()).item()) - 1)
            py1 = min(height - 1, int(torch.ceil(sy_c.max()).item()) + 1)
            if (
                px0 > px1
                or py0 > py1
                or float(ndc_c[:, 2].max().item()) < 0.0
                or float(ndc_c[:, 2].min().item()) > 1.0
            ):
                return base_depth

            py_i = torch.arange(py0, py1 + 1, dtype=torch.int64, device=dev)
            px_i = torch.arange(px0, px1 + 1, dtype=torch.int64, device=dev)
            gpy, gpx = torch.meshgrid(py_i, px_i, indexing="ij")
            sub_global_pix = (gpy * width + gpx).reshape(-1)

            u = (gpx.to(torch.float32) + 0.5) / float(width)
            v = (gpy.to(torch.float32) + 0.5) / float(height)
            x_ndc = u * 2.0 - 1.0
            y_ndc = 1.0 - v * 2.0
            ext = torch.as_tensor(light.ortho_extent, dtype=torch.float32, device=dev)
            v_mat = light.view
            x_axis, y_axis = v_mat[0, :3], v_mat[1, :3]
            ro_flat = (
                light.eye.view(1, 1, 3)
                + (x_ndc * ext).unsqueeze(-1) * x_axis.view(1, 1, 3)
                + (y_ndc * ext).unsqueeze(-1) * y_axis.view(1, 1, 3)
            ).reshape(-1, 3)
            rd_flat = (-light.light_dir).view(1, 3).expand(ro_flat.shape[0], 3)

            pos_eps = torch.full_like(rd_flat, 1e-8)
            neg_eps = torch.full_like(rd_flat, -1e-8)
            safe_rd = torch.where(rd_flat.abs() < 1e-8, torch.where(rd_flat >= 0.0, pos_eps, neg_eps), rd_flat)
            inv_rd = 1.0 / safe_rd
            t0 = (b_min - ro_flat) * inv_rd
            t1 = (b_max - ro_flat) * inv_rd
            tmin = torch.minimum(t0, t1).amax(dim=-1)
            tmax = torch.maximum(t0, t1).amin(dim=-1)

            t_start_all = tmin.clamp(min=near_f)
            t_end_all = tmax.clamp(max=far_f)
            sub_hit = torch.nonzero(t_end_all >= t_start_all, as_tuple=False).squeeze(-1)
            if sub_hit.numel() == 0:
                return base_depth
            cand_idx = sub_global_pix[sub_hit]
            ro_cand = ro_flat[sub_hit]
            rd_cand = rd_flat[sub_hit]
            t_cand = t_start_all[sub_hit]
            tmax_cand = t_end_all[sub_hit]
        else:
            ro, rd, _ = light.generate_rays(height, width)
            ro_cand = ro.reshape(-1, 3)
            rd_cand = rd.reshape(-1, 3)
            num_rays = ro_cand.shape[0]
            cand_idx = torch.arange(num_rays, dtype=torch.int64, device=dev)
            t_cand = torch.full((num_rays,), near_f, dtype=torch.float32, device=dev)
            tmax_cand = torch.full((num_rays,), far_f, dtype=torch.float32, device=dev)

        num_cand = cand_idx.shape[0]
        hit_cand = torch.zeros((num_cand,), dtype=torch.bool, device=dev)
        active_local = torch.arange(num_cand, dtype=torch.int64, device=dev)

        compact_interval = 8
        with torch.no_grad():
            ro_det = ro_cand.detach()
            rd_det = rd_cand.detach()
            step = 0
            while step < self.sdf_max_steps and active_local.numel() > 0:
                sub_steps = min(compact_interval, self.sdf_max_steps - step)
                ro_act = ro_det[active_local]
                rd_act = rd_det[active_local]
                t_act = t_cand[active_local]
                tmax_act = tmax_cand[active_local]
                done_act = torch.zeros_like(t_act, dtype=torch.bool)
                hit_act = torch.zeros_like(t_act, dtype=torch.bool)

                for _ in range(sub_steps):
                    pts = ro_act + t_act.unsqueeze(-1) * rd_act
                    d = sdf_fn(pts)
                    newly_hit = (~done_act) & (d < self.sdf_hit_eps)
                    hit_act = hit_act | newly_hit
                    t_act = torch.where(done_act | newly_hit, t_act, t_act + d)
                    done_act = hit_act | (t_act > tmax_act)

                t_cand[active_local] = t_act
                hit_cand[active_local] = hit_act
                active_local = active_local[~done_act]
                step += sub_steps

        hit_local = torch.nonzero(hit_cand, as_tuple=False).squeeze(-1)
        if hit_local.numel() == 0:
            return base_depth

        hit_pix = cand_idx[hit_local]
        hit_ro = ro_cand[hit_local]
        hit_rd = rd_cand[hit_local]
        t_hit = t_cand[hit_local]

        if self.differentiable_sdf:
            p_raw = hit_ro + t_hit.unsqueeze(-1) * hit_rd
            n_det = calc_sdf_normal(sdf_fn, p_raw.detach())
            denom = (n_det * hit_rd).sum(dim=-1)
            denom_safe = torch.where(denom.abs() < 1e-4, torch.full_like(denom, -1e-4), denom)
            t_hit = t_hit - sdf_fn(p_raw) / denom_safe

        hit_pos = hit_ro + t_hit.unsqueeze(-1) * hit_rd
        hit_ndc_depth = light.world_to_ndc_depth(hit_pos).clamp(0.0, 1.0)

        flat_depth = base_depth.reshape(-1)
        merged = torch.minimum(flat_depth[hit_pix], hit_ndc_depth)
        return flat_depth.scatter(0, hit_pix, merged).reshape(height, width)

    def forward(
        self,
        light: DirectionalShadowLight,
        mesh_casters: Sequence[tuple[Mesh, Tensor | None] | Mesh] | None = None,
        sdf_caster: SdfCasterSpec | None = None,
        resolution: int | None = None,
        **sdf_uniforms,
    ) -> ShadowMap:
        """Render triangle mesh casters and/or an SDF caster into a `[0, 1]` `ShadowMap`."""
        res = int(resolution if resolution is not None else self.resolution)
        dev = light.device

        grad_needed = self.differentiable_sdf or _any_requires_grad(
            light.light_dir,
            light.target,
            light.ortho_extent,
            light.distance,
            light.near,
            light.far,
            *sdf_uniforms.values(),
        )
        if not grad_needed and mesh_casters:
            for item in mesh_casters:
                mesh, model = (item, None) if isinstance(item, Mesh) else item
                if _any_requires_grad(mesh.vertices, model):
                    grad_needed = True
                    break

        use_metal_fast = _mk.METAL_ENABLED and dev.type == "mps" and (not grad_needed) and self.raster_pipe.mode == "hard"

        if use_metal_fast:
            fb, empty_n, empty_uv = self._get_fast_fb(res, dev)
        else:
            fb = Framebuffer.create(res, res, clear_color=(1.0, 1.0, 1.0, 1.0), clear_depth=1.0, device=dev)
            empty_n = None
            empty_uv = None

        if mesh_casters:
            if len(mesh_casters) == 1:
                item = mesh_casters[0]
                mesh, model = (item, None) if isinstance(item, Mesh) else item
                fb = self.raster_pipe(fb, mesh=mesh, mvp=light.mvp(model))
            else:
                verts_list: list[Tensor] = []
                parsed_meshes: list[Mesh] = []
                for item in mesh_casters:
                    mesh, model = (item, None) if isinstance(item, Mesh) else item
                    parsed_meshes.append(mesh)
                    if not grad_needed:
                        w_verts = (
                            (mesh.vertices @ model[:3, :3].transpose(0, 1) + model[:3, 3])
                            if model is not None
                            else mesh.vertices
                        )
                    else:
                        w_verts = transform_points(mesh.vertices, model) if model is not None else mesh.vertices
                    verts_list.append(w_verts)

                merged_verts = torch.cat(verts_list, dim=0)
                if not grad_needed:
                    merged_faces = self._lookup_or_build_merged_faces(parsed_meshes, dev)
                else:
                    faces_list = []
                    v_off = 0
                    for m in parsed_meshes:
                        faces_list.append(m.faces + v_off)
                        v_off += int(m.vertices.shape[0])
                    merged_faces = torch.cat(faces_list, dim=0)

                if use_metal_fast and empty_n is not None and empty_uv is not None:
                    dummy_n, dummy_uv = empty_n, empty_uv
                else:
                    dummy_n = torch.zeros_like(merged_verts)
                    dummy_uv = torch.zeros((merged_verts.shape[0], 2), dtype=merged_verts.dtype, device=dev)

                merged_mesh = Mesh(vertices=merged_verts, faces=merged_faces, normals=dummy_n, uvs=dummy_uv)
                fb = self.raster_pipe(fb, mesh=merged_mesh, mvp=light.light_vp)

        depth_out = fb.depth
        if sdf_caster is not None:
            caster_obj, bounds_raw = self._unpack_sdf_caster(sdf_caster)
            render_shadow_metal_fn = getattr(caster_obj, "render_shadow_metal", None)
            if use_metal_fast and callable(render_shadow_metal_fn):
                depth_out = render_shadow_metal_fn(
                    depth_out,
                    light,
                    sdf_bounds=bounds_raw,
                    max_steps=self.sdf_max_steps,
                    hit_eps=self.sdf_hit_eps,
                    **sdf_uniforms,
                )
            elif use_metal_fast:
                sdf_fn, bounds = self._resolve_sdf_caster(sdf_caster, dev, sdf_uniforms)
                depth_out = self._march_sdf_depth_nosync(depth_out, light, sdf_fn, bounds)
            else:
                sdf_fn, bounds = self._resolve_sdf_caster(sdf_caster, dev, sdf_uniforms)
                depth_out = self._march_sdf_depth(depth_out, light, sdf_fn, bounds)

        if use_metal_fast:
            sm = object.__new__(ShadowMap)
            sm.depth = depth_out
            sm.light_vp = light.light_vp
            sm.light_dir = light.light_dir
            sm.texture = Texture2D(depth_out.unsqueeze(0), trainable=False)
            return sm

        return ShadowMap(depth=depth_out, light_vp=light.light_vp, light_dir=light.light_dir)


def _compute_frustum_bias_scale(light_vp: Tensor) -> Tensor:
    """Keep NDC depth bias consistent in world units across deep orthographic frustums (`far - near > 25`).

    For orthographic projections, `||light_vp[2, :3]||_2 == 1 / (far - near)`.
    - For standard frustums (`far - near <= 25`), returns `1.0` (exact parity with hardware/MSL shaders).
    - For deep outdoor frustums (`far - near > 25`, e.g. `far = 100..500`), scales NDC bias by `20 / (far - near)`
      so world-space depth offset stays bounded (~6-8 cm) and never causes meter-scale Peter-Panning.
    """
    is_persp = torch.linalg.vector_norm(light_vp[3, :3]) > 1e-5
    z_scale = torch.linalg.vector_norm(light_vp[2, :3])  # 1 / (far - near) for orthographic
    deep_scale = (20.0 * z_scale).clamp(0.01, 1.0)
    return torch.where(is_persp | (z_scale >= 0.04) | (z_scale <= 1e-8), torch.ones_like(z_scale), deep_scale)


def sample_shadow_pcf(
    shadow_map: ShadowMap,
    world_pos: Tensor,
    world_normal: Tensor | None = None,
    bias: float = 0.004,
    normal_bias: float = 0.015,
    kernel_radius: int = 1,
    world_bias: float | None = None,
) -> Tensor:
    """Evaluate slope-scaled normal-offset shadow visibility with Percentage-Closer Filtering (PCF).

    For `kernel_radius=1` (default), performs 9-tap (3x3) hardware-style `sampler2DShadow`
    bilinear-compare PCF, returning a smooth visibility factor in `[0.0, 1.0]` of shape
    `world_pos.shape[:-1]` (`1.0` = lit or outside shadow frustum, `0.0` = fully in shadow).
    """
    orig_shape = world_pos.shape[:-1]
    pos = world_pos.reshape(-1, 3)
    light_dir = shadow_map.light_dir.to(device=pos.device, dtype=pos.dtype)

    if world_bias is not None:
        z_scale = torch.linalg.vector_norm(shadow_map.light_vp[2, :3]).clamp(min=1e-6)
        eff_bias = float(world_bias) * z_scale
    else:
        eff_bias = float(bias) * _compute_frustum_bias_scale(shadow_map.light_vp)

    if world_normal is not None:
        n = normalize(world_normal.reshape(-1, 3))
        cos_theta = (n * light_dir).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
        sin_theta = torch.sqrt((1.0 - cos_theta * cos_theta).clamp(min=0.0))
        biased_pos = pos + n * (float(normal_bias) * sin_theta)
        if world_bias is not None:
            tan_slope = (sin_theta.squeeze(-1) / cos_theta.squeeze(-1).clamp(min=0.25)).clamp(0.5, 2.5)
            depth_bias = eff_bias * tan_slope
        else:
            depth_bias = eff_bias * (1.5 - cos_theta.squeeze(-1))
    else:
        biased_pos = pos
        depth_bias = eff_bias.expand(pos.shape[0])

    clip = transform_homogeneous(biased_pos, shadow_map.light_vp)
    w = clip[:, 3]
    w_safe = torch.where(w.abs() < 1e-7, torch.ones_like(w), w)
    ndc_x = clip[:, 0] / w_safe
    ndc_y = clip[:, 1] / w_safe
    ndc_z = clip[:, 2] / w_safe

    in_frustum = (
        (w > 0.0)
        & (ndc_x >= -1.0)
        & (ndc_x <= 1.0)
        & (ndc_y >= -1.0)
        & (ndc_y <= 1.0)
        & (ndc_z >= 0.0)
        & (ndc_z <= 1.0)
    )

    depth_2d = shadow_map.depth
    height, width = int(depth_2d.shape[0]), int(depth_2d.shape[1])
    depth_flat = depth_2d.reshape(-1)

    su = (ndc_x + 1.0) * 0.5
    sv = (1.0 - ndc_y) * 0.5
    z_test = ndc_z - depth_bias

    radius = max(0, int(kernel_radius))
    if radius == 0:
        ix = torch.floor(su * float(width)).to(torch.int64)
        iy = torch.floor(sv * float(height)).to(torch.int64)
        in_tex = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        flat_idx = iy.clamp(0, height - 1) * width + ix.clamp(0, width - 1)
        sampled_z = depth_flat[flat_idx]
        vis = ((~in_tex) | (z_test <= sampled_z)).to(pos.dtype)
        return torch.where(in_frustum, vis, torch.ones_like(vis)).reshape(orig_shape)

    tx = su * float(width) - 0.5
    ty = sv * float(height) - 0.5
    ix_base = torch.floor(tx).to(torch.int64)
    iy_base = torch.floor(ty).to(torch.int64)
    fx = tx - ix_base.to(pos.dtype)
    fy = ty - iy_base.to(pos.dtype)

    k_size = 2 * radius + 1
    inv_k = 1.0 / float(k_size)
    mid_w = torch.full_like(fx, inv_k)

    wx_list = [(1.0 - fx) * inv_k] + [mid_w] * (k_size - 1) + [fx * inv_k]
    wy_list = [(1.0 - fy) * inv_k] + [mid_w] * (k_size - 1) + [fy * inv_k]

    vis_acc = torch.zeros_like(z_test)
    for oy, wy in enumerate(wy_list):
        iy = iy_base - radius + oy
        in_y = (iy >= 0) & (iy < height)
        row_offset = iy.clamp(0, height - 1) * width
        for ox, wx in enumerate(wx_list):
            ix = ix_base - radius + ox
            in_tex = in_y & (ix >= 0) & (ix < width)
            sampled_z = depth_flat[row_offset + ix.clamp(0, width - 1)]
            tap_lit = ((~in_tex) | (z_test <= sampled_z)).to(pos.dtype)
            vis_acc = vis_acc + (wx * wy) * tap_lit

    vis_out = torch.where(in_frustum, vis_acc.clamp(0.0, 1.0), torch.ones_like(vis_acc))
    return vis_out.reshape(orig_shape)


def _cofactor_normal_matrix(upper: Tensor) -> Tensor:
    """Compute signed `sign(det) * cofactor(upper)` (`|det| * (upper^{-1})^T`) without LU syncs."""
    c0, c1, c2 = upper[:, 0], upper[:, 1], upper[:, 2]
    n0 = torch.linalg.cross(c1, c2)
    n1 = torch.linalg.cross(c2, c0)
    n2 = torch.linalg.cross(c0, c1)
    det = torch.dot(c0, n0)
    det_safe = torch.where(det.abs() < 1e-12, torch.ones_like(det), det)
    return torch.stack([n0, n1, n2], dim=-1) / det_safe


class ShadowedBlinnPhongShader(Shader):
    """HDR Blinn-Phong + hemisphere ambient + Fresnel rim shader with 9-tap PCF shadow mapping."""

    def __init__(
        self,
        shininess: float = 48.0,
        specular_strength: float = 0.55,
        rim_strength: float = 0.25,
        shadow_bias: float = 0.004,
        shadow_normal_bias: float = 0.015,
        pcf_radius: int = 1,
    ) -> None:
        super().__init__()
        self.shininess = shininess
        self.specular_strength = specular_strength
        self.rim_strength = rim_strength
        self.shadow_bias = shadow_bias
        self.shadow_normal_bias = shadow_normal_bias
        self.pcf_radius = pcf_radius

    def metal_shader_type(self) -> int:
        return 3

    def vertex(self, mesh: Mesh, **uniforms) -> tuple[Tensor, dict[str, Tensor]]:
        mvp: Tensor = uniforms["mvp"]
        model: Tensor | None = uniforms.get("model")

        if not _any_requires_grad(mesh.vertices, mesh.normals, mvp, model):
            clip = mesh.vertices @ mvp[:, :3].transpose(0, 1) + mvp[:, 3]
            if model is not None:
                upper = model[:3, :3]
                world_pos = mesh.vertices @ upper.transpose(0, 1) + model[:3, 3]
                normal_mat = _cofactor_normal_matrix(upper)
                world_normal = normalize(mesh.normals @ normal_mat.transpose(0, 1))
            else:
                world_pos = mesh.vertices
                world_normal = mesh.normals
        else:
            clip = transform_homogeneous(mesh.vertices, mvp)
            if model is not None:
                world_pos = transform_points(mesh.vertices, model)
                normal_mat = _cofactor_normal_matrix(model[:3, :3])
                world_normal = normalize(mesh.normals @ normal_mat.transpose(0, 1))
            else:
                world_pos = mesh.vertices
                world_normal = mesh.normals

        varyings: dict[str, Tensor] = {
            "world_pos": world_pos,
            "world_normal": world_normal,
            "uv": mesh.uvs,
        }
        if mesh.colors is not None:
            varyings["color"] = mesh.colors
        return clip, varyings

    def fragment(self, varyings: dict[str, Tensor], **uniforms) -> Tensor:
        pos = varyings["world_pos"]
        n = normalize(varyings["world_normal"])
        uv = varyings["uv"]
        dev = pos.device

        albedo = torch.ones((pos.shape[0], 3), dtype=torch.float32, device=dev)
        if "color" in varyings:
            albedo = albedo * varyings["color"]

        albedo_tex: Texture2D | Tensor | None = uniforms.get("albedo_tex")
        if albedo_tex is not None:
            texel = sample2d(albedo_tex, uv, wrap=uniforms.get("tex_wrap", "repeat"))
            albedo = albedo * texel[:, :3]

        base_color = uniforms.get("base_color")
        if base_color is not None:
            bc = torch.as_tensor(base_color, dtype=torch.float32, device=dev)
            albedo = albedo * bc[:3]

        shadow_map: ShadowMap | None = uniforms.get("shadow_map")
        raw_light_dir = uniforms.get("light_dir")
        if raw_light_dir is not None:
            light_dir = normalize(torch.as_tensor(raw_light_dir, dtype=torch.float32, device=dev))
        elif shadow_map is not None:
            light_dir = normalize(shadow_map.light_dir.to(device=dev, dtype=torch.float32))
        else:
            light_dir = normalize(torch.tensor((0.6, 0.8, 0.5), dtype=torch.float32, device=dev))

        light_color = torch.as_tensor(
            uniforms.get("light_color", (1.35, 1.28, 1.18)), dtype=torch.float32, device=dev
        )

        sky_col = torch.as_tensor(uniforms.get("ambient_sky", (0.20, 0.25, 0.36)), dtype=torch.float32, device=dev)
        gnd_col = torch.as_tensor(uniforms.get("ambient_ground", (0.08, 0.06, 0.09)), dtype=torch.float32, device=dev)
        hemi = 0.5 * n[:, 1:2] + 0.5
        ambient = albedo * (hemi * sky_col + (1.0 - hemi) * gnd_col)

        ndotl = (n * light_dir).sum(dim=-1, keepdim=True).clamp(min=0.0)
        diffuse = albedo * light_color * ndotl

        cam_pos = uniforms.get("camera_pos")
        if cam_pos is not None:
            cam_t = torch.as_tensor(cam_pos, dtype=torch.float32, device=dev)
            view_dir = normalize(cam_t - pos)
            half_vec = normalize(light_dir + view_dir)
            shininess = uniforms.get("shininess", self.shininess)
            shin_v = shininess if isinstance(shininess, Tensor) else float(shininess)
            spec_str = uniforms.get("specular_strength", self.specular_strength)
            spec_v = spec_str if isinstance(spec_str, Tensor) else float(spec_str)
            ndoth = (n * half_vec).sum(dim=-1, keepdim=True).clamp(min=0.0)
            spec = light_color * (spec_v * (ndoth ** shin_v)) * (ndotl > 0.0).to(torch.float32)

            rim_str = uniforms.get("rim_strength", self.rim_strength)
            rim_v = rim_str if isinstance(rim_str, Tensor) else float(rim_str)
            rim_col = torch.as_tensor(uniforms.get("rim_color", (0.30, 0.55, 0.95)), dtype=torch.float32, device=dev)
            ndotv = (n * view_dir).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
            rim = rim_col * (rim_v * ((1.0 - ndotv) ** 3.0))
        else:
            spec = 0.0
            rim = 0.0

        if shadow_map is not None:
            s_bias = float(uniforms.get("shadow_bias", self.shadow_bias))
            sn_bias = float(uniforms.get("shadow_normal_bias", self.shadow_normal_bias))
            pcf_rad = int(uniforms.get("pcf_radius", self.pcf_radius))
            shadow_vis = sample_shadow_pcf(
                shadow_map=shadow_map,
                world_pos=pos,
                world_normal=n,
                bias=s_bias,
                normal_bias=sn_bias,
                kernel_radius=pcf_rad,
            ).unsqueeze(-1)
        else:
            shadow_vis = 1.0

        emission = uniforms.get("emission")
        em_term = torch.as_tensor(emission, dtype=torch.float32, device=dev) if emission is not None else 0.0

        hdr_rgb = ambient + shadow_vis * (diffuse + spec) + rim + em_term
        alpha_u = uniforms.get("alpha", 1.0)
        if isinstance(alpha_u, Tensor):
            a_col = alpha_u.to(device=dev, dtype=torch.float32).reshape(1, 1).expand(pos.shape[0], 1)
        else:
            a_col = torch.full((pos.shape[0], 1), float(alpha_u), dtype=torch.float32, device=dev)
        return torch.cat([hdr_rgb, a_col], dim=-1)


__all__ = [
    "DepthOnlyShader",
    "DirectionalShadowLight",
    "OrthographicCamera",
    "ShadowMap",
    "ShadowMapPass",
    "ShadowedBlinnPhongShader",
    "clear_shadow_caches",
    "orthographic",
    "sample_shadow_pcf",
]
