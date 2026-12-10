"""Stateless WebGPU-style Pipelines (Raster, Raymarch, Post-Processing) and RenderGraph."""

from __future__ import annotations

from typing import Any, Literal, Sequence
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from . import metal_kernels as _mk
from .math3d import Camera
from .rasterizer import rasterize
from .raymarch import sphere_trace
from .resources import Framebuffer, Mesh
from .shader import PostShader, RayShader, Shader


class RasterPipeline(nn.Module):
    """Immutable-config triangle rasterization pipeline (`mode='hard'` or `mode='soft'`, optional `antialias=True`)."""

    def __init__(
        self,
        shader: Shader,
        cull: Literal["back", "front", "none"] = "back",
        mode: Literal["hard", "soft"] = "hard",
        depth_test: bool = True,
        depth_write: bool = True,
        blend: Literal["opaque", "alpha"] = "opaque",
        tile_size: int = 16,
        soft_sigma_px: float = 1.25,
        soft_gamma: float = 1e-2,
        soft_halo_px: float = 10.0,
        antialias: bool = False,
    ) -> None:
        super().__init__()
        self.shader = shader
        self.cull: Literal["back", "front", "none"] = cull
        self.mode: Literal["hard", "soft"] = mode
        self.depth_test = depth_test
        self.depth_write = depth_write
        self.blend: Literal["opaque", "alpha"] = blend
        self.tile_size = tile_size
        self.soft_sigma_px = soft_sigma_px
        self.soft_gamma = soft_gamma
        self.soft_halo_px = soft_halo_px
        self.antialias = antialias

    def forward(self, fb: Framebuffer, mesh: Mesh, **uniforms: Any) -> Framebuffer:
        clip_pos, varyings = self.shader.vertex(mesh, **uniforms)
        return rasterize(
            fb=fb,
            clip_pos=clip_pos,
            faces=mesh.faces,
            varyings=varyings,
            fragment_fn=lambda v: self.shader.fragment(v, **uniforms),
            cull=self.cull,
            mode=self.mode,
            depth_test=self.depth_test,
            depth_write=self.depth_write,
            blend=self.blend,
            tile_size=self.tile_size,
            soft_sigma_px=self.soft_sigma_px,
            soft_gamma=self.soft_gamma,
            soft_halo_px=self.soft_halo_px,
            antialias=self.antialias,
            shader=self.shader,
            uniforms=uniforms,
        )

    def render_batch(
        self,
        mesh: Mesh,
        cameras_or_mvps: Sequence[Camera] | Tensor,
        width: int = 256,
        height: int = 256,
        clear_color: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        models: Tensor | Sequence[Tensor | None] | None = None,
        **uniforms: Any,
    ) -> tuple[Tensor, Tensor]:
        """Render `B` camera views of `mesh`, returning `((B, H, W, 4) colors, (B, H, W) depths)`."""
        if isinstance(cameras_or_mvps, Tensor):
            if cameras_or_mvps.ndim != 3 or cameras_or_mvps.shape[1:] != (4, 4):
                raise ValueError(f"Expected `(B, 4, 4)` mvp tensor, got {tuple(cameras_or_mvps.shape)}")
            batch_size = int(cameras_or_mvps.shape[0])
            dev = cameras_or_mvps.device
            is_cam_seq = False
        else:
            batch_size = len(cameras_or_mvps)
            if batch_size == 0:
                dev = mesh.vertices.device
                return (
                    torch.empty((0, height, width, 4), dtype=torch.float32, device=dev),
                    torch.empty((0, height, width), dtype=torch.float32, device=dev),
                )
            dev = cameras_or_mvps[0].device
            is_cam_seq = True

        colors_l: list[Tensor] = []
        depths_l: list[Tensor] = []
        for b in range(batch_size):
            if models is None:
                model_b: Tensor | None = uniforms.get("model")  # type: ignore[assignment]
            elif isinstance(models, Tensor):
                model_b = models if models.ndim == 2 else models[b]
            else:
                model_b = models[b]

            view_u = dict(uniforms)
            if model_b is not None:
                view_u["model"] = model_b

            if is_cam_seq:
                cam_b: Camera = cameras_or_mvps[b]  # type: ignore[index]
                view_u["mvp"] = cam_b.mvp(model_b)
                if "camera_pos" not in view_u:
                    view_u["camera_pos"] = cam_b.eye
            else:
                mvp_b = cameras_or_mvps[b]  # type: ignore[index]
                view_u["mvp"] = mvp_b

            fb_b = Framebuffer.create(width, height, clear_color=clear_color, device=dev)
            out_b = self.forward(fb_b, mesh=mesh, **view_u)
            colors_l.append(out_b.color)
            depths_l.append(out_b.depth)

        return torch.stack(colors_l, dim=0), torch.stack(depths_l, dim=0)


class RayPipeline(nn.Module):
    """SDF Sphere-Tracing pipeline writing both HDR color and hardware-compatible [0, 1] NDC depth."""

    def __init__(
        self,
        shader: RayShader,
        max_steps: int = 72,
        max_dist: float = 30.0,
        hit_eps: float = 1.5e-3,
        differentiable: bool = False,
        depth_test: bool = True,
        depth_write: bool = True,
    ) -> None:
        super().__init__()
        self.shader = shader
        self.max_steps = max_steps
        self.max_dist = max_dist
        self.hit_eps = hit_eps
        self.differentiable = differentiable
        self.depth_test = depth_test
        self.depth_write = depth_write

    @staticmethod
    def _inputs_require_grad(fb: Framebuffer, camera: Camera, shader: RayShader, uniforms: dict[str, object]) -> bool:
        if not torch.is_grad_enabled():
            return False
        if fb.color.requires_grad or fb.depth.requires_grad:
            return True
        if camera.eye.requires_grad or camera.target.requires_grad or camera.up.requires_grad:
            return True
        if isinstance(camera.fov_y, Tensor) and camera.fov_y.requires_grad:
            return True
        if any(p.requires_grad for p in shader.parameters()):
            return True
        for uval in uniforms.values():
            if isinstance(uval, Tensor) and uval.requires_grad:
                return True
            sm_d = getattr(uval, "depth", None)
            if isinstance(sm_d, Tensor) and sm_d.requires_grad:
                return True
            sm_vp = getattr(uval, "light_vp", None)
            if isinstance(sm_vp, Tensor) and sm_vp.requires_grad:
                return True
        return False

    def forward(self, fb: Framebuffer, camera: Camera, **uniforms) -> Framebuffer:
        if (
            _mk.METAL_ENABLED
            and fb.device.type == "mps"
            and torch.backends.mps.is_available()
            and not self.differentiable
        ):
            render_metal_fn = getattr(self.shader, "render_metal", None)
            if callable(render_metal_fn) and not self._inputs_require_grad(fb, camera, self.shader, uniforms):
                metal_fb = render_metal_fn(
                    fb,
                    camera=camera,
                    max_steps=self.max_steps,
                    max_dist=min(self.max_dist, camera.far),
                    hit_eps=self.hit_eps,
                    depth_test=self.depth_test,
                    depth_write=self.depth_write,
                    **uniforms,
                )
                if metal_fb is not None:
                    return metal_fb

        height, width = fb.height, fb.width
        ro, rd, screen_uv = camera.generate_rays(height, width)

        base_color = fb.color
        miss_rgba = self.shader.shade_miss(ro, rd, screen_uv, **uniforms)
        if miss_rgba is not None:
            if miss_rgba.shape[-1] == 3:
                miss_rgba = torch.cat([miss_rgba, torch.ones_like(miss_rgba[..., :1])], dim=-1)
            bg_mask = (fb.depth >= 1.0 - 1e-6).unsqueeze(-1)
            base_color = torch.where(bg_mask, miss_rgba, base_color)

        eff_max_dist = min(self.max_dist, camera.far)
        hits = sphere_trace(
            sdf_fn=lambda p: self.shader.sdf(p, **uniforms),
            ray_origins=ro,
            ray_dirs=rd,
            near=camera.near,
            max_dist=eff_max_dist,
            max_steps=self.max_steps,
            hit_eps=self.hit_eps,
            differentiable=self.differentiable,
        )

        floor_y = getattr(self.shader, "analytical_floor_y", None)
        if floor_y is not None and not self.differentiable:
            ro_flat = ro.reshape(-1, 3)
            rd_flat = rd.reshape(-1, 3)
            miss_flat = ~hits.hit_mask.reshape(-1)
            down_mask = miss_flat & (rd_flat[:, 1] < -1e-5)
            if down_mask.any():
                down_idx = torch.nonzero(down_mask, as_tuple=False).squeeze(-1)
                tf = (float(floor_y) - ro_flat[down_idx, 1]) / rd_flat[down_idx, 1]
                valid_f = (tf >= float(camera.near)) & (tf <= float(eff_max_dist))
                if valid_f.any():
                    from .raymarch import RayHitBatch, calc_sdf_normal

                    f_idx = down_idx[valid_f]
                    f_t = tf[valid_f]
                    f_pos = ro_flat[f_idx] + f_t.unsqueeze(-1) * rd_flat[f_idx]
                    f_dirs = rd_flat[f_idx]
                    f_norm = calc_sdf_normal(lambda p: self.shader.sdf(p, **uniforms), f_pos)

                    new_mask = hits.hit_mask.reshape(-1).clone()
                    new_mask[f_idx] = True
                    new_t = hits.t.reshape(-1).scatter(0, f_idx, f_t)
                    hits = RayHitBatch(
                        hit_mask=new_mask.reshape(height, width),
                        t=new_t.reshape(height, width),
                        hit_pos=torch.cat([hits.hit_pos, f_pos], dim=0),
                        hit_dirs=torch.cat([hits.hit_dirs, f_dirs], dim=0),
                        hit_normals=torch.cat([hits.hit_normals, f_norm], dim=0),
                        hit_indices=torch.cat([hits.hit_indices, f_idx], dim=0),
                    )
        if hits.hit_indices.numel() == 0:
            return Framebuffer(color=base_color, depth=fb.depth, vis_tri_id=fb.vis_tri_id)

        hit_ndc_depth = camera.world_to_ndc_depth(hits.hit_pos).clamp(0.0, 1.0)
        flat_depth = fb.depth.reshape(-1)

        if self.depth_test:
            vis = hit_ndc_depth <= flat_depth[hits.hit_indices]
            if not vis.any():
                return Framebuffer(color=base_color, depth=fb.depth, vis_tri_id=fb.vis_tri_id)
            if not vis.all():
                from .raymarch import RayHitBatch

                hits = RayHitBatch(
                    hit_mask=hits.hit_mask,
                    t=hits.t,
                    hit_pos=hits.hit_pos[vis],
                    hit_dirs=hits.hit_dirs[vis],
                    hit_normals=hits.hit_normals[vis],
                    hit_indices=hits.hit_indices[vis],
                )
                hit_ndc_depth = hit_ndc_depth[vis]

        shaded = self.shader.shade_hits(hits, camera=camera, **uniforms)
        if shaded.shape[-1] == 3:
            shaded = torch.cat([shaded, torch.ones_like(shaded[..., :1])], dim=-1)

        new_color = base_color.reshape(-1, 4).scatter(
            0, hits.hit_indices.unsqueeze(1).expand(-1, 4), shaded
        ).reshape(height, width, 4)

        if self.depth_write:
            new_depth = flat_depth.scatter(0, hits.hit_indices, hit_ndc_depth).reshape(height, width)
        else:
            new_depth = fb.depth

        return Framebuffer(color=new_color, depth=new_depth, vis_tri_id=fb.vis_tri_id)


# ---------------------------------------------------------------------------
# Post-Processing Passes (Conv2d Multi-Scale Bloom, ACES Tonemapping, Vignette)
# ---------------------------------------------------------------------------


class BloomPass(PostShader):
    """Multi-scale separable Gaussian HDR Bloom built with `F.conv2d` & `F.interpolate`."""

    def __init__(
        self,
        threshold: float = 0.90,
        soft_knee: float = 0.35,
        intensity: float = 0.38,
        levels: int = 3,
    ) -> None:
        super().__init__()
        self.threshold = threshold
        self.soft_knee = soft_knee
        self.intensity = intensity
        self.levels = levels

        # 9-tap Gaussian 1D kernel (sigma ~ 2.0)
        coords = torch.arange(-4, 5, dtype=torch.float32)
        k1d = torch.exp(-0.5 * (coords / 2.0) ** 2)
        k1d = k1d / k1d.sum()
        self.register_buffer("kernel_h", k1d.view(1, 1, 1, -1).expand(3, 1, 1, -1).contiguous())
        self.register_buffer("kernel_v", k1d.view(1, 1, -1, 1).expand(3, 1, -1, 1).contiguous())
        self._dev_kernel_cache: tuple[torch.device, Tensor, Tensor] | None = None

    def _blur(self, x: Tensor) -> Tensor:
        cache = self._dev_kernel_cache
        if cache is not None and cache[0] == x.device:
            kh, kv = cache[1], cache[2]
        else:
            kh = self.kernel_h.to(x.device)
            kv = self.kernel_v.to(x.device)
            self._dev_kernel_cache = (x.device, kh, kv)
        pad_h = F.pad(x, (4, 4, 0, 0), mode="replicate")
        h = F.conv2d(pad_h, kh, groups=3)
        pad_v = F.pad(h, (0, 0, 4, 4), mode="replicate")
        return F.conv2d(pad_v, kv, groups=3)

    def forward(self, fb: Framebuffer, **uniforms) -> Framebuffer:
        if (
            _mk.METAL_ENABLED
            and fb.device.type == "mps"
            and torch.backends.mps.is_available()
            and not (torch.is_grad_enabled() and fb.color.requires_grad)
        ):
            out_col = _mk.metal_post_process(
                fb.color,
                bloom_params=(self.threshold, self.soft_knee, self.intensity, self.levels),
                aces_params=None,
                vignette_strength=None,
            )
            if out_col is not None:
                return Framebuffer(color=out_col, depth=fb.depth, vis_tri_id=fb.vis_tri_id)

        rgb = fb.color[..., :3].permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
        lum = 0.2126 * rgb[:, 0:1] + 0.7152 * rgb[:, 1:2] + 0.0722 * rgb[:, 2:3]

        knee = self.threshold * self.soft_knee + 1e-5
        soft = (lum - self.threshold + knee).clamp(0.0, 2.0 * knee)
        soft = (soft * soft) / (4.0 * knee)
        contrib = torch.maximum(soft, lum - self.threshold) / lum.clamp(min=1e-5)
        bright = rgb * contrib.clamp(min=0.0)

        curr = bright
        pyramid: list[Tensor] = []
        for _ in range(self.levels):
            if curr.shape[-1] < 8 or curr.shape[-2] < 8:
                break
            curr = F.avg_pool2d(curr, kernel_size=2, stride=2)
            curr = self._blur(curr)
            pyramid.append(curr)

        bloom = torch.zeros_like(rgb)
        for mip in pyramid:
            up = F.interpolate(mip, size=(fb.height, fb.width), mode="bilinear", align_corners=False)
            bloom = bloom + up / max(len(pyramid), 1)

        out_rgb = (rgb + self.intensity * bloom).squeeze(0).permute(1, 2, 0)
        out_color = torch.cat([out_rgb, fb.color[..., 3:4]], dim=-1)
        return Framebuffer(color=out_color, depth=fb.depth, vis_tri_id=fb.vis_tri_id)


class ACESTonemapPass(PostShader):
    """Narkowicz ACES filmic HDR tonemapping + piecewise sRGB or power-law gamma encoding."""

    def __init__(self, exposure: float = 1.0, gamma: float = 2.2, srgb: bool = False) -> None:
        super().__init__()
        self.exposure = exposure
        self.gamma = gamma
        self.srgb = srgb

    def forward(self, fb: Framebuffer, **uniforms: Any) -> Framebuffer:
        if (
            _mk.METAL_ENABLED
            and fb.device.type == "mps"
            and torch.backends.mps.is_available()
            and not (torch.is_grad_enabled() and fb.color.requires_grad)
        ):
            aces_p: tuple[float, float] | tuple[float, float, bool] = (
                (self.exposure, self.gamma, True) if self.srgb else (self.exposure, self.gamma)
            )
            out_col = _mk.metal_post_process(
                fb.color,
                bloom_params=None,
                aces_params=aces_p,
                vignette_strength=None,
            )
            if out_col is not None:
                return Framebuffer(color=out_col, depth=fb.depth, vis_tri_id=fb.vis_tri_id)

        x = (fb.color[..., :3] * self.exposure).clamp(min=0.0)
        a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
        mapped = ((x * (a * x + b)) / (x * (c * x + d) + e)).clamp(0.0, 1.0)
        if self.srgb:
            mapped = torch.where(
                mapped <= 0.0031308,
                mapped * 12.92,
                1.055 * mapped.clamp(min=1e-8).pow(1.0 / 2.4) - 0.055,
            ).clamp(0.0, 1.0)
        elif self.gamma != 1.0:
            mapped = mapped.clamp(min=1e-8).pow(1.0 / self.gamma)
        out_color = torch.cat([mapped, fb.color[..., 3:4]], dim=-1)
        return Framebuffer(color=out_color, depth=fb.depth, vis_tri_id=fb.vis_tri_id)


class VignettePass(PostShader):
    """Subtle optical lens vignette pass."""

    def __init__(self, strength: float = 0.25) -> None:
        super().__init__()
        self.strength = strength
        self._factor_cache: tuple[tuple[int, int, torch.device, float], Tensor] | None = None

    def _get_factor(self, height: int, width: int, dev: torch.device) -> Tensor:
        key = (height, width, dev, float(self.strength))
        cached = self._factor_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        y = torch.linspace(-1.0, 1.0, height, device=dev)
        x = torch.linspace(-1.0, 1.0, width, device=dev)
        gy, gx = torch.meshgrid(y, x, indexing="ij")
        r2 = gx * gx + gy * gy
        factor = (1.0 - self.strength * r2 * 0.5).clamp(0.0, 1.0).unsqueeze(-1)
        self._factor_cache = (key, factor)
        return factor

    def forward(self, fb: Framebuffer, **uniforms) -> Framebuffer:
        if (
            _mk.METAL_ENABLED
            and fb.device.type == "mps"
            and torch.backends.mps.is_available()
            and not (torch.is_grad_enabled() and fb.color.requires_grad)
        ):
            out_col = _mk.metal_post_process(
                fb.color,
                bloom_params=None,
                aces_params=None,
                vignette_strength=self.strength,
            )
            if out_col is not None:
                return Framebuffer(color=out_col, depth=fb.depth, vis_tri_id=fb.vis_tri_id)

        factor = self._get_factor(fb.height, fb.width, fb.device)
        out_rgb = fb.color[..., :3] * factor
        return Framebuffer(
            color=torch.cat([out_rgb, fb.color[..., 3:4]], dim=-1),
            depth=fb.depth,
            vis_tri_id=fb.vis_tri_id,
        )


class PostPipeline(nn.Module):
    """Sequential chain of PostShader full-screen passes."""

    def __init__(self, passes: Sequence[PostShader]) -> None:
        super().__init__()
        self.passes = nn.ModuleList(passes)

    def _try_metal_fused(self, fb: Framebuffer) -> Framebuffer | None:
        if len(self.passes) == 0:
            return fb
        bloom_p: tuple[float, float, float, int] | None = None
        aces_p: tuple[float, float] | tuple[float, float, bool] | None = None
        vig_s: float | None = None
        stage = 0
        for p in self.passes:
            tp = type(p)
            if tp is BloomPass and stage == 0 and bloom_p is None:
                bloom_p = (p.threshold, p.soft_knee, p.intensity, p.levels)
                stage = 1
            elif tp is ACESTonemapPass and stage <= 1 and aces_p is None:
                aces_p = (p.exposure, p.gamma, True) if p.srgb else (p.exposure, p.gamma)
                stage = 2
            elif tp is VignettePass and stage <= 2 and vig_s is None:
                vig_s = p.strength
                stage = 3
            else:
                return None

        out_col = _mk.metal_post_process(fb.color, bloom_p, aces_p, vig_s)
        if out_col is None:
            return None
        return Framebuffer(color=out_col, depth=fb.depth, vis_tri_id=fb.vis_tri_id)

    def forward(self, fb: Framebuffer, **uniforms) -> Framebuffer:
        if (
            _mk.METAL_ENABLED
            and fb.device.type == "mps"
            and torch.backends.mps.is_available()
            and not (torch.is_grad_enabled() and fb.color.requires_grad)
        ):
            fused = self._try_metal_fused(fb)
            if fused is not None:
                return fused

        curr = fb
        for p in self.passes:
            curr = p(curr, **uniforms)
        return curr


class RenderGraph(nn.Module):
    """Declarative multi-pass render graph registering all sub-pipelines as `nn.Module` children."""

    def __init__(self, passes: dict[str, nn.Module] | None = None) -> None:
        super().__init__()
        self.passes = nn.ModuleDict(passes or {})

    def add_pass(self, name: str, pipeline: nn.Module) -> RenderGraph:
        self.passes[name] = pipeline
        return self
