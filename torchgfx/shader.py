"""Programmable SIMD Shaders (Raster, Raymarch, and Post-Processing) as PyTorch nn.Modules."""

from __future__ import annotations

import math
import torch
from torch import Tensor
import torch.nn as nn

from .math3d import (
    cofactor_normal_matrix,
    normalize,
    transform_homogeneous,
    transform_points,
)
from .raymarch import RayHitBatch
from .resources import Framebuffer, Mesh, Texture2D, sample2d


def _uniform_scalar(val: Tensor | float | int, device: torch.device) -> Tensor | float:
    """Keep scalar Tensor uniforms differentiable on `device`; convert Python numbers to float."""
    if isinstance(val, Tensor):
        return val.to(device=device, dtype=torch.float32)
    return float(val)


def _alpha_column(alpha_val: Tensor | float | int, count: int, device: torch.device) -> Tensor:
    """Build an `(N, 1)` alpha column preserving autograd when `alpha_val` is a Tensor."""
    if isinstance(alpha_val, Tensor):
        return alpha_val.to(device=device, dtype=torch.float32).reshape(1, -1)[:, :1].expand(count, 1)
    return torch.full((count, 1), float(alpha_val), dtype=torch.float32, device=device)


class Shader(nn.Module):
    """Base programmable raster shader operating on explicit (V, ...) and (N_vis, ...) batches.

    Because Shader subclasses `torch.nn.Module`, shaders can hold trainable `nn.Parameter`
    weights (textures, BRDF coefficients, or neural MLP layers) and optimize via `.backward()`.
    """

    def metal_shader_type(self) -> int | None:
        """Return Metal fast-path shader enum (`0`=Unlit, `1`=BlinnPhong) or `None` for custom PyTorch."""
        return None

    def vertex(self, mesh: Mesh, **uniforms) -> tuple[Tensor, dict[str, Tensor]]:
        """Transform mesh vertices to clip space and emit per-vertex varyings."""
        raise NotImplementedError

    def fragment(self, varyings: dict[str, Tensor], **uniforms) -> Tensor:
        """Shade visible interpolated fragments, returning (N_vis, 3) or (N_vis, 4) linear RGBA."""
        raise NotImplementedError


class UnlitShader(Shader):
    """Unlit textured / vertex-colored / flat-tinted shader."""

    def metal_shader_type(self) -> int | None:
        return 0 if type(self) is UnlitShader else None

    def vertex(self, mesh: Mesh, **uniforms) -> tuple[Tensor, dict[str, Tensor]]:
        mvp: Tensor = uniforms["mvp"]
        clip = transform_homogeneous(mesh.vertices, mvp)
        varyings: dict[str, Tensor] = {"uv": mesh.uvs}
        if mesh.colors is not None:
            varyings["color"] = mesh.colors
        return clip, varyings

    def fragment(self, varyings: dict[str, Tensor], **uniforms) -> Tensor:
        uv = varyings["uv"]
        dev = uv.device
        color = torch.ones((uv.shape[0], 3), dtype=torch.float32, device=dev)

        if "color" in varyings:
            color = color * varyings["color"]

        albedo_tex: Texture2D | Tensor | None = uniforms.get("albedo_tex")
        if albedo_tex is not None:
            sampled = sample2d(albedo_tex, uv, wrap=uniforms.get("tex_wrap", "repeat"))
            color = color * sampled[:, :3]

        tint = uniforms.get("base_color")
        if tint is not None:
            tint_t = torch.as_tensor(tint, dtype=torch.float32, device=dev)
            color = color * tint_t[:3]

        a_col = _alpha_column(uniforms.get("alpha", 1.0), int(uv.shape[0]), dev)
        return torch.cat([color, a_col], dim=-1)


class BlinnPhongShader(Shader):
    """HDR Blinn-Phong + hemisphere ambient + Fresnel rim material shader."""

    def __init__(
        self,
        shininess: float = 48.0,
        specular_strength: float = 0.55,
        rim_strength: float = 0.25,
    ) -> None:
        super().__init__()
        self.shininess = shininess
        self.specular_strength = specular_strength
        self.rim_strength = rim_strength

    def metal_shader_type(self) -> int | None:
        return 1 if type(self) is BlinnPhongShader else None

    def vertex(self, mesh: Mesh, **uniforms) -> tuple[Tensor, dict[str, Tensor]]:
        mvp: Tensor = uniforms["mvp"]
        model: Tensor | None = uniforms.get("model")
        clip = transform_homogeneous(mesh.vertices, mvp)

        if model is not None:
            world_pos = transform_points(mesh.vertices, model)
            normal_mat = cofactor_normal_matrix(model)
            world_normal = normalize(mesh.normals @ normal_mat.transpose(-1, -2))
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

        light_dir = normalize(
            torch.as_tensor(uniforms.get("light_dir", (0.6, 0.8, 0.5)), dtype=torch.float32, device=dev)
        )
        light_color = torch.as_tensor(
            uniforms.get("light_color", (1.35, 1.28, 1.18)), dtype=torch.float32, device=dev
        )

        # Hemisphere sky/ground ambient illumination
        sky_col = torch.as_tensor(uniforms.get("ambient_sky", (0.20, 0.25, 0.36)), dtype=torch.float32, device=dev)
        gnd_col = torch.as_tensor(uniforms.get("ambient_ground", (0.08, 0.06, 0.09)), dtype=torch.float32, device=dev)
        hemi = 0.5 * n[:, 1:2] + 0.5
        ambient = albedo * (hemi * sky_col + (1.0 - hemi) * gnd_col)

        # Diffuse Lambertian term
        ndotl = (n * light_dir).sum(dim=-1, keepdim=True).clamp(min=0.0)
        diffuse = albedo * light_color * ndotl

        # Blinn-Phong specular + Fresnel rim if camera_pos provided
        cam_pos = uniforms.get("camera_pos")
        if cam_pos is not None:
            cam_t = torch.as_tensor(cam_pos, dtype=torch.float32, device=dev)
            view_dir = normalize(cam_t - pos)
            half_vec = normalize(light_dir + view_dir)
            shininess = _uniform_scalar(uniforms.get("shininess", self.shininess), dev)
            spec_str = _uniform_scalar(uniforms.get("specular_strength", self.specular_strength), dev)
            ndoth = (n * half_vec).sum(dim=-1, keepdim=True).clamp(min=0.0)
            if isinstance(shininess, Tensor) or ndoth.requires_grad:
                spec_lobe = torch.where(
                    ndoth > 0.0,
                    ndoth.clamp(min=1e-8) ** shininess,
                    torch.zeros_like(ndoth),
                )
            else:
                spec_lobe = ndoth ** shininess
            spec = light_color * (spec_str * spec_lobe) * (ndotl > 0.0).to(torch.float32)

            rim_str = _uniform_scalar(uniforms.get("rim_strength", self.rim_strength), dev)
            rim_col = torch.as_tensor(uniforms.get("rim_color", (0.30, 0.55, 0.95)), dtype=torch.float32, device=dev)
            ndotv = (n * view_dir).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
            rim = rim_col * (rim_str * ((1.0 - ndotv) ** 3.0))
        else:
            spec = 0.0
            rim = 0.0

        emission = uniforms.get("emission")
        em_term = torch.as_tensor(emission, dtype=torch.float32, device=dev) if emission is not None else 0.0

        hdr_rgb = ambient + diffuse + spec + rim + em_term
        a_col = _alpha_column(uniforms.get("alpha", 1.0), int(pos.shape[0]), dev)
        return torch.cat([hdr_rgb, a_col], dim=-1)


class NeuralMaterialShader(Shader):
    """A PyTorch-native neural shader: evaluates a Fourier-feature coordinate MLP per fragment.

    Demonstrates why making shaders `nn.Module`s is uniquely powerful: the surface texture
    itself is a continuous neural field `f_theta(u, v) -> RGB` trained end-to-end via `.backward()`.
    """

    def __init__(self, num_frequencies: int = 5, hidden_dim: int = 48) -> None:
        super().__init__()
        self.num_frequencies = num_frequencies
        in_dim = 2 + 2 * 2 * num_frequencies
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
            nn.Sigmoid(),
        )
        freqs = (2.0 ** torch.arange(num_frequencies, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs)

    def _encode_uv(self, uv: Tensor) -> Tensor:
        # Wrap UVs to [0, 1] for periodic surface parameterization
        uv_mod = uv - torch.floor(uv)
        scaled = uv_mod.unsqueeze(-1) * self.freqs  # (N, 2, F)
        sin_f = torch.sin(scaled).reshape(uv.shape[0], -1)
        cos_f = torch.cos(scaled).reshape(uv.shape[0], -1)
        return torch.cat([uv_mod, sin_f, cos_f], dim=-1)

    def vertex(self, mesh: Mesh, **uniforms) -> tuple[Tensor, dict[str, Tensor]]:
        mvp: Tensor = uniforms["mvp"]
        model: Tensor | None = uniforms.get("model")
        clip = transform_homogeneous(mesh.vertices, mvp)
        if model is not None:
            world_pos = transform_points(mesh.vertices, model)
            normal_mat = cofactor_normal_matrix(model)
            world_normal = normalize(mesh.normals @ normal_mat.transpose(-1, -2))
        else:
            world_pos = mesh.vertices
            world_normal = mesh.normals
        return clip, {"world_pos": world_pos, "world_normal": world_normal, "uv": mesh.uvs}

    def fragment(self, varyings: dict[str, Tensor], **uniforms) -> Tensor:
        uv = varyings["uv"]
        n = normalize(varyings["world_normal"])
        pos = varyings["world_pos"]
        dev = uv.device

        albedo = self.mlp(self._encode_uv(uv))

        light_dir = normalize(
            torch.as_tensor(uniforms.get("light_dir", (0.5, 0.8, 0.6)), dtype=torch.float32, device=dev)
        )
        ambient = _uniform_scalar(uniforms.get("ambient", 0.25), dev)
        ndotl = (n * light_dir).sum(dim=-1, keepdim=True).clamp(min=0.0)
        rgb = albedo * (ambient + (1.0 - ambient) * ndotl)
        a = _alpha_column(uniforms.get("alpha", 1.0), int(pos.shape[0]), dev)
        return torch.cat([rgb, a], dim=-1)


class RayShader(nn.Module):
    """Base programmable SDF / Raymarching shader (`nn.Module`)."""

    def sdf(self, p: Tensor, **uniforms) -> Tensor:
        """Evaluate signed distance at world points `p` of shape (..., 3)."""
        raise NotImplementedError

    def shade_hits(self, hits: RayHitBatch, **uniforms) -> Tensor:
        """Shade surviving ray hits, returning (N_hit, 3) or (N_hit, 4) linear HDR RGBA."""
        raise NotImplementedError

    def shade_miss(
        self,
        ray_origins: Tensor,
        ray_dirs: Tensor,
        screen_uv: Tensor,
        **uniforms,
    ) -> Tensor | None:
        """Optional procedural sky/background shader returning (H, W, 4) or None."""
        return None


class PostShader(nn.Module):
    """Base full-screen post-processing pass (`Framebuffer -> Framebuffer`)."""

    def forward(self, fb: Framebuffer, **uniforms) -> Framebuffer:
        raise NotImplementedError
