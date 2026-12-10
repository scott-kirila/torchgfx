"""Showcase 06: 25,160-Triangle Sponza-Style Sunlit Roman Atrium (Real-Time PBR+GI, BVH Path Tracing & Inverse PBR).

Demonstrates TorchGFX's unified physically based rendering architecture:
1. Real-Time Deferred PBR + GI (`outputs/sponza_realtime_hero.png`, `outputs/sponza_realtime.mp4`):
   - `PBRPipeline` (Cook-Torrance GGX + multi-scatter energy compensation, Split-Sum IBL, Mikktspace TBN normal
     mapping, trilinear mip LOD, 9-tap PCF shadows, analytic Fresnel/Snell glass) lit by the sun PLUS 12 flickering
     warm `PointLight` wall-sconce torches lining both side-aisle colonnades (emissive flames + Karis falloff).
   - Camera-fitted, texel-snapped `DirectionalShadowLight.fit_to_camera` shadow frustum (no sub-texel crawl).
   - 8-stage `DeferredGIPipeline` (`GTAO` + glossy `SSR` on veined marble + shadow-mapped crepuscular
     `VolumetricFogPass` god-rays + `Bloom` + `ACES` + `Vignette` + Halton-jittered `TAAPass` with CAS & `-0.55` mip
     LOD bias, or `FXAA` fallback when TAA is disabled).
2. Progressive Multi-Bounce TLAS/BLAS BVH Path Tracer (`outputs/sponza_pathtraced_hero.png`, `outputs/sponza_comparison.png`):
   - `BVH` + `PathTracerPipeline` (`max_bounces=4`, MIS soft directional sun + HDR env importance sampling, Heitz
     GGX VNDF, indirect crimson/cobalt banner color bleeding, Snell dielectric glass + Beer-Lambert absorption, and
     3-pass edge-avoiding A-Trous wavelet denoiser). The path tracer renders the sun/sky reference (no torches).
3. Differentiable Inverse-PBR Material Recovery (`outputs/sponza_inverse_pbr.png`):
   - Jointly recovers unknown `albedo_map`, tangent-space `normal_map`, and `orm_map` (`AO`/`Roughness`/`Metallic`)
     on an embossed stone-and-gold Roman medallion via `.backward()` through `PBRPipeline` + `Adam`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import Tensor
import torch.nn.functional as F

import torchgfx as gfx

# 12 warm wall-sconce torches mounted on the outer side-aisle pilasters (x = +-4.25 face) at every colonnade post.
TORCH_Z_POSTS: tuple[float, ...] = (-5.0, -3.0, -1.0, 1.0, 3.0, 5.0)
TORCH_X: float = 4.02
TORCH_Y: float = 1.78
TORCH_COLOR: tuple[float, float, float] = (1.0, 0.60, 0.28)
TORCH_FLAME_EMISSION: tuple[float, float, float] = (9.0, 4.4, 1.3)


@dataclass
class JitteredCamera(gfx.Camera):
    """`Camera` whose projection carries a sub-pixel Halton NDC offset, used to feed `TAAPass` jittered frames.

    The jittered camera is used ONLY for rasterization; `TAAPass` and the GI passes receive the original unjittered
    camera together with `taa_jitter=jitter_ndc`, which is the convention `TAAPass.forward` expects.
    """

    jitter_ndc: tuple[float, float] = (0.0, 0.0)

    @classmethod
    def from_camera(cls, cam: gfx.Camera, jitter_ndc: tuple[float, float]) -> JitteredCamera:
        jc = cls(
            eye=cam.eye,
            target=cam.target,
            up=cam.up,
            fov_y=cam.fov_y,
            aspect=cam.aspect,
            near=cam.near,
            far=cam.far,
            jitter_ndc=(float(jitter_ndc[0]), float(jitter_ndc[1])),
        )
        tuple_cache = getattr(cam, "_tuple_cache", None)
        if tuple_cache is not None:
            jc._tuple_cache = tuple_cache  # type: ignore[attr-defined]
        return jc

    @property
    def proj(self) -> Tensor:
        return gfx.TAAPass.apply_projection_jitter(super().proj, self.jitter_ndc)


def _merge_static_meshes(meshes: Sequence[gfx.Mesh]) -> gfx.Mesh:
    """Pre-merge static world-space opaque meshes once so per-frame ShadowMapPass avoids 11-way cats."""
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
        v_offset += m.num_vertices
    return gfx.Mesh(
        vertices=torch.cat(verts_list, dim=0).contiguous(),
        faces=torch.cat(faces_list, dim=0).contiguous(),
        normals=torch.cat(norms_list, dim=0).contiguous(),
        uvs=torch.cat(uvs_list, dim=0).contiguous(),
    )


class SponzaAtriumGraph(gfx.RenderGraph):
    """Unified Real-Time Deferred PBR+GI & Progressive BVH Path-Tracing RenderGraph for the Sponza Atrium."""

    def __init__(
        self,
        device: torch.device,
        shadow_res: int = 1024,
        tex_size: int = 512,
        torches: bool = True,
        taa: bool = True,
        shadow_fit: str = "camera",
        shadow_max_distance: float = 12.0,
    ) -> None:
        super().__init__()
        self.atrium = gfx.build_sponza_atrium(device=device)
        # Use canonical tensor device (e.g. `mps:0` rather than unindexed `mps`) so progressive
        # buffers in PathTracerPipeline match `bvh.device == _accum_f4.device` across frames!
        self.device = self.atrium.device
        device = self.device
        # CPU twin of the atrium animation rig: `animate()` builds its (4, 4) matrices with pure-float CPU fast paths,
        # and we upload all dynamic transforms in ONE stacked copy instead of ~13 tiny host->MPS uploads + 9 MPS
        # matmuls per call (which previously cost ~2.5 ms per call, and was called twice per frame).
        self._anim_rig_cpu = gfx.AtriumGeometry(
            meshes={},
            sun_dir=self.atrium.sun_dir.detach().cpu(),
            sun_dir_tuple=self.atrium.sun_dir_tuple,
            camera_presets=dict(self.atrium.camera_presets),
            banner_pivot_y=self.atrium.banner_pivot_y,
            sculpture_center=self.atrium.sculpture_center,
        )
        self._dyn_cache: tuple[float, dict[str, Tensor]] | None = None
        self.shadow_res = int(shadow_res)
        self.shadow_fit = shadow_fit
        self.shadow_max_distance = float(shadow_max_distance)
        self.torches_enabled = bool(torches)
        self.sun_dir_tuple = self.atrium.sun_dir_tuple
        self.sun_dir = self.atrium.sun_dir
        self.rt_sun_color = (5.6, 4.7, 3.6)
        self.pt_sun_color = (4.6, 4.0, 3.2)
        self.fog_sun_color = (13.5, 10.5, 6.8)

        # Full open-sky HDR environment for multi-bounce BVH Path Tracer (which traces true indoor occlusion)
        self.pt_env = gfx.EnvironmentIBL.sunlit_sky(
            sun_dir=self.sun_dir_tuple,
            sun_color=(14.0, 12.2, 9.8),
            sun_angular_deg=1.8,
            sky_zenith=(0.10, 0.24, 0.62),
            sky_horizon=(0.55, 0.68, 0.88),
            ground_bounce=(0.20, 0.17, 0.14),
            device=device,
        )
        # Indoor atrium sky-aperture IBL for real-time PBR (avoids baking unoccluded outdoor sun/horizon into
        # shaded colonnades), while keeping bright sunlit blue sky in env_map for direct skybox pixels!
        self.realtime_env = gfx.EnvironmentIBL.sunlit_sky(
            sun_dir=self.sun_dir_tuple,
            sun_color=(1.8, 1.5, 1.1),
            sun_angular_deg=1.8,
            sky_zenith=(0.05, 0.11, 0.28),
            sky_horizon=(0.14, 0.16, 0.21),
            ground_bounce=(0.09, 0.07, 0.05),
            device=device,
        )
        with torch.no_grad():
            self.realtime_env.env_map.copy_(self.pt_env.env_map)
        self.env = self.realtime_env

        # Procedural high-detail normal-mapped PBR texture suites
        trav_a, trav_n, trav_o = gfx.PBRTextures.travertine_stone(size=tex_size, device=device)
        marb_a, marb_n, marb_o = gfx.PBRTextures.veined_marble(size=tex_size, device=device)
        gold_a, gold_n, gold_o = gfx.PBRTextures.brushed_metal(
            size=tex_size, base_color=(1.00, 0.78, 0.34), device=device
        )
        brnz_a, brnz_n, brnz_o = gfx.PBRTextures.brushed_metal(
            size=max(256, tex_size // 2), base_color=(0.82, 0.53, 0.26), device=device
        )
        crim_a, crim_n, crim_o = gfx.PBRTextures.woven_fabric(
            size=256, base_color=(0.76, 0.08, 0.12), device=device
        )
        cobl_a, cobl_n, cobl_o = gfx.PBRTextures.woven_fabric(
            size=256, base_color=(0.08, 0.24, 0.76), device=device
        )

        self.materials: dict[str, gfx.PBRMaterial] = {
            "floor": gfx.PBRMaterial(
                albedo=(0.96, 0.95, 0.93),
                roughness=0.52,
                metallic=0.0,
                normal_scale=0.35,
                uv_scale=(1.5, 1.5),
                albedo_map=marb_a,
                normal_map=marb_n,
                orm_map=marb_o,
            ),
            "columns": gfx.PBRMaterial(
                albedo=(0.97, 0.92, 0.83),
                roughness=1.0,
                metallic=0.0,
                normal_scale=0.78,
                uv_scale=(1.0, 1.0),
                albedo_map=trav_a,
                normal_map=trav_n,
                orm_map=trav_o,
            ),
            "arches_lower": gfx.PBRMaterial(
                albedo=(0.95, 0.89, 0.80),
                roughness=1.0,
                metallic=0.0,
                normal_scale=0.80,
                uv_scale=(1.0, 1.0),
                albedo_map=trav_a,
                normal_map=trav_n,
                orm_map=trav_o,
            ),
            "arches_upper": gfx.PBRMaterial(
                albedo=(0.98, 0.93, 0.85),
                roughness=1.0,
                metallic=0.0,
                normal_scale=0.78,
                uv_scale=(1.0, 1.0),
                albedo_map=trav_a,
                normal_map=trav_n,
                orm_map=trav_o,
            ),
            "walls_vaults": gfx.PBRMaterial(
                albedo=(0.90, 0.84, 0.75),
                roughness=1.0,
                metallic=0.0,
                normal_scale=0.80,
                uv_scale=(1.2, 1.2),
                albedo_map=trav_a,
                normal_map=trav_n,
                orm_map=trav_o,
            ),
            "parapets": gfx.PBRMaterial(
                albedo=(0.96, 0.91, 0.82),
                roughness=0.95,
                metallic=0.0,
                normal_scale=0.75,
                uv_scale=(1.0, 1.0),
                albedo_map=trav_a,
                normal_map=trav_n,
                orm_map=trav_o,
            ),
            "banners_crimson": gfx.PBRMaterial(
                albedo=(1.0, 1.0, 1.0),
                roughness=1.0,
                metallic=0.0,
                normal_scale=0.9,
                uv_scale=(2.0, 3.0),
                albedo_map=crim_a,
                normal_map=crim_n,
                orm_map=crim_o,
            ),
            "banners_cobalt": gfx.PBRMaterial(
                albedo=(1.0, 1.0, 1.0),
                roughness=1.0,
                metallic=0.0,
                normal_scale=0.9,
                uv_scale=(2.0, 3.0),
                albedo_map=cobl_a,
                normal_map=cobl_n,
                orm_map=cobl_o,
            ),
            "pedestal_stone": gfx.PBRMaterial(
                albedo=(0.92, 0.90, 0.86),
                roughness=0.95,
                metallic=0.0,
                normal_scale=0.75,
                uv_scale=(1.0, 1.0),
                albedo_map=marb_a,
                normal_map=marb_n,
                orm_map=marb_o,
            ),
            "pedestal_bronze_trim": gfx.PBRMaterial(
                albedo=(1.0, 1.0, 1.0),
                metallic=1.0,
                roughness=1.05,
                normal_scale=0.75,
                uv_scale=(2.0, 1.0),
                albedo_map=brnz_a,
                normal_map=brnz_n,
                orm_map=brnz_o,
            ),
            "hero_torus_knot": gfx.PBRMaterial(
                albedo=(1.00, 0.86, 0.45),
                metallic=1.0,
                roughness=0.48,
                normal_scale=0.28,
                uv_scale=(1.0, 1.0),
                albedo_map=gold_a,
                normal_map=gold_n,
                orm_map=gold_o,
            ),
            "glass_orb": gfx.PBRMaterial(
                albedo=(0.98, 0.99, 1.00),
                metallic=0.0,
                roughness=0.03,
                ior=1.52,
                transmission=0.98,
                thickness=0.54,
                dispersion=0.024,
                absorption_color=(0.86, 0.95, 1.00),
            ),
            "calib_chrome": gfx.PBRMaterial(
                albedo=(0.96, 0.97, 0.99),
                metallic=1.0,
                roughness=0.05,
            ),
            "calib_gold_rough": gfx.PBRMaterial(
                albedo=(0.96, 0.62, 0.28),
                metallic=1.0,
                roughness=0.30,
            ),
            "calib_ceramic": gfx.PBRMaterial(
                albedo=(0.94, 0.93, 0.90),
                metallic=0.0,
                roughness=0.07,
            ),
            "torch_flames": gfx.PBRMaterial(
                albedo=(1.0, 0.55, 0.20),
                metallic=0.0,
                roughness=1.0,
                emission=TORCH_FLAME_EMISSION,
            ),
        }

        # 12 warm colonnade wall-sconce torches: PointLight positions + one merged emissive flame mesh
        self.torch_positions: list[tuple[float, float, float]] = [
            (side * TORCH_X, TORCH_Y, zp) for side in (-1.0, 1.0) for zp in TORCH_Z_POSTS
        ]
        flame_parts = []
        for p in self.torch_positions:
            flame = gfx.Mesh.uv_sphere(radius=0.055, lat_segments=6, lon_segments=10, device="cpu")
            flame_xf = gfx.translate(p, device="cpu") @ gfx.scale((0.85, 1.45, 0.85), device="cpu")
            flame_parts.append(
                gfx.Mesh(
                    vertices=gfx.transform_points(flame.vertices, flame_xf),
                    faces=flame.faces,
                    normals=gfx.normalize(flame.normals @ gfx.cofactor_normal_matrix(flame_xf).transpose(0, 1)),
                    uvs=flame.uvs,
                )
            )
        self.torch_flame_mesh = _merge_static_meshes(flame_parts).to(device)
        _ = gfx.compute_tangents(self.torch_flame_mesh)

        # Precompute Mikktspace tangents across all 15 meshes once at startup
        for m in self.atrium.meshes.values():
            _ = gfx.compute_tangents(m)

        # Pre-merge the 11 static opaque architectural meshes into 1 cached shadow caster
        dynamic_names = {"hero_torus_knot", "glass_orb", "banners_crimson", "banners_cobalt"}
        static_opaque = [m for k, m in self.atrium.meshes.items() if k not in dynamic_names]
        self._static_shadow_mesh = _merge_static_meshes(static_opaque)
        dyn_sh_names = ("hero_torus_knot", "banners_crimson", "banners_cobalt")
        dyn_sh_faces: list[Tensor] = []
        dyn_sh_uvs: list[Tensor] = []
        dyn_sh_norms: list[Tensor] = []
        v_off_d = 0
        for dn in dyn_sh_names:
            dm = self.atrium.meshes[dn]
            dyn_sh_faces.append(dm.faces + v_off_d)
            dyn_sh_uvs.append(dm.uvs)
            dyn_sh_norms.append(dm.normals)
            v_off_d += dm.num_vertices
        self._dyn_shadow_names = dyn_sh_names
        self._dyn_shadow_faces = torch.cat(dyn_sh_faces, dim=0).contiguous()
        self._dyn_shadow_uvs = torch.cat(dyn_sh_uvs, dim=0).contiguous()
        self._dyn_shadow_norms = torch.cat(dyn_sh_norms, dim=0).contiguous()
        self._dyn_shadow_depth_buf: Tensor | None = None

        # Fixed hand-tuned directional shadow frustum (used when `shadow_fit="fixed"`) encompassing the two-story
        # nave, upper clerestory arches, and courtyard.
        self.fixed_shadow_light = gfx.DirectionalShadowLight(
            light_dir=self.sun_dir_tuple,
            target=(0.0, 1.85, -0.75),
            ortho_extent=6.7,
            distance=13.5,
            near=1.0,
            far=26.5,
            device=device,
        )
        self.shadow_light = self.fixed_shadow_light
        self._shadow_light_key: Any = None
        self._fit_cam_key: Any = None
        self._cached_shadow_key: Any = None
        self._cached_shadow_map: gfx.ShadowMap | None = None
        self._static_shadow_color: Tensor | None = None
        self._static_shadow_depth: Tensor | None = None

        # Passes
        self.shadow_pass = gfx.ShadowMapPass(resolution=shadow_res, cull="back")
        self._activate_shadow_light(self.fixed_shadow_light, ("fixed",))

        self.pbr_pipe = gfx.PBRPipeline(cull="back", shadow_bias=0.0028, shadow_normal_bias=0.014, pcf_radius=1)
        # Halton-jittered temporal AA (YCoCg variance-clamped history) also temporally smooths GTAO/SSR/fog noise
        self.taa = gfx.TAAPass(alpha=0.12)
        self._taa_frame = 0
        self.gi_pipe = gfx.DeferredGIPipeline(
            gtao=gfx.GTAOPass(radius=0.85, intensity=1.40, ambient_weight=0.82),
            ssr=gfx.SSRPass(max_roughness=0.55, max_dist=13.0, thickness=0.45, intensity=1.05, num_steps=24),
            volumetric_fog=gfx.VolumetricFogPass(
                density=0.034,
                scattering=1.75,
                anisotropy=0.78,
                base_y=0.25,
                height_falloff=0.22,
                max_dist=18.5,
                num_steps=18,
                outside_frustum_lit=0.0,
                half_res=True,
            ),
            bloom=gfx.BloomPass(threshold=1.06, soft_knee=0.35, intensity=0.26, levels=3),
            tonemap=gfx.ACESTonemapPass(exposure=1.04, gamma=2.2),
            vignette=gfx.VignettePass(strength=0.18),
            taa=self.taa,
            fxaa=gfx.FXAAPass(),
        )
        self.taa_enabled = taa
        self.pt_pipe = gfx.PathTracerPipeline(
            max_bounces=4,
            spp_per_frame=1,
            sun_dir=self.sun_dir_tuple,
            sun_color=self.pt_sun_color,
            sun_angular_deg=1.8,
            max_sample_lum=15.0,
            denoise=True,
            atrous_iterations=3,
            tonemap=True,
            exposure=1.02,
            gamma=2.2,
        )

        self.add_pass("shadow_map", self.shadow_pass)
        self.add_pass("pbr_gbuffer", self.pbr_pipe)
        self.add_pass("deferred_gi", self.gi_pipe)
        self.add_pass("pathtracer", self.pt_pipe)

        self._bvh: gfx.BVH | None = None
        self._bvh_anim_t: float | None = None

    # ------------------------------------------------------------------
    # Temporal AA controls
    # ------------------------------------------------------------------
    @property
    def taa_enabled(self) -> bool:
        return bool(self.gi_pipe.enable_taa)

    @taa_enabled.setter
    def taa_enabled(self, value: bool) -> None:
        value = bool(value)
        if value != bool(self.gi_pipe.enable_taa):
            self.reset_taa()
        self.gi_pipe.enable_taa = value

    def reset_taa(self) -> None:
        """Drop TAA history (call after camera cuts, mode switches, or resolution changes)."""
        self.taa.reset_history()
        self._taa_frame = 0

    # ------------------------------------------------------------------
    # Animation, lights & shadows
    # ------------------------------------------------------------------
    def dynamic_transforms(self, anim_t: float = 0.0) -> dict[str, Tensor]:
        """Dynamic `(4, 4)` model matrices at `anim_t`, built on CPU and uploaded in ONE copy (memoized per `anim_t`)."""
        if self._dyn_cache is not None and self._dyn_cache[0] == anim_t:
            return self._dyn_cache[1]
        dyn_cpu = self._anim_rig_cpu.animate(anim_t)
        names = list(dyn_cpu.keys())
        stacked = torch.stack([dyn_cpu[n] for n in names], dim=0).to(self.device, non_blocking=True)
        dyn = {n: stacked[i] for i, n in enumerate(names)}
        self._dyn_cache = (anim_t, dyn)
        return dyn

    def torch_lights(self, anim_t: float = 0.0) -> list[gfx.PointLight]:
        """12 warm flickering colonnade torches as `PointLight`s (deterministic per-torch flicker phases)."""
        if not self.torches_enabled:
            return []
        lights: list[gfx.PointLight] = []
        for k, pos in enumerate(self.torch_positions):
            flicker = 0.90 + 0.07 * math.sin(anim_t * 11.3 + 1.7 * k) + 0.03 * math.sin(anim_t * 23.1 + 0.9 * k)
            lights.append(gfx.PointLight(position=pos, color=TORCH_COLOR, intensity=1.5 * flicker, range=4.5))
        return lights

    def _activate_shadow_light(self, light: gfx.DirectionalShadowLight, key: Any) -> None:
        """Switch the active shadow frustum, re-rasterizing the merged static casters only when it changes."""
        if key == self._shadow_light_key and self._static_shadow_depth is not None:
            return
        static_sfb = gfx.Framebuffer.create(
            self.shadow_res, self.shadow_res, clear_color=(1.0, 1.0, 1.0, 1.0), clear_depth=1.0, device=self.device
        )
        static_sfb = self.shadow_pass.raster_pipe(static_sfb, mesh=self._static_shadow_mesh, mvp=light.light_vp)
        self._static_shadow_color = static_sfb.color.detach()
        self._static_shadow_depth = static_sfb.depth.detach()
        self.shadow_light = light
        self._shadow_light_key = key

    @staticmethod
    def _camera_cpu_params(camera: gfx.Camera) -> tuple[Any, ...]:
        """`(eye, target, up, fov, aspect, near, far)` as Python floats, sync-free when the camera has a tuple cache."""
        tc = getattr(camera, "_tuple_cache", None)
        if tc is not None and camera.eye is tc[0] and camera.target is tc[3] and camera.up is tc[6]:
            eye_xyz, tgt_xyz, up_xyz = tc[2], tc[5], tc[8]
        else:
            eye_xyz = tuple(float(v) for v in camera.eye.detach().cpu().tolist())
            tgt_xyz = tuple(float(v) for v in camera.target.detach().cpu().tolist())
            up_xyz = tuple(float(v) for v in camera.up.detach().cpu().tolist())

        def _f(v: Any) -> float:
            return float(v.detach().cpu().item()) if isinstance(v, Tensor) else float(v)

        return (eye_xyz, tgt_xyz, up_xyz, _f(camera.fov_y), _f(camera.aspect), _f(camera.near), _f(camera.far))

    def _fit_light(self, params: tuple[Any, ...], fov_scale: float) -> gfx.DirectionalShadowLight:
        eye_xyz, tgt_xyz, up_xyz, fov, aspect, near, far = params
        # CPU proxy camera: `fit_to_camera` reads camera.view/eye, so a CPU camera keeps the fit 100% sync-free on MPS
        proxy = gfx.Camera.create(
            eye=eye_xyz,
            target=tgt_xyz,
            up=up_xyz,
            fov_deg=math.degrees(min(fov * fov_scale, math.radians(170.0))),
            aspect=aspect,
            near=near,
            far=far,
            device="cpu",
        )
        return gfx.DirectionalShadowLight.fit_to_camera(
            proxy,
            light_dir=self.sun_dir_tuple,
            max_distance=self.shadow_max_distance,
            resolution=self.shadow_res,
            margin=3.0,
            device=self.device,
        )

    def _update_shadow_frustum(self, camera: gfx.Camera) -> None:
        """Fit a texel-snapped orthographic sun frustum to the camera slice (or keep the fixed atrium frustum).

        The fit uses a slightly widened (x1.12 fov) camera slice, giving `slack` metres of guard band. The merged
        static casters are re-rasterized only once the snapped frustum centre drifts by more than that guard band,
        so orbiting/dollying usually reuses the cached static shadow depth and the shadows never crawl between refits.
        """
        if self.shadow_fit != "camera":
            self._activate_shadow_light(self.fixed_shadow_light, ("fixed",))
            return
        params = self._camera_cpu_params(camera)
        if params == self._fit_cam_key:
            return  # stationary camera -> identical snapped frustum
        intrinsics = params[3:]
        if getattr(self, "_fit_slack_key", None) != intrinsics:
            tight = self._fit_light(params, 1.0)
            padded = self._fit_light(params, 1.12)
            self._fit_slack = max(float(padded.ortho_extent) - float(tight.ortho_extent), 0.0)
            self._fit_slack_key = intrinsics
            light = padded
        else:
            light = self._fit_light(params, 1.12)

        meta = getattr(light, "_cpu_tuple_meta", None)
        tgt_key = meta[5] if meta is not None else tuple(round(v, 5) for v in light.target.tolist())
        ext = float(light.ortho_extent)
        cur = self._shadow_light_key
        if cur is not None and cur[0] == "fit" and cur[2] == ext:
            drift = math.sqrt(sum((a - b) ** 2 for a, b in zip(tgt_key, cur[1])))
            if drift <= self._fit_slack:
                self._fit_cam_key = params
                return  # still fully covered by the current padded frustum
        self._activate_shadow_light(light, ("fit", tgt_key, ext))
        self._fit_cam_key = params

    def build_instances(
        self, anim_t: float = 0.0, include_torches: bool = False
    ) -> list[tuple[gfx.Mesh, Tensor | None, gfx.PBRMaterial]]:
        """Assemble the 15 `(mesh, model_matrix_or_None, PBRMaterial)` scene instances (+ torch flames) at `anim_t`."""
        dyn = self.dynamic_transforms(anim_t)
        insts: list[tuple[gfx.Mesh, Tensor | None, gfx.PBRMaterial]] = [
            (mesh, dyn.get(name), self.materials[name]) for name, mesh in self.atrium.meshes.items()
        ]
        if include_torches and self.torches_enabled:
            insts.append((self.torch_flame_mesh, None, self.materials["torch_flames"]))
        return insts

    def build_scene(self, anim_t: float = 0.0) -> gfx.Scene:
        """Unified `gfx.Scene` view of the real-time atrium (instances + torch `PointLight`s + sun + IBL)."""
        return gfx.Scene(
            instances=self.build_instances(anim_t, include_torches=True),
            point_lights=self.torch_lights(anim_t),
            directional_light=self.shadow_light,
            env=self.realtime_env,
        )

    def _get_shadow_map(self, anim_t: float) -> gfx.ShadowMap:
        key = (anim_t, self._shadow_light_key)
        if self._cached_shadow_map is not None and self._cached_shadow_key == key:
            return self._cached_shadow_map
        dyn = self.dynamic_transforms(anim_t)
        assert self._static_shadow_color is not None and self._static_shadow_depth is not None
        # Start from pre-rasterized static atrium shadow depth and rasterize the 3 dynamic opaque casters in 1 draw!
        if self._dyn_shadow_depth_buf is None or self._dyn_shadow_depth_buf.shape != self._static_shadow_depth.shape:
            self._dyn_shadow_depth_buf = torch.empty_like(self._static_shadow_depth)
        self._dyn_shadow_depth_buf.copy_(self._static_shadow_depth)
        dyn_verts = torch.cat(
            [
                self.atrium.meshes[n].vertices @ dyn[n][:3, :3].transpose(0, 1) + dyn[n][:3, 3]
                for n in self._dyn_shadow_names
            ],
            dim=0,
        )
        merged_dyn_mesh = gfx.Mesh(
            vertices=dyn_verts,
            faces=self._dyn_shadow_faces,
            normals=self._dyn_shadow_norms,
            uvs=self._dyn_shadow_uvs,
        )
        fb = gfx.Framebuffer(color=self._static_shadow_color, depth=self._dyn_shadow_depth_buf)
        fb = self.shadow_pass.raster_pipe(fb, mesh=merged_dyn_mesh, mvp=self.shadow_light.light_vp)
        smap = gfx.ShadowMap(
            depth=fb.depth,
            light_vp=self.shadow_light.light_vp,
            light_dir=self.shadow_light.light_dir,
        )
        self._cached_shadow_key = key
        self._cached_shadow_map = smap
        return smap

    def ensure_bvh(self, anim_t: float = 0.0) -> tuple[gfx.BVH, bool]:
        """Build or refit the 25,160-triangle SAH BVH; returns `(bvh, pose_changed)`."""
        instances = self.build_instances(anim_t)
        if self._bvh is None:
            self._bvh = gfx.BVH.build(instances, device=self.device)
            self._bvh_anim_t = anim_t
            return self._bvh, True
        if self._bvh_anim_t != anim_t:
            self._bvh.update_dynamic(instances)
            self._bvh_anim_t = anim_t
            return self._bvh, True
        return self._bvh, False

    def render_realtime(
        self,
        width: int,
        height: int,
        anim_t: float = 0.0,
        camera: gfx.Camera | None = None,
        taa_reset: bool = False,
    ) -> gfx.Framebuffer:
        """Render Real-Time Deferred GGX PBR (sun + torches) + IBL + GTAO + SSR + God-Rays + TAA + FXAA."""
        cam = self.atrium.get_camera("hero_view", aspect=width / float(height)) if camera is None else camera
        self._update_shadow_frustum(cam)
        smap = self._get_shadow_map(anim_t)
        instances = self.build_instances(anim_t, include_torches=True)

        if self.taa_enabled:
            jitter = gfx.TAAPass.halton_jitter(self._taa_frame, width, height)
            self._taa_frame += 1
            raster_cam: gfx.Camera = JitteredCamera.from_camera(cam, jitter)
        else:
            jitter = (0.0, 0.0)
            raster_cam = cam

        p_lights = self.torch_lights(anim_t)
        gbuf = self.pbr_pipe.render_scene(
            width=width,
            height=height,
            camera=raster_cam,
            instances=instances,
            env=self.realtime_env,
            shadow_map=smap,
            sun_dir=self.sun_dir_tuple,
            sun_color=self.rt_sun_color,
            point_lights=p_lights if p_lights else None,
            mip_bias=-0.55 if self.taa_enabled else 0.0,
        )
        return self.gi_pipe(
            gbuf,
            camera=cam,
            shadow_map=smap,
            sun_color=self.fog_sun_color,
            sun_dir=self.sun_dir_tuple,
            taa_jitter=jitter,
            taa_reset=taa_reset,
        )

    def render_pathtraced(
        self,
        width: int,
        height: int,
        anim_t: float = 0.0,
        camera: gfx.Camera | None = None,
        spp: int | None = 1,
        reset: bool = False,
        denoise: bool | None = None,
    ) -> gfx.Framebuffer:
        """Render Progressive Multi-Bounce Monte Carlo GGX + Dielectric Glass BVH Path Tracing."""
        cam = self.atrium.get_camera("hero_view", aspect=width / float(height)) if camera is None else camera
        bvh, pose_changed = self.ensure_bvh(anim_t)
        return self.pt_pipe.render_scene(
            width=width,
            height=height,
            camera=cam,
            scene=bvh,
            env=self.pt_env,
            sun_dir=self.sun_dir_tuple,
            sun_color=self.pt_sun_color,
            spp=spp,
            reset=(reset or pose_changed),
            denoise=denoise,
        )

    def render_frame(
        self,
        width: int,
        height: int,
        anim_t: float = 0.0,
        camera: gfx.Camera | None = None,
        mode: str = "realtime",
        spp: int = 1,
        denoise: bool = True,
    ) -> gfx.Framebuffer:
        if mode == "pathtraced":
            return self.render_pathtraced(width, height, anim_t=anim_t, camera=camera, spp=spp, denoise=denoise)
        return self.render_realtime(width, height, anim_t=anim_t, camera=camera)


def _compose_side_by_side_comparison(
    rt_rgba: np.ndarray,
    pt_rgba: np.ndarray,
    rt_label: str,
    pt_label: str,
    header_h: int = 34,
    pad: int = 6,
) -> Image.Image:
    """Create a labeled side-by-side Real-Time PBR+GI vs 256-SPP BVH Path Tracer comparison figure."""
    h, w = rt_rgba.shape[:2]
    total_w = 2 * w + 3 * pad
    total_h = h + header_h + 2 * pad
    canvas = Image.new("RGBA", (total_w, total_h), (14, 17, 26, 255))
    draw = ImageDraw.Draw(canvas)

    for idx, (label, arr) in enumerate([(rt_label, rt_rgba), (pt_label, pt_rgba)]):
        x0 = pad + idx * (w + pad)
        y0 = header_h + pad
        canvas.paste(Image.fromarray(arr, mode="RGBA"), (x0, y0))
        draw.rectangle([x0 - 1, y0 - 1, x0 + w, y0 + h], outline=(72, 86, 122, 255), width=1)
        draw.text((x0 + 10, 10), label, fill=(235, 240, 252, 255))

    return canvas


def _build_ground_truth_medallion_maps(
    tex_res: int,
    device: torch.device,
) -> tuple[gfx.Texture2D, gfx.Texture2D, gfx.Texture2D]:
    """Build a structured Roman travertine + embossed brushed-gold medallion (Albedo, Normal, ORM)."""
    trav_a, trav_n, trav_o = gfx.PBRTextures.travertine_stone(size=tex_res, device=device)
    gold_a, gold_n, gold_o = gfx.PBRTextures.brushed_metal(
        size=tex_res, base_color=(1.00, 0.78, 0.32), device=device
    )

    coords = torch.linspace(-1.0, 1.0, tex_res, dtype=torch.float32, device=device)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")
    r = torch.hypot(gx, gy)
    theta = torch.atan2(gy, gx)

    # Raised fluted 8-petal Roman solar medallion + outer ring in center of travertine slab
    rosette = 0.52 + 0.06 * torch.cos(8.0 * theta)
    in_disk = torch.sigmoid((rosette - r) * 32.0)
    in_ring = torch.sigmoid((0.76 - r) * 36.0) * torch.sigmoid((r - 0.64) * 36.0)
    gold_mask = torch.maximum(in_disk, in_ring)  # (H, W) in [0, 1]

    # Embossed height profile -> Sobel tangent-space normal perturbation (+X = +U, +Y = -gy = +V)
    height_profile = 0.55 * in_disk * (1.0 + 0.25 * torch.cos(12.0 * r)) + 0.65 * in_ring
    dh_du = torch.roll(height_profile, -1, dims=1) - torch.roll(height_profile, 1, dims=1)
    dh_dv = torch.roll(height_profile, 1, dims=0) - torch.roll(height_profile, -1, dims=0)
    emboss_nx = (-2.6 * dh_du).clamp(-0.85, 0.85)
    emboss_ny = (-2.6 * dh_dv).clamp(-0.85, 0.85)

    m3 = gold_mask.unsqueeze(0)
    albedo = ((1.0 - m3) * trav_a.data + m3 * gold_a.data).clamp(0.03, 0.98)

    base_n = ((1.0 - m3) * trav_n.data + m3 * gold_n.data) * 2.0 - 1.0
    nx = base_n[0] + emboss_nx
    ny = base_n[1] + emboss_ny
    nz = base_n[2].clamp(min=0.35)
    n_unit = gfx.normalize(torch.stack([nx, ny, nz], dim=-1)).permute(2, 0, 1).contiguous()
    normal_rgb = (0.5 * n_unit + 0.5).clamp(0.02, 0.99)

    # ORM: ch0 = AO, ch1 = Roughness (glossy ~0.16 on gold medallion, matte ~0.76 on stone), ch2 = Metallic
    ao = ((1.0 - gold_mask) * trav_o.data[0] + gold_mask * 0.96).clamp(0.25, 1.0)
    rough = ((1.0 - gold_mask) * (0.55 + 0.35 * trav_o.data[1]) + gold_mask * 0.16).clamp(0.08, 0.95)
    metal = (gold_mask * 0.96).clamp(0.0, 1.0)
    orm = torch.stack([ao, rough, metal], dim=0).contiguous()

    return gfx.Texture2D(albedo), gfx.Texture2D(normal_rgb), gfx.Texture2D(orm)


def run_inverse_pbr_recovery(
    out_dir: Path,
    device: torch.device,
    tex_res: int = 64,
    render_res: int = 160,
    steps: int = 140,
) -> Path:
    """Part C: Jointly recover Albedo, TBN Normal, and Roughness/Metallic ORM maps via PBRPipeline .backward()."""
    print(
        f"[TorchGFX] Part C: Running .backward() Inverse-PBR Material Recovery "
        f"({tex_res}x{tex_res} maps, {steps} Adam steps @ {render_res}x{render_res} on '{device}')..."
    )
    torch.manual_seed(29)

    # Subdivided planar Roman medallion relief tile facing +Y with 1:1 [0, 1] UVs
    tile = gfx.Mesh.plane(width=2.4, depth=2.4, uv_scale=1.0, device=device)
    _ = gfx.compute_tangents(tile)

    gt_alb, gt_nrm, gt_orm = _build_ground_truth_medallion_maps(tex_res, device)
    gt_mat = gfx.PBRMaterial(
        albedo=(1.0, 1.0, 1.0),
        metallic=1.0,
        roughness=1.0,
        albedo_map=gt_alb,
        normal_map=gt_nrm,
        orm_map=gt_orm,
    )

    # Multi-view + full-tile specular sun grid sweeps the narrow GGX specular lobe across 100% of the medallion
    # (necessary to disambiguate metallic=1 gold + sky reflection from metallic=0 teal diffuse albedo!) + grazing
    # raking-light angles for crisp photometric-stereo TBN normal recovery.
    cameras = [
        gfx.Camera.create(eye=(0.0, 2.55, 0.95), target=(0.0, 0.0, 0.0), fov_deg=48.0, aspect=1.0, device=device),
        gfx.Camera.create(eye=(0.85, 2.35, -0.75), target=(0.0, 0.0, 0.0), fov_deg=48.0, aspect=1.0, device=device),
    ]
    sun_dirs = [
        (0.68, 0.62, 0.38),
        (-0.68, 0.62, 0.38),
        (0.25, 0.60, -0.76),
        (-0.30, 0.64, -0.70),
        (0.76, 0.55, -0.34),
        (0.05, 0.92, 0.38),
        (0.00, 0.88, -0.45),
        (0.00, 0.95, 0.00),
    ]
    novel_cam = gfx.Camera.create(
        eye=(-0.55, 2.30, 1.15), target=(0.0, 0.0, 0.0), fov_deg=48.0, aspect=1.0, device=device
    )
    novel_sun = (0.52, 0.68, 0.51)

    env = gfx.EnvironmentIBL.sunlit_sky(sun_dir=novel_sun, device=device)
    pbr_pipe = gfx.PBRPipeline(cull="back")
    tonemap = gfx.ACESTonemapPass(exposure=1.05, gamma=2.2)
    sun_col = (4.6, 4.1, 3.4)

    # Render ground-truth multi-light observations
    gt_obs: list[tuple[gfx.Camera, tuple[float, float, float], Tensor]] = []
    with torch.no_grad():
        for i, sdir in enumerate(sun_dirs):
            cam = cameras[i % len(cameras)]
            gb = pbr_pipe.render_scene(
                render_res, render_res, cam, [(tile, None, gt_mat)], env, sun_dir=sdir, sun_color=sun_col
            )
            gt_obs.append((cam, sdir, gb.color[..., :3].detach()))

        gt_novel_hdr = pbr_pipe.render_scene(
            render_res, render_res, novel_cam, [(tile, None, gt_mat)], env, sun_dir=novel_sun, sun_color=sun_col
        )
        gt_novel_srgb = tonemap(gt_novel_hdr.to_framebuffer())

    raw_alb = torch.nn.Parameter(torch.zeros((3, tex_res, tex_res), dtype=torch.float32, device=device))
    raw_nrm_xy = torch.nn.Parameter(torch.zeros((2, tex_res, tex_res), dtype=torch.float32, device=device))
    raw_rough_metal = torch.nn.Parameter(torch.zeros((2, tex_res, tex_res), dtype=torch.float32, device=device))
    fixed_ao = torch.full((1, tex_res, tex_res), 0.92, dtype=torch.float32, device=device)

    def _decode_maps() -> tuple[Tensor, Tensor, Tensor]:
        alb = torch.sigmoid(raw_alb) * 0.94 + 0.03
        nxy = torch.tanh(raw_nrm_xy) * 0.85
        nz = torch.ones((1, tex_res, tex_res), dtype=torch.float32, device=device)
        n_unit = gfx.normalize(torch.cat([nxy, nz], dim=0).permute(1, 2, 0)).permute(2, 0, 1).contiguous()
        nrm_rgb = 0.5 * n_unit + 0.5
        rm = torch.sigmoid(raw_rough_metal)
        rough = rm[0:1] * 0.88 + 0.07
        metal = rm[1:2]
        orm = torch.cat([fixed_ao, rough, metal], dim=0)
        return alb, nrm_rgb, orm

    base_lrs = [0.095, 0.08, 0.10]
    opt = torch.optim.Adam(
        [
            {"params": [raw_alb], "lr": base_lrs[0]},
            {"params": [raw_nrm_xy], "lr": base_lrs[1]},
            {"params": [raw_rough_metal], "lr": base_lrs[2]},
        ]
    )

    t0 = time.perf_counter()
    init_loss = 0.0
    final_loss = 0.0
    for step in range(steps):
        cosine = 0.5 * (1.0 + math.cos(math.pi * step / float(max(steps, 1))))
        for gi, blr in enumerate(base_lrs):
            opt.param_groups[gi]["lr"] = blr * (0.10 + 0.90 * cosine)

        opt.zero_grad()
        alb_t, nrm_t, orm_t = _decode_maps()
        pred_mat = gfx.PBRMaterial(
            albedo=(1.0, 1.0, 1.0),
            metallic=1.0,
            roughness=1.0,
            albedo_map=gfx.Texture2D(alb_t),
            normal_map=gfx.Texture2D(nrm_t),
            orm_map=gfx.Texture2D(orm_t),
        )

        # Full-batch evaluation across all 6 multi-azimuth / specular observations eliminates gradient jitter
        loss = torch.zeros((), dtype=torch.float32, device=device)
        for cam, sdir, targ_hdr in gt_obs:
            pred_gb = pbr_pipe.render_scene(
                render_res, render_res, cam, [(tile, None, pred_mat)], env, sun_dir=sdir, sun_color=sun_col
            )
            pred_hdr = pred_gb.color[..., :3]
            loss = loss + (
                0.75 * F.l1_loss(torch.log1p(pred_hdr.clamp(min=0.0)), torch.log1p(targ_hdr.clamp(min=0.0)))
                + 0.25 * F.mse_loss(torch.log1p(pred_hdr.clamp(min=0.0)), torch.log1p(targ_hdr.clamp(min=0.0)))
            ) / float(len(gt_obs))

        # Anisotropic Total-Variation smoothness regularizer (1.5e-3 * (|dI/dx| + |dI/dy|)) removes grazing speckles
        tv_alb = (alb_t[:, :, 1:] - alb_t[:, :, :-1]).abs().mean() + (alb_t[:, 1:, :] - alb_t[:, :-1, :]).abs().mean()
        tv_nrm = (nrm_t[:, :, 1:] - nrm_t[:, :, :-1]).abs().mean() + (nrm_t[:, 1:, :] - nrm_t[:, :-1, :]).abs().mean()
        tv_orm = (orm_t[1:, :, 1:] - orm_t[1:, :, :-1]).abs().mean() + (orm_t[1:, 1:, :] - orm_t[1:, :-1, :]).abs().mean()
        total_loss = loss + 1.5e-3 * (tv_alb + tv_nrm + tv_orm)
        total_loss.backward()
        opt.step()

        if step == 0:
            init_loss = float(loss.item())
        final_loss = float(loss.item())
        if step % 30 == 0 or step == steps - 1:
            print(f"  step {step:3d}/{steps} | photometric_loss={final_loss:.5f}")

    gfx.synchronize(device)
    elapsed = time.perf_counter() - t0

    with torch.no_grad():
        rec_alb, rec_nrm, rec_orm = _decode_maps()
        rec_mat = gfx.PBRMaterial(
            albedo=(1.0, 1.0, 1.0),
            metallic=1.0,
            roughness=1.0,
            albedo_map=gfx.Texture2D(rec_alb),
            normal_map=gfx.Texture2D(rec_nrm),
            orm_map=gfx.Texture2D(rec_orm),
        )
        rec_novel_hdr = pbr_pipe.render_scene(
            render_res, render_res, novel_cam, [(tile, None, rec_mat)], env, sun_dir=novel_sun, sun_color=sun_col
        )
        rec_novel_srgb = tonemap(rec_novel_hdr.to_framebuffer())
        novel_mse = float(F.mse_loss(rec_novel_srgb.color[..., :3], gt_novel_srgb.color[..., :3]).item())
        novel_psnr = -10.0 * math.log10(max(novel_mse, 1e-10))

    # Assemble 2-row x 4-column visual comparison grid (160x160 upscaled panels)
    panel_px = 160

    def _chw_to_rgba_panel(chw: Tensor, srgb_encode: bool = False) -> np.ndarray:
        up = F.interpolate(chw.unsqueeze(0), size=(panel_px, panel_px), mode="bilinear", align_corners=False).squeeze(0)
        hwc = up.permute(1, 2, 0).clamp(0.0, 1.0)
        if srgb_encode:
            hwc = hwc.clamp(min=1e-8).pow(1.0 / 2.2)
        rgba = torch.cat([hwc, torch.ones_like(hwc[..., :1])], dim=-1)
        return (rgba.detach().cpu() * 255.0 + 0.5).to(torch.uint8).numpy()

    def _fb_to_rgba_panel(fb: gfx.Framebuffer) -> np.ndarray:
        chw = fb.color[..., :3].permute(2, 0, 1)
        return _chw_to_rgba_panel(chw, srgb_encode=False)

    def _orm_vis_chw(orm_3hw: Tensor) -> Tensor:
        # Visualize Roughness in Green, Metallic in Blue, and (1 - Roughness)*0.35 + Metallic*0.85 in Red/Gold
        r_ch = 0.20 * orm_3hw[0] + 0.75 * orm_3hw[2]
        g_ch = orm_3hw[1]
        b_ch = orm_3hw[2]
        return torch.stack([r_ch, g_ch, b_ch], dim=0)

    top_row = [
        (f"Recovered Render ({novel_psnr:.1f} dB)", _fb_to_rgba_panel(rec_novel_srgb)),
        ("Recovered Albedo Map", _chw_to_rgba_panel(rec_alb, srgb_encode=True)),
        ("Recovered TBN Normal", _chw_to_rgba_panel(rec_nrm, srgb_encode=False)),
        ("Recovered Rough(G)/Metal(B)", _chw_to_rgba_panel(_orm_vis_chw(rec_orm), srgb_encode=False)),
    ]
    bot_row = [
        ("Ground-Truth Novel View", _fb_to_rgba_panel(gt_novel_srgb)),
        ("Ground-Truth Albedo Map", _chw_to_rgba_panel(gt_alb.data, srgb_encode=True)),
        ("Ground-Truth TBN Normal", _chw_to_rgba_panel(gt_nrm.data, srgb_encode=False)),
        ("Ground-Truth Rough(G)/Metal(B)", _chw_to_rgba_panel(_orm_vis_chw(gt_orm.data), srgb_encode=False)),
    ]

    pad = 6
    hdr_h = 28
    cols = 4
    total_w = cols * panel_px + (cols + 1) * pad
    total_h = 2 * (panel_px + hdr_h) + 3 * pad
    canvas = Image.new("RGBA", (total_w, total_h), (14, 17, 26, 255))
    draw = ImageDraw.Draw(canvas)

    for r_idx, row in enumerate([top_row, bot_row]):
        y_hdr = pad + r_idx * (panel_px + hdr_h + pad)
        y_img = y_hdr + hdr_h
        for c_idx, (label, arr) in enumerate(row):
            x0 = pad + c_idx * (panel_px + pad)
            canvas.paste(Image.fromarray(arr, mode="RGBA"), (x0, y_img))
            draw.rectangle([x0 - 1, y_img - 1, x0 + panel_px, y_img + panel_px], outline=(70, 84, 120, 255), width=1)
            draw.text((x0 + 6, y_hdr + 6), label, fill=(232, 238, 250, 255))

    out_path = out_dir / "sponza_inverse_pbr.png"
    canvas.save(out_path)
    print(
        f"[TorchGFX] Saved Inverse-PBR recovery grid -> {out_path} "
        f"(loss {init_loss:.4f} -> {final_loss:.4f}, novel-view PSNR={novel_psnr:.1f} dB in {elapsed:.2f}s)"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render 25k-triangle Sponza Roman Atrium (Real-Time PBR+GI, 256-SPP BVH Path Tracer, Inverse PBR)."
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=420)
    parser.add_argument("--spp", type=int, default=256)
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--inv-steps", type=int, default=120)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-taa", action="store_true", help="Disable Halton-jittered TAAPass in Part A.")
    parser.add_argument("--no-torches", action="store_true", help="Disable the 12 colonnade PointLight torches.")
    parser.add_argument(
        "--fixed-shadows", action="store_true", help="Use the fixed hand-tuned sun frustum instead of fit_to_camera."
    )
    parser.add_argument(
        "--taa-converge", type=int, default=8, help="Jittered TAA frames accumulated before saving the hero still."
    )
    args = parser.parse_args()

    device = gfx.default_device(args.device)
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[TorchGFX] Building 25,160-triangle SponzaAtriumGraph on device='{device}' "
        f"({args.width}x{args.height})..."
    )
    t_init0 = time.perf_counter()
    graph = SponzaAtriumGraph(
        device=device,
        shadow_res=1024,
        tex_size=512,
        torches=not args.no_torches,
        taa=not args.no_taa,
        shadow_fit="fixed" if args.fixed_shadows else "camera",
    )
    gfx.synchronize(device)
    init_ms = (time.perf_counter() - t_init0) * 1000.0
    print(
        f"[TorchGFX] SponzaAtriumGraph ready ({graph.atrium.total_triangles:,} tris + "
        f"{graph.torch_flame_mesh.num_faces:,} torch-flame tris, {len(graph.torch_positions)} torch PointLights, "
        f"TAA={'ON' if graph.taa_enabled else 'OFF'}, shadows={graph.shadow_fit}; "
        f"IBL + 512x512 PBR textures + tangents built in {init_ms:.1f} ms)"
    )

    hero_t = 0.0
    hero_cam = graph.atrium.get_camera("hero_view", aspect=args.width / float(args.height), device=device)

    # -------------------------------------------------------------------------
    # Part A: Real-Time Deferred PBR (sun + torches) + IBL + GTAO + SSR + God-Rays + TAA + FXAA
    # -------------------------------------------------------------------------
    _ = graph.render_realtime(args.width, args.height, anim_t=hero_t, camera=hero_cam)
    gfx.synchronize(device)

    bench_n = 24
    t_rt0 = time.perf_counter()
    for i in range(bench_n):
        rt_fb = graph.render_realtime(args.width, args.height, anim_t=i * 0.04, camera=hero_cam)
    gfx.synchronize(device)
    rt_ms = ((time.perf_counter() - t_rt0) / bench_n) * 1000.0

    # Hero still: accumulate `--taa-converge` Halton-jittered frames at a frozen pose so TAA resolves sub-pixel
    # edges and temporally averages the rotating GTAO/SSR/fog sampling lattices.
    graph.reset_taa()
    n_hero = max(1, args.taa_converge if graph.taa_enabled else 1)
    for _ in range(n_hero):
        rt_hero_fb = graph.render_realtime(args.width, args.height, anim_t=hero_t, camera=hero_cam)
    gfx.synchronize(device)
    rt_hero_path = out_dir / "sponza_realtime_hero.png"
    rt_hero_fb.save(rt_hero_path)
    print(
        f"[TorchGFX] Saved Real-Time PBR+GI hero ({n_hero} TAA frames) -> {rt_hero_path} "
        f"({rt_ms:.2f} ms/frame = {1000.0 / rt_ms:.1f} FPS @ {args.width}x{args.height} on {device})"
    )

    # Record smooth 60fps real-time atrium camera dolly + centerpiece rotation MP4
    mp4_path = out_dir / "sponza_realtime.mp4"
    graph.reset_taa()
    t_vid0 = time.perf_counter()
    with gfx.VideoRecorder(mp4_path, args.width, args.height, fps=args.fps) as rec:
        for fi in range(args.frames):
            u = fi / float(max(args.frames - 1, 1))
            anim_t = u * (2.0 * math.pi)
            # Gentle cinematic dolly arc across the sunlit Roman nave toward the golden sculpture & crystal orb
            eye = (
                1.22 * math.cos(u * 0.85) - 0.15 * math.sin(u * 0.85),
                1.82 + 0.14 * math.sin(u * math.pi),
                4.45 - 1.35 * u,
            )
            target = (-0.12 + 0.18 * u, 1.50 - 0.06 * u, -0.85)
            cam_f = gfx.Camera.create(
                eye=eye,
                target=target,
                fov_deg=52.0,
                aspect=args.width / float(args.height),
                near=0.12,
                far=40.0,
                device=device,
            )
            fb_f = graph.render_realtime(args.width, args.height, anim_t=anim_t, camera=cam_f)
            rec.write_frame(fb_f)
    gfx.synchronize(device)
    vid_s = time.perf_counter() - t_vid0
    print(f"[TorchGFX] Encoded {args.frames}-frame 60fps real-time atrium video -> {mp4_path} ({vid_s:.2f}s)")

    # -------------------------------------------------------------------------
    # Part B: 256-SPP Progressive Multi-Bounce SAH BVH Path Tracer + Comparison Strip
    # -------------------------------------------------------------------------
    print(
        f"[TorchGFX] Part B: Rendering {args.spp}-SPP Multi-Bounce BVH Path-Traced GI + Dielectric Glass "
        f"({args.width}x{args.height} on '{device}')..."
    )
    t_bvh0 = time.perf_counter()
    bvh, _ = graph.ensure_bvh(hero_t)
    gfx.synchronize(device)
    bvh_ms = (time.perf_counter() - t_bvh0) * 1000.0

    # Warm-up 1 SPP & time interactive 1-SPP/frame rate, then accumulate cleanly to args.spp
    _ = graph.render_pathtraced(args.width, args.height, anim_t=hero_t, camera=hero_cam, spp=1, reset=True)
    gfx.synchronize(device)

    t_pt1 = time.perf_counter()
    for _ in range(8):
        _ = graph.render_pathtraced(args.width, args.height, anim_t=hero_t, camera=hero_cam, spp=1, reset=False)
    gfx.synchronize(device)
    pt_1spp_ms = ((time.perf_counter() - t_pt1) / 8.0) * 1000.0

    t_pt_hero = time.perf_counter()
    pt_hero_fb = graph.render_pathtraced(
        args.width,
        args.height,
        anim_t=hero_t,
        camera=hero_cam,
        spp=args.spp,
        reset=True,
        denoise=True,
    )
    gfx.synchronize(device)
    pt_hero_s = time.perf_counter() - t_pt_hero

    pt_hero_path = out_dir / "sponza_pathtraced_hero.png"
    pt_hero_fb.save(pt_hero_path)
    print(
        f"[TorchGFX] Saved {graph.pt_pipe.sample_count}-SPP BVH Path-Traced hero -> {pt_hero_path} "
        f"(BVH={bvh_ms:.1f} ms, 1-SPP live={pt_1spp_ms:.2f} ms / {1000.0 / pt_1spp_ms:.1f} FPS, "
        f"{args.spp}-SPP total={pt_hero_s:.2f}s, nodes={bvh.nodes_f4.shape[0] // 2:,})"
    )

    comp_img = _compose_side_by_side_comparison(
        rt_rgba=rt_hero_fb.to_uint8().numpy(),
        pt_rgba=pt_hero_fb.to_uint8().numpy(),
        rt_label=f"Real-Time PBR + 12 Torches + SSR + GTAO + God-Rays + TAA ({rt_ms:.1f} ms | {1000.0 / rt_ms:.0f} FPS)",
        pt_label=f"{args.spp}-SPP Multi-Bounce TLAS/BLAS BVH Path Tracer (MIS sun/sky + GI Bleed + Snell Glass)",
    )
    comp_path = out_dir / "sponza_comparison.png"
    comp_img.save(comp_path)
    print(f"[TorchGFX] Saved Real-Time vs Path-Traced comparison strip -> {comp_path}")

    # -------------------------------------------------------------------------
    # Part C: .backward() Differentiable Inverse-PBR Material Recovery
    # -------------------------------------------------------------------------
    run_inverse_pbr_recovery(out_dir=out_dir, device=device, steps=args.inv_steps)


if __name__ == "__main__":
    main()
