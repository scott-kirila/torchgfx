"""Showcase 01: Hybrid RenderGraph combining SDF Raymarching + Tile Rasterization + Conv2d Bloom.

Both `RayPipeline` and `RasterPipeline` share the exact same [0, 1] NDC depth attachment in
`Framebuffer`, so rasterized triangle meshes orbit smoothly in front of and behind raymarched
CSG metaballs with subpixel-accurate mutual occlusion.
"""

from __future__ import annotations

from functools import lru_cache
import argparse
import math
from pathlib import Path
import time
from typing import Any
import torch
from torch import Tensor

import torchgfx as gfx
from torchgfx.metal_kernels import colorize_linear_depth


_MSL_METABALL_SCENE_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

inline float3 load_vec3_mb(device const float* buf, long idx) {
    long base = idx * 3;
    return float3(buf[base + 0], buf[base + 1], buf[base + 2]);
}

inline float sd_metaball_scene(
    float3 p,
    float twist_s,
    float3 orb0,
    float3 orb1,
    float3 orb2
) {
    float ang = p.y * twist_s;
    float c = cos(ang);
    float s = sin(ang);
    float3 pt = float3(c * p.x - s * p.z, p.y, s * p.x + c * p.z);

    float3 q = fabs(pt) - float3(0.44f, 0.56f, 0.44f);
    float outside = length(max(q, float3(0.0f)));
    float inside = min(max(q.x, max(q.y, q.z)), 0.0f);
    float core = (outside + inside) - 0.08f;

    const float k = 0.28f;
    const float inv_k = 1.0f / 0.28f;

    float d0 = length(p - orb0) - 0.30f;
    float h0 = clamp(0.5f + 0.5f * (d0 - core) * inv_k, 0.0f, 1.0f);
    core = d0 * (1.0f - h0) + core * h0 - k * h0 * (1.0f - h0);

    float d1 = length(p - orb1) - 0.30f;
    float h1 = clamp(0.5f + 0.5f * (d1 - core) * inv_k, 0.0f, 1.0f);
    core = d1 * (1.0f - h1) + core * h1 - k * h1 * (1.0f - h1);

    float d2 = length(p - orb2) - 0.30f;
    float h2 = clamp(0.5f + 0.5f * (d2 - core) * inv_k, 0.0f, 1.0f);
    core = d2 * (1.0f - h2) + core * h2 - k * h2 * (1.0f - h2);

    return min(core, p.y + 1.25f);
}

kernel void render_hybrid_metaballs_msl(
    device const float4*      in_color    [[buffer(0)]],
    device const float*       init_depth  [[buffer(1)]],
    device const float*       cam_eye_buf [[buffer(2)]],
    device const float4*      view_mat    [[buffer(3)]],
    device const float4*      vp_mat      [[buffer(4)]],
    device const float*       orb_buf     [[buffer(5)]],
    device const float*       ldir_buf    [[buffer(6)]],
    device const float*       palette_buf [[buffer(7)]],
    device float4*            out_color   [[buffer(8)]],
    device float*             out_depth   [[buffer(9)]],
    constant const long*      pi          [[buffer(10)]],
    constant const float*     pf          [[buffer(11)]],
    uint2                     gid         [[thread_position_in_grid]]
) {
    int width  = int(pi[0]);
    int height = int(pi[1]);
    int px_i = int(gid.x);
    int py_i = int(gid.y);
    if (px_i >= width || py_i >= height) {
        return;
    }
    int pix = py_i * width + px_i;

    float u = (float(px_i) + 0.5f) / float(width);
    float v = (float(py_i) + 0.5f) / float(height);
    float x_ndc = u * 2.0f - 1.0f;
    float y_ndc = 1.0f - v * 2.0f;

    float3 dv = float3(x_ndc * pf[0] * pf[1], y_ndc * pf[1], -1.0f);
    dv /= max(length(dv), 1e-8f);

    float3 cam_right = view_mat[0].xyz;
    float3 cam_up    = view_mat[1].xyz;
    float3 cam_back  = view_mat[2].xyz;
    float3 rd_raw = dv.x * cam_right + dv.y * cam_up + dv.z * cam_back;
    float3 rd = rd_raw / max(length(rd_raw), 1e-8f);
    float3 ro = float3(cam_eye_buf[0], cam_eye_buf[1], cam_eye_buf[2]);

    float3 horizon   = load_vec3_mb(palette_buf, 0);
    float3 zenith    = load_vec3_mb(palette_buf, 1);
    float3 sun_col   = load_vec3_mb(palette_buf, 2);
    float3 light_dir = float3(ldir_buf[0], ldir_buf[1], ldir_buf[2]);
    light_dir /= max(length(light_dir), 1e-8f);

    float init_d = init_depth[pix];
    float4 base_col;
    if (init_d >= 1.0f - 1e-6f) {
        float up_t = clamp(rd.y * 0.5f + 0.5f, 0.0f, 1.0f);
        float w_sky = pow(up_t, 0.7f);
        float3 sky = zenith * w_sky + horizon * (1.0f - w_sky);
        float sun_dot = max(dot(rd, light_dir), 0.0f);
        sky += sun_col * (pow(sun_dot, 32.0f) * 0.6f);
        base_col = float4(sky, 1.0f);
    } else {
        base_col = in_color[pix];
    }

    float3 orb0 = load_vec3_mb(orb_buf, 0);
    float3 orb1 = load_vec3_mb(orb_buf, 1);
    float3 orb2 = load_vec3_mb(orb_buf, 2);
    int max_steps = int(pi[2]);
    float t = pf[2];
    float max_dist = pf[3];
    float hit_eps = pf[4];
    float anim_t = pf[5];
    float twist_s = pf[6];

    bool hit = false;
    for (int step = 0; step < max_steps; ++step) {
        float d = sd_metaball_scene(ro + t * rd, twist_s, orb0, orb1, orb2);
        if (d < hit_eps) {
            hit = true;
            break;
        }
        t += d;
        if (t > max_dist) {
            break;
        }
    }

    if (!hit && rd.y < -1e-5f) {
        float tf = (-1.25f - ro.y) / rd.y;
        if (tf >= pf[2] && tf <= max_dist) {
            hit = true;
            t = tf;
        }
    }

    if (!hit) {
        out_color[pix] = base_col;
        if (pi[4] != 0) {
            out_depth[pix] = init_d;
        }
        return;
    }

    float3 hit_pos = ro + t * rd;
    float4 hp4 = float4(hit_pos, 1.0f);
    float clip_z = dot(hp4, vp_mat[2]);
    float clip_w = max(dot(hp4, vp_mat[3]), 1e-7f);
    float hit_ndc_d = clamp(clip_z / clip_w, 0.0f, 1.0f);

    if (pi[3] != 0 && !(hit_ndc_d <= init_d)) {
        out_color[pix] = base_col;
        if (pi[4] != 0) {
            out_depth[pix] = init_d;
        }
        return;
    }

    const float eps = 1e-3f;
    float3 k0 = float3( 1.0f, -1.0f, -1.0f);
    float3 k1 = float3(-1.0f, -1.0f,  1.0f);
    float3 k2 = float3(-1.0f,  1.0f, -1.0f);
    float3 k3 = float3( 1.0f,  1.0f,  1.0f);
    float3 grad = k0 * sd_metaball_scene(hit_pos + eps * k0, twist_s, orb0, orb1, orb2)
                + k1 * sd_metaball_scene(hit_pos + eps * k1, twist_s, orb0, orb1, orb2)
                + k2 * sd_metaball_scene(hit_pos + eps * k2, twist_s, orb0, orb1, orb2)
                + k3 * sd_metaball_scene(hit_pos + eps * k3, twist_s, orb0, orb1, orb2);
    float3 n = grad / max(length(grad), 1e-8f);
    float3 v_dir = -rd;

    bool is_floor = (hit_pos.y < -1.22f);
    float3 floor_a   = load_vec3_mb(palette_buf, 3);
    float3 floor_b   = load_vec3_mb(palette_buf, 4);
    float3 sculp_a   = load_vec3_mb(palette_buf, 5);
    float3 sculp_b   = load_vec3_mb(palette_buf, 6);
    float3 light_rgb = load_vec3_mb(palette_buf, 7);
    float3 rim_rgb   = load_vec3_mb(palette_buf, 8);

    float3 albedo;
    if (is_floor) {
        int chk = (int(floor(hit_pos.x * 1.5f)) + int(floor(hit_pos.z * 1.5f))) & 1;
        albedo = (chk == 0) ? floor_a : floor_b;
    } else {
        float hue_t = clamp(0.5f + 0.5f * sin(hit_pos.y * 3.0f + anim_t * 2.0f), 0.0f, 1.0f);
        albedo = hue_t * sculp_a + (1.0f - hue_t) * sculp_b;
    }

    float shadow = 1.0f;
    float st = 0.03f;
    float3 s_ro = hit_pos + n * 0.02f;
    for (int si = 0; si < 14; ++si) {
        float sh = sd_metaball_scene(s_ro + st * light_dir, twist_s, orb0, orb1, orb2);
        shadow = min(shadow, clamp(12.0f * sh / max(st, 1e-4f), 0.0f, 1.0f));
        st = min(st + clamp(sh, 0.02f, 0.45f), 8.0f);
    }
    shadow = clamp(shadow, 0.0f, 1.0f);

    float occ = 0.0f;
    float weight = 1.0f;
    for (int ai = 0; ai < 4; ++ai) {
        float ah = 0.02f + 0.11f * float(ai) / 3.0f;
        float ad = sd_metaball_scene(hit_pos + ah * n, twist_s, orb0, orb1, orb2);
        occ += max(ah - ad, 0.0f) * weight;
        weight *= 0.72f;
    }
    float ao = clamp(1.0f - 2.5f * occ, 0.0f, 1.0f);

    float ndotl = max(dot(n, light_dir), 0.0f);
    float3 hv_raw = light_dir + v_dir;
    float3 half_v = hv_raw / max(length(hv_raw), 1e-8f);
    float ndoth = max(dot(n, half_v), 0.0f);
    float spec_pow = is_floor ? 24.0f : 72.0f;
    float spec_str = is_floor ? 0.25f : 0.95f;
    float spec = pow(ndoth, spec_pow) * spec_str * shadow;

    float3 ambient = albedo * (0.22f * ao);
    float3 diffuse = albedo * light_rgb * (ndotl * shadow);
    float omv = 1.0f - clamp(dot(n, v_dir), 0.0f, 1.0f);
    float fresnel = (omv * omv * omv) * 0.30f;
    float3 rim = is_floor ? float3(0.0f) : (rim_rgb * fresnel);

    float dist = length(hit_pos - ro);
    float fog = clamp(1.0f - exp(-0.018f * pow(dist, 1.5f)), 0.0f, 0.85f);
    float3 hdr = (ambient + diffuse + float3(spec) + rim) * (1.0f - fog) + horizon * fog;

    out_color[pix] = float4(hdr, 1.0f);
    if (pi[4] != 0) {
        out_depth[pix] = hit_ndc_d;
    }
}
"""


@lru_cache(maxsize=1)
def _get_metaball_metal_lib() -> Any:
    return torch.mps.compile_shader(_MSL_METABALL_SCENE_SOURCE)


def render_hybrid_metaballs_metal(
    fb: gfx.Framebuffer,
    camera: gfx.Camera,
    palette_buf: Tensor,
    orb_centers: Tensor,
    light_dir_t: Tensor,
    anim_t: float,
    twist_s: float,
    max_steps: int,
    max_dist: float,
    hit_eps: float,
    depth_test: bool,
    depth_write: bool,
) -> gfx.Framebuffer:
    """Showcase-local single-dispatch MSL SDF raymarcher for `HybridMetaballRayShader` on MPS."""
    dev = fb.device
    height, width = fb.height, fb.width
    lib = _get_metaball_metal_lib()

    def _f32(t: Tensor) -> Tensor:
        d = t.detach()
        if d.dtype != torch.float32:
            d = d.to(torch.float32)
        return d if d.is_contiguous() else d.contiguous()

    out_color = torch.empty((height, width, 4), dtype=torch.float32, device=dev)
    if depth_write:
        out_depth = torch.empty((height, width), dtype=torch.float32, device=dev)
        depth_buf = out_depth
    else:
        out_depth = None
        depth_buf = torch.empty((1,), dtype=torch.float32, device=dev)

    fov_f = float(camera.fov_y.detach().item()) if isinstance(camera.fov_y, Tensor) else float(camera.fov_y)
    pi_list = [width, height, int(max_steps), 1 if depth_test else 0, 1 if depth_write else 0]
    pf_list = [
        float(camera.aspect),
        math.tan(fov_f * 0.5),
        float(camera.near),
        float(max_dist),
        float(hit_eps),
        float(anim_t),
        float(twist_s),
    ]
    num_tx = (width + 15) // 16
    num_ty = (height + 15) // 16
    lib.render_hybrid_metaballs_msl(
        _f32(fb.color),
        _f32(fb.depth),
        _f32(camera.eye),
        _f32(camera.view),
        _f32(camera.vp),
        _f32(orb_centers),
        _f32(light_dir_t),
        _f32(palette_buf),
        out_color,
        depth_buf,
        pi_list,
        pf_list,
        threads=(num_tx * 16, num_ty * 16),
        group_size=(16, 16),
    )
    new_depth = out_depth if (depth_write and out_depth is not None) else fb.depth
    return gfx.Framebuffer(color=out_color, depth=new_depth, vis_tri_id=fb.vis_tri_id)


class HybridMetaballRayShader(gfx.RayShader):
    """Animated CSG smooth-union metaballs + SDF ground plane with soft shadows & AO."""

    analytical_floor_y: float | None = -1.25

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.register_buffer("horizon", torch.tensor([0.11, 0.14, 0.24], device=device))
        self.register_buffer("zenith", torch.tensor([0.02, 0.03, 0.07], device=device))
        self.register_buffer("sun_col", torch.tensor([1.20, 0.85, 0.55], device=device))
        self.register_buffer("floor_a", torch.tensor([0.22, 0.25, 0.32], device=device))
        self.register_buffer("floor_b", torch.tensor([0.08, 0.09, 0.13], device=device))
        self.register_buffer("sculp_a", torch.tensor([1.05, 0.42, 0.18], device=device))
        self.register_buffer("sculp_b", torch.tensor([0.25, 0.78, 0.95], device=device))
        self.register_buffer("light_rgb", torch.tensor([1.35, 1.28, 1.18], device=device))
        self.register_buffer("rim_rgb", torch.tensor([0.35, 0.65, 1.10], device=device))
        self._palette_cache: tuple[tuple[Any, ...], Tensor] | None = None

    def _get_palette_buffer(self, dev: torch.device) -> Tensor:
        bufs = (
            self.horizon,
            self.zenith,
            self.sun_col,
            self.floor_a,
            self.floor_b,
            self.sculp_a,
            self.sculp_b,
            self.light_rgb,
            self.rim_rgb,
        )
        key = (dev.type, dev.index or 0, *(b._version for b in bufs), *(b.data_ptr() for b in bufs))
        cached = self._palette_cache
        if cached is not None and cached[0] == key and cached[1].device == dev:
            return cached[1]
        pal = torch.stack([b.to(device=dev, dtype=torch.float32) for b in bufs], dim=0).contiguous()
        self._palette_cache = (key, pal)
        return pal

    def render_metal(
        self,
        fb: gfx.Framebuffer,
        camera: gfx.Camera,
        max_steps: int,
        max_dist: float,
        hit_eps: float,
        depth_test: bool,
        depth_write: bool,
        **uniforms,
    ) -> gfx.Framebuffer:
        """Single-dispatch JIT Metal raymarching fast path invoked by `RayPipeline` on MPS."""
        return render_hybrid_metaballs_metal(
            fb=fb,
            camera=camera,
            palette_buf=self._get_palette_buffer(fb.device),
            orb_centers=uniforms["orb_centers"],
            light_dir_t=uniforms["light_dir_t"],
            anim_t=float(uniforms.get("time", 0.0)),
            twist_s=float(uniforms["twist_s"]),
            max_steps=max_steps,
            max_dist=max_dist,
            hit_eps=hit_eps,
            depth_test=depth_test,
            depth_write=depth_write,
        )

    @staticmethod
    def compute_orb_centers(anim_t: float, device: torch.device) -> Tensor:
        """Precompute the (3, 3) metaball centers once per frame (zero CPU->GPU allocs inside march loop)."""
        centers = []
        for i in range(3):
            phase = anim_t * 1.6 + i * (2.0 * math.pi / 3.0)
            centers.append([0.72 * math.cos(phase), 0.34 * math.sin(phase * 1.3 + i), 0.72 * math.sin(phase)])
        return torch.tensor(centers, dtype=torch.float32, device=device)

    def sdf_sculpture(self, p: Tensor, twist_strength: float, orb_centers: Tensor) -> Tensor:
        p_twist = gfx.op_twist_y(p, strength=twist_strength)
        core = gfx.sd_box(p_twist, (0.44, 0.56, 0.44)) - 0.08

        # Batched distance to all 3 orbiting metaballs without inner-loop allocations
        diffs = p.unsqueeze(-2) - orb_centers  # (..., 3, 3)
        dists = torch.linalg.vector_norm(diffs, dim=-1) - 0.30  # (..., 3)
        core = gfx.op_smooth_union(core, dists[..., 0], k=0.28)
        core = gfx.op_smooth_union(core, dists[..., 1], k=0.28)
        core = gfx.op_smooth_union(core, dists[..., 2], k=0.28)
        return core

    def sdf(self, p: Tensor, **uniforms) -> Tensor:
        twist_s = float(uniforms["twist_s"])
        orb_centers: Tensor = uniforms["orb_centers"]
        d_sculp = self.sdf_sculpture(p, twist_s, orb_centers)
        d_floor = p[..., 1] + 1.25
        return gfx.op_union(d_sculp, d_floor)

    def shade_miss(self, ray_origins: Tensor, ray_dirs: Tensor, screen_uv: Tensor, **uniforms) -> Tensor:
        up_t = (ray_dirs[..., 1:2] * 0.5 + 0.5).clamp(0.0, 1.0)
        w = up_t ** 0.7
        sky = self.zenith * w + self.horizon * (1.0 - w)

        light_dir: Tensor = uniforms["light_dir_t"]
        sun_dot = (ray_dirs * light_dir).sum(dim=-1, keepdim=True).clamp(min=0.0)
        sky = sky + self.sun_col * (sun_dot ** 32.0) * 0.6
        return torch.cat([sky, torch.ones_like(sky[..., :1])], dim=-1)

    def shade_hits(self, hits: gfx.RayHitBatch, **uniforms) -> Tensor:
        anim_t = float(uniforms.get("time", 0.0))
        twist_s = float(uniforms["twist_s"])
        orb_centers: Tensor = uniforms["orb_centers"]
        light_dir: Tensor = uniforms["light_dir_t"]

        p = hits.hit_pos
        n = hits.hit_normals
        v = -hits.hit_dirs

        is_floor = (p[:, 1] < -1.22).unsqueeze(-1)

        checker = ((torch.floor(p[:, 0] * 1.5) + torch.floor(p[:, 2] * 1.5)) % 2 == 0).to(torch.float32).unsqueeze(-1)
        floor_col = checker * self.floor_a + (1.0 - checker) * self.floor_b

        hue_t = (0.5 + 0.5 * torch.sin(p[:, 1:2] * 3.0 + anim_t * 2.0)).clamp(0.0, 1.0)
        sculp_col = hue_t * self.sculp_a + (1.0 - hue_t) * self.sculp_b
        albedo = torch.where(is_floor, floor_col, sculp_col)

        sdf_fn = lambda q: self.sdf(q, twist_s=twist_s, orb_centers=orb_centers)
        shadow = gfx.calc_soft_shadow(sdf_fn, p + n * 0.02, light_dir, sharpness=12.0, steps=14).unsqueeze(-1)
        ao = gfx.calc_ao(sdf_fn, p, n, steps=4).unsqueeze(-1)

        ndotl = (n * light_dir).sum(dim=-1, keepdim=True).clamp(min=0.0)
        half_v = gfx.normalize(light_dir + v)
        ndoth = (n * half_v).sum(dim=-1, keepdim=True).clamp(min=0.0)
        spec_pow = torch.where(is_floor, torch.full_like(ndoth, 24.0), torch.full_like(ndoth, 72.0))
        spec_str = torch.where(is_floor, torch.full_like(ndoth, 0.25), torch.full_like(ndoth, 0.95))
        spec = (ndoth ** spec_pow) * spec_str * shadow

        ambient = albedo * (0.22 * ao)
        diffuse = albedo * self.light_rgb * ndotl * shadow
        fresnel = ((1.0 - (n * v).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)) ** 3.0) * 0.30
        rim = self.rim_rgb * fresnel * (~is_floor).to(torch.float32)

        dist = torch.linalg.vector_norm(p - uniforms["camera"].eye, dim=-1, keepdim=True)
        fog = (1.0 - torch.exp(-0.018 * (dist ** 1.5))).clamp(0.0, 0.85)

        hdr = (ambient + diffuse + spec + rim) * (1.0 - fog) + self.horizon * fog
        return torch.cat([hdr, torch.ones_like(hdr[:, :1])], dim=-1)


class HybridSceneGraph(gfx.RenderGraph):
    """Complete multi-pass RenderGraph: RayPipeline -> RasterPipeline -> PostPipeline."""

    analytical_floor_y: float | None = -1.25

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.torus_mesh = gfx.Mesh.torus(major_r=1.45, minor_r=0.22, major_segments=56, minor_segments=28, device=device)
        self.cube_mesh = gfx.Mesh.cube(size=0.38, device=device)
        self.uv_tex = gfx.Texture2D.uv_grid(256, 256, cells=8, device=device)
        self.checker_tex = gfx.Texture2D.checkerboard(
            128, 128, tiles=4, color_a=(0.95, 0.96, 1.0), color_b=(0.20, 0.25, 0.35), device=device
        )

        self.ray_shader = HybridMetaballRayShader(device=device)
        self.light_dir_t = gfx.normalize(torch.tensor([0.55, 0.78, 0.45], dtype=torch.float32, device=device))

        self.add_pass("ray_sdf", gfx.RayPipeline(shader=self.ray_shader, max_steps=144, max_dist=26.0))
        self.add_pass("raster_mesh", gfx.RasterPipeline(shader=gfx.BlinnPhongShader(shininess=56.0), cull="back", mode="hard"))
        self.add_pass(
            "post",
            gfx.PostPipeline([
                gfx.BloomPass(threshold=0.92, intensity=0.45, levels=3),
                gfx.ACESTonemapPass(exposure=1.05, gamma=2.2),
                gfx.VignettePass(strength=0.22),
            ]),
        )

    def render_frame(
        self,
        width: int,
        height: int,
        anim_t: float,
        camera: gfx.Camera | None = None,
        mode: str = "hybrid",
    ) -> gfx.Framebuffer:
        dev = self.device
        if camera is None:
            cam_angle = anim_t * 0.35
            camera = gfx.Camera.create(
                eye=(3.8 * math.sin(cam_angle), 1.45 + 0.25 * math.sin(anim_t * 0.7), 3.8 * math.cos(cam_angle)),
                target=(0.0, -0.05, 0.0),
                fov_deg=48.0,
                aspect=width / float(height),
                device=dev,
            )

        light_dir = self.light_dir_t
        fb = gfx.Framebuffer.create(width, height, clear_color=(0.04, 0.05, 0.10, 1.0), device=dev)

        # Pass 1: SDF Raymarching (writes HDR color + [0, 1] NDC depth)
        if mode in ("hybrid", "ray_only", "depth"):
            orb_centers = HybridMetaballRayShader.compute_orb_centers(anim_t, dev)
            twist_s = 0.9 * math.sin(anim_t * 1.2)
            fb = self.passes["ray_sdf"](
                fb,
                camera=camera,
                time=anim_t,
                twist_s=twist_s,
                orb_centers=orb_centers,
                light_dir_t=light_dir,
            )

        # Pass 2: Tile-Binned Triangle Rasterization (depth-tested against Pass 1!)
        if mode in ("hybrid", "raster_only", "depth"):
            torus_model = (
                gfx.rotate_axis_angle((0.0, 1.0, 0.0), anim_t * 0.9, device=dev)
                @ gfx.rotate_axis_angle((1.0, 0.0, 0.3), 0.65 + 0.25 * math.sin(anim_t * 0.8), device=dev)
            )
            fb = self.passes["raster_mesh"](
                fb,
                mesh=self.torus_mesh,
                mvp=camera.mvp(torus_model),
                model=torus_model,
                albedo_tex=self.uv_tex,
                light_dir=light_dir,
                camera_pos=camera.eye,
            )

            # Two glowing HDR emissive cubes orbiting through the torus ring
            glow_colors = [(1.8, 0.45, 0.85), (0.35, 1.55, 1.85)]
            for idx, glow in enumerate(glow_colors):
                orb_a = -anim_t * 1.4 + idx * math.pi
                pos = (2.15 * math.cos(orb_a), 0.35 * math.sin(orb_a * 2.0), 2.15 * math.sin(orb_a))
                cube_model = (
                    gfx.translate(pos, device=dev)
                    @ gfx.rotate_axis_angle((1.0, 1.0, 0.0), anim_t * 2.2 + idx, device=dev)
                )
                fb = self.passes["raster_mesh"](
                    fb,
                    mesh=self.cube_mesh,
                    mvp=camera.mvp(cube_model),
                    model=cube_model,
                    albedo_tex=self.checker_tex,
                    light_dir=light_dir,
                    camera_pos=camera.eye,
                    emission=tuple(c * 0.45 for c in glow),
                )

        if mode == "depth":
            # Linearize hyperbolic perspective [0, 1] NDC depth to true eye-space depth z_eye
            # and map foreground [near, 10.0] through a high-contrast perceptual colormap.
            col_rgba = colorize_linear_depth(
                fb.depth,
                near=float(camera.near),
                far=float(camera.far),
                max_eye_z=10.0,
            )
            return gfx.Framebuffer(
                color=col_rgba,
                depth=fb.depth,
                vis_tri_id=fb.vis_tri_id,
            )

        # Pass 3: Multi-scale Conv2d HDR Bloom + ACES Tonemapping + Vignette
        return self.passes["post"](fb)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render hybrid TorchGFX scene to PNG and MP4.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=420)
    parser.add_argument("--frames", type=int, default=75)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = gfx.default_device(args.device)
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[TorchGFX] Initializing HybridSceneGraph on device='{device}' ({args.width}x{args.height})...")
    graph = HybridSceneGraph(device=device)

    # Warm-up & save hero still frame
    hero_fb = graph.render_frame(args.width, args.height, anim_t=0.85)
    gfx.synchronize(device)
    hero_path = out_dir / "hybrid_hero.png"
    hero_fb.save(hero_path)
    print(f"[TorchGFX] Saved hero frame -> {hero_path}")

    mp4_path = out_dir / "hybrid_scene.mp4"
    t0 = time.perf_counter()
    with gfx.VideoRecorder(mp4_path, args.width, args.height, fps=args.fps) as rec:
        for frame_i in range(args.frames):
            anim_t = (frame_i / float(args.fps)) * (2.0 * math.pi / 5.0) * 2.0
            fb = graph.render_frame(args.width, args.height, anim_t=anim_t)
            rec.write_frame(fb)
    gfx.synchronize(device)
    elapsed = time.perf_counter() - t0
    ms_per_frame = (elapsed / max(args.frames, 1)) * 1000.0
    print(
        f"[TorchGFX] Encoded {args.frames} frames -> {mp4_path} "
        f"({ms_per_frame:.1f} ms/frame, {1000.0 / ms_per_frame:.1f} FPS on {device})"
    )


if __name__ == "__main__":
    main()
