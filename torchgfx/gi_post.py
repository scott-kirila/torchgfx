"""Modern Screen-Space Deferred Global Illumination, Temporal AA & Post-FX for TorchGFX.

Dual-Backend Architecture:
- Differentiable / pure-PyTorch tensor execution on CPU, when `METAL:OFF`, or when `requires_grad=True`.
- Zero-sync JIT-compiled Apple Metal Shading Language (MSL) kernels (`torch.mps.compile_shader`)
  with grow-only scratch buffers on `device='mps'`, executing the full `DeferredGIPipeline`
  (`GTAO -> SSR -> Volumetric God-Rays -> Bloom -> ACES -> Vignette -> (TAA+CAS | FXAA)`) in < 2.0 ms at 520x338.

Duck-Typed G-Buffer Contract (compatible with `torchgfx.pbr.GBuffer`):
- `gbuf.color`:        (H, W, 4) float32 linear HDR RGBA
- `gbuf.depth`:        (H, W)    float32 [0, 1] NDC depth (>= 0.9999 = sky)
- `gbuf.albedo_metal`: (H, W, 4) float32 (rgb = albedo, a = metallic)
- `gbuf.normal_rough`: (H, W, 4) float32 (xyz = world normal, w = perceptual roughness)
- `gbuf.world_pos`:    (H, W, 4) float32 (xyz = world pos, w = material_ao, 0.0 on sky)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any
import weakref
import torch
from torch import Tensor
import torch.nn as nn

from . import metal_kernels as _mk
from .math3d import Camera, normalize, reflect, transform_homogeneous
from .pipeline import ACESTonemapPass, BloomPass, VignettePass
from .resources import Framebuffer
from .shader import PostShader
from .shadows import ShadowMap


@dataclass
class GIFramebuffer(Framebuffer):
    """Hybrid Framebuffer + G-Buffer container enabling seamless chaining across GI and PostShader passes."""

    albedo_metal: Tensor | None = None
    normal_rough: Tensor | None = None
    world_pos: Tensor | None = None
    ao_map: Tensor | None = None
    ssr_map: Tensor | None = None
    fog_map: Tensor | None = None


def _wrap_gi_output(
    gbuf: Any,
    new_color: Tensor,
    ao_map: Tensor | None = None,
    ssr_map: Tensor | None = None,
    fog_map: Tensor | None = None,
) -> GIFramebuffer:
    return GIFramebuffer(
        color=new_color,
        depth=gbuf.depth,
        vis_tri_id=getattr(gbuf, "vis_tri_id", None),
        albedo_metal=getattr(gbuf, "albedo_metal", None),
        normal_rough=getattr(gbuf, "normal_rough", None),
        world_pos=getattr(gbuf, "world_pos", None),
        ao_map=ao_map if ao_map is not None else getattr(gbuf, "ao_map", None),
        ssr_map=ssr_map if ssr_map is not None else getattr(gbuf, "ssr_map", None),
        fog_map=fog_map if fog_map is not None else getattr(gbuf, "fog_map", None),
    )


def _is_ortho_camera(camera: Any) -> bool:
    return bool(getattr(camera, "is_ortho", False) or hasattr(camera, "ortho_extent"))


def _gbuf_requires_grad(gbuf: Any, *extra: Any) -> bool:
    if not torch.is_grad_enabled():
        return False
    for attr in ("color", "depth", "albedo_metal", "normal_rough", "world_pos"):
        t = getattr(gbuf, attr, None)
        if isinstance(t, Tensor) and t.requires_grad:
            return True
    for val in extra:
        if isinstance(val, Tensor) and val.requires_grad:
            return True
        if val is not None:
            for sub in ("eye", "target", "up", "fov_y", "depth", "light_vp", "light_dir"):
                st = getattr(val, sub, None)
                if isinstance(st, Tensor) and st.requires_grad:
                    return True
    return False


def _can_use_metal(dev: torch.device, gbuf: Any, *extra: Any) -> bool:
    return (
        _mk.METAL_ENABLED
        and dev.type == "mps"
        and torch.backends.mps.is_available()
        and not _gbuf_requires_grad(gbuf, *extra)
    )


def _lattice_noise(height: int, width: int, device: torch.device, frame_idx: int = 0) -> tuple[Tensor, Tensor]:
    """Bit-exact 64-level integer rank-1 spatial-temporal lattice noise matching MSL with 0 ULP drift."""
    py = torch.arange(height, dtype=torch.int64, device=device).unsqueeze(1)
    px = torch.arange(width, dtype=torch.int64, device=device).unsqueeze(0)
    f_off1 = (int(frame_idx) * 37) & 63
    f_off2 = (int(frame_idx) * 53) & 63
    n1 = ((px * 73 + py * 199 + f_off1) & 63).to(torch.float32) * (1.0 / 64.0)
    n2 = ((px * 151 + py * 43 + 19 + f_off2) & 63).to(torch.float32) * (1.0 / 64.0)
    return n1, n2


def _linear_eye_depth_from_ndc(ndc_depth: Tensor, camera: Camera) -> Tensor:
    linearize_fn = getattr(camera, "linearize_depth", None)
    if callable(linearize_fn) and not _is_ortho_camera(camera):
        return linearize_fn(ndc_depth)
    near_f = float(camera.near)
    far_f = float(camera.far)
    d = ndc_depth.clamp(0.0, 1.0)
    if _is_ortho_camera(camera):
        return near_f + d * (far_f - near_f)
    denom = (far_f - d * (far_f - near_f)).clamp(min=1e-6)
    return (near_f * far_f) / denom


def _bilinear_sample_hwc(img: Tensor, su: Tensor, sv: Tensor) -> Tensor:
    """Texel-center-aligned bilinear sampler on `(H, W, C)` matching MSL `sample_rgba_rgb_bilinear`."""
    h, w, c = int(img.shape[0]), int(img.shape[1]), int(img.shape[2])
    tx = su * float(w) - 0.5
    ty = sv * float(h) - 0.5
    x0 = torch.floor(tx).to(torch.int64)
    y0 = torch.floor(ty).to(torch.int64)
    fx = (tx - x0.to(img.dtype)).unsqueeze(-1)
    fy = (ty - y0.to(img.dtype)).unsqueeze(-1)

    cx0 = x0.clamp(0, w - 1)
    cx1 = (x0 + 1).clamp(0, w - 1)
    cy0 = y0.clamp(0, h - 1)
    cy1 = (y0 + 1).clamp(0, h - 1)

    flat = img.reshape(-1, c)
    c00 = flat[cy0 * w + cx0]
    c10 = flat[cy0 * w + cx1]
    c01 = flat[cy1 * w + cx0]
    c11 = flat[cy1 * w + cx1]

    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy
    return w00 * c00 + w10 * c10 + w01 * c01 + w11 * c11


def _catmull_rom_5tap_sample_hwc(img: Tensor, su: Tensor, sv: Tensor) -> Tensor:
    """Jimenez 5-tap Catmull-Rom bicubic sampler on `(H, W, C)` matching MSL `sample_rgba_rgb_catmull_rom_5tap`."""
    h, w, c = int(img.shape[0]), int(img.shape[1]), int(img.shape[2])
    tx = su.clamp(0.0, 1.0) * float(w) - 0.5
    ty = sv.clamp(0.0, 1.0) * float(h) - 0.5
    x1_f = torch.floor(tx)
    y1_f = torch.floor(ty)
    fx = tx - x1_f
    fy = ty - y1_f
    x1 = x1_f.to(torch.int64)
    y1 = y1_f.to(torch.int64)

    fx2 = fx * fx
    fx3 = fx2 * fx
    w0x = -0.5 * fx + fx2 - 0.5 * fx3
    w1x = 1.0 - 2.5 * fx2 + 1.5 * fx3
    w2x = 0.5 * fx + 2.0 * fx2 - 1.5 * fx3
    w3x = -0.5 * fx2 + 0.5 * fx3

    fy2 = fy * fy
    fy3 = fy2 * fy
    w0y = -0.5 * fy + fy2 - 0.5 * fy3
    w1y = 1.0 - 2.5 * fy2 + 1.5 * fy3
    w2y = 0.5 * fy + 2.0 * fy2 - 1.5 * fy3
    w3y = -0.5 * fy2 + 0.5 * fy3

    w12x = w1x + w2x
    off12x = (w2x / w12x.clamp(min=1e-6)).unsqueeze(-1)
    w12y = w1y + w2y
    off12y = (w2y / w12y.clamp(min=1e-6)).unsqueeze(-1)

    cx0 = (x1 - 1).clamp(0, w - 1)
    cx1 = x1.clamp(0, w - 1)
    cx2 = (x1 + 1).clamp(0, w - 1)
    cx3 = (x1 + 2).clamp(0, w - 1)

    cy0 = (y1 - 1).clamp(0, h - 1)
    cy1 = y1.clamp(0, h - 1)
    cy2 = (y1 + 1).clamp(0, h - 1)
    cy3 = (y1 + 2).clamp(0, h - 1)

    flat = img.reshape(-1, c)
    c11 = flat[cy1 * w + cx1]
    c21 = flat[cy1 * w + cx2]
    c12 = flat[cy2 * w + cx1]
    c22 = flat[cy2 * w + cx2]
    row1_12 = c11 + off12x * (c21 - c11)
    row2_12 = c12 + off12x * (c22 - c12)
    tap_c = row1_12 + off12y * (row2_12 - row1_12)

    c10 = flat[cy0 * w + cx1]
    c20 = flat[cy0 * w + cx2]
    tap_t = c10 + off12x * (c20 - c10)

    c13 = flat[cy3 * w + cx1]
    c23 = flat[cy3 * w + cx2]
    tap_b = c13 + off12x * (c23 - c13)

    c01 = flat[cy1 * w + cx0]
    c02 = flat[cy2 * w + cx0]
    tap_l = c01 + off12y * (c02 - c01)

    c31 = flat[cy1 * w + cx3]
    c32 = flat[cy2 * w + cx3]
    tap_r = c31 + off12y * (c32 - c31)

    wc = (w12x * w12y).unsqueeze(-1)
    wt = (w12x * w0y).unsqueeze(-1)
    wb = (w12x * w3y).unsqueeze(-1)
    wl = (w0x * w12y).unsqueeze(-1)
    wr = (w3x * w12y).unsqueeze(-1)
    w_sum = (wc + wt + wb + wl + wr).clamp(min=1e-6)
    return ((wc * tap_c + wt * tap_t + wb * tap_b + wl * tap_l + wr * tap_r) / w_sum).clamp(min=0.0)


def _smoothstep(edge0: float, edge1: float, x: Tensor) -> Tensor:
    t = ((x - edge0) / max(edge1 - edge0, 1e-6)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rgb_to_ycocg(rgb: Tensor) -> Tensor:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.25 * (r + b) + 0.50 * g
    co = 0.50 * (r - b)
    cg = 0.50 * g - 0.25 * (r + b)
    return torch.stack([y, co, cg], dim=-1)


def _ycocg_to_rgb(ycocg: Tensor) -> Tensor:
    y, co, cg = ycocg[..., 0], ycocg[..., 1], ycocg[..., 2]
    tmp = y - cg
    r = tmp + co
    g = y + cg
    b = tmp - co
    return torch.stack([r, g, b], dim=-1)


def _halton_scalar(index: int, base: int) -> float:
    f = 1.0
    r = 0.0
    i = int(index)
    while i > 0:
        f /= float(base)
        r += f * float(i % base)
        i //= base
    return r


# ---------------------------------------------------------------------------
# JIT-Compiled Apple Metal (MSL) Screen-Space GI, TAA & Post-FX Kernel Suite
# ---------------------------------------------------------------------------

_MSL_GI_POST_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

inline float lattice_n1(int px, int py, int f_idx) {
    int off = (f_idx * 37) & 63;
    return float((px * 73 + py * 199 + off) & 63) * (1.0f / 64.0f);
}

inline float lattice_n2(int px, int py, int f_idx) {
    int off = (f_idx * 53) & 63;
    return float((px * 151 + py * 43 + 19 + off) & 63) * (1.0f / 64.0f);
}

inline float linearize_ndc(float ndc_d, float near_v, float far_v, int is_ortho) {
    float d = clamp(ndc_d, 0.0f, 1.0f);
    if (is_ortho != 0) {
        return near_v + d * (far_v - near_v);
    }
    return (near_v * far_v) / max(far_v - d * (far_v - near_v), 1e-6f);
}

inline float smoothstep_f(float e0, float e1, float x) {
    float t = clamp((x - e0) / max(e1 - e0, 1e-6f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float3 sample_rgba_rgb_bilinear(device const float4* img, int w, int h, float su, float sv) {
    float tx = su * float(w) - 0.5f;
    float ty = sv * float(h) - 0.5f;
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

inline float3 sample_rgba_rgb_catmull_rom_5tap(device const float4* img, int w, int h, float su, float sv) {
    float tx = clamp(su, 0.0f, 1.0f) * float(w) - 0.5f;
    float ty = clamp(sv, 0.0f, 1.0f) * float(h) - 0.5f;
    float x1_f = floor(tx);
    float y1_f = floor(ty);
    float fx = tx - x1_f;
    float fy = ty - y1_f;
    int x1 = int(x1_f);
    int y1 = int(y1_f);

    float fx2 = fx * fx;
    float fx3 = fx2 * fx;
    float w0x = -0.5f * fx + fx2 - 0.5f * fx3;
    float w1x = 1.0f - 2.5f * fx2 + 1.5f * fx3;
    float w2x = 0.5f * fx + 2.0f * fx2 - 1.5f * fx3;
    float w3x = -0.5f * fx2 + 0.5f * fx3;

    float fy2 = fy * fy;
    float fy3 = fy2 * fy;
    float w0y = -0.5f * fy + fy2 - 0.5f * fy3;
    float w1y = 1.0f - 2.5f * fy2 + 1.5f * fy3;
    float w2y = 0.5f * fy + 2.0f * fy2 - 1.5f * fy3;
    float w3y = -0.5f * fy2 + 0.5f * fy3;

    float w12x = w1x + w2x;
    float off12x = w2x / max(w12x, 1e-6f);
    float w12y = w1y + w2y;
    float off12y = w2y / max(w12y, 1e-6f);

    int cx0 = clamp(x1 - 1, 0, w - 1);
    int cx1 = clamp(x1,     0, w - 1);
    int cx2 = clamp(x1 + 1, 0, w - 1);
    int cx3 = clamp(x1 + 2, 0, w - 1);

    int cy0 = clamp(y1 - 1, 0, h - 1) * w;
    int cy1 = clamp(y1,     0, h - 1) * w;
    int cy2 = clamp(y1 + 1, 0, h - 1) * w;
    int cy3 = clamp(y1 + 2, 0, h - 1) * w;

    float3 c11 = img[cy1 + cx1].xyz;
    float3 c21 = img[cy1 + cx2].xyz;
    float3 c12 = img[cy2 + cx1].xyz;
    float3 c22 = img[cy2 + cx2].xyz;
    float3 row1_12 = c11 + off12x * (c21 - c11);
    float3 row2_12 = c12 + off12x * (c22 - c12);
    float3 tap_c = row1_12 + off12y * (row2_12 - row1_12);

    float3 c10 = img[cy0 + cx1].xyz;
    float3 c20 = img[cy0 + cx2].xyz;
    float3 tap_t = c10 + off12x * (c20 - c10);

    float3 c13 = img[cy3 + cx1].xyz;
    float3 c23 = img[cy3 + cx2].xyz;
    float3 tap_b = c13 + off12x * (c23 - c13);

    float3 c01 = img[cy1 + cx0].xyz;
    float3 c02 = img[cy2 + cx0].xyz;
    float3 tap_l = c01 + off12y * (c02 - c01);

    float3 c31 = img[cy1 + cx3].xyz;
    float3 c32 = img[cy2 + cx3].xyz;
    float3 tap_r = c31 + off12y * (c32 - c31);

    float wc = w12x * w12y;
    float wt = w12x * w0y;
    float wb = w12x * w3y;
    float wl = w0x * w12y;
    float wr = w3x * w12y;
    float w_sum = max(wc + wt + wb + wl + wr, 1e-6f);
    return max((wc * tap_c + wt * tap_t + wb * tap_b + wl * tap_l + wr * tap_r) / w_sum, float3(0.0f));
}

inline float3 rgb_to_ycocg_msl(float3 rgb) {
    float rb = 0.25f * (rgb.x + rgb.z);
    return float3(rb + 0.5f * rgb.y, 0.5f * (rgb.x - rgb.z), 0.5f * rgb.y - rb);
}

inline float3 ycocg_to_rgb_msl(float3 ycc) {
    float tmp = ycc.x - ycc.z;
    return float3(tmp + ycc.y, ycc.x + ycc.z, tmp - ycc.y);
}

// 1A. Cosine-Weighted Ground-Truth Horizon Ambient Occlusion (GTAO)
kernel void gtao_raw_msl(
    device const float*   depth_buf    [[buffer(0)]],
    device const float4*  norm_rough   [[buffer(1)]],
    device const float4*  world_pos    [[buffer(2)]],
    device float*         out_raw_ao   [[buffer(3)]],
    constant const long*  pi           [[buffer(4)]],
    constant const float* pf           [[buffer(5)]],
    uint2                 gid          [[thread_position_in_grid]]
) {
    int width    = int(pi[0]);
    int height   = int(pi[1]);
    int num_dirs = int(pi[2]);
    int num_step = int(pi[3]);
    int is_ortho = int(pi[4]);
    int f_idx    = int(pi[5]);

    int px = int(gid.x);
    int py = int(gid.y);
    if (px >= width || py >= height) {
        return;
    }
    int pix = py * width + px;
    float d_c = depth_buf[pix];
    if (d_c >= 0.9999f) {
        out_raw_ao[pix] = 1.0f;
        return;
    }

    float radius_w  = pf[0];
    float bias_v    = pf[1];
    float intensity = pf[2];
    float power_v   = pf[3];
    float focal_px  = pf[4];
    float near_v    = pf[5];
    float far_v     = pf[6];
    float min_px    = pf[7];
    float max_px    = pf[8];

    float3 P = world_pos[pix].xyz;
    float3 nw = norm_rough[pix].xyz;
    float3 N = nw / max(length(nw), 1e-8f);

    float z_eye = linearize_ndc(d_c, near_v, far_v, is_ortho);
    float raw_rad = (is_ortho != 0) ? (radius_w * focal_px) : (radius_w * focal_px / max(z_eye, 0.25f));
    float rad_px = clamp(raw_rad, min_px, max_px);
    float inv_rad2 = 1.0f / max(radius_w * radius_w, 1e-6f);
    float inv_one_minus_bias = 1.0f / max(1.0f - bias_v, 1e-4f);

    float n1 = lattice_n1(px, py, f_idx);
    float n2 = lattice_n2(px, py, f_idx);

    // Exact cosine-weighted Lambertian horizon occlusion integral:
    // 2 * int_{pi/2 - h}^{pi/2} cos(theta) sin(theta) d_theta = sin^2(h)
    float occ_sum = 0.0f;
    float pi_over_dirs = 3.14159265359f / float(num_dirs);

    for (int d = 0; d < num_dirs; ++d) {
        float phi = (float(d) + n1) * pi_over_dirs;
        float dx = cos(phi);
        float dy = sin(phi);

        for (int sgn = -1; sgn <= 1; sgn += 2) {
            float dir_x = float(sgn) * dx;
            float dir_y = float(sgn) * dy;
            float max_sin_h = 0.0f;

            for (int s = 1; s <= num_step; ++s) {
                float frac_s = (float(s) - 0.5f + 0.5f * n2) / float(num_step);
                float step_len = max(1.5f, frac_s * rad_px);
                int qx = clamp(int(floor(float(px) + dir_x * step_len + 0.5f)), 0, width - 1);
                int qy = clamp(int(floor(float(py) + dir_y * step_len + 0.5f)), 0, height - 1);
                int qpix = qy * width + qx;

                if (depth_buf[qpix] < 0.9999f) {
                    float3 diff = world_pos[qpix].xyz - P;
                    float dist2 = dot(diff, diff);
                    if (dist2 > 1e-8f) {
                        float inv_dist = rsqrt(dist2);
                        float sin_h = dot(diff, N) * inv_dist;
                        float falloff = clamp(1.0f - dist2 * inv_rad2, 0.0f, 1.0f);
                        float h_val = clamp((sin_h - bias_v) * inv_one_minus_bias, 0.0f, 1.0f) * falloff;
                        max_sin_h = max(max_sin_h, h_val);
                    }
                }
            }
            // Cosine-weighted hemisphere occlusion of horizon angle h is sin^2(h)
            occ_sum += (max_sin_h * max_sin_h);
        }
    }

    float mean_occ = occ_sum / float(2 * num_dirs);
    float raw_ao = pow(clamp(1.0f - intensity * mean_occ, 0.05f, 1.0f), power_v);
    out_raw_ao[pix] = raw_ao;
}

// 1B. 5-tap Horizontal Cross-Bilateral GTAO Blur
kernel void gtao_bilateral_h_msl(
    device const float*   in_ao      [[buffer(0)]],
    device const float*   depth_buf  [[buffer(1)]],
    device const float4*  norm_rough [[buffer(2)]],
    device float*         out_ao_h   [[buffer(3)]],
    constant const long*  pi         [[buffer(4)]],
    constant const float* pf         [[buffer(5)]],
    uint2                 gid        [[thread_position_in_grid]]
) {
    int width    = int(pi[0]);
    int height   = int(pi[1]);
    int is_ortho = int(pi[2]);
    int px = int(gid.x);
    int py = int(gid.y);
    if (px >= width || py >= height) {
        return;
    }
    int pix = py * width + px;
    float d_c = depth_buf[pix];
    if (d_c >= 0.9999f) {
        out_ao_h[pix] = 1.0f;
        return;
    }

    float near_v = pf[0];
    float far_v  = pf[1];
    float z_c = linearize_ndc(d_c, near_v, far_v, is_ortho);
    float inv_z_sigma = 1.0f / max(0.06f * z_c, 0.025f);
    float3 nw = norm_rough[pix].xyz;
    float3 N_c = nw / max(length(nw), 1e-8f);

    const float kw[5] = { 0.06136f, 0.24477f, 0.38774f, 0.24477f, 0.06136f };
    float acc = 0.0f;
    float w_sum = 0.0f;

    for (int k = -2; k <= 2; ++k) {
        int qx = clamp(px + k, 0, width - 1);
        int qpix = py * width + qx;
        float d_n = depth_buf[qpix];
        if (d_n < 0.9999f) {
            float z_n = linearize_ndc(d_n, near_v, far_v, is_ortho);
            float w_z = exp(-fabs(z_n - z_c) * inv_z_sigma);
            float3 nq = norm_rough[qpix].xyz;
            float3 N_n = nq / max(length(nq), 1e-8f);
            float nd = clamp(dot(N_c, N_n), 0.0f, 1.0f);
            float nd2 = nd * nd;
            float nd4 = nd2 * nd2;
            float w = kw[k + 2] * w_z * (nd4 * nd4);
            acc += w * in_ao[qpix];
            w_sum += w;
        }
    }
    out_ao_h[pix] = (w_sum > 1e-6f) ? (acc / w_sum) : in_ao[pix];
}

// 1C. 5-tap Vertical Cross-Bilateral GTAO Blur + Albedo-Bounded Energy-Conserving Ambient Deduction
kernel void gtao_bilateral_v_apply_msl(
    device const float*   in_ao_h      [[buffer(0)]],
    device const float4*  in_color     [[buffer(1)]],
    device const float*   depth_buf    [[buffer(2)]],
    device const float4*  albedo_metal [[buffer(3)]],
    device const float4*  norm_rough   [[buffer(4)]],
    device const float4*  world_pos    [[buffer(5)]],
    device float*         out_ao       [[buffer(6)]],
    device float4*        out_color    [[buffer(7)]],
    constant const long*  pi           [[buffer(8)]],
    constant const float* pf           [[buffer(9)]],
    uint2                 gid          [[thread_position_in_grid]]
) {
    int width    = int(pi[0]);
    int height   = int(pi[1]);
    int is_ortho = int(pi[2]);
    int px = int(gid.x);
    int py = int(gid.y);
    if (px >= width || py >= height) {
        return;
    }
    int pix = py * width + px;
    float4 col = in_color[pix];
    float d_c = depth_buf[pix];
    if (d_c >= 0.9999f) {
        out_ao[pix] = 1.0f;
        out_color[pix] = col;
        return;
    }

    float near_v    = pf[0];
    float far_v     = pf[1];
    float ao_weight = pf[2];

    float z_c = linearize_ndc(d_c, near_v, far_v, is_ortho);
    float inv_z_sigma = 1.0f / max(0.06f * z_c, 0.025f);
    float3 nw = norm_rough[pix].xyz;
    float3 N_c = nw / max(length(nw), 1e-8f);

    const float kw[5] = { 0.06136f, 0.24477f, 0.38774f, 0.24477f, 0.06136f };
    float acc = 0.0f;
    float w_sum = 0.0f;

    for (int k = -2; k <= 2; ++k) {
        int qy = clamp(py + k, 0, height - 1);
        int qpix = qy * width + px;
        float d_n = depth_buf[qpix];
        if (d_n < 0.9999f) {
            float z_n = linearize_ndc(d_n, near_v, far_v, is_ortho);
            float w_z = exp(-fabs(z_n - z_c) * inv_z_sigma);
            float3 nq = norm_rough[qpix].xyz;
            float3 N_n = nq / max(length(nq), 1e-8f);
            float nd = clamp(dot(N_c, N_n), 0.0f, 1.0f);
            float nd2 = nd * nd;
            float nd4 = nd2 * nd2;
            float w = kw[k + 2] * w_z * (nd4 * nd4);
            acc += w * in_ao_h[qpix];
            w_sum += w;
        }
    }
    float screen_ao = (w_sum > 1e-6f) ? (acc / w_sum) : in_ao_h[pix];
    out_ao[pix] = screen_ao;

    // Combine micro material AO and macro GTAO via `min` (no double-multiplication!),
    // and only attenuate the albedo-bounded ambient baseline so direct sun & HDR emissives stay undimmed!
    float mat_ao = clamp(world_pos[pix].w, 0.1f, 1.0f);
    float eff_ao = min(screen_ao, mat_ao);
    float3 alb = clamp(albedo_metal[pix].xyz, float3(0.08f), float3(1.0f));
    float3 amb_est = min(col.xyz, alb * 1.15f);
    float3 occluded_rgb = max(col.xyz - amb_est * (ao_weight * (1.0f - eff_ao)), float3(0.0f));
    out_color[pix] = float4(occluded_rgb, col.w);
}

// 2A. Screen-Space Glossy Reflections (SSR) Raymarch (with Orthographic & Energy-Conserving Coverage)
kernel void ssr_trace_msl(
    device const float4*  in_color     [[buffer(0)]],
    device const float*   depth_buf    [[buffer(1)]],
    device const float4*  albedo_metal [[buffer(2)]],
    device const float4*  norm_rough   [[buffer(3)]],
    device const float4*  world_pos    [[buffer(4)]],
    device const float*   cam_view     [[buffer(5)]],
    device const float*   cam_vp       [[buffer(6)]],
    device const float*   cam_eye      [[buffer(7)]],
    device float4*        out_ssr      [[buffer(8)]],
    constant const long*  pi           [[buffer(9)]],
    constant const float* pf           [[buffer(10)]],
    uint2                 gid          [[thread_position_in_grid]]
) {
    int width     = int(pi[0]);
    int height    = int(pi[1]);
    int num_steps = int(pi[2]);
    int is_ortho  = int(pi[3]);
    int f_idx     = int(pi[4]);

    int px = int(gid.x);
    int py = int(gid.y);
    if (px >= width || py >= height) {
        return;
    }
    int pix = py * width + px;
    float d_c = depth_buf[pix];
    float4 nr = norm_rough[pix];
    float rough = nr.w;

    float max_rough = pf[0];
    if (d_c >= 0.9999f || rough >= max_rough) {
        out_ssr[pix] = float4(0.0f);
        return;
    }

    float max_dist  = pf[1];
    float min_step  = pf[2];
    float thickness = pf[3];
    float intensity = pf[4];
    float near_v    = pf[5];
    float far_v     = pf[6];

    float3 P = world_pos[pix].xyz;
    float3 N = nr.xyz / max(length(nr.xyz), 1e-8f);
    float3 cam_z = float3(cam_view[8], cam_view[9], cam_view[10]);
    float cam_tz = cam_view[11];

    float3 I;
    if (is_ortho != 0) {
        float3 fwd = -cam_z;
        I = fwd / max(length(fwd), 1e-8f);
    } else {
        float3 eye = float3(cam_eye[0], cam_eye[1], cam_eye[2]);
        float3 v_to_p = P - eye;
        I = v_to_p / max(length(v_to_p), 1e-8f);
    }
    float3 R = I - 2.0f * dot(I, N) * N;
    R = R / max(length(R), 1e-8f);

    float p_eye_z = -(dot(cam_z, P) + cam_tz);
    float r_z_rate = dot(cam_z, R);

    float eff_max_dist = max_dist;
    if (r_z_rate > 1e-5f) {
        float near_limit = (p_eye_z - (near_v + 0.05f)) / r_z_rate;
        if (near_limit <= min_step) {
            out_ssr[pix] = float4(0.0f);
            return;
        }
        eff_max_dist = min(eff_max_dist, near_limit);
    }

    float jitter = lattice_n1(px, py, f_idx) * clamp(rough * 3.5f, 0.10f, 1.0f);
    float span = max(eff_max_dist - min_step, 1e-4f);

    bool hit = false;
    float t_prev = min_step;
    float t_hit = min_step;
    float hit_su = 0.5f;
    float hit_sv = 0.5f;

    for (int k = 0; k < num_steps; ++k) {
        float s = (float(k) + 0.25f + 0.65f * jitter) / float(num_steps);
        float t = min_step + span * (0.20f * s + 0.80f * s * s);
        float3 X = P + t * R;

        float cx = cam_vp[0] * X.x + cam_vp[1] * X.y + cam_vp[2] * X.z + cam_vp[3];
        float cy = cam_vp[4] * X.x + cam_vp[5] * X.y + cam_vp[6] * X.z + cam_vp[7];
        float cw = cam_vp[12] * X.x + cam_vp[13] * X.y + cam_vp[14] * X.z + cam_vp[15];
        if (cw <= 1e-5f) {
            break;
        }
        float inv_w = 1.0f / cw;
        float su = (cx * inv_w + 1.0f) * 0.5f;
        float sv = (1.0f - cy * inv_w) * 0.5f;
        if (su < 0.0f || su > 1.0f || sv < 0.0f || sv > 1.0f) {
            break;
        }

        int ix = clamp(int(floor(su * float(width))), 0, width - 1);
        int iy = clamp(int(floor(sv * float(height))), 0, height - 1);
        float buf_ndc = depth_buf[iy * width + ix];
        if (buf_ndc < 0.9999f) {
            float ray_z = -(dot(cam_z, X) + cam_tz);
            float buf_z = linearize_ndc(buf_ndc, near_v, far_v, is_ortho);
            float dz = ray_z - buf_z;
            if (dz > 0.005f && dz < (thickness + 0.12f * t)) {
                hit = true;
                t_hit = t;
                hit_su = su;
                hit_sv = sv;
                break;
            }
        }
        t_prev = t;
    }

    if (!hit) {
        out_ssr[pix] = float4(0.0f);
        return;
    }

    float lo = t_prev;
    float hi = t_hit;
    for (int b = 0; b < 3; ++b) {
        float mid = 0.5f * (lo + hi);
        float3 Xm = P + mid * R;
        float cx = cam_vp[0] * Xm.x + cam_vp[1] * Xm.y + cam_vp[2] * Xm.z + cam_vp[3];
        float cy = cam_vp[4] * Xm.x + cam_vp[5] * Xm.y + cam_vp[6] * Xm.z + cam_vp[7];
        float cw = max(cam_vp[12] * Xm.x + cam_vp[13] * Xm.y + cam_vp[14] * Xm.z + cam_vp[15], 1e-5f);
        float su = clamp((cx / cw + 1.0f) * 0.5f, 0.0f, 1.0f);
        float sv = clamp((1.0f - cy / cw) * 0.5f, 0.0f, 1.0f);
        int ix = clamp(int(floor(su * float(width))), 0, width - 1);
        int iy = clamp(int(floor(sv * float(height))), 0, height - 1);
        float buf_ndc = depth_buf[iy * width + ix];
        float ray_z = -(dot(cam_z, Xm) + cam_tz);
        float buf_z = linearize_ndc(buf_ndc, near_v, far_v, is_ortho);
        if (buf_ndc < 0.9999f && ray_z > buf_z) {
            hi = mid;
            hit_su = su;
            hit_sv = sv;
        } else {
            lo = mid;
        }
    }

    float3 hit_rgb = min(sample_rgba_rgb_bilinear(in_color, width, height, hit_su, hit_sv), float3(12.0f));
    float4 am = albedo_metal[pix];
    float3 f0 = mix(float3(0.04f), am.xyz, clamp(am.w, 0.0f, 1.0f));
    float ndotv = clamp(dot(N, -I), 0.0f, 1.0f);
    float omv = 1.0f - ndotv;
    float omv2 = omv * omv;
    float3 fresnel = f0 + (1.0f - f0) * (omv2 * omv2 * omv);

    float rough_fade = 1.0f - smoothstep_f(0.08f, max_rough, rough);
    float edge_d = min(min(hit_su, 1.0f - hit_su), min(hit_sv, 1.0f - hit_sv));
    float edge_fade = smoothstep_f(0.0f, 0.07f, edge_d);

    float cov = clamp(rough_fade * edge_fade * intensity, 0.0f, 1.0f);
    float3 spec_w = clamp(fresnel * cov, float3(0.0f), float3(1.0f));
    float mean_spec_w = (spec_w.x + spec_w.y + spec_w.z) * (1.0f / 3.0f);
    out_ssr[pix] = float4(hit_rgb * spec_w, mean_spec_w);
}

// 2B. Roughness-Scaled 3x3 Bilateral SSR Resolve + Energy-Conserving IBL Replacement Composite
kernel void ssr_resolve_apply_msl(
    device const float4*  in_color   [[buffer(0)]],
    device const float4*  in_ssr     [[buffer(1)]],
    device const float*   depth_buf  [[buffer(2)]],
    device const float4*  norm_rough [[buffer(3)]],
    device float4*        out_color  [[buffer(4)]],
    constant const long*  pi         [[buffer(5)]],
    constant const float* pf         [[buffer(6)]],
    uint2                 gid        [[thread_position_in_grid]]
) {
    int width    = int(pi[0]);
    int height   = int(pi[1]);
    int is_ortho = int(pi[2]);
    int px = int(gid.x);
    int py = int(gid.y);
    if (px >= width || py >= height) {
        return;
    }
    int pix = py * width + px;
    float4 base_c = in_color[pix];
    float d_c = depth_buf[pix];
    float4 nr = norm_rough[pix];
    float rough = nr.w;
    float max_rough = pf[0];

    if (d_c >= 0.9999f || rough >= max_rough) {
        out_color[pix] = base_c;
        return;
    }

    float4 center_ssr = in_ssr[pix];
    float blur_mix = smoothstep_f(0.06f, 0.38f, rough);
    float4 resolved = center_ssr;

    if (blur_mix > 1e-4f) {
        float near_v = pf[1];
        float far_v  = pf[2];
        float z_c = linearize_ndc(d_c, near_v, far_v, is_ortho);
        float inv_z_sig = 1.0f / max(0.08f * z_c, 0.03f);
        float3 N_c = nr.xyz / max(length(nr.xyz), 1e-8f);

        float4 acc = float4(0.0f);
        float w_sum = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            int qy = clamp(py + dy, 0, height - 1);
            float wy = (dy == 0) ? 0.5f : 0.25f;
            for (int dx = -1; dx <= 1; ++dx) {
                int qx = clamp(px + dx, 0, width - 1);
                float wx = (dx == 0) ? 0.5f : 0.25f;
                int qpix = qy * width + qx;
                float d_n = depth_buf[qpix];
                if (d_n < 0.9999f) {
                    float z_n = linearize_ndc(d_n, near_v, far_v, is_ortho);
                    float w_z = exp(-fabs(z_n - z_c) * inv_z_sig);
                    float3 nq = norm_rough[qpix].xyz;
                    float3 N_n = nq / max(length(nq), 1e-8f);
                    float nd = clamp(dot(N_c, N_n), 0.0f, 1.0f);
                    float w = (wx * wy) * w_z * (nd * nd * nd * nd);
                    acc += w * in_ssr[qpix];
                    w_sum += w;
                }
            }
        }
        float4 blurred = (w_sum > 1e-6f) ? (acc / w_sum) : center_ssr;
        resolved = mix(center_ssr, blurred, blur_mix);
    }

    float rep_w = clamp(resolved.w, 0.0f, 1.0f);
    float3 ibl_removed = min(base_c.xyz, float3(1.2f)) * rep_w;
    float3 final_rgb = max(base_c.xyz - ibl_removed, float3(0.0f)) + resolved.xyz;
    out_color[pix] = float4(final_rgb, base_c.w);
}

// 3A. Volumetric Shadow-Mapped / Unshadowed Crepuscular God-Rays
kernel void volfog_march_msl(
    device const float*   depth_buf  [[buffer(0)]],
    device const float*   cam_view   [[buffer(1)]],
    device const float*   cam_eye    [[buffer(2)]],
    device const float*   sm_depth   [[buffer(3)]],
    device const float*   sm_vp      [[buffer(4)]],
    device const float*   sun_dir_b  [[buffer(5)]],
    device float4*        out_fog_tr [[buffer(6)]],
    constant const long*  pi         [[buffer(7)]],
    constant const float* pf         [[buffer(8)]],
    uint2                 gid        [[thread_position_in_grid]]
) {
    int full_w    = int(pi[0]);
    int full_h    = int(pi[1]);
    int fog_w     = int(pi[2]);
    int fog_h     = int(pi[3]);
    int num_steps = int(pi[4]);
    int has_smap  = int(pi[5]);
    int sm_w      = int(pi[6]);
    int sm_h      = int(pi[7]);
    int is_ortho  = int(pi[8]);
    int f_idx     = int(pi[9]);

    int hx = int(gid.x);
    int hy = int(gid.y);
    if (hx >= fog_w || hy >= fog_h) {
        return;
    }

    float aspect       = pf[0];
    float tan_half_fov = pf[1];
    float near_v       = pf[2];
    float far_v        = pf[3];
    float max_dist     = pf[4];
    float density      = pf[5];
    float base_y       = pf[6];
    float h_falloff    = pf[7];
    float g_aniso      = pf[8];
    float scatter_str  = pf[9];
    float sm_bias      = pf[10];
    float out_lit      = pf[11];
    float3 sun_col     = float3(pf[12], pf[13], pf[14]);

    float u = (float(hx) + 0.5f) / float(fog_w);
    float v = (float(hy) + 0.5f) / float(fog_h);
    int fx_i = clamp(int(floor(u * float(full_w))), 0, full_w - 1);
    int fy_i = clamp(int(floor(v * float(full_h))), 0, full_h - 1);
    float d_ndc = depth_buf[fy_i * full_w + fx_i];

    float x_ndc = u * 2.0f - 1.0f;
    float y_ndc = 1.0f - v * 2.0f;
    float3 cam_x = float3(cam_view[0], cam_view[1], cam_view[2]);
    float3 cam_y = float3(cam_view[4], cam_view[5], cam_view[6]);
    float3 cam_z = float3(cam_view[8], cam_view[9], cam_view[10]);
    float3 eye   = float3(cam_eye[0], cam_eye[1], cam_eye[2]);

    float3 ro;
    float3 rd;
    float hit_dist;
    if (is_ortho != 0) {
        float ortho_ext = tan_half_fov;
        ro = eye + (x_ndc * aspect * ortho_ext) * cam_x + (y_ndc * ortho_ext) * cam_y;
        float3 fwd = -cam_z;
        rd = fwd / max(length(fwd), 1e-8f);
        hit_dist = (d_ndc >= 0.9999f) ? max_dist : min(linearize_ndc(d_ndc, near_v, far_v, 1), max_dist);
    } else {
        float3 dv_raw = float3(x_ndc * aspect * tan_half_fov, y_ndc * tan_half_fov, -1.0f);
        float3 dir_view = dv_raw / max(length(dv_raw), 1e-8f);
        float3 rd_raw = dir_view.x * cam_x + dir_view.y * cam_y + dir_view.z * cam_z;
        rd = rd_raw / max(length(rd_raw), 1e-8f);
        ro = eye;
        if (d_ndc >= 0.9999f) {
            hit_dist = max_dist;
        } else {
            float z_eye = linearize_ndc(d_ndc, near_v, far_v, 0);
            float cos_fwd = max(dot(rd, -cam_z), 1e-4f);
            hit_dist = min(z_eye / cos_fwd, max_dist);
        }
    }

    float march_len = max(hit_dist - near_v, 0.0f);
    if (march_len <= 1e-4f || density <= 1e-6f) {
        out_fog_tr[hy * fog_w + hx] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }

    float3 raw_sd = float3(sun_dir_b[0], sun_dir_b[1], sun_dir_b[2]);
    float3 sun_dir = raw_sd / max(length(raw_sd), 1e-8f);
    float cos_theta = clamp(dot(rd, sun_dir), -1.0f, 1.0f);

    // Normalized dual-lobe Mie Henyey-Greenstein + Rayleigh atmospheric phase (integrates to 1.0 over 4*pi)
    float g2 = g_aniso * g_aniso;
    float hg_denom = max(1.0f + g2 - 2.0f * g_aniso * cos_theta, 1e-3f);
    float p_hg = (1.0f - g2) / (12.566370614f * hg_denom * sqrt(hg_denom));
    float p_ray = 0.05968310366f * (1.0f + cos_theta * cos_theta);  // 3 / (16 * pi)
    float phase = 0.65f * p_hg + 0.35f * p_ray;

    float dt = march_len / float(num_steps);
    float jitter = lattice_n1(hx, hy, f_idx);

    float3 accum_fog = float3(0.0f);
    float trans = 1.0f;

    for (int k = 0; k < num_steps; ++k) {
        float t = near_v + (float(k) + jitter) * dt;
        float3 p = ro + t * rd;
        float sigma_t = density * exp(-max(p.y - base_y, 0.0f) * h_falloff);

        // When no shadow map is supplied (`has_smap == 0`), unshadowed sun fog has `lit = 1.0f`!
        float lit = (has_smap != 0) ? out_lit : 1.0f;
        if (has_smap != 0) {
            float sx = sm_vp[0] * p.x + sm_vp[1] * p.y + sm_vp[2] * p.z + sm_vp[3];
            float sy = sm_vp[4] * p.x + sm_vp[5] * p.y + sm_vp[6] * p.z + sm_vp[7];
            float sz = sm_vp[8] * p.x + sm_vp[9] * p.y + sm_vp[10] * p.z + sm_vp[11];
            float sw = sm_vp[12] * p.x + sm_vp[13] * p.y + sm_vp[14] * p.z + sm_vp[15];
            float sw_safe = (fabs(sw) < 1e-7f) ? 1.0f : sw;
            float nx = sx / sw_safe;
            float ny = sy / sw_safe;
            float nz = sz / sw_safe;

            if (sw > 0.0f && nx >= -1.0f && nx <= 1.0f && ny >= -1.0f && ny <= 1.0f && nz >= 0.0f && nz <= 1.0f) {
                float su = (nx + 1.0f) * 0.5f;
                float sv = (1.0f - ny) * 0.5f;
                int ix = clamp(int(floor(su * float(sm_w))), 0, sm_w - 1);
                int iy = clamp(int(floor(sv * float(sm_h))), 0, sm_h - 1);
                float map_z = sm_depth[iy * sm_w + ix];
                lit = ((nz - sm_bias) <= map_z) ? 1.0f : 0.0f;
            }
        }

        float step_tr = exp(-sigma_t * dt);
        float3 step_sc = sun_col * (lit * phase * scatter_str * (1.0f - step_tr));
        accum_fog += trans * step_sc;
        trans *= step_tr;
        if (trans < 1e-3f) {
            break;
        }
    }

    out_fog_tr[hy * fog_w + hx] = float4(accum_fog, trans);
}

// 3B. Depth-Aware 3x3 Bilateral Volumetric Upsample + Radiative Transfer Composite
kernel void volfog_upsample_apply_msl(
    device const float4*  in_color   [[buffer(0)]],
    device const float*   depth_buf  [[buffer(1)]],
    device const float4*  in_fog_tr  [[buffer(2)]],
    device float4*        out_fog_tr [[buffer(3)]],
    device float4*        out_color  [[buffer(4)]],
    constant const long*  pi         [[buffer(5)]],
    constant const float* pf         [[buffer(6)]],
    uint2                 gid        [[thread_position_in_grid]]
) {
    int full_w   = int(pi[0]);
    int full_h   = int(pi[1]);
    int fog_w    = int(pi[2]);
    int fog_h    = int(pi[3]);
    int is_ortho = int(pi[4]);

    int px = int(gid.x);
    int py = int(gid.y);
    if (px >= full_w || py >= full_h) {
        return;
    }
    int pix = py * full_w + px;
    float near_v = pf[0];
    float far_v  = pf[1];
    float max_d  = pf[2];

    float d_c = depth_buf[pix];
    float z_c = (d_c >= 0.9999f) ? max_d : min(linearize_ndc(d_c, near_v, far_v, is_ortho), max_d);
    float inv_z_sig = 1.0f / max(0.10f * z_c, 0.08f);

    float u = (float(px) + 0.5f) / float(full_w);
    float v = (float(py) + 0.5f) / float(full_h);
    int hx_c = clamp(int(floor(u * float(fog_w))), 0, fog_w - 1);
    int hy_c = clamp(int(floor(v * float(fog_h))), 0, fog_h - 1);

    float4 acc = float4(0.0f);
    float w_sum = 0.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        int hy = clamp(hy_c + dy, 0, fog_h - 1);
        float wy = (dy == 0) ? 0.5f : 0.25f;
        float sv_tap = (float(hy) + 0.5f) / float(fog_h);
        int fy_tap = clamp(int(floor(sv_tap * float(full_h))), 0, full_h - 1);

        for (int dx = -1; dx <= 1; ++dx) {
            int hx = clamp(hx_c + dx, 0, fog_w - 1);
            float wx = (dx == 0) ? 0.5f : 0.25f;
            float su_tap = (float(hx) + 0.5f) / float(fog_w);
            int fx_tap = clamp(int(floor(su_tap * float(full_w))), 0, full_w - 1);

            float d_tap = depth_buf[fy_tap * full_w + fx_tap];
            float z_tap = (d_tap >= 0.9999f) ? max_d : min(linearize_ndc(d_tap, near_v, far_v, is_ortho), max_d);
            float w_z = exp(-fabs(z_tap - z_c) * inv_z_sig);
            float w = (wx * wy) * w_z;
            acc += w * in_fog_tr[hy * fog_w + hx];
            w_sum += w;
        }
    }

    float4 resolved = (w_sum > 1e-6f) ? (acc / w_sum) : in_fog_tr[hy_c * fog_w + hx_c];
    out_fog_tr[pix] = resolved;
    float4 base_c = in_color[pix];
    out_color[pix] = float4(base_c.xyz * resolved.w + resolved.xyz, base_c.w);
}

// 4. Temporal Anti-Aliasing (TAA) with Unjittered Closest-Depth Reprojection, 5-Tap Catmull-Rom & 3x3 YCoCg Clipping
kernel void taa_resolve_msl(
    device const float4*  curr_color [[buffer(0)]],
    device const float4*  hist_color [[buffer(1)]],
    device const float*   depth_buf  [[buffer(2)]],
    device const float*   prev_vp    [[buffer(3)]],
    device const float*   curr_vp    [[buffer(4)]],
    device float4*        out_color  [[buffer(5)]],
    constant const long*  pi         [[buffer(6)]],
    constant const float* pf         [[buffer(7)]],
    uint2                 gid        [[thread_position_in_grid]],
    uint2                 tid        [[thread_position_in_threadgroup]]
) {
    threadgroup float4 tg_reproj[3];
    if (tid.x == 0u && tid.y == 0u) {
        bool same_vp = true;
        for (int i = 0; i < 16; ++i) {
            if (fabs(prev_vp[i] - curr_vp[i]) > 1e-7f) {
                same_vp = false;
            }
        }
        if (same_vp) {
            tg_reproj[0] = float4(1.0f, 0.0f, 0.0f, 0.0f);
            tg_reproj[1] = float4(0.0f, 1.0f, 0.0f, 0.0f);
            tg_reproj[2] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        } else {
            float a00 = curr_vp[0],  a01 = curr_vp[1],  a02 = curr_vp[2],  a03 = curr_vp[3];
            float a10 = curr_vp[4],  a11 = curr_vp[5],  a12 = curr_vp[6],  a13 = curr_vp[7];
            float a20 = curr_vp[8],  a21 = curr_vp[9],  a22 = curr_vp[10], a23 = curr_vp[11];
            float a30 = curr_vp[12], a31 = curr_vp[13], a32 = curr_vp[14], a33 = curr_vp[15];

            float s0 = a00 * a11 - a10 * a01;
            float s1 = a00 * a12 - a10 * a02;
            float s2 = a00 * a13 - a10 * a03;
            float s3 = a01 * a12 - a11 * a02;
            float s4 = a01 * a13 - a11 * a03;
            float s5 = a02 * a13 - a12 * a03;

            float c5 = a22 * a33 - a32 * a23;
            float c4 = a21 * a33 - a31 * a23;
            float c3 = a21 * a32 - a31 * a22;
            float c2 = a20 * a33 - a30 * a23;
            float c1 = a20 * a32 - a30 * a22;
            float c0 = a20 * a31 - a30 * a21;

            float det = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
            float inv_det = (fabs(det) > 1e-12f) ? (1.0f / det) : 0.0f;

            float4 inv_r0 = float4( a11 * c5 - a12 * c4 + a13 * c3,
                                   -a01 * c5 + a02 * c4 - a03 * c3,
                                    a31 * s5 - a32 * s4 + a33 * s3,
                                   -a21 * s5 + a22 * s4 - a23 * s3) * inv_det;
            float4 inv_r1 = float4(-a10 * c5 + a12 * c2 - a13 * c1,
                                    a00 * c5 - a02 * c2 + a03 * c1,
                                   -a30 * s5 + a32 * s2 - a33 * s1,
                                    a20 * s5 - a22 * s2 + a23 * s1) * inv_det;
            float4 inv_r2 = float4( a10 * c4 - a11 * c2 + a13 * c0,
                                   -a00 * c4 + a01 * c2 - a03 * c0,
                                    a30 * s4 - a31 * s2 + a33 * s0,
                                   -a20 * s4 + a21 * s2 - a23 * s0) * inv_det;
            float4 inv_r3 = float4(-a10 * c3 + a11 * c1 - a12 * c0,
                                    a00 * c3 - a01 * c1 + a02 * c0,
                                   -a30 * s3 + a31 * s1 - a32 * s0,
                                    a20 * s3 - a21 * s1 + a22 * s0) * inv_det;

            int rows[3] = {0, 4, 12};
            for (int k = 0; k < 3; ++k) {
                int ro = rows[k];
                tg_reproj[k] = prev_vp[ro + 0] * inv_r0
                             + prev_vp[ro + 1] * inv_r1
                             + prev_vp[ro + 2] * inv_r2
                             + prev_vp[ro + 3] * inv_r3;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int width  = int(pi[0]);
    int height = int(pi[1]);
    int px = int(gid.x);
    int py = int(gid.y);
    if (px >= width || py >= height) {
        return;
    }
    int pix = py * width + px;
    float4 curr_rgba = curr_color[pix];

    float alpha_blend = pf[0];
    float var_gamma   = pf[1];
    float jit_x       = pf[2];
    float jit_y       = pf[3];

    // 3x3 cross foreground depth dilation (closest [0, 1] NDC depth = minimum depth)
    int xm1 = max(px - 1, 0);
    int xp1 = min(px + 1, width - 1);
    int ym1 = max(py - 1, 0);
    int yp1 = min(py + 1, height - 1);
    float d_closest = min(
        depth_buf[pix],
        min(
            min(depth_buf[ym1 * width + px], depth_buf[yp1 * width + px]),
            min(depth_buf[py  * width + xm1], depth_buf[py  * width + xp1])
        )
    );

    // hist_color lives on the unjittered pixel-center grid -> reproject unjittered screen NDC!
    float u_curr = (float(px) + 0.5f) / float(width);
    float v_curr = (float(py) + 0.5f) / float(height);
    float ndc_x = u_curr * 2.0f - 1.0f;
    float ndc_y = 1.0f - v_curr * 2.0f;
    float ndc_z = clamp(d_closest, 0.0f, 1.0f);
    float4 ndc4 = float4(ndc_x, ndc_y, ndc_z, 1.0f);

    float rx = dot(tg_reproj[0], ndc4);
    float ry = dot(tg_reproj[1], ndc4);
    float rw = dot(tg_reproj[2], ndc4);

    if (rw <= 1e-5f) {
        out_color[pix] = curr_rgba;
        return;
    }

    float prev_u = (rx / rw + 1.0f) * 0.5f;
    float prev_v = (1.0f - ry / rw) * 0.5f;
    if (prev_u < 0.0f || prev_u > 1.0f || prev_v < 0.0f || prev_v > 1.0f) {
        out_color[pix] = curr_rgba;
        return;
    }

    float du_px = fabs(prev_u * float(width) - (float(px) + 0.5f));
    float dv_px = fabs(prev_v * float(height) - (float(py) + 0.5f));
    float3 hist_rgb = (max(du_px, dv_px) <= 1e-3f)
        ? hist_color[pix].xyz
        : sample_rgba_rgb_catmull_rom_5tap(hist_color, width, height, prev_u, prev_v);
    float3 hist_ycc = rgb_to_ycocg_msl(hist_rgb);
    float3 curr_ycc = rgb_to_ycocg_msl(curr_rgba.xyz);

    // 3x3 YCoCg variance + min/max neighborhood bounding box
    float3 m1 = float3(0.0f);
    float3 m2 = float3(0.0f);
    float3 b_min = float3(1e9f);
    float3 b_max = float3(-1e9f);

    for (int dy = -1; dy <= 1; ++dy) {
        int qy = clamp(py + dy, 0, height - 1);
        int row_off = qy * width;
        for (int dx = -1; dx <= 1; ++dx) {
            int qx = clamp(px + dx, 0, width - 1);
            float3 ycc = rgb_to_ycocg_msl(curr_color[row_off + qx].xyz);
            m1 += ycc;
            m2 += ycc * ycc;
            b_min = min(b_min, ycc);
            b_max = max(b_max, ycc);
        }
    }

    const float inv9 = 1.0f / 9.0f;
    float3 mu = m1 * inv9;
    float3 sigma = sqrt(max(m2 * inv9 - mu * mu, float3(0.0f)));
    float3 c_min = min(curr_ycc, max(b_min, mu - var_gamma * sigma));
    float3 c_max = max(curr_ycc, min(b_max, mu + var_gamma * sigma));

    float3 clamped_ycc = clamp(hist_ycc, c_min, c_max);
    float3 clamped_rgb = max(ycocg_to_rgb_msl(clamped_ycc), float3(0.0f));

    // Blackman-Harris-style subpixel reconstruction weight
    float jx_px = jit_x * 0.5f * float(width);
    float jy_px = jit_y * 0.5f * float(height);
    float alpha_eff = clamp(alpha_blend * exp(-1.5f * (jx_px * jx_px + jy_px * jy_px)), 0.0f, 1.0f);
    float3 blended = (1.0f - alpha_eff) * clamped_rgb + alpha_eff * curr_rgba.xyz;
    out_color[pix] = float4(blended, curr_rgba.w);
}

// 4B. AMD FidelityFX Contrast-Adaptive Sharpening (CAS) 5-Tap Cross Filter
kernel void taa_cas_msl(
    device const float4*  in_color  [[buffer(0)]],
    device float4*        out_color [[buffer(1)]],
    constant const long*  pi        [[buffer(2)]],
    constant const float* pf        [[buffer(3)]],
    uint2                 gid       [[thread_position_in_grid]]
) {
    int width  = int(pi[0]);
    int height = int(pi[1]);
    int px = int(gid.x);
    int py = int(gid.y);
    if (px >= width || py >= height) {
        return;
    }
    int pix = py * width + px;
    float4 c4 = in_color[pix];
    float s_amt = clamp(pf[0], 0.0f, 1.0f);
    if (s_amt <= 1e-6f) {
        out_color[pix] = c4;
        return;
    }

    int xm1 = max(px - 1, 0);
    int xp1 = min(px + 1, width - 1);
    int ym1 = max(py - 1, 0);
    int yp1 = min(py + 1, height - 1);

    float3 c = c4.xyz;
    float3 n = in_color[ym1 * width + px].xyz;
    float3 s = in_color[yp1 * width + px].xyz;
    float3 w = in_color[py  * width + xm1].xyz;
    float3 e = in_color[py  * width + xp1].xyz;

    float3 min_rgb = min(c, min(min(n, s), min(w, e)));
    float3 max_rgb = max(c, max(max(n, s), max(w, e)));
    float3 amp = sqrt(clamp(min(min_rgb, 1.0f - max_rgb) / max(max_rgb, float3(1e-4f)), float3(0.0f), float3(1.0f)));
    float3 w_cas = amp * (-0.2f * s_amt);
    float3 denom = max(1.0f + 4.0f * w_cas, float3(1e-4f));
    float3 sharp = max((c + (n + s + w + e) * w_cas) / denom, float3(0.0f));
    sharp = min(sharp, max(max_rgb, float3(1.0f)));
    out_color[pix] = float4(sharp, c4.w);
}

// 5. FXAA 3.11 Quality Luma Edge Anti-Aliasing
inline float fxaa_luma(float3 rgb) {
    return dot(rgb, float3(0.299f, 0.587f, 0.114f));
}

kernel void fxaa_msl(
    device const float4*  in_color   [[buffer(0)]],
    device float4*        out_color  [[buffer(1)]],
    constant const long*  pi         [[buffer(2)]],
    constant const float* pf         [[buffer(3)]],
    uint2                 gid        [[thread_position_in_grid]]
) {
    int width  = int(pi[0]);
    int height = int(pi[1]);
    int px = int(gid.x);
    int py = int(gid.y);
    if (px >= width || py >= height) {
        return;
    }
    int pix = py * width + px;
    float4 rgba_m = in_color[pix];
    float3 rgb_m  = rgba_m.xyz;

    float edge_thresh     = pf[0];
    float edge_thresh_min = pf[1];
    float subpix_quality  = pf[2];

    int xm1 = max(px - 1, 0);
    int xp1 = min(px + 1, width - 1);
    int ym1 = max(py - 1, 0);
    int yp1 = min(py + 1, height - 1);

    float l_m = fxaa_luma(rgb_m);
    float l_n = fxaa_luma(in_color[ym1 * width + px].xyz);
    float l_s = fxaa_luma(in_color[yp1 * width + px].xyz);
    float l_w = fxaa_luma(in_color[py  * width + xm1].xyz);
    float l_e = fxaa_luma(in_color[py  * width + xp1].xyz);

    float l_min = min(l_m, min(min(l_n, l_s), min(l_w, l_e)));
    float l_max = max(l_m, max(max(l_n, l_s), max(l_w, l_e)));
    float l_range = l_max - l_min;

    if (l_range < max(edge_thresh_min, l_max * edge_thresh)) {
        out_color[pix] = rgba_m;
        return;
    }

    float l_nw = fxaa_luma(in_color[ym1 * width + xm1].xyz);
    float l_ne = fxaa_luma(in_color[ym1 * width + xp1].xyz);
    float l_sw = fxaa_luma(in_color[yp1 * width + xm1].xyz);
    float l_se = fxaa_luma(in_color[yp1 * width + xp1].xyz);

    float l_avg = (2.0f * (l_n + l_s + l_w + l_e) + (l_nw + l_ne + l_sw + l_se)) * (1.0f / 12.0f);
    float sub_p = clamp(fabs(l_avg - l_m) / max(l_range, 1e-5f), 0.0f, 1.0f);
    float sub_s = smoothstep_f(0.0f, 1.0f, sub_p);
    float blend_sub = sub_s * sub_s * subpix_quality;

    float edge_h = fabs(-2.0f * l_w + l_nw + l_sw) + 2.0f * fabs(-2.0f * l_m + l_n + l_s) + fabs(-2.0f * l_e + l_ne + l_se);
    float edge_v = fabs(-2.0f * l_n + l_nw + l_ne) + 2.0f * fabs(-2.0f * l_m + l_w + l_e) + fabs(-2.0f * l_s + l_sw + l_se);
    bool is_horiz = (edge_h >= edge_v);

    float l1 = is_horiz ? l_n : l_w;
    float l2 = is_horiz ? l_s : l_e;
    float g1 = fabs(l1 - l_m);
    float g2 = fabs(l2 - l_m);
    bool is_1_steep = (g1 >= g2);
    float grad_scaled = 0.25f * max(g1, g2);
    float step_sign = is_1_steep ? -1.0f : 1.0f;
    float l_local_avg = 0.5f * ((is_1_steep ? l1 : l2) + l_m);
    bool is_m_less = (l_m < l_local_avg);

    float inv_w = 1.0f / float(width);
    float inv_h = 1.0f / float(height);
    float u_c = (float(px) + 0.5f) * inv_w;
    float v_c = (float(py) + 0.5f) * inv_h;

    float edge_u = u_c + (is_horiz ? 0.0f : (0.5f * step_sign * inv_w));
    float edge_v_uv = v_c + (is_horiz ? (0.5f * step_sign * inv_h) : 0.0f);
    float tan_du = is_horiz ? inv_w : 0.0f;
    float tan_dv = is_horiz ? 0.0f : inv_h;

    const float step_mult[6] = { 1.0f, 1.5f, 2.0f, 2.0f, 2.0f, 4.0f };
    float u_neg = edge_u;
    float v_neg = edge_v_uv;
    float u_pos = edge_u;
    float v_pos = edge_v_uv;
    float dl_neg = 0.0f;
    float dl_pos = 0.0f;
    bool done_neg = false;
    bool done_pos = false;

    for (int i = 0; i < 6; ++i) {
        if (!done_neg) {
            u_neg -= tan_du * step_mult[i];
            v_neg -= tan_dv * step_mult[i];
            dl_neg = fxaa_luma(sample_rgba_rgb_bilinear(in_color, width, height, clamp(u_neg, 0.0f, 1.0f), clamp(v_neg, 0.0f, 1.0f))) - l_local_avg;
            done_neg = (fabs(dl_neg) >= grad_scaled);
        }
        if (!done_pos) {
            u_pos += tan_du * step_mult[i];
            v_pos += tan_dv * step_mult[i];
            dl_pos = fxaa_luma(sample_rgba_rgb_bilinear(in_color, width, height, clamp(u_pos, 0.0f, 1.0f), clamp(v_pos, 0.0f, 1.0f))) - l_local_avg;
            done_pos = (fabs(dl_pos) >= grad_scaled);
        }
        if (done_neg && done_pos) {
            break;
        }
    }

    float dist_neg = is_horiz ? (u_c - u_neg) : (v_c - v_neg);
    float dist_pos = is_horiz ? (u_pos - u_c) : (v_pos - v_c);
    bool is_dir_neg = (dist_neg < dist_pos);
    float dist_min = min(dist_neg, dist_pos);
    float span_len = max(dist_neg + dist_pos, 1e-6f);
    float dl_end = is_dir_neg ? dl_neg : dl_pos;

    bool good_span = ((dl_end < 0.0f) != is_m_less);
    float pixel_offset = good_span ? (0.5f - dist_min / span_len) : 0.0f;
    float final_offset = max(pixel_offset, blend_sub);

    float out_u = clamp(u_c + (is_horiz ? 0.0f : (final_offset * step_sign * inv_w)), 0.0f, 1.0f);
    float out_v = clamp(v_c + (is_horiz ? (final_offset * step_sign * inv_h) : 0.0f), 0.0f, 1.0f);
    float3 aa_rgb = sample_rgba_rgb_bilinear(in_color, width, height, out_u, out_v);
    out_color[pix] = float4(aa_rgb, rgba_m.w);
}
"""


@lru_cache(maxsize=1)
def get_metal_gi_post_library() -> Any:
    """JIT-compile and cache the TorchGFX Screen-Space GI, TAA & FXAA Metal shader library."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("GI/Post Metal compute shaders require an available MPS backend.")
    return torch.mps.compile_shader(_MSL_GI_POST_SOURCE)


class _GIMetalScratch:
    """Per-device MPS scratch arena for zero-allocation GTAO, SSR, and Volumetric Fog passes."""

    def __init__(self) -> None:
        self._pools: dict[tuple[str, int | None], tuple[int, int, Tensor, Tensor, Tensor, Tensor, Tensor]] = {}

    def clear(self) -> None:
        self._pools.clear()

    def ensure(
        self, height: int, width: int, device: torch.device
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        key = (device.type, device.index)
        cur = self._pools.get(key)
        if cur is None or height > cur[0] or width > cur[1]:
            nh = max(cur[0] if cur is not None else 0, height)
            nw = max(cur[1] if cur is not None else 0, width)
            ao_a = torch.empty((nh * nw,), dtype=torch.float32, device=device)
            ao_b = torch.empty((nh * nw,), dtype=torch.float32, device=device)
            rgba_a = torch.empty((nh * nw, 4), dtype=torch.float32, device=device)
            rgba_b = torch.empty((nh * nw, 4), dtype=torch.float32, device=device)
            dummy_f = torch.zeros((16,), dtype=torch.float32, device=device)
            cur = (nh, nw, ao_a, ao_b, rgba_a, rgba_b, dummy_f)
            self._pools[key] = cur
        _, _, ao_a, ao_b, rgba_a, rgba_b, dummy_f = cur
        n = height * width
        return (
            ao_a[:n].view(height, width),
            ao_b[:n].view(height, width),
            rgba_a[:n].view(height, width, 4),
            rgba_b[:n].view(height, width, 4),
            dummy_f,
        )


_GI_SCRATCH = _GIMetalScratch()
_LIVE_TAA_PASSES: "weakref.WeakSet[TAAPass]" = weakref.WeakSet()


def clear_gi_caches() -> None:
    """Release all GI/Post MPS scratch arenas and reset temporal `TAAPass` history buffers."""
    _GI_SCRATCH.clear()
    for taa in list(_LIVE_TAA_PASSES):
        taa.reset_history()


# ---------------------------------------------------------------------------
# 1. GTAOPass: Cosine-Weighted Screen-Space Horizon AO + 5x5 Cross-Bilateral Filter
# ---------------------------------------------------------------------------


class GTAOPass(nn.Module):
    """Cosine-weighted Screen-Space Horizon GTAO with 5x5 depth/normal cross-bilateral filter."""

    def __init__(
        self,
        radius: float = 0.85,
        bias: float = 0.06,
        intensity: float = 1.65,
        power: float = 1.25,
        ambient_weight: float = 0.80,
        num_dirs: int = 4,
        num_steps: int = 3,
        min_radius_px: float = 4.0,
        max_radius_px: float = 28.0,
    ) -> None:
        super().__init__()
        self.radius = radius
        self.bias = bias
        self.intensity = intensity
        self.power = power
        self.ambient_weight = ambient_weight
        self.num_dirs = num_dirs
        self.num_steps = num_steps
        self.min_radius_px = min_radius_px
        self.max_radius_px = max_radius_px

    def _compute_pytorch(self, gbuf: Any, camera: Camera, frame_idx: int = 0) -> tuple[Tensor, Tensor]:
        dev = gbuf.color.device
        h, w = int(gbuf.depth.shape[0]), int(gbuf.depth.shape[1])
        depth = gbuf.depth
        sky_mask = depth >= 0.9999
        geom_mask = ~sky_mask

        pos = gbuf.world_pos[..., :3]
        mat_ao = gbuf.world_pos[..., 3].clamp(0.1, 1.0)
        norm = normalize(gbuf.normal_rough[..., :3])

        z_eye = _linear_eye_depth_from_ndc(depth, camera)
        is_ortho = _is_ortho_camera(camera)
        if is_ortho:
            focal_px = (0.5 * float(h)) / max(float(getattr(camera, "ortho_extent", 4.0)), 1e-4)
            rad_px = torch.full_like(z_eye, float(self.radius * focal_px)).clamp(self.min_radius_px, self.max_radius_px)
        else:
            fov_f = float(camera.fov_y.detach().item()) if isinstance(camera.fov_y, Tensor) else float(camera.fov_y)
            focal_px = (0.5 * float(h)) / max(math.tan(fov_f * 0.5), 1e-4)
            rad_px = (self.radius * focal_px / z_eye.clamp(min=0.25)).clamp(self.min_radius_px, self.max_radius_px)

        n1, n2 = _lattice_noise(h, w, dev, frame_idx=frame_idx)
        py_f = torch.arange(h, dtype=torch.float32, device=dev).unsqueeze(1).expand(h, w)
        px_f = torch.arange(w, dtype=torch.float32, device=dev).unsqueeze(0).expand(h, w)

        inv_rad2 = 1.0 / max(self.radius * self.radius, 1e-6)
        inv_omb = 1.0 / max(1.0 - self.bias, 1e-4)
        pos_flat = pos.reshape(-1, 3)
        depth_flat = depth.reshape(-1)

        occ_sum = torch.zeros((h, w), dtype=torch.float32, device=dev)
        pi_over_d = math.pi / float(self.num_dirs)

        for d in range(self.num_dirs):
            phi = (float(d) + n1) * pi_over_d
            dx = torch.cos(phi)
            dy = torch.sin(phi)
            for sgn in (-1.0, 1.0):
                dir_x = sgn * dx
                dir_y = sgn * dy
                max_sin_h = torch.zeros((h, w), dtype=torch.float32, device=dev)
                for s in range(1, self.num_steps + 1):
                    frac_s = (float(s) - 0.5 + 0.5 * n2) / float(self.num_steps)
                    step_len = (frac_s * rad_px).clamp(min=1.5)
                    qx = torch.floor(px_f + dir_x * step_len + 0.5).to(torch.int64).clamp(0, w - 1)
                    qy = torch.floor(py_f + dir_y * step_len + 0.5).to(torch.int64).clamp(0, h - 1)
                    qidx = (qy * w + qx).reshape(-1)

                    q_valid = (depth_flat[qidx] < 0.9999).reshape(h, w)
                    diff = pos_flat[qidx].reshape(h, w, 3) - pos
                    dist2 = (diff * diff).sum(dim=-1)
                    inv_dist = torch.rsqrt(dist2.clamp(min=1e-8))
                    sin_h = (diff * norm).sum(dim=-1) * inv_dist
                    falloff = (1.0 - dist2 * inv_rad2).clamp(0.0, 1.0)
                    h_val = ((sin_h - self.bias) * inv_omb).clamp(0.0, 1.0) * falloff
                    h_val = torch.where(q_valid & (dist2 > 1e-8), h_val, torch.zeros_like(h_val))
                    max_sin_h = torch.maximum(max_sin_h, h_val)
                occ_sum = occ_sum + (max_sin_h * max_sin_h)

        mean_occ = occ_sum / float(2 * self.num_dirs)
        raw_ao = (1.0 - self.intensity * mean_occ).clamp(0.05, 1.0).pow(self.power)
        raw_ao = torch.where(geom_mask, raw_ao, torch.ones_like(raw_ao))

        kw = (0.06136, 0.24477, 0.38774, 0.24477, 0.06136)
        inv_z_sig = 1.0 / (0.06 * z_eye).clamp(min=0.025)
        px_i = torch.arange(w, dtype=torch.int64, device=dev).unsqueeze(0).expand(h, w)
        py_i = torch.arange(h, dtype=torch.int64, device=dev).unsqueeze(1).expand(h, w)

        acc_h = torch.zeros_like(raw_ao)
        wsum_h = torch.zeros_like(raw_ao)
        for idx_k, k in enumerate(range(-2, 3)):
            qx = (px_i + k).clamp(0, w - 1)
            d_n = depth.gather(1, qx)
            z_n = z_eye.gather(1, qx)
            ao_n = raw_ao.gather(1, qx)
            n_n = norm.gather(1, qx.unsqueeze(-1).expand(h, w, 3))
            w_z = torch.exp(-(z_n - z_eye).abs() * inv_z_sig)
            w_n = (norm * n_n).sum(dim=-1).clamp(0.0, 1.0).pow(8.0)
            wk = torch.where(d_n < 0.9999, kw[idx_k] * w_z * w_n, torch.zeros_like(w_z))
            acc_h = acc_h + wk * ao_n
            wsum_h = wsum_h + wk
        ao_h = torch.where(geom_mask & (wsum_h > 1e-6), acc_h / wsum_h.clamp(min=1e-6), raw_ao)

        acc_v = torch.zeros_like(ao_h)
        wsum_v = torch.zeros_like(ao_h)
        for idx_k, k in enumerate(range(-2, 3)):
            qy = (py_i + k).clamp(0, h - 1)
            d_n = depth.gather(0, qy)
            z_n = z_eye.gather(0, qy)
            ao_n = ao_h.gather(0, qy)
            n_n = norm.gather(0, qy.unsqueeze(-1).expand(h, w, 3))
            w_z = torch.exp(-(z_n - z_eye).abs() * inv_z_sig)
            w_n = (norm * n_n).sum(dim=-1).clamp(0.0, 1.0).pow(8.0)
            wk = torch.where(d_n < 0.9999, kw[idx_k] * w_z * w_n, torch.zeros_like(w_z))
            acc_v = acc_v + wk * ao_n
            wsum_v = wsum_v + wk
        screen_ao = torch.where(geom_mask & (wsum_v > 1e-6), acc_v / wsum_v.clamp(min=1e-6), ao_h)
        screen_ao = torch.where(geom_mask, screen_ao, torch.ones_like(screen_ao))

        rgb = gbuf.color[..., :3]
        eff_ao = torch.minimum(screen_ao, mat_ao)
        alb = gbuf.albedo_metal[..., :3].clamp(0.08, 1.0)
        amb_est = torch.minimum(rgb, alb * 1.15)
        occluded_rgb = (rgb - amb_est * (self.ambient_weight * (1.0 - eff_ao)).unsqueeze(-1)).clamp(min=0.0)
        out_rgb = torch.where(geom_mask.unsqueeze(-1), occluded_rgb, rgb)
        return torch.cat([out_rgb, gbuf.color[..., 3:4]], dim=-1), screen_ao

    def _compute_metal(
        self, gbuf: Any, camera: Camera, emit_ao_copy: bool = False, frame_idx: int = 0
    ) -> tuple[Tensor, Tensor]:
        dev = gbuf.color.device
        h, w = int(gbuf.depth.shape[0]), int(gbuf.depth.shape[1])
        ao_raw, ao_h, _, _, _ = _GI_SCRATCH.ensure(h, w, dev)

        depth_c = gbuf.depth.detach().contiguous()
        am_c = gbuf.albedo_metal.detach().contiguous()
        nr_c = gbuf.normal_rough.detach().contiguous()
        wp_c = gbuf.world_pos.detach().contiguous()
        col_c = gbuf.color.detach().contiguous()

        is_ortho = 1 if _is_ortho_camera(camera) else 0
        if is_ortho:
            focal_px = (0.5 * float(h)) / max(float(getattr(camera, "ortho_extent", 4.0)), 1e-4)
        else:
            fov_f = float(camera.fov_y.detach().item()) if isinstance(camera.fov_y, Tensor) else float(camera.fov_y)
            focal_px = (0.5 * float(h)) / max(math.tan(fov_f * 0.5), 1e-4)
        near_f, far_f = float(camera.near), float(camera.far)

        out_ao = torch.empty((h, w), dtype=torch.float32, device=dev) if emit_ao_copy else ao_raw
        out_color = torch.empty((h, w, 4), dtype=torch.float32, device=dev)

        threads = (((w + 15) // 16) * 16, ((h + 15) // 16) * 16)
        lib = get_metal_gi_post_library()

        lib.gtao_raw_msl(
            depth_c,
            nr_c,
            wp_c,
            ao_raw,
            [w, h, int(self.num_dirs), int(self.num_steps), is_ortho, int(frame_idx)],
            [
                float(self.radius),
                float(self.bias),
                float(self.intensity),
                float(self.power),
                float(focal_px),
                near_f,
                far_f,
                float(self.min_radius_px),
                float(self.max_radius_px),
            ],
            threads=threads,
            group_size=(16, 16),
        )
        lib.gtao_bilateral_h_msl(
            ao_raw,
            depth_c,
            nr_c,
            ao_h,
            [w, h, is_ortho],
            [near_f, far_f],
            threads=threads,
            group_size=(16, 16),
        )
        lib.gtao_bilateral_v_apply_msl(
            ao_h,
            col_c,
            depth_c,
            am_c,
            nr_c,
            wp_c,
            out_ao,
            out_color,
            [w, h, is_ortho],
            [near_f, far_f, float(self.ambient_weight)],
            threads=threads,
            group_size=(16, 16),
        )
        return out_color, out_ao

    def compute_ao(self, gbuf: Any, camera: Camera, frame_idx: int = 0) -> Tensor:
        """Compute and return the denoised `(H, W)` screen-space ambient occlusion map in `[0, 1]`."""
        if _can_use_metal(gbuf.color.device, gbuf, camera):
            _, ao = self._compute_metal(gbuf, camera, emit_ao_copy=True, frame_idx=frame_idx)
            return ao
        _, ao = self._compute_pytorch(gbuf, camera, frame_idx=frame_idx)
        return ao

    def forward(self, gbuf: Any, camera: Camera, frame_idx: int = 0) -> GIFramebuffer:
        if _can_use_metal(gbuf.color.device, gbuf, camera):
            out_col, ao = self._compute_metal(gbuf, camera, emit_ao_copy=True, frame_idx=frame_idx)
            return _wrap_gi_output(gbuf, out_col, ao_map=ao)
        out_col, ao = self._compute_pytorch(gbuf, camera, frame_idx=frame_idx)
        return _wrap_gi_output(gbuf, out_col, ao_map=ao)


# ---------------------------------------------------------------------------
# 2. SSRPass: Energy-Conserving Screen-Space Glossy Raymarched Reflections
# ---------------------------------------------------------------------------


class SSRPass(nn.Module):
    """Screen-Space Glossy Raymarched Reflections with ortho support & energy-conserving IBL replacement."""

    def __init__(
        self,
        max_roughness: float = 0.55,
        max_dist: float = 12.0,
        min_step: float = 0.04,
        thickness: float = 0.45,
        intensity: float = 0.90,
        num_steps: int = 24,
    ) -> None:
        super().__init__()
        self.max_roughness = max_roughness
        self.max_dist = max_dist
        self.min_step = min_step
        self.thickness = thickness
        self.intensity = intensity
        self.num_steps = num_steps

    def _compute_pytorch(self, gbuf: Any, camera: Camera, frame_idx: int = 0) -> tuple[Tensor, Tensor]:
        dev = gbuf.color.device
        h, w = int(gbuf.depth.shape[0]), int(gbuf.depth.shape[1])
        depth = gbuf.depth
        rough = gbuf.normal_rough[..., 3]
        glossy_mask = (depth < 0.9999) & (rough < self.max_roughness)

        ssr_raw4 = torch.zeros((h, w, 4), dtype=torch.float32, device=dev)
        active_idx = torch.nonzero(glossy_mask.reshape(-1), as_tuple=False).squeeze(-1)
        if active_idx.numel() == 0:
            return gbuf.color, torch.zeros((h, w, 3), dtype=torch.float32, device=dev)

        pos_all = gbuf.world_pos[..., :3].reshape(-1, 3)
        norm_all = normalize(gbuf.normal_rough[..., :3]).reshape(-1, 3)
        alb_all = gbuf.albedo_metal[..., :3].reshape(-1, 3)
        met_all = gbuf.albedo_metal[..., 3:4].reshape(-1, 1).clamp(0.0, 1.0)
        rough_all = rough.reshape(-1)

        P = pos_all[active_idx]
        N = norm_all[active_idx]
        rough_act = rough_all[active_idx]

        v_mat = camera.view
        cam_z = v_mat[2, :3]
        cam_tz = v_mat[2, 3]
        cam_vp = camera.vp
        near_f = float(camera.near)
        is_ortho = _is_ortho_camera(camera)

        if is_ortho:
            I = normalize(-cam_z).view(1, 3).expand_as(P)
        else:
            I = normalize(P - camera.eye.view(1, 3))
        R = normalize(reflect(I, N))

        z_eye_2d = _linear_eye_depth_from_ndc(depth, camera)
        z_eye_flat = z_eye_2d.reshape(-1)
        depth_flat = depth.reshape(-1)

        p_eye_z = -((P * cam_z).sum(dim=-1) + cam_tz)
        r_z_rate = (R * cam_z).sum(dim=-1)
        near_limit = torch.where(
            r_z_rate > 1e-5,
            (p_eye_z - (near_f + 0.05)) / r_z_rate.clamp(min=1e-5),
            torch.full_like(p_eye_z, self.max_dist),
        )
        eff_max_dist = torch.minimum(torch.full_like(p_eye_z, float(self.max_dist)), near_limit)
        can_march = eff_max_dist > self.min_step

        n1_2d, _ = _lattice_noise(h, w, dev, frame_idx=frame_idx)
        jitter = n1_2d.reshape(-1)[active_idx] * (rough_act * 3.5).clamp(0.10, 1.0)
        span = (eff_max_dist - self.min_step).clamp(min=1e-4)

        m_cnt = active_idx.shape[0]
        hit = torch.zeros((m_cnt,), dtype=torch.bool, device=dev)
        stopped = ~can_march
        t_prev = torch.full((m_cnt,), float(self.min_step), dtype=torch.float32, device=dev)
        t_hit = torch.full((m_cnt,), float(self.min_step), dtype=torch.float32, device=dev)
        hit_su = torch.full((m_cnt,), 0.5, dtype=torch.float32, device=dev)
        hit_sv = torch.full((m_cnt,), 0.5, dtype=torch.float32, device=dev)

        for k in range(self.num_steps):
            s = (float(k) + 0.25 + 0.65 * jitter) / float(self.num_steps)
            t = self.min_step + span * (0.20 * s + 0.80 * s * s)
            X = P + t.unsqueeze(-1) * R
            clip = transform_homogeneous(X, cam_vp)
            cw = clip[:, 3]
            valid_w = cw > 1e-5
            inv_w = 1.0 / cw.clamp(min=1e-5)
            su = (clip[:, 0] * inv_w + 1.0) * 0.5
            sv = (1.0 - clip[:, 1] * inv_w) * 0.5
            in_scr = valid_w & (su >= 0.0) & (su <= 1.0) & (sv >= 0.0) & (sv <= 1.0)
            stopped = stopped | (~in_scr)

            ix = torch.floor(su * float(w)).to(torch.int64).clamp(0, w - 1)
            iy = torch.floor(sv * float(h)).to(torch.int64).clamp(0, h - 1)
            pix_q = iy * w + ix
            buf_ndc = depth_flat[pix_q]
            buf_z = z_eye_flat[pix_q]
            ray_z = -((X * cam_z).sum(dim=-1) + cam_tz)
            dz = ray_z - buf_z
            newly_hit = (~stopped) & (~hit) & (buf_ndc < 0.9999) & (dz > 0.005) & (dz < (self.thickness + 0.12 * t))

            t_hit = torch.where(newly_hit, t, t_hit)
            hit_su = torch.where(newly_hit, su, hit_su)
            hit_sv = torch.where(newly_hit, sv, hit_sv)
            t_prev = torch.where(hit | newly_hit | stopped, t_prev, t)
            hit = hit | newly_hit

        if hit.any():
            lo = t_prev.clone()
            hi = t_hit.clone()
            for _ in range(3):
                mid = 0.5 * (lo + hi)
                Xm = P + mid.unsqueeze(-1) * R
                clip = transform_homogeneous(Xm, cam_vp)
                cw = clip[:, 3].clamp(min=1e-5)
                su = ((clip[:, 0] / cw + 1.0) * 0.5).clamp(0.0, 1.0)
                sv = ((1.0 - clip[:, 1] / cw) * 0.5).clamp(0.0, 1.0)
                ix = torch.floor(su * float(w)).to(torch.int64).clamp(0, w - 1)
                iy = torch.floor(sv * float(h)).to(torch.int64).clamp(0, h - 1)
                pix_q = iy * w + ix
                buf_ndc = depth_flat[pix_q]
                buf_z = z_eye_flat[pix_q]
                ray_z = -((Xm * cam_z).sum(dim=-1) + cam_tz)
                under = hit & (buf_ndc < 0.9999) & (ray_z > buf_z)
                hi = torch.where(under, mid, hi)
                lo = torch.where(under, lo, mid)
                hit_su = torch.where(under, su, hit_su)
                hit_sv = torch.where(under, sv, hit_sv)

            sampled_rgb = _bilinear_sample_hwc(gbuf.color[..., :3], hit_su, hit_sv).clamp(max=12.0)
            f0 = 0.04 * (1.0 - met_all[active_idx]) + alb_all[active_idx] * met_all[active_idx]
            ndotv = (N * (-I)).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
            fresnel = f0 + (1.0 - f0) * ((1.0 - ndotv) ** 5.0)
            rough_fade = 1.0 - _smoothstep(0.08, self.max_roughness, rough_act)
            edge_d = torch.minimum(torch.minimum(hit_su, 1.0 - hit_su), torch.minimum(hit_sv, 1.0 - hit_sv))
            edge_fade = _smoothstep(0.0, 0.07, edge_d)

            cov = (rough_fade * edge_fade * self.intensity).clamp(0.0, 1.0).unsqueeze(-1)
            spec_w = (fresnel * cov).clamp(0.0, 1.0)
            mean_spec_w = spec_w.mean(dim=-1, keepdim=True)
            packed = torch.cat([sampled_rgb * spec_w, mean_spec_w], dim=-1)
            packed = torch.where(hit.unsqueeze(-1), packed, torch.zeros_like(packed))
            ssr_raw4 = ssr_raw4.reshape(-1, 4).scatter(0, active_idx.unsqueeze(-1).expand(-1, 4), packed).reshape(h, w, 4)

        norm_2d = norm_all.reshape(h, w, 3)
        inv_z_sig = 1.0 / (0.08 * z_eye_2d).clamp(min=0.03)
        px_i = torch.arange(w, dtype=torch.int64, device=dev).unsqueeze(0).expand(h, w)
        py_i = torch.arange(h, dtype=torch.int64, device=dev).unsqueeze(1).expand(h, w)

        acc = torch.zeros_like(ssr_raw4)
        w_sum = torch.zeros((h, w, 1), dtype=torch.float32, device=dev)
        for dy in (-1, 0, 1):
            qy = (py_i + dy).clamp(0, h - 1)
            wy = 0.5 if dy == 0 else 0.25
            for dx in (-1, 0, 1):
                qx = (px_i + dx).clamp(0, w - 1)
                wx = 0.5 if dx == 0 else 0.25
                qflat = (qy * w + qx).reshape(-1)
                d_n = depth_flat[qflat].reshape(h, w)
                z_n = z_eye_flat[qflat].reshape(h, w)
                n_n = norm_all[qflat].reshape(h, w, 3)
                s_n = ssr_raw4.reshape(-1, 4)[qflat].reshape(h, w, 4)
                w_z = torch.exp(-(z_n - z_eye_2d).abs() * inv_z_sig)
                w_n = (norm_2d * n_n).sum(dim=-1).clamp(0.0, 1.0).pow(4.0)
                wt = torch.where(d_n < 0.9999, (wx * wy) * w_z * w_n, torch.zeros_like(w_z)).unsqueeze(-1)
                acc = acc + wt * s_n
                w_sum = w_sum + wt

        blurred = torch.where(w_sum > 1e-6, acc / w_sum.clamp(min=1e-6), ssr_raw4)
        blur_mix = _smoothstep(0.06, 0.38, rough).unsqueeze(-1)
        resolved4 = torch.where(
            glossy_mask.unsqueeze(-1),
            ssr_raw4 * (1.0 - blur_mix) + blurred * blur_mix,
            torch.zeros_like(ssr_raw4),
        )

        base_rgb = gbuf.color[..., :3]
        rep_w = resolved4[..., 3:4].clamp(0.0, 1.0)
        ibl_removed = base_rgb.clamp(max=1.2) * rep_w
        final_rgb = (base_rgb - ibl_removed).clamp(min=0.0) + resolved4[..., :3]
        out_color = torch.cat([final_rgb, gbuf.color[..., 3:4]], dim=-1)
        return out_color, resolved4[..., :3]

    def _compute_metal(
        self, gbuf: Any, camera: Camera, emit_ssr_diff: bool = False, frame_idx: int = 0
    ) -> tuple[Tensor, Tensor | None]:
        dev = gbuf.color.device
        h, w = int(gbuf.depth.shape[0]), int(gbuf.depth.shape[1])
        _, _, ssr_scratch, _, _ = _GI_SCRATCH.ensure(h, w, dev)

        col_c = gbuf.color.detach().contiguous()
        depth_c = gbuf.depth.detach().contiguous()
        am_c = gbuf.albedo_metal.detach().contiguous()
        nr_c = gbuf.normal_rough.detach().contiguous()
        wp_c = gbuf.world_pos.detach().contiguous()
        c_view = camera.view.detach().contiguous()
        c_vp = camera.vp.detach().contiguous()
        c_eye = camera.eye.detach().contiguous()

        is_ortho = 1 if _is_ortho_camera(camera) else 0
        near_f, far_f = float(camera.near), float(camera.far)
        out_color = torch.empty((h, w, 4), dtype=torch.float32, device=dev)

        threads = (((w + 15) // 16) * 16, ((h + 15) // 16) * 16)
        lib = get_metal_gi_post_library()

        lib.ssr_trace_msl(
            col_c,
            depth_c,
            am_c,
            nr_c,
            wp_c,
            c_view,
            c_vp,
            c_eye,
            ssr_scratch,
            [w, h, int(self.num_steps), is_ortho, int(frame_idx)],
            [
                float(self.max_roughness),
                float(self.max_dist),
                float(self.min_step),
                float(self.thickness),
                float(self.intensity),
                near_f,
                far_f,
            ],
            threads=threads,
            group_size=(16, 16),
        )
        lib.ssr_resolve_apply_msl(
            col_c,
            ssr_scratch,
            depth_c,
            nr_c,
            out_color,
            [w, h, is_ortho],
            [float(self.max_roughness), near_f, far_f],
            threads=threads,
            group_size=(16, 16),
        )
        ssr_map = ssr_scratch[..., :3].clone() if emit_ssr_diff else None
        return out_color, ssr_map

    def compute_ssr(self, gbuf: Any, camera: Camera, frame_idx: int = 0) -> Tensor:
        """Compute and return the `(H, W, 3)` HDR screen-space reflection radiance."""
        if _can_use_metal(gbuf.color.device, gbuf, camera):
            _, ssr = self._compute_metal(gbuf, camera, emit_ssr_diff=True, frame_idx=frame_idx)
            assert ssr is not None
            return ssr
        _, ssr = self._compute_pytorch(gbuf, camera, frame_idx=frame_idx)
        return ssr

    def forward(self, gbuf: Any, camera: Camera, frame_idx: int = 0) -> GIFramebuffer:
        if _can_use_metal(gbuf.color.device, gbuf, camera):
            out_col, ssr = self._compute_metal(gbuf, camera, emit_ssr_diff=True, frame_idx=frame_idx)
            return _wrap_gi_output(gbuf, out_col, ssr_map=ssr)
        out_col, ssr = self._compute_pytorch(gbuf, camera, frame_idx=frame_idx)
        return _wrap_gi_output(gbuf, out_col, ssr_map=ssr)


# ---------------------------------------------------------------------------
# 3. VolumetricFogPass: Shadow-Mapped & Unshadowed Crepuscular God-Rays
# ---------------------------------------------------------------------------


class VolumetricFogPass(nn.Module):
    """Participating media / crepuscular god-rays with normalized Mie+Rayleigh phase & bilateral upsample."""

    def __init__(
        self,
        density: float = 0.055,
        scattering: float = 2.60,
        anisotropy: float = 0.65,
        base_y: float = 0.0,
        height_falloff: float = 0.32,
        max_dist: float = 20.0,
        num_steps: int = 18,
        shadow_bias: float = 0.003,
        outside_frustum_lit: float = 0.0,
        half_res: bool = True,
    ) -> None:
        super().__init__()
        self.density = density
        self.scattering = scattering
        self.anisotropy = anisotropy
        self.base_y = base_y
        self.height_falloff = height_falloff
        self.max_dist = max_dist
        self.num_steps = num_steps
        self.shadow_bias = shadow_bias
        self.outside_frustum_lit = outside_frustum_lit
        self.half_res = half_res

    def _resolve_sun_tensors(
        self,
        dev: torch.device,
        shadow_map: ShadowMap | None,
        sun_color: tuple[float, float, float] | Tensor,
        sun_dir: tuple[float, float, float] | Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        if sun_dir is not None:
            sd_t = (
                sun_dir.to(device=dev, dtype=torch.float32)
                if isinstance(sun_dir, Tensor)
                else torch.tensor(sun_dir, dtype=torch.float32, device=dev)
            )
        elif shadow_map is not None:
            sd_t = shadow_map.light_dir.to(device=dev, dtype=torch.float32)
        else:
            sd_t = torch.tensor((0.42, 0.76, 0.50), dtype=torch.float32, device=dev)

        sc_t = (
            sun_color.to(device=dev, dtype=torch.float32).reshape(-1)[:3]
            if isinstance(sun_color, Tensor)
            else torch.tensor((float(sun_color[0]), float(sun_color[1]), float(sun_color[2])), dtype=torch.float32, device=dev)
        )
        return normalize(sd_t), sc_t

    def _compute_pytorch(
        self,
        gbuf: Any,
        camera: Camera,
        shadow_map: ShadowMap | None,
        sun_color: tuple[float, float, float] | Tensor,
        sun_dir: tuple[float, float, float] | Tensor | None,
        frame_idx: int = 0,
    ) -> tuple[Tensor, Tensor]:
        dev = gbuf.color.device
        full_h, full_w = int(gbuf.depth.shape[0]), int(gbuf.depth.shape[1])
        fog_h = max(1, (full_h + 1) // 2) if self.half_res else full_h
        fog_w = max(1, (full_w + 1) // 2) if self.half_res else full_w

        if shadow_map is None and sun_dir is None:
            zero_fog = torch.cat(
                [
                    torch.zeros((full_h, full_w, 3), dtype=torch.float32, device=dev),
                    torch.ones((full_h, full_w, 1), dtype=torch.float32, device=dev),
                ],
                dim=-1,
            )
            return gbuf.color, zero_fog

        sun_dir_t, sun_col_t = self._resolve_sun_tensors(dev, shadow_map, sun_color, sun_dir)

        hy = torch.arange(fog_h, dtype=torch.float32, device=dev) + 0.5
        hx = torch.arange(fog_w, dtype=torch.float32, device=dev) + 0.5
        gy, gx = torch.meshgrid(hy, hx, indexing="ij")
        u = gx / float(fog_w)
        v = gy / float(fog_h)

        fx_i = torch.floor(u * float(full_w)).to(torch.int64).clamp(0, full_w - 1)
        fy_i = torch.floor(v * float(full_h)).to(torch.int64).clamp(0, full_h - 1)
        d_ndc = gbuf.depth.reshape(-1)[(fy_i * full_w + fx_i).reshape(-1)].reshape(fog_h, fog_w)

        x_ndc = u * 2.0 - 1.0
        y_ndc = 1.0 - v * 2.0
        v_mat = camera.view
        cam_x, cam_y, cam_z = v_mat[0, :3], v_mat[1, :3], v_mat[2, :3]
        near_f = float(camera.near)
        is_ortho = _is_ortho_camera(camera)

        if is_ortho:
            ext = float(getattr(camera, "ortho_extent", 4.0))
            ro = (
                camera.eye.view(1, 1, 3)
                + (x_ndc * float(camera.aspect) * ext).unsqueeze(-1) * cam_x.view(1, 1, 3)
                + (y_ndc * ext).unsqueeze(-1) * cam_y.view(1, 1, 3)
            )
            rd = normalize(-cam_z).view(1, 1, 3).expand(fog_h, fog_w, 3)
            z_lin = _linear_eye_depth_from_ndc(d_ndc, camera)
            hit_dist = torch.where(d_ndc >= 0.9999, torch.full_like(z_lin, self.max_dist), z_lin.clamp(max=self.max_dist))
        else:
            tan_half = (
                torch.tan(camera.fov_y * 0.5)
                if isinstance(camera.fov_y, Tensor)
                else math.tan(float(camera.fov_y) * 0.5)
            )
            dir_view = normalize(
                torch.stack([x_ndc * float(camera.aspect) * tan_half, y_ndc * tan_half, -torch.ones_like(x_ndc)], dim=-1)
            )
            rd = normalize(
                dir_view[..., 0:1] * cam_x + dir_view[..., 1:2] * cam_y + dir_view[..., 2:3] * cam_z
            )
            ro = camera.eye.view(1, 1, 3).expand(fog_h, fog_w, 3)
            z_lin = _linear_eye_depth_from_ndc(d_ndc, camera)
            cos_fwd = (rd * (-cam_z)).sum(dim=-1).clamp(min=1e-4)
            hit_dist = torch.where(
                d_ndc >= 0.9999,
                torch.full_like(z_lin, self.max_dist),
                (z_lin / cos_fwd).clamp(max=self.max_dist),
            )

        march_len = (hit_dist - near_f).clamp(min=0.0)
        dt = march_len / float(self.num_steps)
        jitter, _ = _lattice_noise(fog_h, fog_w, dev, frame_idx=frame_idx)

        cos_theta = (rd * sun_dir_t.view(1, 1, 3)).sum(dim=-1).clamp(-1.0, 1.0)
        g2 = self.anisotropy * self.anisotropy
        hg_denom = (1.0 + g2 - 2.0 * self.anisotropy * cos_theta).clamp(min=1e-3)
        p_hg = (1.0 - g2) / (4.0 * math.pi * hg_denom * torch.sqrt(hg_denom))
        p_ray = (3.0 / (16.0 * math.pi)) * (1.0 + cos_theta * cos_theta)
        phase = 0.65 * p_hg + 0.35 * p_ray

        accum_fog = torch.zeros((fog_h, fog_w, 3), dtype=torch.float32, device=dev)
        trans = torch.ones((fog_h, fog_w), dtype=torch.float32, device=dev)

        if shadow_map is not None:
            sm_w = int(shadow_map.depth.shape[1])
            sm_h = int(shadow_map.depth.shape[0])
            sm_flat = shadow_map.depth.reshape(-1)
            sm_vp = shadow_map.light_vp
        else:
            sm_w, sm_h = 1, 1
            sm_flat = None
            sm_vp = None

        for k in range(self.num_steps):
            t = near_f + (float(k) + jitter) * dt
            p = ro + t.unsqueeze(-1) * rd
            sigma_t = self.density * torch.exp(-(p[..., 1] - self.base_y).clamp(min=0.0) * self.height_falloff)

            if shadow_map is not None and sm_flat is not None and sm_vp is not None:
                clip = transform_homogeneous(p, sm_vp)
                sw = clip[..., 3]
                sw_safe = torch.where(sw.abs() < 1e-7, torch.ones_like(sw), sw)
                nx = clip[..., 0] / sw_safe
                ny = clip[..., 1] / sw_safe
                nz = clip[..., 2] / sw_safe
                in_frus = (sw > 0.0) & (nx >= -1.0) & (nx <= 1.0) & (ny >= -1.0) & (ny <= 1.0) & (nz >= 0.0) & (nz <= 1.0)
                su_s = (nx + 1.0) * 0.5
                sv_s = (1.0 - ny) * 0.5
                ix = torch.floor(su_s * float(sm_w)).to(torch.int64).clamp(0, sm_w - 1)
                iy = torch.floor(sv_s * float(sm_h)).to(torch.int64).clamp(0, sm_h - 1)
                map_z = sm_flat[(iy * sm_w + ix).reshape(-1)].reshape(fog_h, fog_w)
                in_lit = ((nz - self.shadow_bias) <= map_z).to(torch.float32)
                lit = torch.where(in_frus, in_lit, torch.full_like(in_lit, float(self.outside_frustum_lit)))
            else:
                # Unshadowed sun fog (`shadow_map is None`): every marched point receives direct sun `lit = 1.0`!
                lit = torch.ones_like(sigma_t)

            step_tr = torch.exp(-sigma_t * dt)
            step_w = (lit * phase * self.scattering * (1.0 - step_tr)).unsqueeze(-1)
            accum_fog = accum_fog + trans.unsqueeze(-1) * (sun_col_t.view(1, 1, 3) * step_w)
            trans = trans * step_tr

        fog_tr_low = torch.cat([accum_fog, trans.unsqueeze(-1)], dim=-1)

        z_full_raw = _linear_eye_depth_from_ndc(gbuf.depth, camera)
        z_full = torch.where(gbuf.depth >= 0.9999, torch.full_like(z_full_raw, self.max_dist), z_full_raw.clamp(max=self.max_dist))
        z_full_flat = z_full.reshape(-1)
        inv_z_sig = 1.0 / (0.10 * z_full).clamp(min=0.08)

        uf = (torch.arange(full_w, dtype=torch.float32, device=dev) + 0.5) / float(full_w)
        vf = (torch.arange(full_h, dtype=torch.float32, device=dev) + 0.5) / float(full_h)
        gvf, guf = torch.meshgrid(vf, uf, indexing="ij")
        hx_c = torch.floor(guf * float(fog_w)).to(torch.int64).clamp(0, fog_w - 1)
        hy_c = torch.floor(gvf * float(fog_h)).to(torch.int64).clamp(0, fog_h - 1)

        fog_flat = fog_tr_low.reshape(-1, 4)
        acc = torch.zeros((full_h, full_w, 4), dtype=torch.float32, device=dev)
        w_sum = torch.zeros((full_h, full_w, 1), dtype=torch.float32, device=dev)

        for dy in (-1, 0, 1):
            hy_t = (hy_c + dy).clamp(0, fog_h - 1)
            wy = 0.5 if dy == 0 else 0.25
            fy_tap = torch.floor(((hy_t.to(torch.float32) + 0.5) / float(fog_h)) * float(full_h)).to(torch.int64).clamp(0, full_h - 1)
            for dx in (-1, 0, 1):
                hx_t = (hx_c + dx).clamp(0, fog_w - 1)
                wx = 0.5 if dx == 0 else 0.25
                fx_tap = torch.floor(((hx_t.to(torch.float32) + 0.5) / float(fog_w)) * float(full_w)).to(torch.int64).clamp(0, full_w - 1)

                z_tap = z_full_flat[(fy_tap * full_w + fx_tap).reshape(-1)].reshape(full_h, full_w)
                w_z = torch.exp(-(z_tap - z_full).abs() * inv_z_sig)
                wt = ((wx * wy) * w_z).unsqueeze(-1)
                tap_val = fog_flat[(hy_t * fog_w + hx_t).reshape(-1)].reshape(full_h, full_w, 4)
                acc = acc + wt * tap_val
                w_sum = w_sum + wt

        fallback_val = fog_flat[(hy_c * fog_w + hx_c).reshape(-1)].reshape(full_h, full_w, 4)
        resolved = torch.where(w_sum > 1e-6, acc / w_sum.clamp(min=1e-6), fallback_val)
        out_rgb = gbuf.color[..., :3] * resolved[..., 3:4] + resolved[..., :3]
        out_color = torch.cat([out_rgb, gbuf.color[..., 3:4]], dim=-1)
        return out_color, resolved

    def _compute_metal(
        self,
        gbuf: Any,
        camera: Camera,
        shadow_map: ShadowMap | None,
        sun_color: tuple[float, float, float] | Tensor,
        sun_dir: tuple[float, float, float] | Tensor | None,
        emit_fog_copy: bool = False,
        frame_idx: int = 0,
    ) -> tuple[Tensor, Tensor]:
        dev = gbuf.color.device
        full_h, full_w = int(gbuf.depth.shape[0]), int(gbuf.depth.shape[1])
        if shadow_map is None and sun_dir is None:
            zero_fog = torch.zeros((full_h, full_w, 4), dtype=torch.float32, device=dev)
            zero_fog[..., 3] = 1.0
            return gbuf.color, zero_fog

        # Fall back to PyTorch if dynamic accelerator Tensor uniforms are passed to avoid `.item()` syncs
        if (isinstance(sun_color, Tensor) and sun_color.device.type != "cpu") or (
            isinstance(camera.fov_y, Tensor) and camera.fov_y.device.type != "cpu"
        ):
            return self._compute_pytorch(gbuf, camera, shadow_map, sun_color, sun_dir, frame_idx=frame_idx)

        fog_h = max(1, (full_h + 1) // 2) if self.half_res else full_h
        fog_w = max(1, (full_w + 1) // 2) if self.half_res else full_w
        _, _, rgba_a, rgba_b, dummy_f = _GI_SCRATCH.ensure(full_h, full_w, dev)
        low_fog_buf = rgba_a.reshape(-1, 4)[: fog_h * fog_w].view(fog_h, fog_w, 4)
        full_fog_buf = torch.empty((full_h, full_w, 4), dtype=torch.float32, device=dev) if emit_fog_copy else rgba_b

        if sun_dir is not None:
            sd_buf = (
                sun_dir.detach().to(device=dev, dtype=torch.float32).contiguous()
                if isinstance(sun_dir, Tensor)
                else torch.tensor(sun_dir, dtype=torch.float32, device=dev)
            )
        elif shadow_map is not None:
            sd_buf = shadow_map.light_dir.detach().contiguous()
        else:
            sd_buf = torch.tensor((0.42, 0.76, 0.50), dtype=torch.float32, device=dev)

        if isinstance(sun_color, Tensor):
            sc_flat = sun_color.detach().reshape(-1)
            sc_rgb = (float(sc_flat[0].item()), float(sc_flat[1].item()), float(sc_flat[2].item()))
        else:
            sc_rgb = (float(sun_color[0]), float(sun_color[1]), float(sun_color[2]))

        col_c = gbuf.color.detach().contiguous()
        depth_c = gbuf.depth.detach().contiguous()
        c_view = camera.view.detach().contiguous()
        c_eye = camera.eye.detach().contiguous()

        if shadow_map is not None:
            has_smap = 1
            sm_depth_b = shadow_map.depth.detach().contiguous()
            sm_vp_b = shadow_map.light_vp.detach().contiguous()
            sm_h, sm_w = int(shadow_map.depth.shape[0]), int(shadow_map.depth.shape[1])
        else:
            has_smap = 0
            sm_depth_b = dummy_f
            sm_vp_b = dummy_f
            sm_h, sm_w = 1, 1

        is_ortho = 1 if _is_ortho_camera(camera) else 0
        if is_ortho:
            tan_or_ext = float(getattr(camera, "ortho_extent", 4.0))
        else:
            fov_f = float(camera.fov_y.item()) if isinstance(camera.fov_y, Tensor) else float(camera.fov_y)
            tan_or_ext = math.tan(fov_f * 0.5)
        near_f, far_f = float(camera.near), float(camera.far)

        out_color = torch.empty((full_h, full_w, 4), dtype=torch.float32, device=dev)
        lib = get_metal_gi_post_library()

        lib.volfog_march_msl(
            depth_c,
            c_view,
            c_eye,
            sm_depth_b,
            sm_vp_b,
            sd_buf,
            low_fog_buf,
            [full_w, full_h, fog_w, fog_h, int(self.num_steps), has_smap, sm_w, sm_h, is_ortho, int(frame_idx)],
            [
                float(camera.aspect),
                float(tan_or_ext),
                near_f,
                far_f,
                float(self.max_dist),
                float(self.density),
                float(self.base_y),
                float(self.height_falloff),
                float(self.anisotropy),
                float(self.scattering),
                float(self.shadow_bias),
                float(self.outside_frustum_lit),
                sc_rgb[0],
                sc_rgb[1],
                sc_rgb[2],
            ],
            threads=(((fog_w + 15) // 16) * 16, ((fog_h + 15) // 16) * 16),
            group_size=(16, 16),
        )
        lib.volfog_upsample_apply_msl(
            col_c,
            depth_c,
            low_fog_buf,
            full_fog_buf,
            out_color,
            [full_w, full_h, fog_w, fog_h, is_ortho],
            [near_f, far_f, float(self.max_dist)],
            threads=(((full_w + 15) // 16) * 16, ((full_h + 15) // 16) * 16),
            group_size=(16, 16),
        )
        return out_color, full_fog_buf

    def compute_fog(
        self,
        gbuf: Any,
        camera: Camera,
        shadow_map: ShadowMap | None = None,
        sun_color: tuple[float, float, float] | Tensor = (14.0, 12.2, 9.8),
        sun_dir: tuple[float, float, float] | Tensor | None = None,
        frame_idx: int = 0,
    ) -> Tensor:
        """Compute `(H, W, 4)` `(in_scatter_r, in_scatter_g, in_scatter_b, transmittance)` buffer."""
        if _can_use_metal(gbuf.color.device, gbuf, camera, shadow_map, sun_color, sun_dir):
            _, fog = self._compute_metal(
                gbuf, camera, shadow_map, sun_color, sun_dir, emit_fog_copy=True, frame_idx=frame_idx
            )
            return fog
        _, fog = self._compute_pytorch(gbuf, camera, shadow_map, sun_color, sun_dir, frame_idx=frame_idx)
        return fog

    def forward(
        self,
        gbuf: Any,
        camera: Camera,
        shadow_map: ShadowMap | None = None,
        sun_color: tuple[float, float, float] | Tensor = (14.0, 12.2, 9.8),
        sun_dir: tuple[float, float, float] | Tensor | None = None,
        frame_idx: int = 0,
    ) -> GIFramebuffer:
        if _can_use_metal(gbuf.color.device, gbuf, camera, shadow_map, sun_color, sun_dir):
            out_col, fog = self._compute_metal(
                gbuf, camera, shadow_map, sun_color, sun_dir, emit_fog_copy=True, frame_idx=frame_idx
            )
            return _wrap_gi_output(gbuf, out_col, fog_map=fog)
        out_col, fog = self._compute_pytorch(gbuf, camera, shadow_map, sun_color, sun_dir, frame_idx=frame_idx)
        return _wrap_gi_output(gbuf, out_col, fog_map=fog)


# ---------------------------------------------------------------------------
# 4. TAAPass: Temporal Anti-Aliasing & Temporal GI Stabilization
# ---------------------------------------------------------------------------


class TAAPass(nn.Module):
    """Dual-Backend Temporal Anti-Aliasing (`TAAPass`) with Halton (2, 3) jitter, unjittered closest-depth
    `prev_vp @ inv(curr_vp)` reprojection, Jimenez 5-tap Catmull-Rom history sampling, `3x3` YCoCg variance
    clamping, Blackman-Harris subpixel weighting, and AMD FidelityFX Contrast-Adaptive Sharpening (`CAS`).
    """

    def __init__(
        self,
        alpha: float = 0.10,
        variance_gamma: float = 1.25,
        sharpen: float = 0.32,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.variance_gamma = variance_gamma
        self.sharpen = float(sharpen)
        self._history_color: Tensor | None = None
        self._prev_vp: Tensor | None = None
        self._ping_a: Tensor | None = None
        self._ping_b: Tensor | None = None
        self.frame_count: int = 0
        _LIVE_TAA_PASSES.add(self)

    def reset_history(self) -> None:
        """Clear accumulated temporal history and previous view-projection matrix."""
        self._history_color = None
        self._prev_vp = None
        self._ping_a = None
        self._ping_b = None
        self.frame_count = 0

    @staticmethod
    def halton_jitter(frame_idx: int, width: int, height: int, period: int = 8) -> tuple[float, float]:
        """Return 8-sample Halton `(2, 3)` subpixel NDC projection jitter `(jx_ndc, jy_ndc)`.

        Shifts NDC clip coordinates by `[-1/W, +1/W]` horizontally and `[-1/H, +1/H]` vertically
        (`[-0.5, +0.5]` pixels). Add `(jx_ndc, jy_ndc)` to `proj[0, 2]`/`proj[1, 2]` (perspective) or
        `proj[0, 3]`/`proj[1, 3]` (orthographic) via `TAAPass.apply_projection_jitter(proj, jitter)`.
        """
        idx = (int(frame_idx) % max(int(period), 1)) + 1
        hx = _halton_scalar(idx, 2) - 0.5
        hy = _halton_scalar(idx, 3) - 0.5
        jx_ndc = (2.0 * hx) / float(max(int(width), 1))
        jy_ndc = (2.0 * hy) / float(max(int(height), 1))
        return jx_ndc, jy_ndc

    @staticmethod
    def apply_projection_jitter(proj: Tensor, jitter_ndc: tuple[float, float]) -> Tensor:
        """Apply NDC subpixel jitter `(jx_ndc, jy_ndc)` to a perspective or orthographic `(4, 4)` `proj`."""
        jx, jy = float(jitter_ndc[0]), float(jitter_ndc[1])
        if abs(jx) < 1e-12 and abs(jy) < 1e-12:
            return proj
        out = proj.clone()
        # For perspective (`w_clip = -z_view`, `row 3 = [0, 0, -1, 0]`), `x_clip += -jx * z_view -> proj[0, 2] -= jx`
        # Equivalently for ANY projection matrix: `clip.xy += jitter_ndc * clip.w` -> `out[0] += jx * out[3]`!
        out[0] = out[0] + jx * out[3]
        out[1] = out[1] + jy * out[3]
        return out

    @staticmethod
    def _build_reproj_matrix(prev_vp: Tensor, curr_vp: Tensor, dev: torch.device) -> Tensor:
        # Copy (4, 4) float32 to CPU first (MPS has no float64!), then invert in float64
        curr_cpu64 = curr_vp.detach().cpu().to(dtype=torch.float64)
        prev_cpu64 = prev_vp.detach().cpu().to(dtype=torch.float64)
        if torch.allclose(prev_cpu64, curr_cpu64, atol=1e-7, rtol=0.0):
            return torch.eye(4, dtype=torch.float32, device=dev)
        reproj64 = prev_cpu64 @ torch.linalg.inv(curr_cpu64)
        return reproj64.to(dtype=torch.float32).to(device=dev).contiguous()

    def _resolve_pytorch(
        self,
        curr_color: Tensor,
        hist_color: Tensor,
        depth: Tensor,
        reproj_mat: Tensor,
        jitter: tuple[float, float],
    ) -> Tensor:
        dev = curr_color.device
        h, w = int(depth.shape[0]), int(depth.shape[1])
        jx, jy = float(jitter[0]), float(jitter[1])

        px_center = torch.arange(w, dtype=torch.float32, device=dev) + 0.5
        py_center = torch.arange(h, dtype=torch.float32, device=dev) + 0.5
        u_1d = px_center / float(w)
        v_1d = py_center / float(h)
        gv, gu = torch.meshgrid(v_1d, u_1d, indexing="ij")

        # 3x3 cross foreground depth dilation (closest [0, 1] NDC depth = minimum depth)
        d_min = depth
        if h > 1:
            d_min = torch.minimum(d_min, torch.cat([depth[:1, :], depth[:-1, :]], dim=0))
            d_min = torch.minimum(d_min, torch.cat([depth[1:, :], depth[-1:, :]], dim=0))
        if w > 1:
            d_min = torch.minimum(d_min, torch.cat([depth[:, :1], depth[:, :-1]], dim=1))
            d_min = torch.minimum(d_min, torch.cat([depth[:, 1:], depth[:, -1:]], dim=1))

        # hist_color lives on the unjittered pixel-center grid -> reproject unjittered screen NDC!
        ndc_x = gu * 2.0 - 1.0
        ndc_y = 1.0 - gv * 2.0
        ndc_z = d_min.clamp(0.0, 1.0)
        ndc4 = torch.stack([ndc_x, ndc_y, ndc_z, torch.ones_like(ndc_z)], dim=-1)  # (H, W, 4)

        prev_clip = ndc4 @ reproj_mat.transpose(0, 1)
        rw = prev_clip[..., 3]
        rw_safe = torch.where(rw.abs() < 1e-6, torch.ones_like(rw), rw)
        prev_u = (prev_clip[..., 0] / rw_safe + 1.0) * 0.5
        prev_v = (1.0 - prev_clip[..., 1] / rw_safe) * 0.5

        in_bounds = (rw > 1e-5) & (prev_u >= 0.0) & (prev_u <= 1.0) & (prev_v >= 0.0) & (prev_v <= 1.0)
        motion_px = torch.maximum(
            (prev_u * float(w) - px_center.unsqueeze(0)).abs(),
            (prev_v * float(h) - py_center.unsqueeze(1)).abs(),
        )
        if not (torch.is_grad_enabled() and depth.requires_grad) and not bool((motion_px > 1e-3).any()):
            hist_rgb = hist_color[..., :3]
        else:
            catmull_rgb = _catmull_rom_5tap_sample_hwc(
                hist_color[..., :3],
                prev_u.clamp(0.0, 1.0),
                prev_v.clamp(0.0, 1.0),
            )
            hist_rgb = torch.where((motion_px <= 1e-3).unsqueeze(-1), hist_color[..., :3], catmull_rgb)
        hist_ycc = _rgb_to_ycocg(hist_rgb)

        curr_ycc = _rgb_to_ycocg(curr_color[..., :3])
        ycc_flat = curr_ycc.reshape(-1, 3)
        px_i = torch.arange(w, dtype=torch.int64, device=dev).unsqueeze(0).expand(h, w)
        py_i = torch.arange(h, dtype=torch.int64, device=dev).unsqueeze(1).expand(h, w)

        m1 = torch.zeros_like(curr_ycc)
        m2 = torch.zeros_like(curr_ycc)
        b_min = torch.full_like(curr_ycc, 1e9)
        b_max = torch.full_like(curr_ycc, -1e9)

        for dy in (-1, 0, 1):
            qy = (py_i + dy).clamp(0, h - 1)
            for dx in (-1, 0, 1):
                qx = (px_i + dx).clamp(0, w - 1)
                tap = ycc_flat[(qy * w + qx).reshape(-1)].reshape(h, w, 3)
                m1 = m1 + tap
                m2 = m2 + tap * tap
                b_min = torch.minimum(b_min, tap)
                b_max = torch.maximum(b_max, tap)

        inv9 = 1.0 / 9.0
        mu = m1 * inv9
        sigma = torch.sqrt((m2 * inv9 - mu * mu).clamp(min=0.0))
        c_min = torch.minimum(curr_ycc, torch.maximum(b_min, mu - self.variance_gamma * sigma))
        c_max = torch.maximum(curr_ycc, torch.minimum(b_max, mu + self.variance_gamma * sigma))

        clamped_ycc = torch.minimum(torch.maximum(hist_ycc, c_min), c_max)
        clamped_rgb = _ycocg_to_rgb(clamped_ycc).clamp(min=0.0)

        jx_px = jx * 0.5 * float(w)
        jy_px = jy * 0.5 * float(h)
        alpha_eff = min(max(float(self.alpha) * math.exp(-1.5 * (jx_px * jx_px + jy_px * jy_px)), 0.0), 1.0)
        blended_rgb = (1.0 - alpha_eff) * clamped_rgb + alpha_eff * curr_color[..., :3]
        out_rgb = torch.where(in_bounds.unsqueeze(-1), blended_rgb, curr_color[..., :3])
        return torch.cat([out_rgb, curr_color[..., 3:4]], dim=-1)

    def _apply_cas_pytorch(self, rgba: Tensor) -> Tensor:
        s_amt = min(max(float(self.sharpen), 0.0), 1.0)
        if s_amt <= 1e-6:
            return rgba
        rgb = rgba[..., :3]
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        n = torch.cat([rgb[:1, :, :], rgb[:-1, :, :]], dim=0) if h > 1 else rgb
        s = torch.cat([rgb[1:, :, :], rgb[-1:, :, :]], dim=0) if h > 1 else rgb
        w_t = torch.cat([rgb[:, :1, :], rgb[:, :-1, :]], dim=1) if w > 1 else rgb
        e = torch.cat([rgb[:, 1:, :], rgb[:, -1:, :]], dim=1) if w > 1 else rgb

        min_rgb = torch.minimum(rgb, torch.minimum(torch.minimum(n, s), torch.minimum(w_t, e)))
        max_rgb = torch.maximum(rgb, torch.maximum(torch.maximum(n, s), torch.maximum(w_t, e)))
        amp = torch.sqrt((torch.minimum(min_rgb, 1.0 - max_rgb) / max_rgb.clamp(min=1e-4)).clamp(0.0, 1.0))
        w_cas = amp * (-0.2 * s_amt)
        denom = (1.0 + 4.0 * w_cas).clamp(min=1e-4)
        sharp = ((rgb + (n + s + w_t + e) * w_cas) / denom).clamp(min=0.0)
        sharp = torch.minimum(sharp, torch.maximum(max_rgb, torch.ones_like(max_rgb)))
        return torch.cat([sharp, rgba[..., 3:4]], dim=-1)

    def _apply_cas_metal(self, rgba: Tensor) -> Tensor:
        s_amt = min(max(float(self.sharpen), 0.0), 1.0)
        if s_amt <= 1e-6:
            return rgba.clone() if (
                (self._ping_a is not None and rgba.data_ptr() == self._ping_a.data_ptr())
                or (self._ping_b is not None and rgba.data_ptr() == self._ping_b.data_ptr())
            ) else rgba
        dev = rgba.device
        h, w = int(rgba.shape[0]), int(rgba.shape[1])
        in_c = rgba.detach().contiguous()
        out_c = torch.empty((h, w, 4), dtype=torch.float32, device=dev)
        lib = get_metal_gi_post_library()
        lib.taa_cas_msl(
            in_c,
            out_c,
            [w, h],
            [s_amt],
            threads=(((w + 15) // 16) * 16, ((h + 15) // 16) * 16),
            group_size=(16, 16),
        )
        return out_c

    def _resolve_metal(
        self,
        curr_color: Tensor,
        hist_color: Tensor,
        depth: Tensor,
        prev_vp: Tensor,
        curr_vp: Tensor,
        jitter: tuple[float, float],
    ) -> Tensor:
        dev = curr_color.device
        h, w = int(depth.shape[0]), int(depth.shape[1])
        curr_c = curr_color.detach().contiguous()
        hist_c = hist_color.detach().contiguous()
        dep_c = depth.detach().contiguous()
        pvp_c = prev_vp.detach().contiguous()
        cvp_c = curr_vp.detach().contiguous()
        if self._ping_a is None or self._ping_a.shape != (h, w, 4) or self._ping_a.device != dev:
            self._ping_a = torch.empty((h, w, 4), dtype=torch.float32, device=dev)
            self._ping_b = torch.empty((h, w, 4), dtype=torch.float32, device=dev)
        assert self._ping_b is not None
        # Never write into the same buffer backing hist_c!
        out_c = self._ping_b if (hist_c.data_ptr() == self._ping_a.data_ptr()) else self._ping_a

        lib = get_metal_gi_post_library()
        lib.taa_resolve_msl(
            curr_c,
            hist_c,
            dep_c,
            pvp_c,
            cvp_c,
            out_c,
            [w, h],
            [float(self.alpha), float(self.variance_gamma), float(jitter[0]), float(jitter[1])],
            threads=(((w + 15) // 16) * 16, ((h + 15) // 16) * 16),
            group_size=(16, 16),
        )
        return out_c

    def forward(
        self,
        fb_or_gbuf: Any,
        camera: Camera,
        jitter: tuple[float, float] = (0.0, 0.0),
        reset: bool = False,
    ) -> Framebuffer:
        curr_col: Tensor = fb_or_gbuf.color
        depth: Tensor = fb_or_gbuf.depth
        vis_tri_id: Tensor | None = getattr(fb_or_gbuf, "vis_tri_id", None)
        dev = curr_col.device
        curr_vp = camera.vp

        use_metal = (
            _mk.METAL_ENABLED
            and dev.type == "mps"
            and torch.backends.mps.is_available()
            and not (torch.is_grad_enabled() and (curr_col.requires_grad or depth.requires_grad))
        )

        if (
            reset
            or self._history_color is None
            or self._prev_vp is None
            or self._history_color.shape != curr_col.shape
            or self._history_color.device != dev
        ):
            self._history_color = curr_col.detach().clone()
            self._prev_vp = curr_vp.detach().clone()
            self.frame_count = 1
            out_init = self._apply_cas_metal(curr_col) if use_metal else self._apply_cas_pytorch(curr_col)
            if isinstance(fb_or_gbuf, GIFramebuffer):
                return _wrap_gi_output(fb_or_gbuf, out_init)
            return Framebuffer(color=out_init, depth=depth, vis_tri_id=vis_tri_id)

        if use_metal:
            resolved_col = self._resolve_metal(curr_col, self._history_color, depth, self._prev_vp, curr_vp, jitter)
            # Store unsharpened resolved buffer into history so CAS sharpening never accumulates across frames!
            self._history_color = resolved_col.detach()
            out_col = self._apply_cas_metal(resolved_col)
        else:
            reproj_mat = self._build_reproj_matrix(self._prev_vp, curr_vp, dev)
            resolved_col = self._resolve_pytorch(curr_col, self._history_color, depth, reproj_mat, jitter)
            # Store unsharpened resolved buffer into history so CAS sharpening never accumulates across frames!
            self._history_color = resolved_col.detach().clone()
            out_col = self._apply_cas_pytorch(resolved_col)

        self._prev_vp = curr_vp.detach().clone()
        self.frame_count += 1

        if isinstance(fb_or_gbuf, GIFramebuffer):
            return _wrap_gi_output(fb_or_gbuf, out_col)
        return Framebuffer(color=out_col, depth=depth, vis_tri_id=vis_tri_id)


# ---------------------------------------------------------------------------
# 5. FXAAPass: Luma-Based Subpixel Edge Anti-Aliasing (FXAA 3.11 Quality)
# ---------------------------------------------------------------------------


class FXAAPass(PostShader):
    """FXAA 3.11 quality luma-based subpixel & span-search edge anti-aliasing (`PostShader`)."""

    def __init__(
        self,
        edge_threshold: float = 0.125,
        edge_threshold_min: float = 0.0312,
        subpixel_quality: float = 0.75,
    ) -> None:
        super().__init__()
        self.edge_threshold = edge_threshold
        self.edge_threshold_min = edge_threshold_min
        self.subpixel_quality = subpixel_quality

    @staticmethod
    def _luma(rgb: Tensor) -> Tensor:
        return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    def _forward_pytorch(self, fb: Framebuffer) -> Framebuffer:
        dev = fb.color.device
        h, w = fb.height, fb.width
        rgb = fb.color[..., :3]

        px_i = torch.arange(w, dtype=torch.int64, device=dev).unsqueeze(0).expand(h, w)
        py_i = torch.arange(h, dtype=torch.int64, device=dev).unsqueeze(1).expand(h, w)
        xm1 = (px_i - 1).clamp(0, w - 1)
        xp1 = (px_i + 1).clamp(0, w - 1)
        ym1 = (py_i - 1).clamp(0, h - 1)
        yp1 = (py_i + 1).clamp(0, h - 1)

        luma = self._luma(rgb)
        luma_flat = luma.reshape(-1)

        def _gather_l(yy: Tensor, xx: Tensor) -> Tensor:
            return luma_flat[(yy * w + xx).reshape(-1)].reshape(h, w)

        l_m = luma
        l_n = _gather_l(ym1, px_i)
        l_s = _gather_l(yp1, px_i)
        l_w = _gather_l(py_i, xm1)
        l_e = _gather_l(py_i, xp1)

        l_min = torch.minimum(l_m, torch.minimum(torch.minimum(l_n, l_s), torch.minimum(l_w, l_e)))
        l_max = torch.maximum(l_m, torch.maximum(torch.maximum(l_n, l_s), torch.maximum(l_w, l_e)))
        l_range = l_max - l_min
        active = l_range >= torch.maximum(
            torch.full_like(l_max, float(self.edge_threshold_min)), l_max * self.edge_threshold
        )

        # Compact only active edge pixels for the 6-step span search (eliminates ~90% wasted work!)
        act_idx = torch.nonzero(active.reshape(-1), as_tuple=False).squeeze(-1)
        if act_idx.numel() == 0:
            return Framebuffer(color=fb.color.clone(), depth=fb.depth, vis_tri_id=fb.vis_tri_id)

        def _sel(t: Tensor) -> Tensor:
            return t.reshape(-1)[act_idx]

        lm_a = _sel(l_m)
        ln_a = _sel(l_n)
        ls_a = _sel(l_s)
        lw_a = _sel(l_w)
        le_a = _sel(l_e)
        lr_a = _sel(l_range)

        lnw_a = luma_flat[(ym1 * w + xm1).reshape(-1)[act_idx]]
        lne_a = luma_flat[(ym1 * w + xp1).reshape(-1)[act_idx]]
        lsw_a = luma_flat[(yp1 * w + xm1).reshape(-1)[act_idx]]
        lse_a = luma_flat[(yp1 * w + xp1).reshape(-1)[act_idx]]

        l_avg = (2.0 * (ln_a + ls_a + lw_a + le_a) + (lnw_a + lne_a + lsw_a + lse_a)) / 12.0
        sub_p = ((l_avg - lm_a).abs() / lr_a.clamp(min=1e-5)).clamp(0.0, 1.0)
        sub_s = _smoothstep(0.0, 1.0, sub_p)
        blend_sub = sub_s * sub_s * self.subpixel_quality

        edge_h = (
            (-2.0 * lw_a + lnw_a + lsw_a).abs()
            + 2.0 * (-2.0 * lm_a + ln_a + ls_a).abs()
            + (-2.0 * le_a + lne_a + lse_a).abs()
        )
        edge_v = (
            (-2.0 * ln_a + lnw_a + lne_a).abs()
            + 2.0 * (-2.0 * lm_a + lw_a + le_a).abs()
            + (-2.0 * ls_a + lsw_a + lse_a).abs()
        )
        is_horiz = edge_h >= edge_v

        l1 = torch.where(is_horiz, ln_a, lw_a)
        l2 = torch.where(is_horiz, ls_a, le_a)
        g1 = (l1 - lm_a).abs()
        g2 = (l2 - lm_a).abs()
        is_1_steep = g1 >= g2
        grad_scaled = 0.25 * torch.maximum(g1, g2)
        step_sign = torch.where(is_1_steep, torch.full_like(lm_a, -1.0), torch.full_like(lm_a, 1.0))
        l_local_avg = 0.5 * (torch.where(is_1_steep, l1, l2) + lm_a)
        is_m_less = lm_a < l_local_avg

        inv_w, inv_h = 1.0 / float(w), 1.0 / float(h)
        u_c = (_sel(px_i).to(torch.float32) + 0.5) * inv_w
        v_c = (_sel(py_i).to(torch.float32) + 0.5) * inv_h

        edge_u = u_c + torch.where(is_horiz, torch.zeros_like(u_c), 0.5 * step_sign * inv_w)
        edge_v_uv = v_c + torch.where(is_horiz, 0.5 * step_sign * inv_h, torch.zeros_like(v_c))
        tan_du = torch.where(is_horiz, torch.full_like(u_c, inv_w), torch.zeros_like(u_c))
        tan_dv = torch.where(is_horiz, torch.zeros_like(v_c), torch.full_like(v_c, inv_h))

        u_neg, v_neg = edge_u.clone(), edge_v_uv.clone()
        u_pos, v_pos = edge_u.clone(), edge_v_uv.clone()
        dl_neg = torch.zeros_like(lm_a)
        dl_pos = torch.zeros_like(lm_a)
        done_neg = torch.zeros_like(is_horiz)
        done_pos = torch.zeros_like(is_horiz)

        for mult in (1.0, 1.5, 2.0, 2.0, 2.0, 4.0):
            u_neg = torch.where(done_neg, u_neg, u_neg - tan_du * mult)
            v_neg = torch.where(done_neg, v_neg, v_neg - tan_dv * mult)
            s_neg = self._luma(_bilinear_sample_hwc(rgb, u_neg.clamp(0.0, 1.0), v_neg.clamp(0.0, 1.0))) - l_local_avg
            dl_neg = torch.where(done_neg, dl_neg, s_neg)
            done_neg = done_neg | (dl_neg.abs() >= grad_scaled)

            u_pos = torch.where(done_pos, u_pos, u_pos + tan_du * mult)
            v_pos = torch.where(done_pos, v_pos, v_pos + tan_dv * mult)
            s_pos = self._luma(_bilinear_sample_hwc(rgb, u_pos.clamp(0.0, 1.0), v_pos.clamp(0.0, 1.0))) - l_local_avg
            dl_pos = torch.where(done_pos, dl_pos, s_pos)
            done_pos = done_pos | (dl_pos.abs() >= grad_scaled)

        dist_neg = torch.where(is_horiz, u_c - u_neg, v_c - v_neg)
        dist_pos = torch.where(is_horiz, u_pos - u_c, v_pos - v_c)
        is_dir_neg = dist_neg < dist_pos
        dist_min = torch.minimum(dist_neg, dist_pos)
        span_len = (dist_neg + dist_pos).clamp(min=1e-6)
        dl_end = torch.where(is_dir_neg, dl_neg, dl_pos)

        good_span = (dl_end < 0.0) != is_m_less
        pixel_offset = torch.where(good_span, 0.5 - dist_min / span_len, torch.zeros_like(dist_min))
        final_offset = torch.maximum(pixel_offset, blend_sub)

        out_u = (u_c + torch.where(is_horiz, torch.zeros_like(u_c), final_offset * step_sign * inv_w)).clamp(0.0, 1.0)
        out_v = (v_c + torch.where(is_horiz, final_offset * step_sign * inv_h, torch.zeros_like(v_c))).clamp(0.0, 1.0)
        sampled_act = _bilinear_sample_hwc(rgb, out_u, out_v)

        aa_rgb = rgb.reshape(-1, 3).scatter(0, act_idx.unsqueeze(-1).expand(-1, 3), sampled_act).reshape(h, w, 3)
        return Framebuffer(
            color=torch.cat([aa_rgb, fb.color[..., 3:4]], dim=-1),
            depth=fb.depth,
            vis_tri_id=fb.vis_tri_id,
        )

    def forward(self, fb: Framebuffer, **uniforms: Any) -> Framebuffer:
        if (
            _mk.METAL_ENABLED
            and fb.device.type == "mps"
            and torch.backends.mps.is_available()
            and not (torch.is_grad_enabled() and fb.color.requires_grad)
        ):
            h, w = fb.height, fb.width
            in_c = fb.color.detach().contiguous()
            out_c = torch.empty((h, w, 4), dtype=torch.float32, device=fb.device)
            lib = get_metal_gi_post_library()
            lib.fxaa_msl(
                in_c,
                out_c,
                [w, h],
                [float(self.edge_threshold), float(self.edge_threshold_min), float(self.subpixel_quality)],
                threads=(((w + 15) // 16) * 16, ((h + 15) // 16) * 16),
                group_size=(16, 16),
            )
            return Framebuffer(color=out_c, depth=fb.depth, vis_tri_id=fb.vis_tri_id)

        return self._forward_pytorch(fb)


# ---------------------------------------------------------------------------
# 6. DeferredGIPipeline: Unified Screen-Space GI, TAA & Post-FX Pipeline
# ---------------------------------------------------------------------------


class DeferredGIPipeline(nn.Module):
    """High-level Deferred GI, TAA & Post-FX pipeline:
    `GTAOPass -> SSRPass -> VolumetricFogPass -> (optional HDR TAAPass) -> Bloom -> ACES -> Vignette -> (TAA / FXAA)`.
    """

    def __init__(
        self,
        gtao: GTAOPass | None = None,
        ssr: SSRPass | None = None,
        volumetric_fog: VolumetricFogPass | None = None,
        bloom: BloomPass | None = None,
        tonemap: ACESTonemapPass | None = None,
        vignette: VignettePass | None = None,
        taa: TAAPass | None = None,
        fxaa: FXAAPass | None = None,
        enable_gtao: bool = True,
        enable_ssr: bool = True,
        enable_fog: bool = True,
        enable_bloom: bool = True,
        enable_tonemap: bool = True,
        enable_vignette: bool = True,
        enable_taa: bool = False,
        enable_fxaa: bool = True,
    ) -> None:
        super().__init__()
        self.gtao = gtao if gtao is not None else GTAOPass()
        self.ssr = ssr if ssr is not None else SSRPass()
        self.volumetric_fog = volumetric_fog if volumetric_fog is not None else VolumetricFogPass()
        self.bloom = bloom if bloom is not None else BloomPass(threshold=1.05, soft_knee=0.35, intensity=0.32, levels=3)
        self.tonemap = tonemap if tonemap is not None else ACESTonemapPass(exposure=1.0, gamma=2.2)
        self.vignette = vignette if vignette is not None else VignettePass(strength=0.18)
        self.taa = taa
        self.fxaa = fxaa if fxaa is not None else FXAAPass()

        self.enable_gtao = enable_gtao
        self.enable_ssr = enable_ssr
        self.enable_fog = enable_fog
        self.enable_bloom = enable_bloom
        self.enable_tonemap = enable_tonemap
        self.enable_vignette = enable_vignette
        self.enable_taa = enable_taa or (taa is not None)
        self.enable_fxaa = enable_fxaa

    def _run_hdr_post(self, color: Tensor, depth: Tensor, vis_tri_id: Tensor | None) -> Framebuffer:
        fb = Framebuffer(color=color, depth=depth, vis_tri_id=vis_tri_id)
        if (
            self.enable_tonemap
            and _mk.METAL_ENABLED
            and fb.device.type == "mps"
            and torch.backends.mps.is_available()
            and not (torch.is_grad_enabled() and color.requires_grad)
        ):
            bloom_p = (
                (self.bloom.threshold, self.bloom.soft_knee, self.bloom.intensity, self.bloom.levels)
                if self.enable_bloom
                else None
            )
            aces_p = (self.tonemap.exposure, self.tonemap.gamma)
            vig_s = self.vignette.strength if self.enable_vignette else None
            fused = _mk.metal_post_process(color, bloom_p, aces_p, vig_s)
            if fused is not None:
                return Framebuffer(color=fused, depth=depth, vis_tri_id=vis_tri_id)

        if self.enable_bloom:
            fb = self.bloom(fb)
        if self.enable_tonemap:
            fb = self.tonemap(fb)
        if self.enable_vignette:
            fb = self.vignette(fb)
        return fb

    def forward(
        self,
        gbuf: Any,
        camera: Camera,
        shadow_map: ShadowMap | None = None,
        sun_color: tuple[float, float, float] | Tensor = (14.0, 12.2, 9.8),
        sun_dir: tuple[float, float, float] | Tensor | None = None,
        taa_jitter: tuple[float, float] = (0.0, 0.0),
        taa_reset: bool = False,
    ) -> Framebuffer:
        dev = gbuf.color.device
        vis_tri_id = getattr(gbuf, "vis_tri_id", None)
        use_taa = self.enable_taa and (self.taa is not None)
        # Rotate GI lattice phase across frames when TAA is active so temporal accumulation smooths spatial jitter!
        f_idx = int(self.taa.frame_count) if (use_taa and self.taa is not None and not taa_reset) else 0

        if _can_use_metal(dev, gbuf, camera, shadow_map, sun_color, sun_dir):
            curr = gbuf
            if self.enable_gtao:
                col_ao, _ = self.gtao._compute_metal(curr, camera, emit_ao_copy=False, frame_idx=f_idx)
                curr = _wrap_gi_output(curr, col_ao)
            if self.enable_ssr:
                col_ssr, _ = self.ssr._compute_metal(curr, camera, emit_ssr_diff=False, frame_idx=f_idx)
                curr = _wrap_gi_output(curr, col_ssr)
            if self.enable_fog and (shadow_map is not None or sun_dir is not None):
                col_fog, _ = self.volumetric_fog._compute_metal(
                    curr, camera, shadow_map, sun_color, sun_dir, emit_fog_copy=False, frame_idx=f_idx
                )
                curr = _wrap_gi_output(curr, col_fog)

            fb = self._run_hdr_post(curr.color, gbuf.depth, vis_tri_id)
            if use_taa and self.taa is not None:
                fb = self.taa(fb, camera, jitter=taa_jitter, reset=taa_reset)
            elif self.enable_fxaa:
                fb = self.fxaa(fb)
            return fb

        curr_py: Any = gbuf
        if self.enable_gtao:
            curr_py = self.gtao(curr_py, camera, frame_idx=f_idx)
        if self.enable_ssr:
            curr_py = self.ssr(curr_py, camera, frame_idx=f_idx)
        if self.enable_fog and (shadow_map is not None or sun_dir is not None):
            curr_py = self.volumetric_fog(
                curr_py, camera, shadow_map=shadow_map, sun_color=sun_color, sun_dir=sun_dir, frame_idx=f_idx
            )

        fb = self._run_hdr_post(curr_py.color, gbuf.depth, vis_tri_id)
        if use_taa and self.taa is not None:
            fb = self.taa(fb, camera, jitter=taa_jitter, reset=taa_reset)
        elif self.enable_fxaa:
            fb = self.fxaa(fb)
        return fb


__all__ = [
    "DeferredGIPipeline",
    "FXAAPass",
    "GIFramebuffer",
    "GTAOPass",
    "SSRPass",
    "TAAPass",
    "VolumetricFogPass",
    "clear_gi_caches",
    "get_metal_gi_post_library",
]
