"""Showcase 04: Hybrid 1024x1024 9-Tap PCF Shadow Mapping (Meshes + Raymarched SDF Sculpture).

Demonstrates TorchGFX's unified [0, 1] NDC shadow pipeline (`torchgfx.shadows`):
- `ShadowMapPass` renders both triangle meshes (`Mesh.torus`, `Mesh.cube`, `Mesh.uv_sphere`,
  architectural pedestal) AND an animated raymarched CSG SDF sculpture (`RayShader`) into a
  single orthographic shadow depth buffer (with zero-sync JIT MSL kernels on Apple Metal MPS).
- `ShadowedBlinnPhongShader` & `sample_shadow_pcf` shade all receivers with slope-scaled
  normal-offset bias and 9-tap hardware-style `sampler2DShadow` PCF, producing crisp, acne-free,
  contact-accurate soft shadows across both rasterized meshes and raymarched SDF surfaces.
- Finished with multi-scale `BloomPass`, `ACESTonemapPass`, and `VignettePass`.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import math
from pathlib import Path
import time
from typing import Any
import torch
from torch import Tensor

import torchgfx as gfx
from torchgfx.shadows import (
    DirectionalShadowLight,
    ShadowMap,
    ShadowMapPass,
    ShadowedBlinnPhongShader,
    sample_shadow_pcf,
)

_MSL_CARVED_SCULPTURE_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

inline float safe_inv_f(float x) {
    float s = (fabs(x) < 1e-8f) ? ((x >= 0.0f) ? 1e-8f : -1e-8f) : x;
    return 1.0f / s;
}

inline float3 safe_inv3(float3 v) {
    return float3(safe_inv_f(v.x), safe_inv_f(v.y), safe_inv_f(v.z));
}

inline float op_smooth_union_msl(float d1, float d2, float k) {
    float h = clamp(0.5f + 0.5f * (d2 - d1) / k, 0.0f, 1.0f);
    return d2 * (1.0f - h) + d1 * h - k * h * (1.0f - h);
}

inline float eval_carved_sdf(
    float3 p,
    float3 center_off,
    float3 box_ext,
    float twist_s,
    float3 orb0,
    float3 orb1,
    float3 orb2
) {
    float3 q = p - center_off;
    float angle = q.y * twist_s;
    float c = cos(angle);
    float s = sin(angle);
    float3 q_twist = float3(c * q.x - s * q.z, q.y, s * q.x + c * q.z);

    float3 bq = fabs(q_twist) - box_ext;
    float outside = length(max(bq, float3(0.0f)));
    float inside = min(max(bq.x, max(bq.y, bq.z)), 0.0f);
    float outer_box = (outside + inside) - 0.06f;

    float inner_cavity = length(q) - 0.43f;
    float tunnel_x = length(float2(q_twist.y, q_twist.z)) - 0.24f;
    float tunnel_z = length(float2(q_twist.x, q_twist.y)) - 0.24f;
    float cut_d = min(inner_cavity, min(tunnel_x, tunnel_z));
    float carved = max(outer_box, -cut_d);

    float d0 = length(q - orb0) - 0.22f;
    float d1 = length(q - orb1) - 0.22f;
    float d2 = length(q - orb2) - 0.22f;

    float sculp = op_smooth_union_msl(carved, d0, 0.20f);
    sculp = op_smooth_union_msl(sculp, d1, 0.20f);
    sculp = op_smooth_union_msl(sculp, d2, 0.20f);
    return sculp;
}

kernel void render_carved_shadow_msl(
    device float*         out_depth  [[buffer(0)]],
    device const float*   light_view [[buffer(1)]],
    device const float*   light_vp   [[buffer(2)]],
    device const float*   light_eye  [[buffer(3)]],
    device const float*   orb_buf    [[buffer(4)]],
    device const float*   sculp_cfg  [[buffer(5)]],
    constant const long*  pi         [[buffer(6)]],
    constant const float* pf         [[buffer(7)]],
    uint2                 gid        [[thread_position_in_grid]]
) {
    int width  = int(pi[0]);
    int height = int(pi[1]);
    int px_i = int(gid.x);
    int py_i = int(gid.y);
    if (px_i >= width || py_i >= height) {
        return;
    }

    float ortho_ext = pf[0];
    float near_val  = pf[1];
    float far_val   = pf[2];
    float hit_eps   = pf[3];
    float twist_s   = pf[4];
    float3 b_min    = float3(pf[5], pf[6], pf[7]);
    float3 b_max    = float3(pf[8], pf[9], pf[10]);

    float u = (float(px_i) + 0.5f) / float(width);
    float v = (float(py_i) + 0.5f) / float(height);
    float x_ndc = u * 2.0f - 1.0f;
    float y_ndc = 1.0f - v * 2.0f;

    float3 x_axis = float3(light_view[0], light_view[1], light_view[2]);
    float3 y_axis = float3(light_view[4], light_view[5], light_view[6]);
    float3 z_axis = float3(light_view[8], light_view[9], light_view[10]);
    float3 eye    = float3(light_eye[0], light_eye[1], light_eye[2]);

    float3 ro = eye + (x_ndc * ortho_ext) * x_axis + (y_ndc * ortho_ext) * y_axis;
    float3 rd_raw = -z_axis;
    float3 rd = rd_raw / max(length(rd_raw), 1e-8f);

    float3 inv_rd = safe_inv3(rd);
    float3 t0 = (b_min - ro) * inv_rd;
    float3 t1 = (b_max - ro) * inv_rd;
    float3 tsmall = min(t0, t1);
    float3 tbig   = max(t0, t1);
    float t_enter = max(max(tsmall.x, max(tsmall.y, tsmall.z)), near_val);
    float t_exit  = min(min(tbig.x, min(tbig.y, tbig.z)), far_val);
    if (t_exit < t_enter) {
        return;
    }

    float3 center_off = float3(sculp_cfg[21], sculp_cfg[22], sculp_cfg[23]);
    float3 box_ext    = float3(sculp_cfg[24], sculp_cfg[25], sculp_cfg[26]);
    float3 orb0       = float3(orb_buf[0], orb_buf[1], orb_buf[2]);
    float3 orb1       = float3(orb_buf[3], orb_buf[4], orb_buf[5]);
    float3 orb2       = float3(orb_buf[6], orb_buf[7], orb_buf[8]);

    int max_steps = int(pi[2]);
    float t = t_enter;
    bool hit = false;
    for (int step = 0; step < max_steps; ++step) {
        float d = eval_carved_sdf(ro + t * rd, center_off, box_ext, twist_s, orb0, orb1, orb2);
        if (d < hit_eps) {
            hit = true;
            break;
        }
        t += d;
        if (t > t_exit) {
            break;
        }
    }
    if (!hit) {
        return;
    }

    float3 hit_pos = ro + t * rd;
    float cz = light_vp[8] * hit_pos.x + light_vp[9] * hit_pos.y + light_vp[10] * hit_pos.z + light_vp[11];
    float cw = max(light_vp[12] * hit_pos.x + light_vp[13] * hit_pos.y + light_vp[14] * hit_pos.z + light_vp[15], 1e-7f);
    float hit_ndc_z = clamp(cz / cw, 0.0f, 1.0f);

    int pix = py_i * width + px_i;
    float prev_z = out_depth[pix];
    if (hit_ndc_z < prev_z) {
        out_depth[pix] = hit_ndc_z;
    }
}

kernel void render_carved_camera_msl(
    device const float4*  in_color   [[buffer(0)]],
    device const float*   in_depth   [[buffer(1)]],
    device float4*        out_color  [[buffer(2)]],
    device float*         out_depth  [[buffer(3)]],
    device const float*   cam_view   [[buffer(4)]],
    device const float*   cam_vp     [[buffer(5)]],
    device const float*   cam_eye    [[buffer(6)]],
    device const float*   ldir_buf   [[buffer(7)]],
    device const float*   orb_buf    [[buffer(8)]],
    device const float*   sculp_cfg  [[buffer(9)]],
    device const float*   sm_depth   [[buffer(10)]],
    device const float*   sm_vp      [[buffer(11)]],
    device const float*   sm_ldir    [[buffer(12)]],
    constant const long*  pi         [[buffer(13)]],
    constant const float* pf         [[buffer(14)]],
    uint2                 gid        [[thread_position_in_grid]]
) {
    int width  = int(pi[0]);
    int height = int(pi[1]);
    int px_i = int(gid.x);
    int py_i = int(gid.y);
    if (px_i >= width || py_i >= height) {
        return;
    }
    int pix = py_i * width + px_i;

    int max_steps   = int(pi[2]);
    int depth_test  = int(pi[3]);
    int depth_write = int(pi[4]);
    int has_smap    = int(pi[5]);
    int sm_w        = int(pi[6]);
    int sm_h        = int(pi[7]);

    float aspect       = pf[0];
    float tan_half_fov = pf[1];
    float near_val     = pf[2];
    float max_dist_val = pf[3];
    float hit_eps      = pf[4];
    float anim_t       = pf[5];
    float twist_s      = pf[6];
    float3 b_min       = float3(pf[7], pf[8], pf[9]);
    float3 b_max       = float3(pf[10], pf[11], pf[12]);

    float u = (float(px_i) + 0.5f) / float(width);
    float v = (float(py_i) + 0.5f) / float(height);
    float x_ndc = u * 2.0f - 1.0f;
    float y_ndc = 1.0f - v * 2.0f;

    float3 dv_raw = float3(x_ndc * aspect * tan_half_fov, y_ndc * tan_half_fov, -1.0f);
    float3 dir_view = dv_raw / max(length(dv_raw), 1e-8f);

    float3 cam_x = float3(cam_view[0], cam_view[1], cam_view[2]);
    float3 cam_y = float3(cam_view[4], cam_view[5], cam_view[6]);
    float3 cam_z = float3(cam_view[8], cam_view[9], cam_view[10]);
    float3 rd_raw = dir_view.x * cam_x + dir_view.y * cam_y + dir_view.z * cam_z;
    float3 rd = rd_raw / max(length(rd_raw), 1e-8f);
    float3 ro = float3(cam_eye[0], cam_eye[1], cam_eye[2]);

    float3 raw_ld = float3(ldir_buf[0], ldir_buf[1], ldir_buf[2]);
    float3 light_dir = raw_ld / max(length(raw_ld), 1e-8f);

    float prev_depth = in_depth[pix];
    float4 base_col  = in_color[pix];
    if (prev_depth >= 1.0f - 1e-6f) {
        float3 horizon = float3(sculp_cfg[0], sculp_cfg[1], sculp_cfg[2]);
        float3 zenith  = float3(sculp_cfg[3], sculp_cfg[4], sculp_cfg[5]);
        float3 sun_col = float3(sculp_cfg[6], sculp_cfg[7], sculp_cfg[8]);
        float up_t = clamp(rd.y * 0.5f + 0.5f, 0.0f, 1.0f);
        float w_sky = pow(up_t, 0.75f);
        float3 sky = zenith * w_sky + horizon * (1.0f - w_sky);
        float sun_dot = max(dot(rd, light_dir), 0.0f);
        sky += sun_col * pow(sun_dot, 48.0f) * 0.60f;
        base_col = float4(sky, 1.0f);
    }

    // Ray-AABB early reject against expanded sculpture bounds
    float3 inv_rd = safe_inv3(rd);
    float3 t0 = (b_min - ro) * inv_rd;
    float3 t1 = (b_max - ro) * inv_rd;
    float3 tsmall = min(t0, t1);
    float3 tbig   = max(t0, t1);
    float t_enter = max(max(tsmall.x, max(tsmall.y, tsmall.z)), near_val);
    float t_exit  = min(min(tbig.x, min(tbig.y, tbig.z)), max_dist_val);
    if (t_exit < t_enter) {
        out_color[pix] = base_col;
        if (depth_write != 0) {
            out_depth[pix] = prev_depth;
        }
        return;
    }

    float3 center_off = float3(sculp_cfg[21], sculp_cfg[22], sculp_cfg[23]);
    float3 box_ext    = float3(sculp_cfg[24], sculp_cfg[25], sculp_cfg[26]);
    float3 orb0       = float3(orb_buf[0], orb_buf[1], orb_buf[2]);
    float3 orb1       = float3(orb_buf[3], orb_buf[4], orb_buf[5]);
    float3 orb2       = float3(orb_buf[6], orb_buf[7], orb_buf[8]);

    // Start at near_val to match sphere_trace step trajectory bit-for-bit
    float t = near_val;
    bool hit = false;
    for (int step = 0; step < max_steps; ++step) {
        float d = eval_carved_sdf(ro + t * rd, center_off, box_ext, twist_s, orb0, orb1, orb2);
        if (d < hit_eps) {
            hit = true;
            break;
        }
        t += d;
        if (t > max_dist_val) {
            break;
        }
    }

    if (!hit) {
        out_color[pix] = base_col;
        if (depth_write != 0) {
            out_depth[pix] = prev_depth;
        }
        return;
    }

    float3 p = ro + t * rd;
    float cz = cam_vp[8] * p.x + cam_vp[9] * p.y + cam_vp[10] * p.z + cam_vp[11];
    float cw = max(cam_vp[12] * p.x + cam_vp[13] * p.y + cam_vp[14] * p.z + cam_vp[15], 1e-7f);
    float hit_ndc_z = clamp(cz / cw, 0.0f, 1.0f);

    if (depth_test != 0 && hit_ndc_z > prev_depth) {
        out_color[pix] = base_col;
        if (depth_write != 0) {
            out_depth[pix] = prev_depth;
        }
        return;
    }

    // 4-tap tetrahedron normal
    const float eps = 1e-3f;
    float dn0 = eval_carved_sdf(p + float3( eps, -eps, -eps), center_off, box_ext, twist_s, orb0, orb1, orb2);
    float dn1 = eval_carved_sdf(p + float3(-eps, -eps,  eps), center_off, box_ext, twist_s, orb0, orb1, orb2);
    float dn2 = eval_carved_sdf(p + float3(-eps,  eps, -eps), center_off, box_ext, twist_s, orb0, orb1, orb2);
    float dn3 = eval_carved_sdf(p + float3( eps,  eps,  eps), center_off, box_ext, twist_s, orb0, orb1, orb2);
    float3 grad = float3( 1.0f, -1.0f, -1.0f) * dn0
                + float3(-1.0f, -1.0f,  1.0f) * dn1
                + float3(-1.0f,  1.0f, -1.0f) * dn2
                + float3( 1.0f,  1.0f,  1.0f) * dn3;
    float3 n = grad / max(length(grad), 1e-8f);

    // 4-tap SDF ambient occlusion
    float occ = 0.0f;
    float weight = 1.0f;
    for (int i = 0; i < 4; ++i) {
        float h = 0.02f + 0.11f * float(i) / 3.0f;
        float d_ao = eval_carved_sdf(p + h * n, center_off, box_ext, twist_s, orb0, orb1, orb2);
        occ += max(h - d_ao, 0.0f) * weight;
        weight *= 0.72f;
    }
    float ao = clamp(1.0f - 2.5f * occ, 0.0f, 1.0f);

    // 14-step SDF soft self-shadow
    float sdf_vis = 1.0f;
    float ts = 0.03f;
    float3 s_ro = p + n * 0.02f;
    for (int i = 0; i < 14; ++i) {
        float h = eval_carved_sdf(s_ro + ts * light_dir, center_off, box_ext, twist_s, orb0, orb1, orb2);
        sdf_vis = min(sdf_vis, clamp(14.0f * h / max(ts, 1e-4f), 0.0f, 1.0f));
        ts = min(ts + clamp(h, 0.02f, 0.45f), 8.0f);
    }
    sdf_vis = clamp(sdf_vis, 0.0f, 1.0f);

    // Optional 9-tap separable bilinear-compare PCF against hybrid shadow map
    float vis = sdf_vis;
    if (has_smap != 0) {
        float3 raw_sm_ld = float3(sm_ldir[0], sm_ldir[1], sm_ldir[2]);
        float3 sm_l = raw_sm_ld / max(length(raw_sm_ld), 1e-8f);
        float cos_t = clamp(dot(n, sm_l), 0.0f, 1.0f);
        float sin_t = sqrt(max(1.0f - cos_t * cos_t, 0.0f));
        float3 b_pos = p + n * (0.02f * sin_t);
        bool sm_persp = length(float3(sm_vp[12], sm_vp[13], sm_vp[14])) > 1e-5f;
        float sm_zscale = length(float3(sm_vp[8], sm_vp[9], sm_vp[10]));
        float bias_scale = (!sm_persp && sm_zscale > 1e-8f && sm_zscale < 0.04f)
            ? clamp(20.0f * sm_zscale, 0.01f, 1.0f)
            : 1.0f;
        float d_bias = (0.0035f * bias_scale) * (1.5f - cos_t);

        float sx = sm_vp[0] * b_pos.x + sm_vp[1] * b_pos.y + sm_vp[2] * b_pos.z + sm_vp[3];
        float sy = sm_vp[4] * b_pos.x + sm_vp[5] * b_pos.y + sm_vp[6] * b_pos.z + sm_vp[7];
        float sz_c = sm_vp[8] * b_pos.x + sm_vp[9] * b_pos.y + sm_vp[10] * b_pos.z + sm_vp[11];
        float sw = sm_vp[12] * b_pos.x + sm_vp[13] * b_pos.y + sm_vp[14] * b_pos.z + sm_vp[15];
        float sw_safe = (fabs(sw) < 1e-7f) ? 1.0f : sw;
        float nx = sx / sw_safe;
        float ny = sy / sw_safe;
        float nz = sz_c / sw_safe;

        float map_vis = 1.0f;
        if (sw > 0.0f && nx >= -1.0f && nx <= 1.0f && ny >= -1.0f && ny <= 1.0f && nz >= 0.0f && nz <= 1.0f) {
            float su = (nx + 1.0f) * 0.5f;
            float sv = (1.0f - ny) * 0.5f;
            float z_test = nz - d_bias;

            float tx = su * float(sm_w) - 0.5f;
            float ty = sv * float(sm_h) - 0.5f;
            int ix_base = int(floor(tx));
            int iy_base = int(floor(ty));
            float fx = tx - float(ix_base);
            float fy = ty - float(iy_base);

            const float inv3 = 1.0f / 3.0f;
            float wx[4] = { (1.0f - fx) * inv3, inv3, inv3, fx * inv3 };
            float wy[4] = { (1.0f - fy) * inv3, inv3, inv3, fy * inv3 };

            float acc = 0.0f;
            for (int oy = 0; oy < 4; ++oy) {
                int iy = iy_base - 1 + oy;
                bool in_y = (iy >= 0) && (iy < sm_h);
                int row_off = clamp(iy, 0, sm_h - 1) * sm_w;
                for (int ox = 0; ox < 4; ++ox) {
                    int ix = ix_base - 1 + ox;
                    bool in_tex = in_y && (ix >= 0) && (ix < sm_w);
                    float sampled_z = sm_depth[row_off + clamp(ix, 0, sm_w - 1)];
                    float tap_lit = (!in_tex || (z_test <= sampled_z)) ? 1.0f : 0.0f;
                    acc += (wx[ox] * wy[oy]) * tap_lit;
                }
            }
            map_vis = clamp(acc, 0.0f, 1.0f);
        }
        vis = min(sdf_vis, map_vis);
    }

    float3 sculp_gold = float3(sculp_cfg[9],  sculp_cfg[10], sculp_cfg[11]);
    float3 sculp_cyan = float3(sculp_cfg[12], sculp_cfg[13], sculp_cfg[14]);
    float3 light_rgb  = float3(sculp_cfg[15], sculp_cfg[16], sculp_cfg[17]);
    float3 rim_rgb    = float3(sculp_cfg[18], sculp_cfg[19], sculp_cfg[20]);

    float3 view_v = -rd;
    float hue_t = clamp(0.5f + 0.5f * sin((p.y - 0.40f) * 3.6f + anim_t * 1.8f), 0.0f, 1.0f);
    float3 albedo = hue_t * sculp_gold + (1.0f - hue_t) * sculp_cyan;

    float ndotl = max(dot(n, light_dir), 0.0f);
    float3 hv_raw = light_dir + view_v;
    float3 half_v = hv_raw / max(length(hv_raw), 1e-8f);
    float ndoth = max(dot(n, half_v), 0.0f);

    float3 ambient = albedo * (0.16f * ao);
    float3 diffuse = albedo * light_rgb * ndotl * vis;
    float gate = (ndotl > 0.0f) ? 1.0f : 0.0f;
    float3 spec = light_rgb * (0.90f * pow(ndoth, 68.0f)) * vis * gate;
    float omv = 1.0f - clamp(dot(n, view_v), 0.0f, 1.0f);
    float3 rim = rim_rgb * ((omv * omv * omv) * 0.24f);

    out_color[pix] = float4(ambient + diffuse + spec + rim, 1.0f);
    if (depth_write != 0) {
        out_depth[pix] = hit_ndc_z;
    }
}
"""


@lru_cache(maxsize=1)
def _get_carved_sculpture_metal_lib() -> Any:
    if not torch.backends.mps.is_available():
        raise RuntimeError("CarvedSculptureRayShader Metal kernels require an available MPS backend.")
    return torch.mps.compile_shader(_MSL_CARVED_SCULPTURE_SOURCE)


def _extract_bounds_floats(
    bounds: Any,
    fallback: tuple[tuple[float, float, float], tuple[float, float, float]],
) -> tuple[float, float, float, float, float, float]:
    if bounds is None:
        return (-1e6, -1e6, -1e6, 1e6, 1e6, 1e6)
    if isinstance(bounds, (int, float)):
        r = abs(float(bounds))
        return (-r, -r, -r, r, r, r)
    if isinstance(bounds, (tuple, list)) and len(bounds) == 2:
        b0, b1 = bounds
        if not isinstance(b0, Tensor) and not isinstance(b1, Tensor):
            return (
                min(float(b0[0]), float(b1[0])),
                min(float(b0[1]), float(b1[1])),
                min(float(b0[2]), float(b1[2])),
                max(float(b0[0]), float(b1[0])),
                max(float(b0[1]), float(b1[1])),
                max(float(b0[2]), float(b1[2])),
            )
    fb0, fb1 = fallback
    return (fb0[0], fb0[1], fb0[2], fb1[0], fb1[1], fb1[2])


class CarvedSculptureRayShader(gfx.RayShader):
    """Animated hollow CSG twisted box + orbiting metaballs casting & receiving PCF shadows."""

    sdf_bounds = ((-1.02, -0.30, -1.02), (1.02, 1.68, 1.02))

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.register_buffer("horizon", torch.tensor([0.07, 0.09, 0.17], device=device))
        self.register_buffer("zenith", torch.tensor([0.015, 0.02, 0.055], device=device))
        self.register_buffer("sun_col", torch.tensor([1.45, 1.02, 0.62], device=device))
        self.register_buffer("sculp_gold", torch.tensor([1.08, 0.56, 0.18], device=device))
        self.register_buffer("sculp_cyan", torch.tensor([0.20, 0.80, 0.98], device=device))
        self.register_buffer("light_rgb", torch.tensor([1.65, 1.48, 1.28], device=device))
        self.register_buffer("rim_rgb", torch.tensor([0.32, 0.64, 1.08], device=device))
        self.register_buffer("center_offset", torch.tensor([0.0, 0.68, 0.0], device=device))
        self.register_buffer("box_extents", torch.tensor([0.44, 0.50, 0.44], device=device))
        self.register_buffer("_dummy_f", torch.zeros((16,), dtype=torch.float32, device=device))

        cfg_tensor = torch.cat(
            [
                self.horizon,
                self.zenith,
                self.sun_col,
                self.sculp_gold,
                self.sculp_cyan,
                self.light_rgb,
                self.rim_rgb,
                self.center_offset,
                self.box_extents,
            ],
            dim=0,
        ).contiguous()
        self.register_buffer("_sculp_cfg_buf", cfg_tensor)

    @staticmethod
    def compute_orb_centers(anim_t: float, device: torch.device) -> Tensor:
        """Precompute (3, 3) orbiting SDF metaball offsets once per frame (zero inner-loop allocs)."""
        pts = []
        for i in range(3):
            a = anim_t * 1.5 + i * (2.0 * math.pi / 3.0)
            pts.append([0.65 * math.cos(a), 0.26 * math.sin(a * 1.5 + i), 0.65 * math.sin(a)])
        return torch.tensor(pts, dtype=torch.float32, device=device)

    def _packed_cfg_buf(self) -> Tensor:
        return self._sculp_cfg_buf

    def render_shadow_metal(
        self,
        depth_buf: Tensor,
        light: DirectionalShadowLight,
        sdf_bounds: Any = None,
        max_steps: int = 48,
        hit_eps: float = 1.5e-3,
        **sdf_uniforms: Any,
    ) -> Tensor:
        """Single-dispatch JIT Metal orthographic SDF shadow depth kernel (zero CPU-GPU syncs)."""
        height, width = int(depth_buf.shape[0]), int(depth_buf.shape[1])
        out_depth = depth_buf.detach().clone().contiguous()

        l_view = light.view.detach().contiguous()
        l_vp = light.light_vp.detach().contiguous()
        l_eye = light.eye.detach().contiguous()
        orb_t: Tensor = sdf_uniforms["orb_centers"]
        orb_c = orb_t.detach().contiguous()

        ext_f = float(light.ortho_extent) if isinstance(light.ortho_extent, (int, float)) else float(light.ortho_extent.item())
        near_f = float(light.near) if isinstance(light.near, (int, float)) else float(light.near.item())
        far_f = float(light.far) if isinstance(light.far, (int, float)) else float(light.far.item())
        twist_s = float(sdf_uniforms.get("twist_s", 0.7))

        b0x, b0y, b0z, b1x, b1y, b1z = _extract_bounds_floats(
            sdf_bounds if sdf_bounds is not None else self.sdf_bounds,
            self.sdf_bounds,
        )

        pi_list = [width, height, int(max_steps)]
        pf_list = [ext_f, near_f, far_f, float(hit_eps), twist_s, b0x, b0y, b0z, b1x, b1y, b1z]

        num_tx = (width + 15) // 16
        num_ty = (height + 15) // 16
        lib = _get_carved_sculpture_metal_lib()
        lib.render_carved_shadow_msl(
            out_depth,
            l_view,
            l_vp,
            l_eye,
            orb_c,
            self._packed_cfg_buf(),
            pi_list,
            pf_list,
            threads=(num_tx * 16, num_ty * 16),
            group_size=(16, 16),
        )
        return out_depth

    def render_metal(
        self,
        fb: gfx.Framebuffer,
        camera: gfx.Camera,
        max_steps: int = 60,
        max_dist: float = 28.0,
        hit_eps: float = 1.5e-3,
        depth_test: bool = True,
        depth_write: bool = True,
        **uniforms: Any,
    ) -> gfx.Framebuffer:
        """Single-dispatch JIT Metal camera raymarch + sky + AO + soft shadow + 9-tap PCF shader."""
        dev = fb.device
        height, width = fb.height, fb.width

        in_col = fb.color.detach()
        in_col_c = in_col if in_col.is_contiguous() else in_col.contiguous()
        in_dep = fb.depth.detach()
        in_dep_c = in_dep if in_dep.is_contiguous() else in_dep.contiguous()

        out_col = torch.empty((height, width, 4), dtype=torch.float32, device=dev)
        if depth_write:
            out_dep = torch.empty((height, width), dtype=torch.float32, device=dev)
            out_dep_buf = out_dep
        else:
            out_dep = fb.depth
            out_dep_buf = self._dummy_f

        cam_view = camera.view.detach().contiguous()
        cam_vp = camera.vp.detach().contiguous()
        cam_eye = camera.eye.detach().contiguous()

        ld_val = uniforms["light_dir"]
        ldir_buf = (
            ld_val.detach().contiguous()
            if isinstance(ld_val, Tensor)
            else torch.tensor(ld_val, dtype=torch.float32, device=dev)
        )
        orb_c = uniforms["orb_centers"].detach().contiguous()

        shadow_map: ShadowMap | None = uniforms.get("shadow_map")
        if shadow_map is not None:
            has_smap = 1
            sm_d = shadow_map.depth.detach()
            sm_depth_buf = sm_d if sm_d.is_contiguous() else sm_d.contiguous()
            sm_vp_buf = shadow_map.light_vp.detach().contiguous()
            sm_ldir_buf = shadow_map.light_dir.detach().contiguous()
            sm_h, sm_w = int(sm_d.shape[0]), int(sm_d.shape[1])
        else:
            has_smap = 0
            sm_depth_buf = self._dummy_f
            sm_vp_buf = self._dummy_f
            sm_ldir_buf = self._dummy_f
            sm_h, sm_w = 1, 1

        fov_f = float(camera.fov_y) if isinstance(camera.fov_y, (int, float)) else float(camera.fov_y.item())
        tan_half = math.tan(fov_f * 0.5)
        anim_t = float(uniforms.get("time", 0.0))
        twist_s = float(uniforms.get("twist_s", 0.7))

        # Slightly padded sculpture bounds for conservative ray-AABB early rejection
        (b0x, b0y, b0z), (b1x, b1y, b1z) = self.sdf_bounds
        pad = 0.12

        pi_list = [
            width,
            height,
            int(max_steps),
            1 if depth_test else 0,
            1 if depth_write else 0,
            has_smap,
            sm_w,
            sm_h,
        ]
        pf_list = [
            float(camera.aspect),
            tan_half,
            float(camera.near),
            float(min(max_dist, camera.far)),
            float(hit_eps),
            anim_t,
            twist_s,
            b0x - pad,
            b0y - pad,
            b0z - pad,
            b1x + pad,
            b1y + pad,
            b1z + pad,
        ]

        num_tx = (width + 15) // 16
        num_ty = (height + 15) // 16
        lib = _get_carved_sculpture_metal_lib()
        lib.render_carved_camera_msl(
            in_col_c,
            in_dep_c,
            out_col,
            out_dep_buf,
            cam_view,
            cam_vp,
            cam_eye,
            ldir_buf,
            orb_c,
            self._packed_cfg_buf(),
            sm_depth_buf,
            sm_vp_buf,
            sm_ldir_buf,
            pi_list,
            pf_list,
            threads=(num_tx * 16, num_ty * 16),
            group_size=(16, 16),
        )
        return gfx.Framebuffer(color=out_col, depth=out_dep, vis_tri_id=fb.vis_tri_id)

    def sdf(self, p: Tensor, **uniforms: Any) -> Tensor:
        twist_s = float(uniforms.get("twist_s", 0.7))
        orb_centers: Tensor = uniforms["orb_centers"]

        q = p - self.center_offset
        q_twist = gfx.op_twist_y(q, strength=twist_s)

        # Twisted rounded box hollowed by an inner sphere + cross-tunnels so sunlight beams through!
        outer_box = gfx.sd_box(q_twist, self.box_extents) - 0.06
        inner_cavity = gfx.sd_sphere(q, radius=0.43)
        tunnel_x = torch.linalg.vector_norm(q_twist[..., [1, 2]], dim=-1) - 0.24
        tunnel_z = torch.linalg.vector_norm(q_twist[..., [0, 1]], dim=-1) - 0.24
        carved = gfx.op_subtract(outer_box, gfx.op_union(inner_cavity, gfx.op_union(tunnel_x, tunnel_z)))

        diffs = q.unsqueeze(-2) - orb_centers
        orb_dists = torch.linalg.vector_norm(diffs, dim=-1) - 0.22
        sculp = gfx.op_smooth_union(carved, orb_dists[..., 0], k=0.20)
        sculp = gfx.op_smooth_union(sculp, orb_dists[..., 1], k=0.20)
        sculp = gfx.op_smooth_union(sculp, orb_dists[..., 2], k=0.20)
        return sculp

    def shade_miss(self, ray_origins: Tensor, ray_dirs: Tensor, screen_uv: Tensor, **uniforms: Any) -> Tensor:
        up_t = (ray_dirs[..., 1:2] * 0.5 + 0.5).clamp(0.0, 1.0)
        w = up_t ** 0.75
        sky = self.zenith * w + self.horizon * (1.0 - w)

        light_dir: Tensor = uniforms["light_dir"]
        sun_dot = (ray_dirs * light_dir).sum(dim=-1, keepdim=True).clamp(min=0.0)
        sky = sky + self.sun_col * (sun_dot ** 48.0) * 0.60
        return torch.cat([sky, torch.ones_like(sky[..., :1])], dim=-1)

    def shade_hits(self, hits: gfx.RayHitBatch, **uniforms: Any) -> Tensor:
        anim_t = float(uniforms.get("time", 0.0))
        twist_s = float(uniforms.get("twist_s", 0.7))
        orb_centers: Tensor = uniforms["orb_centers"]
        light_dir: Tensor = uniforms["light_dir"]
        shadow_map: ShadowMap | None = uniforms.get("shadow_map")

        p = hits.hit_pos
        n = hits.hit_normals
        v = -hits.hit_dirs

        hue_t = (0.5 + 0.5 * torch.sin((p[:, 1:2] - 0.40) * 3.6 + anim_t * 1.8)).clamp(0.0, 1.0)
        albedo = hue_t * self.sculp_gold + (1.0 - hue_t) * self.sculp_cyan

        sdf_fn = lambda x: self.sdf(x, twist_s=twist_s, orb_centers=orb_centers)
        ao = gfx.calc_ao(sdf_fn, p, n, steps=4).unsqueeze(-1)
        sdf_vis = gfx.calc_soft_shadow(sdf_fn, p + n * 0.02, light_dir, sharpness=14.0, steps=14).unsqueeze(-1)

        if shadow_map is not None:
            map_vis = sample_shadow_pcf(
                shadow_map, p, n, bias=0.0035, normal_bias=0.02, kernel_radius=1
            ).unsqueeze(-1)
            vis = torch.minimum(sdf_vis, map_vis)
        else:
            vis = sdf_vis

        ndotl = (n * light_dir).sum(dim=-1, keepdim=True).clamp(min=0.0)
        half_v = gfx.normalize(light_dir + v)
        ndoth = (n * half_v).sum(dim=-1, keepdim=True).clamp(min=0.0)

        ambient = albedo * (0.16 * ao)
        diffuse = albedo * self.light_rgb * ndotl * vis
        spec = self.light_rgb * (0.90 * (ndoth ** 68.0)) * vis * (ndotl > 0.0).to(torch.float32)
        fresnel = ((1.0 - (n * v).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)) ** 3.0) * 0.24
        rim = self.rim_rgb * fresnel

        hdr = ambient + diffuse + spec + rim
        return torch.cat([hdr, torch.ones_like(hdr[:, :1])], dim=-1)


def _create_subdivided_plane(
    width: float = 18.0,
    depth: float = 18.0,
    subdivisions: int = 28,
    uv_scale: float = 9.0,
    y_offset: float = 0.0,
    device: torch.device | str | None = None,
) -> gfx.Mesh:
    """Create a subdivided horizontal XZ ground plane so near-camera tiles never clip as giant quads."""
    dev = gfx.default_device(device)
    hw, hd = width * 0.5, depth * 0.5
    zs = torch.linspace(hd, -hd, subdivisions + 1, device=dev)
    xs = torch.linspace(-hw, hw, subdivisions + 1, device=dev)
    gz, gx = torch.meshgrid(zs, xs, indexing="ij")
    gy = torch.full_like(gx, float(y_offset))

    vertices = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
    normals = torch.tensor([0.0, 1.0, 0.0], device=dev).expand_as(vertices).contiguous()

    u = ((gx + hw) / width) * uv_scale
    v = ((hd - gz) / depth) * uv_scale
    uvs = torch.stack([u, v], dim=-1).reshape(-1, 2)

    stride = subdivisions + 1
    iz = torch.arange(subdivisions, device=dev).unsqueeze(1).expand(subdivisions, subdivisions)
    ix = torch.arange(subdivisions, device=dev).unsqueeze(0).expand(subdivisions, subdivisions)
    i00 = (iz * stride + ix).reshape(-1)
    i01 = (iz * stride + (ix + 1)).reshape(-1)
    i11 = ((iz + 1) * stride + (ix + 1)).reshape(-1)
    i10 = ((iz + 1) * stride + ix).reshape(-1)

    f1 = torch.stack([i00, i01, i11], dim=-1)
    f2 = torch.stack([i00, i11, i10], dim=-1)
    faces = torch.cat([f1, f2], dim=0).to(torch.int64)
    return gfx.Mesh(vertices=vertices, faces=faces, normals=normals, uvs=uvs)


def _bake_pedestal_mesh(floor_y: float, device: torch.device) -> gfx.Mesh:
    """Pre-bake the static two-tier stepped stone pedestal into world space (zero per-frame transforms)."""
    unit = gfx.Mesh.cube(size=1.0, device=device)
    plinth_m = gfx.translate((0.0, floor_y + 0.11, 0.0), device=device) @ gfx.scale((2.25, 0.22, 2.25), device=device)
    dais_m = gfx.translate((0.0, floor_y + 0.32, 0.0), device=device) @ gfx.scale((1.50, 0.20, 1.50), device=device)

    v0 = gfx.transform_points(unit.vertices, plinth_m)
    v1 = gfx.transform_points(unit.vertices, dais_m)
    # Axis-aligned positive scales preserve unit axis normals identically
    n_both = torch.cat([unit.normals, unit.normals], dim=0)
    uv_both = torch.cat([unit.uvs, unit.uvs], dim=0)
    f_both = torch.cat([unit.faces, unit.faces + unit.num_vertices], dim=0)
    return gfx.Mesh(vertices=torch.cat([v0, v1], dim=0), faces=f_both, normals=n_both, uvs=uv_both)


class ShadowShowcaseGraph(gfx.RenderGraph):
    """Multi-pass RenderGraph: Hybrid ShadowMapPass -> RayPipeline -> Shadowed RasterPipeline -> Post."""

    def __init__(self, device: torch.device, shadow_res: int = 1024) -> None:
        super().__init__()
        self.device = device
        self.floor_y = -1.20

        # Pre-baked static world-space floor & two-tier stepped pedestal (model=None -> zero per-frame matrix work)
        self.floor_mesh = _create_subdivided_plane(
            width=18.0,
            depth=18.0,
            subdivisions=28,
            uv_scale=9.0,
            y_offset=self.floor_y,
            device=device,
        )
        self.pedestal_mesh = _bake_pedestal_mesh(self.floor_y, device=device)
        self.orbit_cube = gfx.Mesh.cube(size=0.42, device=device)
        self.orbit_sphere = gfx.Mesh.uv_sphere(radius=0.27, lat_segments=24, lon_segments=36, device=device)
        self.torus_mesh = gfx.Mesh.torus(major_r=1.38, minor_r=0.18, major_segments=64, minor_segments=28, device=device)

        # Procedural textures
        self.floor_tex = gfx.Texture2D.checkerboard(
            256,
            256,
            tiles=4,
            color_a=(0.76, 0.79, 0.86),
            color_b=(0.18, 0.22, 0.30),
            device=device,
        )
        self.pedestal_tex = gfx.Texture2D.checkerboard(
            128,
            128,
            tiles=2,
            color_a=(0.86, 0.83, 0.78),
            color_b=(0.64, 0.61, 0.57),
            device=device,
        )
        self.torus_tex = gfx.Texture2D.uv_grid(256, 256, cells=8, device=device)
        self.cube_tex = gfx.Texture2D.checkerboard(
            128,
            128,
            tiles=4,
            color_a=(0.96, 0.97, 1.00),
            color_b=(0.22, 0.28, 0.40),
            device=device,
        )

        # Pre-built material uniform dictionaries to eliminate per-frame Python dict churn
        self._floor_mat: dict[str, Any] = {
            "albedo_tex": self.floor_tex,
            "shininess": 36.0,
            "specular_strength": 0.30,
            "rim_strength": 0.02,
        }
        self._pedestal_mat: dict[str, Any] = {
            "albedo_tex": self.pedestal_tex,
            "shininess": 42.0,
            "specular_strength": 0.35,
            "rim_strength": 0.08,
        }
        self._torus_mat: dict[str, Any] = {
            "albedo_tex": self.torus_tex,
            "shininess": 68.0,
            "specular_strength": 0.68,
            "rim_strength": 0.20,
        }
        cube_tints = [
            ((1.00, 0.45, 0.58), (0.26, 0.04, 0.09)),
            ((0.42, 0.88, 1.00), (0.04, 0.18, 0.26)),
            ((1.00, 0.82, 0.36), (0.24, 0.15, 0.03)),
        ]
        self._cube_mats: list[dict[str, Any]] = [
            {
                "albedo_tex": self.cube_tex,
                "base_color": tint,
                "emission": glow,
                "shininess": 56.0,
                "specular_strength": 0.62,
            }
            for tint, glow in cube_tints
        ]
        sphere_colors = [(0.92, 0.95, 1.00), (1.00, 0.72, 0.42)]
        self._sphere_mats: list[dict[str, Any]] = [
            {
                "base_color": scol,
                "shininess": 96.0,
                "specular_strength": 0.98,
                "rim_strength": 0.22,
            }
            for scol in sphere_colors
        ]
        self._torus_offset_m = gfx.translate((0.0, 0.68, 0.0), device=device)

        # Side-elevated golden-hour directional light casting long diagonal shadows across pedestal & floor
        self.light = DirectionalShadowLight(
            light_dir=(0.78, 0.74, 0.32),
            target=(-0.45, -0.40, -0.15),
            ortho_extent=4.5,
            distance=7.2,
            near=1.0,
            far=13.5,
            device=device,
        )

        self.ray_shader = CarvedSculptureRayShader(device=device)
        self.shadow_shader = ShadowedBlinnPhongShader(
            shininess=56.0,
            specular_strength=0.55,
            rim_strength=0.16,
            shadow_bias=0.0025,
            shadow_normal_bias=0.015,
            pcf_radius=1,
        )

        self.add_pass("shadow_map", ShadowMapPass(resolution=shadow_res, cull="none", sdf_max_steps=48))
        self.add_pass("ray_sdf", gfx.RayPipeline(shader=self.ray_shader, max_steps=60, max_dist=28.0))
        self.add_pass("raster_lit", gfx.RasterPipeline(shader=self.shadow_shader, cull="back", mode="hard"))
        self.add_pass(
            "post",
            gfx.PostPipeline([
                gfx.BloomPass(threshold=0.98, intensity=0.34, levels=3),
                gfx.ACESTonemapPass(exposure=1.02, gamma=2.2),
                gfx.VignettePass(strength=0.22),
            ]),
        )

    def _build_scene_draws(
        self, anim_t: float
    ) -> tuple[tuple[gfx.Mesh, Tensor | None, dict[str, Any]], list[tuple[gfx.Mesh, Tensor | None, dict[str, Any]]]]:
        dev = self.device

        floor_draw: tuple[gfx.Mesh, Tensor | None, dict[str, Any]] = (self.floor_mesh, None, self._floor_mat)
        casters: list[tuple[gfx.Mesh, Tensor | None, dict[str, Any]]] = [
            # 1. Static pre-baked world-space two-tier pedestal (model=None)
            (self.pedestal_mesh, None, self._pedestal_mat),
        ]

        # 2. Spinning UV-mapped torus tilted in 3D perspective around the central SDF sculpture
        torus_rot = (
            gfx.rotate_axis_angle((0.0, 1.0, 0.0), anim_t * 0.85 + 0.45, device=dev)
            @ gfx.rotate_axis_angle((1.0, 0.0, 0.25), 0.88 + 0.22 * math.sin(anim_t * 0.9), device=dev)
        )
        torus_m = self._torus_offset_m @ torus_rot
        casters.append((self.torus_mesh, torus_m, self._torus_mat))

        # 3. Three orbiting textured cubes casting crisp rotating shadows across the floor
        for idx, cmat in enumerate(self._cube_mats):
            orb_a = -anim_t * 1.15 + idx * (2.0 * math.pi / 3.0) + 0.25
            pos = (
                2.38 * math.cos(orb_a),
                -0.12 + 0.36 * math.sin(orb_a * 2.0 + idx),
                2.38 * math.sin(orb_a),
            )
            cube_m = (
                gfx.translate(pos, device=dev)
                @ gfx.rotate_axis_angle((1.0, 1.0, 0.3), anim_t * 2.0 + idx * 1.1, device=dev)
            )
            casters.append((self.orbit_cube, cube_m, cmat))

        # 4. Two glossy spheres orbiting closer to the pedestal
        for idx, smat in enumerate(self._sphere_mats):
            sa = anim_t * 1.3 + idx * math.pi + 0.8
            spos = (1.82 * math.cos(sa), -0.56 + 0.20 * math.cos(sa * 2.0), 1.82 * math.sin(sa))
            sphere_m = gfx.translate(spos, device=dev)
            casters.append((self.orbit_sphere, sphere_m, smat))

        return floor_draw, casters

    def render_frame(
        self,
        width: int,
        height: int,
        anim_t: float,
        camera: gfx.Camera | None = None,
    ) -> gfx.Framebuffer:
        dev = self.device
        if camera is None:
            cam_angle = -0.18 + anim_t * 0.30
            camera = gfx.Camera.create(
                eye=(
                    4.85 * math.sin(cam_angle),
                    2.65 + 0.20 * math.sin(anim_t * 0.65),
                    4.85 * math.cos(cam_angle),
                ),
                target=(-0.42, -0.18, -0.15),
                fov_deg=47.0,
                aspect=width / float(height),
                device=dev,
            )

        floor_draw, caster_draws = self._build_scene_draws(anim_t)
        orb_centers = CarvedSculptureRayShader.compute_orb_centers(anim_t, dev)
        twist_s = 0.85 * math.sin(anim_t * 1.1 + 0.5)

        # Pass 1: Hybrid Shadow Map (batched triangle mesh casters + raymarched CSG SDF!)
        mesh_casters = [(mesh, model) for (mesh, model, _) in caster_draws]
        shadow_map: ShadowMap = self.passes["shadow_map"](
            self.light,
            mesh_casters=mesh_casters,
            sdf_caster=self.ray_shader,
            twist_s=twist_s,
            orb_centers=orb_centers,
        )

        # Pass 2: Sky + Central Raymarched CSG SDF Sculpture (writes HDR color + [0, 1] NDC depth)
        fb = gfx.Framebuffer.create(width, height, clear_color=(0.03, 0.04, 0.08, 1.0), device=dev)
        fb = self.passes["ray_sdf"](
            fb,
            camera=camera,
            time=anim_t,
            twist_s=twist_s,
            orb_centers=orb_centers,
            light_dir=self.light.light_dir,
            shadow_map=shadow_map,
        )

        # Pass 3: Rasterized 3D Meshes shaded with 9-tap PCF ShadowedBlinnPhongShader
        cam_vp = camera.vp
        cam_eye = camera.eye
        ldir = self.light.light_dir
        raster_pass = self.passes["raster_lit"]
        for mesh, model, mat_uniforms in (floor_draw, *caster_draws):
            mvp = cam_vp if model is None else (cam_vp @ model)
            fb = raster_pass(
                fb,
                mesh=mesh,
                mvp=mvp,
                model=model,
                light_dir=ldir,
                light_color=(1.65, 1.48, 1.28),
                ambient_sky=(0.09, 0.12, 0.20),
                ambient_ground=(0.03, 0.03, 0.05),
                camera_pos=cam_eye,
                shadow_map=shadow_map,
                **mat_uniforms,
            )

        # Pass 4: HDR Multi-scale Conv2d Bloom + ACES Filmic Tonemapping + Vignette
        return self.passes["post"](fb)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render TorchGFX hybrid 9-tap PCF shadow mapping showcase.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=420)
    parser.add_argument("--shadow-res", type=int, default=1024)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = gfx.default_device(args.device)
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[TorchGFX] Initializing ShadowShowcaseGraph on device='{device}' "
        f"({args.width}x{args.height}, shadow_map={args.shadow_res}x{args.shadow_res})..."
    )
    graph = ShadowShowcaseGraph(device=device, shadow_res=args.shadow_res)

    # Warm-up & save hero still frame
    hero_fb = graph.render_frame(args.width, args.height, anim_t=0.55)
    gfx.synchronize(device)
    hero_path = out_dir / "shadows_hero.png"
    hero_fb.save(hero_path)
    print(f"[TorchGFX] Saved hero frame -> {hero_path}")

    mp4_path = out_dir / "shadows_scene.mp4"
    t0 = time.perf_counter()
    with gfx.VideoRecorder(mp4_path, args.width, args.height, fps=args.fps) as rec:
        for frame_i in range(args.frames):
            anim_t = (frame_i / float(max(args.frames, 1))) * (2.0 * math.pi)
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
