"""JIT-compiled Metal Shading Language (MSL) kernels for TorchGFX (Prefix-Sum Tile Raster, Clip, Post, Depth)."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import math
import sys
from typing import Any, Iterator
import torch
from torch import Tensor

from .resources import Framebuffer, Texture2D

METAL_ENABLED: bool = True


@contextmanager
def metal_enabled(enabled: bool) -> Iterator[None]:
    """Temporarily enable or disable the MPS Metal fast path (useful for parity/FPS benchmarks)."""
    global METAL_ENABLED
    prev = METAL_ENABLED
    METAL_ENABLED = enabled
    try:
        yield
    finally:
        METAL_ENABLED = prev


def _compute_bloom_k1d_str() -> str:
    coords = torch.arange(-4, 5, dtype=torch.float32)
    k1d = torch.exp(-0.5 * (coords / 2.0) ** 2)
    k1d = k1d / k1d.sum()
    return ", ".join(f"{float(v):.10e}f" for v in k1d.tolist())


_MSL_RASTER_SOURCE = (
    r"""
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

constant float BLOOM_K[9] = { """
    + _compute_bloom_k1d_str()
    + r""" };

inline float edge_fn(float ax, float ay, float bx, float by, float px, float py) {
    return (px - ax) * (by - ay) - (py - ay) * (bx - ax);
}

inline float3 load_vec3(device const float* buf, long idx) {
    long base = idx * 3;
    return float3(buf[base + 0], buf[base + 1], buf[base + 2]);
}

inline int pos_mod_tex(int a, int m) {
    int r = a % m;
    return (r < 0) ? (r + m) : r;
}

inline float3 linear_to_srgb_msl(float3 x) {
    float3 c = clamp(x, float3(0.0f), float3(1.0f));
    float3 lo = 12.92f * c;
    float3 hi = 1.055f * pow(max(c, float3(1e-8f)), float3(1.0f / 2.4f)) - 0.055f;
    return select(hi, lo, c <= 0.0031308f);
}

inline float3 sample_tex_bilinear(
    device const float* tex,
    int tex_c,
    int tex_h,
    int tex_w,
    float u,
    float v,
    int wrap_mode
) {
    float uw = u;
    float vw = v;
    if (wrap_mode == 0) {
        uw = u - floor(u);
        vw = v - floor(v);
    } else if (wrap_mode == 2) {
        float tu = u - 2.0f * floor(u * 0.5f);
        float tv = v - 2.0f * floor(v * 0.5f);
        uw = (tu > 1.0f) ? (2.0f - tu) : tu;
        vw = (tv > 1.0f) ? (2.0f - tv) : tv;
    }

    float ix = uw * float(tex_w) - 0.5f;
    float iy = (1.0f - vw) * float(tex_h) - 0.5f;

    int x0 = int(floor(ix));
    int y0 = int(floor(iy));
    float tx = ix - float(x0);
    float ty = iy - float(y0);

    int cx0, cx1, cy0, cy1;
    if (wrap_mode == 0) {
        cx0 = pos_mod_tex(x0, tex_w);
        cx1 = (cx0 + 1 == tex_w) ? 0 : (cx0 + 1);
        cy0 = pos_mod_tex(y0, tex_h);
        cy1 = (cy0 + 1 == tex_h) ? 0 : (cy0 + 1);
    } else {
        cx0 = clamp(x0, 0, tex_w - 1);
        cx1 = clamp(x0 + 1, 0, tex_w - 1);
        cy0 = clamp(y0, 0, tex_h - 1);
        cy1 = clamp(y0 + 1, 0, tex_h - 1);
    }

    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;

    int plane_stride = tex_h * tex_w;
    int r00 = cy0 * tex_w + cx0;
    int r10 = cy0 * tex_w + cx1;
    int r01 = cy1 * tex_w + cx0;
    int r11 = cy1 * tex_w + cx1;

    float3 out_rgb;
    for (int c = 0; c < 3; ++c) {
        int ch = min(c, tex_c - 1);
        int off = ch * plane_stride;
        out_rgb[c] = (
            w00 * tex[off + r00] +
            w10 * tex[off + r10] +
            w01 * tex[off + r01] +
            w11 * tex[off + r11]
        );
    }
    return out_rgb;
}

inline float eval_shadow_pcf(
    device const float*  sm_depth,
    device const float4* sm_vp,
    device const float*  sm_ldir_buf,
    int                  sm_h,
    int                  sm_w,
    int                  pcf_radius,
    float                shadow_bias,
    float                shadow_normal_bias,
    float3               pos,
    float3               n
) {
    float3 sm_ld_raw = float3(sm_ldir_buf[0], sm_ldir_buf[1], sm_ldir_buf[2]);
    float3 sm_ld = sm_ld_raw / max(length(sm_ld_raw), 1e-8f);
    float cos_theta = clamp(dot(n, sm_ld), 0.0f, 1.0f);
    float sin_theta = sqrt(max(1.0f - cos_theta * cos_theta, 0.0f));
    float3 biased_pos = pos + n * (shadow_normal_bias * sin_theta);
    float depth_bias = shadow_bias * (1.5f - cos_theta);

    float4 bp4 = float4(biased_pos, 1.0f);
    float cx = dot(bp4, sm_vp[0]);
    float cy = dot(bp4, sm_vp[1]);
    float cz = dot(bp4, sm_vp[2]);
    float cw = dot(bp4, sm_vp[3]);

    float w_safe = (fabs(cw) < 1e-7f) ? 1.0f : cw;
    float ndc_x = cx / w_safe;
    float ndc_y = cy / w_safe;
    float ndc_z = cz / w_safe;

    bool in_frustum = (cw > 0.0f) &&
                      (ndc_x >= -1.0f) && (ndc_x <= 1.0f) &&
                      (ndc_y >= -1.0f) && (ndc_y <= 1.0f) &&
                      (ndc_z >= 0.0f)  && (ndc_z <= 1.0f);
    if (!in_frustum) {
        return 1.0f;
    }

    float su = (ndc_x + 1.0f) * 0.5f;
    float sv = (1.0f - ndc_y) * 0.5f;
    float z_test = ndc_z - depth_bias;

    if (pcf_radius <= 0) {
        int ix = int(floor(su * float(sm_w)));
        int iy = int(floor(sv * float(sm_h)));
        bool in_tex = (ix >= 0) && (ix < sm_w) && (iy >= 0) && (iy < sm_h);
        float sampled_z = sm_depth[clamp(iy, 0, sm_h - 1) * sm_w + clamp(ix, 0, sm_w - 1)];
        return (!in_tex || (z_test <= sampled_z)) ? 1.0f : 0.0f;
    }

    float tx = su * float(sm_w) - 0.5f;
    float ty = sv * float(sm_h) - 0.5f;
    int ix_base = int(floor(tx));
    int iy_base = int(floor(ty));
    float fx = tx - float(ix_base);
    float fy = ty - float(iy_base);

    int k_size = 2 * pcf_radius + 1;
    float inv_k = 1.0f / float(k_size);
    float vis_acc = 0.0f;

    for (int oy = 0; oy <= k_size; ++oy) {
        float wy = (oy == 0) ? ((1.0f - fy) * inv_k) : ((oy == k_size) ? (fy * inv_k) : inv_k);
        int iy = iy_base - pcf_radius + oy;
        bool in_y = (iy >= 0) && (iy < sm_h);
        int row_off = clamp(iy, 0, sm_h - 1) * sm_w;
        for (int ox = 0; ox <= k_size; ++ox) {
            float wx = (ox == 0) ? ((1.0f - fx) * inv_k) : ((ox == k_size) ? (fx * inv_k) : inv_k);
            int ix = ix_base - pcf_radius + ox;
            bool in_tex = in_y && (ix >= 0) && (ix < sm_w);
            float sampled_z = sm_depth[row_off + clamp(ix, 0, sm_w - 1)];
            float tap_lit = (!in_tex || (z_test <= sampled_z)) ? 1.0f : 0.0f;
            vis_acc += (wx * wy) * tap_lit;
        }
    }
    return clamp(vis_acc, 0.0f, 1.0f);
}

inline void emit_projected_subtri(
    float4 q0,
    float4 q1,
    float4 q2,
    float3 c0,
    float3 c1,
    float3 c2,
    bool   was_clipped,
    int    orig_fid,
    int    width,
    int    height,
    int    num_tx,
    int    num_ty,
    int    cull_mode,
    device short4*      out_boxes,
    device float4*      out_geom,
    device float4*      out_inv_w,
    device float4*      out_clip_w,
    device atomic_uint* counters
) {
    float inv_w0 = 1.0f / max(q0.w, 1e-6f);
    float inv_w1 = 1.0f / max(q1.w, 1e-6f);
    float inv_w2 = 1.0f / max(q2.w, 1e-6f);

    float3 ndc0 = q0.xyz * inv_w0;
    float3 ndc1 = q1.xyz * inv_w1;
    float3 ndc2 = q2.xyz * inv_w2;

    float hw = 0.5f * float(width);
    float hh = 0.5f * float(height);

    float sx0 = (ndc0.x + 1.0f) * hw;
    float sy0 = (1.0f - ndc0.y) * hh;
    float sx1 = (ndc1.x + 1.0f) * hw;
    float sy1 = (1.0f - ndc1.y) * hh;
    float sx2 = (ndc2.x + 1.0f) * hw;
    float sy2 = (1.0f - ndc2.y) * hh;

    float z0 = ndc0.z;
    float z1 = ndc1.z;
    float z2 = ndc2.z;

    float area2 = edge_fn(sx0, sy0, sx1, sy1, sx2, sy2);
    bool facing_ok = false;
    if (cull_mode == 0) {
        facing_ok = (area2 > 1e-7f);
    } else if (cull_mode == 1) {
        facing_ok = (area2 < -1e-7f);
    } else {
        facing_ok = (fabs(area2) > 1e-7f);
    }
    if (!facing_ok) {
        return;
    }

    float min_sx = min(min(sx0, sx1), sx2);
    float max_sx = max(max(sx0, sx1), sx2);
    float min_sy = min(min(sy0, sy1), sy2);
    float max_sy = max(max(sy0, sy1), sy2);
    float min_z  = min(min(z0, z1), z2);
    float max_z  = max(max(z0, z1), z2);

    if (!(max_sx >= 0.0f && min_sx < float(width) &&
          max_sy >= 0.0f && min_sy < float(height) &&
          max_z >= 0.0f && min_z <= 1.0f)) {
        return;
    }

    int tx0 = clamp(int(floor(min_sx / 16.0f)), 0, num_tx - 1);
    int tx1 = clamp(int(floor(max_sx / 16.0f)), 0, num_tx - 1);
    int ty0 = clamp(int(floor(min_sy / 16.0f)), 0, num_ty - 1);
    int ty1 = clamp(int(floor(max_sy / 16.0f)), 0, num_ty - 1);

    uint slot = atomic_fetch_add_explicit(&counters[0], 1u, memory_order_relaxed);
    out_boxes[slot] = short4(short(tx0), short(tx1), short(ty0), short(ty1));

    uint base = slot * 3u;
    out_geom[base + 0u] = float4(sx0, sy0, sx1, sy1);
    out_geom[base + 1u] = float4(sx2, sy2, 1.0f / area2, as_type<float>(orig_fid));
    out_geom[base + 2u] = float4(z0, z1, z2, 0.0f);
    out_inv_w[slot]     = float4(inv_w0, inv_w1, inv_w2, was_clipped ? 1.0f : 0.0f);
    if (was_clipped) {
        out_clip_w[base + 0u] = float4(c0, 0.0f);
        out_clip_w[base + 1u] = float4(c1, 0.0f);
        out_clip_w[base + 2u] = float4(c2, 0.0f);
    }
}

kernel void setup_active_triangles(
    device const float4* clip_pos      [[buffer(0)]],
    device const long*   faces         [[buffer(1)]],
    device short4*       out_boxes     [[buffer(2)]],
    device float4*       out_geom      [[buffer(3)]],
    device float4*       out_inv_w     [[buffer(4)]],
    device float4*       out_clip_w    [[buffer(5)]],
    device atomic_uint*  counters      [[buffer(6)]],
    constant int&        num_faces     [[buffer(7)]],
    constant int&        width         [[buffer(8)]],
    constant int&        height        [[buffer(9)]],
    constant int&        num_tx        [[buffer(10)]],
    constant int&        num_ty        [[buffer(11)]],
    constant int&        cull_mode     [[buffer(12)]],
    uint                 fid           [[thread_position_in_grid]]
) {
    if (int(fid) >= num_faces) {
        return;
    }

    long i0 = faces[fid * 3u + 0u];
    long i1 = faces[fid * 3u + 1u];
    long i2 = faces[fid * 3u + 2u];

    float4 v0 = clip_pos[i0];
    float4 v1 = clip_pos[i1];
    float4 v2 = clip_pos[i2];

    // Trivial near-plane reject
    if ((v0.z < 0.0f && v1.z < 0.0f && v2.z < 0.0f) ||
        (v0.w <= 1e-5f && v1.w <= 1e-5f && v2.w <= 1e-5f)) {
        return;
    }

    // Fast unclipped path (all 3 vertices strictly inside z_clip >= 0 and w > 1e-5)
    if (v0.z >= 0.0f && v1.z >= 0.0f && v2.z >= 0.0f &&
        v0.w > 1e-5f && v1.w > 1e-5f && v2.w > 1e-5f) {
        emit_projected_subtri(
            v0, v1, v2,
            float3(1.0f, 0.0f, 0.0f),
            float3(0.0f, 1.0f, 0.0f),
            float3(0.0f, 0.0f, 1.0f),
            false, int(fid), width, height, num_tx, num_ty, cull_mode,
            out_boxes, out_geom, out_inv_w, out_clip_w, counters
        );
        return;
    }

    // Homogeneous Sutherland-Hodgman near-plane clipping against z >= 0 and w >= 1e-5
    float4 pv[5] = { v0, v1, v2, float4(0.0f), float4(0.0f) };
    float3 pc[5] = {
        float3(1.0f, 0.0f, 0.0f),
        float3(0.0f, 1.0f, 0.0f),
        float3(0.0f, 0.0f, 1.0f),
        float3(0.0f),
        float3(0.0f)
    };
    int n_v = 3;

    // Plane 1: v.z >= 0.0f
    {
        float4 nv[5];
        float3 nc[5];
        int out_n = 0;
        float4 prev_v = pv[n_v - 1];
        float3 prev_c = pc[n_v - 1];
        float  prev_d = prev_v.z;
        for (int m = 0; m < n_v; ++m) {
            float4 curr_v = pv[m];
            float3 curr_c = pc[m];
            float  curr_d = curr_v.z;
            bool prev_in = (prev_d >= 0.0f);
            bool curr_in = (curr_d >= 0.0f);
            if (prev_in != curr_in) {
                float t = clamp(prev_d / (prev_d - curr_d), 0.0f, 1.0f);
                nv[out_n] = prev_v + t * (curr_v - prev_v);
                nv[out_n].z = max(nv[out_n].z, 0.0f);
                nc[out_n] = prev_c + t * (curr_c - prev_c);
                ++out_n;
            }
            if (curr_in) {
                nv[out_n] = curr_v;
                nc[out_n] = curr_c;
                ++out_n;
            }
            prev_v = curr_v;
            prev_c = curr_c;
            prev_d = curr_d;
        }
        if (out_n < 3) {
            return;
        }
        for (int m = 0; m < out_n; ++m) {
            pv[m] = nv[m];
            pc[m] = nc[m];
        }
        n_v = out_n;
    }

    // Plane 2 (guard for exotic raw clip matrices): v.w >= 1e-5f
    bool need_w_clip = false;
    for (int m = 0; m < n_v; ++m) {
        if (pv[m].w < 1e-5f) {
            need_w_clip = true;
        }
    }
    if (need_w_clip) {
        float4 nv[5];
        float3 nc[5];
        int out_n = 0;
        float4 prev_v = pv[n_v - 1];
        float3 prev_c = pc[n_v - 1];
        float  prev_d = prev_v.w - 1e-5f;
        for (int m = 0; m < n_v; ++m) {
            float4 curr_v = pv[m];
            float3 curr_c = pc[m];
            float  curr_d = curr_v.w - 1e-5f;
            bool prev_in = (prev_d >= 0.0f);
            bool curr_in = (curr_d >= 0.0f);
            if (prev_in != curr_in) {
                float t = clamp(prev_d / (prev_d - curr_d), 0.0f, 1.0f);
                nv[out_n] = prev_v + t * (curr_v - prev_v);
                nv[out_n].w = max(nv[out_n].w, 1e-5f);
                nc[out_n] = prev_c + t * (curr_c - prev_c);
                ++out_n;
            }
            if (curr_in) {
                nv[out_n] = curr_v;
                nc[out_n] = curr_c;
                ++out_n;
            }
            prev_v = curr_v;
            prev_c = curr_c;
            prev_d = curr_d;
        }
        if (out_n < 3) {
            return;
        }
        for (int m = 0; m < out_n; ++m) {
            pv[m] = nv[m];
            pc[m] = nc[m];
        }
        n_v = out_n;
    }

    for (int k = 1; k + 1 < n_v; ++k) {
        emit_projected_subtri(
            pv[0], pv[k], pv[k + 1],
            pc[0], pc[k], pc[k + 1],
            true, int(fid), width, height, num_tx, num_ty, cull_mode,
            out_boxes, out_geom, out_inv_w, out_clip_w, counters
        );
    }
}

// ---------------------------------------------------------------------------
// 3-Stage GPU Prefix-Sum Tile Binning: count -> exclusive_prefix_sum -> scatter
// ---------------------------------------------------------------------------

kernel void count_tile_overlaps(
    device const short4* active_boxes [[buffer(0)]],
    device const uint*   counters     [[buffer(1)]],
    device atomic_uint*  tile_counts  [[buffer(2)]],
    constant int&        num_tx       [[buffer(3)]],
    uint                 act_i        [[thread_position_in_grid]]
) {
    uint n_act = counters[0];
    if (act_i >= n_act) {
        return;
    }
    short4 box = active_boxes[act_i];
    for (int ty = int(box.z); ty <= int(box.w); ++ty) {
        int row = ty * num_tx;
        for (int tx = int(box.x); tx <= int(box.y); ++tx) {
            atomic_fetch_add_explicit(&tile_counts[row + tx], 1u, memory_order_relaxed);
        }
    }
}

kernel void exclusive_prefix_sum_tiles(
    device const uint* tile_counts  [[buffer(0)]],
    device uint*       tile_offsets [[buffer(1)]],
    device uint*       tile_cursors [[buffer(2)]],
    device uint*       counters     [[buffer(3)]],
    constant int&      num_tiles    [[buffer(4)]],
    constant uint&     pair_cap     [[buffer(5)]],
    uint               tid          [[thread_index_in_threadgroup]]
) {
    threadgroup uint s_scan[256];
    threadgroup uint running_base;
    if (tid == 0u) {
        running_base = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_t = uint(max(num_tiles, 0));
    for (uint base = 0u; base < n_t; base += 256u) {
        uint idx = base + tid;
        uint val = (idx < n_t) ? tile_counts[idx] : 0u;
        s_scan[tid] = val;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint offset = 1u; offset < 256u; offset <<= 1u) {
            uint add_v = (tid >= offset) ? s_scan[tid - offset] : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            s_scan[tid] += add_v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint excl = running_base + s_scan[tid] - val;
        if (idx < n_t) {
            tile_offsets[idx] = excl;
            tile_cursors[idx] = excl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 255u) {
            running_base += s_scan[255];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        tile_offsets[n_t] = running_base;
        counters[2] = (running_base > pair_cap) ? 1u : 0u;
    }
}

kernel void scatter_tile_tri_ids(
    device const short4* active_boxes [[buffer(0)]],
    device const uint*   counters     [[buffer(1)]],
    device atomic_uint*  tile_cursors [[buffer(2)]],
    device uint*         tile_pairs   [[buffer(3)]],
    constant int&        num_tx       [[buffer(4)]],
    uint                 act_i        [[thread_position_in_grid]]
) {
    if (counters[2] != 0u || act_i >= counters[0]) {
        return;
    }
    short4 box = active_boxes[act_i];
    for (int ty = int(box.z); ty <= int(box.w); ++ty) {
        int row = ty * num_tx;
        for (int tx = int(box.x); tx <= int(box.y); ++tx) {
            uint dst = atomic_fetch_add_explicit(&tile_cursors[row + tx], 1u, memory_order_relaxed);
            tile_pairs[dst] = act_i;
        }
    }
}

kernel void rasterize_tiles(
    device const short4* active_boxes  [[buffer(0)]],
    device const float4* active_geom   [[buffer(1)]],
    device const float4* active_inv_w  [[buffer(2)]],
    device const float4* active_clip_w [[buffer(3)]],
    device atomic_uint*  counters      [[buffer(4)]],
    device const uint*   tile_offsets  [[buffer(5)]],
    device const uint*   tile_pairs    [[buffer(6)]],
    device const float*  init_depth    [[buffer(7)]],
    device long*         out_vis_tri   [[buffer(8)]],
    device float*        out_bary      [[buffer(9)]],
    device float*        out_depth     [[buffer(10)]],
    constant int&        width         [[buffer(11)]],
    constant int&        height        [[buffer(12)]],
    constant int&        num_tx        [[buffer(13)]],
    constant int&        depth_test    [[buffer(14)]],
    constant int&        write_depth   [[buffer(15)]],
    uint2                gid           [[thread_position_in_grid]],
    uint2                tid           [[thread_position_in_threadgroup]],
    uint2                tgid          [[threadgroup_position_in_grid]]
) {
    threadgroup uint   shared_idx[256];
    threadgroup float4 shared_g0[256];
    threadgroup float4 shared_g1[256];
    threadgroup float4 shared_g2[256];
    threadgroup atomic_uint tg_count;

    uint tid_linear = tid.y * 16u + tid.x;
    int px_i = int(gid.x);
    int py_i = int(gid.y);
    bool in_bounds = (px_i < width) && (py_i < height);

    int pix = py_i * width + px_i;
    float px = float(px_i) + 0.5f;
    float py = float(py_i) + 0.5f;

    float init_d_val = (in_bounds && depth_test != 0) ? clamp(init_depth[pix], 0.0f, 1.0f) : 1.0f;
    uint best_zq = uint(int(init_d_val * 1000000000.0f));
    int best_tri = 0x7FFFFFFF;
    int best_act_idx = -1;
    float best_b0 = 0.0f;
    float best_b1 = 0.0f;
    float best_z  = 1.0f;

    int tile_x = int(tgid.x);
    int tile_y = int(tgid.y);
    uint overflow = atomic_load_explicit(&counters[2], memory_order_relaxed);

    if (overflow == 0u) {
        uint tile_id = uint(tile_y * num_tx + tile_x);
        uint t_start = tile_offsets[tile_id];
        uint t_end   = tile_offsets[tile_id + 1u];

        for (uint base = t_start; base < t_end; base += 256u) {
            uint count = min(256u, t_end - base);
            if (tid_linear < count) {
                uint gi = tile_pairs[base + tid_linear];
                shared_idx[tid_linear] = gi;
                uint gbase = gi * 3u;
                shared_g0[tid_linear] = active_geom[gbase + 0u];
                shared_g1[tid_linear] = active_geom[gbase + 1u];
                shared_g2[tid_linear] = active_geom[gbase + 2u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (in_bounds) {
                for (uint k = 0u; k < count; ++k) {
                    float4 g0 = shared_g0[k];
                    float4 g1 = shared_g1[k];
                    float4 g2 = shared_g2[k];

                    float inv_area = g1.z;
                    float e0 = edge_fn(g0.z, g0.w, g1.x, g1.y, px, py) * inv_area;
                    float e1 = edge_fn(g1.x, g1.y, g0.x, g0.y, px, py) * inv_area;
                    float e2 = 1.0f - e0 - e1;

                    if (e0 >= -1e-6f && e1 >= -1e-6f && e2 >= -1e-6f) {
                        float z_interp = e0 * g2.x + e1 * g2.y + e2 * g2.z;
                        if (z_interp >= 0.0f && z_interp <= 1.0f) {
                            uint zq = uint(int(clamp(z_interp, 0.0f, 1.0f) * 1000000000.0f));
                            int tri_id = as_type<int>(g1.w);
                            if (zq < best_zq || (zq == best_zq && tri_id < best_tri)) {
                                best_zq = zq;
                                best_tri = tri_id;
                                best_act_idx = int(shared_idx[k]);
                                best_b0 = e0;
                                best_b1 = e1;
                                best_z  = z_interp;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        uint n_act = atomic_load_explicit(&counters[0], memory_order_relaxed);
        for (uint base = 0u; base < n_act; base += 256u) {
            if (tid_linear == 0u) {
                atomic_store_explicit(&tg_count, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint act_i = base + tid_linear;
            if (act_i < n_act) {
                short4 box = active_boxes[act_i];
                if (tile_x >= int(box.x) && tile_x <= int(box.y) &&
                    tile_y >= int(box.z) && tile_y <= int(box.w)) {
                    uint slot = atomic_fetch_add_explicit(&tg_count, 1u, memory_order_relaxed);
                    shared_idx[slot] = act_i;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint count = atomic_load_explicit(&tg_count, memory_order_relaxed);
            if (tid_linear < count) {
                uint gi = shared_idx[tid_linear];
                uint gbase = gi * 3u;
                shared_g0[tid_linear] = active_geom[gbase + 0u];
                shared_g1[tid_linear] = active_geom[gbase + 1u];
                shared_g2[tid_linear] = active_geom[gbase + 2u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (in_bounds) {
                for (uint k = 0u; k < count; ++k) {
                    float4 g0 = shared_g0[k];
                    float4 g1 = shared_g1[k];
                    float4 g2 = shared_g2[k];

                    float inv_area = g1.z;
                    float e0 = edge_fn(g0.z, g0.w, g1.x, g1.y, px, py) * inv_area;
                    float e1 = edge_fn(g1.x, g1.y, g0.x, g0.y, px, py) * inv_area;
                    float e2 = 1.0f - e0 - e1;

                    if (e0 >= -1e-6f && e1 >= -1e-6f && e2 >= -1e-6f) {
                        float z_interp = e0 * g2.x + e1 * g2.y + e2 * g2.z;
                        if (z_interp >= 0.0f && z_interp <= 1.0f) {
                            uint zq = uint(int(clamp(z_interp, 0.0f, 1.0f) * 1000000000.0f));
                            int tri_id = as_type<int>(g1.w);
                            if (zq < best_zq || (zq == best_zq && tri_id < best_tri)) {
                                best_zq = zq;
                                best_tri = tri_id;
                                best_act_idx = int(shared_idx[k]);
                                best_b0 = e0;
                                best_b1 = e1;
                                best_z  = z_interp;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!in_bounds) {
        return;
    }

    if (best_act_idx >= 0) {
        atomic_store_explicit(&counters[1], 1u, memory_order_relaxed);
        out_vis_tri[pix] = long(best_tri);
        uint a_idx = uint(best_act_idx);
        float4 iw = active_inv_w[a_idx];
        float b2 = 1.0f - best_b0 - best_b1;
        float p0 = best_b0 * iw.x;
        float p1 = best_b1 * iw.y;
        float p2 = b2 * iw.z;
        float inv_psum = 1.0f / max(p0 + p1 + p2, 1e-8f);
        float w0 = p0 * inv_psum;
        float w1 = p1 * inv_psum;
        float w2 = p2 * inv_psum;
        if (iw.w > 0.5f) {
            uint cbase = a_idx * 3u;
            float3 c0 = active_clip_w[cbase + 0u].xyz;
            float3 c1 = active_clip_w[cbase + 1u].xyz;
            float3 c2 = active_clip_w[cbase + 2u].xyz;
            float3 w_orig = w0 * c0 + w1 * c1 + w2 * c2;
            w0 = w_orig.x;
            w1 = w_orig.y;
            w2 = w_orig.z;
        }
        int b_off = pix * 3;
        out_bary[b_off + 0] = w0;
        out_bary[b_off + 1] = w1;
        out_bary[b_off + 2] = w2;
        if (write_depth != 0) {
            out_depth[pix] = clamp(best_z, 0.0f, 1.0f);
        }
    } else {
        out_vis_tri[pix] = -1L;
        int b_off = pix * 3;
        out_bary[b_off + 0] = 0.0f;
        out_bary[b_off + 1] = 0.0f;
        out_bary[b_off + 2] = 0.0f;
        if (write_depth != 0) {
            out_depth[pix] = init_depth[pix];
        }
    }
}

kernel void rasterize_depth_only_tiles(
    device const short4* active_boxes  [[buffer(0)]],
    device const float4* active_geom   [[buffer(1)]],
    device const float4* active_inv_w  [[buffer(2)]],
    device atomic_uint*  counters      [[buffer(3)]],
    device const uint*   tile_offsets  [[buffer(4)]],
    device const uint*   tile_pairs    [[buffer(5)]],
    device const float*  init_depth    [[buffer(6)]],
    device const float4* in_color      [[buffer(7)]],
    device const long*   prev_vis_tri  [[buffer(8)]],
    device long*         out_vis_tri   [[buffer(9)]],
    device float*        out_depth     [[buffer(10)]],
    device float4*       out_color     [[buffer(11)]],
    constant int&        width         [[buffer(12)]],
    constant int&        height        [[buffer(13)]],
    constant int&        num_tx        [[buffer(14)]],
    constant int&        depth_test    [[buffer(15)]],
    constant int&        write_depth   [[buffer(16)]],
    constant int&        has_prev_vis  [[buffer(17)]],
    uint2                gid           [[thread_position_in_grid]],
    uint2                tid           [[thread_position_in_threadgroup]],
    uint2                tgid          [[threadgroup_position_in_grid]]
) {
    threadgroup uint   shared_idx[256];
    threadgroup float4 shared_g0[256];
    threadgroup float4 shared_g1[256];
    threadgroup float4 shared_g2[256];
    threadgroup atomic_uint tg_count;

    uint tid_linear = tid.y * 16u + tid.x;
    int px_i = int(gid.x);
    int py_i = int(gid.y);
    bool in_bounds = (px_i < width) && (py_i < height);

    int pix = py_i * width + px_i;
    float px = float(px_i) + 0.5f;
    float py = float(py_i) + 0.5f;

    float init_d_val = (in_bounds && depth_test != 0) ? clamp(init_depth[pix], 0.0f, 1.0f) : 1.0f;
    uint best_zq = uint(int(init_d_val * 1000000000.0f));
    int best_tri = 0x7FFFFFFF;
    int best_act_idx = -1;
    float best_b0 = 0.0f;
    float best_b1 = 0.0f;
    float best_z  = 1.0f;

    int tile_x = int(tgid.x);
    int tile_y = int(tgid.y);
    uint overflow = atomic_load_explicit(&counters[2], memory_order_relaxed);

    if (overflow == 0u) {
        uint tile_id = uint(tile_y * num_tx + tile_x);
        uint t_start = tile_offsets[tile_id];
        uint t_end   = tile_offsets[tile_id + 1u];

        for (uint base = t_start; base < t_end; base += 256u) {
            uint count = min(256u, t_end - base);
            if (tid_linear < count) {
                uint gi = tile_pairs[base + tid_linear];
                shared_idx[tid_linear] = gi;
                uint gbase = gi * 3u;
                shared_g0[tid_linear] = active_geom[gbase + 0u];
                shared_g1[tid_linear] = active_geom[gbase + 1u];
                shared_g2[tid_linear] = active_geom[gbase + 2u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (in_bounds) {
                for (uint k = 0u; k < count; ++k) {
                    float4 g0 = shared_g0[k];
                    float4 g1 = shared_g1[k];
                    float4 g2 = shared_g2[k];

                    float inv_area = g1.z;
                    float e0 = edge_fn(g0.z, g0.w, g1.x, g1.y, px, py) * inv_area;
                    float e1 = edge_fn(g1.x, g1.y, g0.x, g0.y, px, py) * inv_area;
                    float e2 = 1.0f - e0 - e1;

                    if (e0 >= -1e-6f && e1 >= -1e-6f && e2 >= -1e-6f) {
                        float z_interp = e0 * g2.x + e1 * g2.y + e2 * g2.z;
                        if (z_interp >= 0.0f && z_interp <= 1.0f) {
                            uint zq = uint(int(clamp(z_interp, 0.0f, 1.0f) * 1000000000.0f));
                            int tri_id = as_type<int>(g1.w);
                            if (zq < best_zq || (zq == best_zq && tri_id < best_tri)) {
                                best_zq = zq;
                                best_tri = tri_id;
                                best_act_idx = int(shared_idx[k]);
                                best_b0 = e0;
                                best_b1 = e1;
                                best_z  = z_interp;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        uint n_act = atomic_load_explicit(&counters[0], memory_order_relaxed);
        for (uint base = 0u; base < n_act; base += 256u) {
            if (tid_linear == 0u) {
                atomic_store_explicit(&tg_count, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint act_i = base + tid_linear;
            if (act_i < n_act) {
                short4 box = active_boxes[act_i];
                if (tile_x >= int(box.x) && tile_x <= int(box.y) &&
                    tile_y >= int(box.z) && tile_y <= int(box.w)) {
                    uint slot = atomic_fetch_add_explicit(&tg_count, 1u, memory_order_relaxed);
                    shared_idx[slot] = act_i;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint count = atomic_load_explicit(&tg_count, memory_order_relaxed);
            if (tid_linear < count) {
                uint gi = shared_idx[tid_linear];
                uint gbase = gi * 3u;
                shared_g0[tid_linear] = active_geom[gbase + 0u];
                shared_g1[tid_linear] = active_geom[gbase + 1u];
                shared_g2[tid_linear] = active_geom[gbase + 2u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (in_bounds) {
                for (uint k = 0u; k < count; ++k) {
                    float4 g0 = shared_g0[k];
                    float4 g1 = shared_g1[k];
                    float4 g2 = shared_g2[k];

                    float inv_area = g1.z;
                    float e0 = edge_fn(g0.z, g0.w, g1.x, g1.y, px, py) * inv_area;
                    float e1 = edge_fn(g1.x, g1.y, g0.x, g0.y, px, py) * inv_area;
                    float e2 = 1.0f - e0 - e1;

                    if (e0 >= -1e-6f && e1 >= -1e-6f && e2 >= -1e-6f) {
                        float z_interp = e0 * g2.x + e1 * g2.y + e2 * g2.z;
                        if (z_interp >= 0.0f && z_interp <= 1.0f) {
                            uint zq = uint(int(clamp(z_interp, 0.0f, 1.0f) * 1000000000.0f));
                            int tri_id = as_type<int>(g1.w);
                            if (zq < best_zq || (zq == best_zq && tri_id < best_tri)) {
                                best_zq = zq;
                                best_tri = tri_id;
                                best_act_idx = int(shared_idx[k]);
                                best_b0 = e0;
                                best_b1 = e1;
                                best_z  = z_interp;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!in_bounds) {
        return;
    }

    if (best_act_idx >= 0) {
        atomic_store_explicit(&counters[1], 1u, memory_order_relaxed);
        out_vis_tri[pix] = long(best_tri);
        if (write_depth != 0) {
            out_depth[pix] = clamp(best_z, 0.0f, 1.0f);
        }
        float4 iw = active_inv_w[uint(best_act_idx)];
        float4 g2 = active_geom[uint(best_act_idx) * 3u + 2u];
        float b2 = 1.0f - best_b0 - best_b1;
        float p0 = best_b0 * iw.x;
        float p1 = best_b1 * iw.y;
        float p2 = b2 * iw.z;
        float inv_ps = 1.0f / max(p0 + p1 + p2, 1e-8f);
        float cz = clamp((p0 * g2.x + p1 * g2.y + p2 * g2.z) * inv_ps, 0.0f, 1.0f);
        out_color[pix] = float4(cz, cz, cz, 1.0f);
    } else {
        out_vis_tri[pix] = (has_prev_vis != 0) ? prev_vis_tri[pix] : -1L;
        if (write_depth != 0) {
            out_depth[pix] = init_depth[pix];
        }
        out_color[pix] = in_color[pix];
    }
}

kernel void shade_deferred_standard(
    device const long*        faces        [[buffer(0)]],
    device long*              vis_tri      [[buffer(1)]],
    device const long*        prev_vis_tri [[buffer(2)]],
    device const uint*        counters     [[buffer(3)]],
    device const float*       bary         [[buffer(4)]],
    device const float*       uvs          [[buffer(5)]],
    device const float*       world_pos    [[buffer(6)]],
    device const float*       world_norm   [[buffer(7)]],
    device const float*       vtx_color    [[buffer(8)]],
    device const float*       tex          [[buffer(9)]],
    device const float*       ldir_buf     [[buffer(10)]],
    device const float*       cam_buf      [[buffer(11)]],
    device const float*       sm_depth     [[buffer(12)]],
    device const float4*      sm_vp        [[buffer(13)]],
    device const float*       sm_ldir_buf  [[buffer(14)]],
    device const float4*      in_color     [[buffer(15)]],
    device float4*            out_color    [[buffer(16)]],
    constant const long*      pi           [[buffer(17)]],
    constant const float*     pf           [[buffer(18)]],
    uint2                     gid          [[thread_position_in_grid]]
) {
    int width  = int(pi[0]);
    int height = int(pi[1]);
    int px_i = int(gid.x);
    int py_i = int(gid.y);
    if (px_i >= width || py_i >= height) {
        return;
    }
    int pix = py_i * width + px_i;

    long tri_id = (counters[1] == 0u) ? -1L : vis_tri[pix];
    if (tri_id < 0) {
        out_color[pix] = in_color[pix];
        if (pi[13] != 0) {
            vis_tri[pix] = prev_vis_tri[pix];
        }
        return;
    }

    long f0 = faces[tri_id * 3 + 0];
    long f1 = faces[tri_id * 3 + 1];
    long f2 = faces[tri_id * 3 + 2];

    int b_off = pix * 3;
    float w0 = bary[b_off + 0];
    float w1 = bary[b_off + 1];
    float w2 = bary[b_off + 2];

    float u = w0 * uvs[f0 * 2 + 0] + w1 * uvs[f1 * 2 + 0] + w2 * uvs[f2 * 2 + 0];
    float v = w0 * uvs[f0 * 2 + 1] + w1 * uvs[f1 * 2 + 1] + w2 * uvs[f2 * 2 + 1];

    float3 albedo = float3(1.0f, 1.0f, 1.0f);
    if (pi[8] != 0) {
        albedo *= (w0 * load_vec3(vtx_color, f0) + w1 * load_vec3(vtx_color, f1) + w2 * load_vec3(vtx_color, f2));
    }
    if (pi[3] != 0) {
        albedo *= sample_tex_bilinear(tex, int(pi[4]), int(pi[5]), int(pi[6]), u, v, int(pi[7]));
    }
    albedo *= float3(pf[4], pf[5], pf[6]);

    float3 hdr_rgb;
    if (pi[2] == 0) {
        hdr_rgb = albedo;
    } else {
        float3 pos = w0 * load_vec3(world_pos, f0) + w1 * load_vec3(world_pos, f1) + w2 * load_vec3(world_pos, f2);
        float3 wn  = w0 * load_vec3(world_norm, f0) + w1 * load_vec3(world_norm, f1) + w2 * load_vec3(world_norm, f2);
        float3 n   = wn / max(length(wn), 1e-8f);

        float3 raw_ld = (pi[11] != 0)
            ? float3(ldir_buf[0], ldir_buf[1], ldir_buf[2])
            : float3(pf[7], pf[8], pf[9]);
        float3 ldir = raw_ld / max(length(raw_ld), 1e-8f);

        float3 sky_col = float3(pf[13], pf[14], pf[15]);
        float3 gnd_col = float3(pf[16], pf[17], pf[18]);
        float hemi = 0.5f * n.y + 0.5f;
        float3 ambient = albedo * (hemi * sky_col + (1.0f - hemi) * gnd_col);

        float3 light_col = float3(pf[10], pf[11], pf[12]);
        float ndotl = max(dot(n, ldir), 0.0f);
        float3 diffuse = albedo * light_col * ndotl;

        float3 spec = float3(0.0f);
        float3 rim  = float3(0.0f);
        if (pi[9] != 0) {
            float3 cam_p = (pi[10] != 0)
                ? float3(cam_buf[0], cam_buf[1], cam_buf[2])
                : float3(pf[25], pf[26], pf[27]);
            float3 vd_raw = cam_p - pos;
            float3 view_dir = vd_raw / max(length(vd_raw), 1e-8f);
            float3 hv_raw = ldir + view_dir;
            float3 half_vec = hv_raw / max(length(hv_raw), 1e-8f);
            float ndoth = max(dot(n, half_vec), 0.0f);
            float gate = (ndotl > 0.0f) ? 1.0f : 0.0f;
            spec = light_col * (pf[2] * pow(ndoth, pf[1])) * gate;

            float3 rim_col = float3(pf[19], pf[20], pf[21]);
            float ndotv = clamp(dot(n, view_dir), 0.0f, 1.0f);
            float omv = 1.0f - ndotv;
            rim = rim_col * (pf[3] * (omv * omv * omv));
        }

        float shadow_vis = 1.0f;
        if (pi[14] != 0) {
            shadow_vis = eval_shadow_pcf(
                sm_depth,
                sm_vp,
                sm_ldir_buf,
                int(pi[15]),
                int(pi[16]),
                int(pi[17]),
                pf[28],
                pf[29],
                pos,
                n
            );
        }

        hdr_rgb = ambient + shadow_vis * (diffuse + spec) + rim + float3(pf[22], pf[23], pf[24]);
    }

    float alpha_val = pf[0];
    if (pi[12] != 0) {
        float a = clamp(alpha_val, 0.0f, 1.0f);
        float4 bg = in_color[pix];
        out_color[pix] = float4(a * hdr_rgb + (1.0f - a) * bg.xyz, a + (1.0f - a) * bg.w);
    } else {
        out_color[pix] = float4(hdr_rgb, alpha_val);
    }
}

// ---------------------------------------------------------------------------
// Post-Processing Kernels (Bloom Downsample/Blur + Fused ACES + sRGB + Vignette) & Linear Depth Colormap
// ---------------------------------------------------------------------------

inline float3 eval_bloom_bright(float3 rgb, float threshold, float knee) {
    float lum = 0.2126f * rgb.x + 0.7152f * rgb.y + 0.0722f * rgb.z;
    float soft = clamp(lum - threshold + knee, 0.0f, 2.0f * knee);
    soft = (soft * soft) / (4.0f * knee);
    float contrib = max(soft, lum - threshold) / max(lum, 1e-5f);
    return rgb * max(contrib, 0.0f);
}

kernel void bloom_downsample_thresh(
    device const float4* in_color  [[buffer(0)]],
    device float4*       out_mip   [[buffer(1)]],
    constant int&        in_w      [[buffer(2)]],
    constant int&        out_w     [[buffer(3)]],
    constant int&        out_h     [[buffer(4)]],
    constant float&      threshold [[buffer(5)]],
    constant float&      knee      [[buffer(6)]],
    uint2                gid       [[thread_position_in_grid]]
) {
    int ox = int(gid.x);
    int oy = int(gid.y);
    if (ox >= out_w || oy >= out_h) {
        return;
    }
    int ix = ox * 2;
    int iy = oy * 2;
    float3 b00 = eval_bloom_bright(in_color[iy * in_w + ix].xyz, threshold, knee);
    float3 b10 = eval_bloom_bright(in_color[iy * in_w + (ix + 1)].xyz, threshold, knee);
    float3 b01 = eval_bloom_bright(in_color[(iy + 1) * in_w + ix].xyz, threshold, knee);
    float3 b11 = eval_bloom_bright(in_color[(iy + 1) * in_w + (ix + 1)].xyz, threshold, knee);
    out_mip[oy * out_w + ox] = float4((b00 + b10 + b01 + b11) * 0.25f, 0.0f);
}

kernel void bloom_downsample_2x(
    device const float4* in_mip  [[buffer(0)]],
    device float4*       out_mip [[buffer(1)]],
    constant int&        in_w    [[buffer(2)]],
    constant int&        out_w   [[buffer(3)]],
    constant int&        out_h   [[buffer(4)]],
    uint2                gid     [[thread_position_in_grid]]
) {
    int ox = int(gid.x);
    int oy = int(gid.y);
    if (ox >= out_w || oy >= out_h) {
        return;
    }
    int ix = ox * 2;
    int iy = oy * 2;
    float3 s = in_mip[iy * in_w + ix].xyz
             + in_mip[iy * in_w + (ix + 1)].xyz
             + in_mip[(iy + 1) * in_w + ix].xyz
             + in_mip[(iy + 1) * in_w + (ix + 1)].xyz;
    out_mip[oy * out_w + ox] = float4(s * 0.25f, 0.0f);
}

kernel void bloom_blur_h(
    device const float4* src   [[buffer(0)]],
    device float4*       dst   [[buffer(1)]],
    constant int&        w     [[buffer(2)]],
    constant int&        h     [[buffer(3)]],
    uint2                gid   [[thread_position_in_grid]]
) {
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= w || y >= h) {
        return;
    }
    int row = y * w;
    float3 acc = float3(0.0f);
    for (int k = -4; k <= 4; ++k) {
        int cx = clamp(x + k, 0, w - 1);
        acc += src[row + cx].xyz * BLOOM_K[k + 4];
    }
    dst[row + x] = float4(acc, 0.0f);
}

kernel void bloom_blur_v(
    device const float4* src   [[buffer(0)]],
    device float4*       dst   [[buffer(1)]],
    constant int&        w     [[buffer(2)]],
    constant int&        h     [[buffer(3)]],
    uint2                gid   [[thread_position_in_grid]]
) {
    int x = int(gid.x);
    int y = int(gid.y);
    if (x >= w || y >= h) {
        return;
    }
    float3 acc = float3(0.0f);
    for (int k = -4; k <= 4; ++k) {
        int cy = clamp(y + k, 0, h - 1);
        acc += src[cy * w + x].xyz * BLOOM_K[k + 4];
    }
    dst[y * w + x] = float4(acc, 0.0f);
}

inline float3 sample_mip_bilinear(
    device const float4* mip,
    int mip_off,
    int mip_w,
    int mip_h,
    int full_w,
    int full_h,
    int px_i,
    int py_i
) {
    float sx = (float(mip_w) / float(full_w)) * (float(px_i) + 0.5f) - 0.5f;
    float sy = (float(mip_h) / float(full_h)) * (float(py_i) + 0.5f) - 0.5f;
    int x0 = int(floor(sx));
    int y0 = int(floor(sy));
    float tx = sx - float(x0);
    float ty = sy - float(y0);
    int cx0 = clamp(x0, 0, mip_w - 1);
    int cx1 = clamp(x0 + 1, 0, mip_w - 1);
    int cy0 = clamp(y0, 0, mip_h - 1);
    int cy1 = clamp(y0 + 1, 0, mip_h - 1);

    float3 v00 = mip[mip_off + cy0 * mip_w + cx0].xyz;
    float3 v10 = mip[mip_off + cy0 * mip_w + cx1].xyz;
    float3 v01 = mip[mip_off + cy1 * mip_w + cx0].xyz;
    float3 v11 = mip[mip_off + cy1 * mip_w + cx1].xyz;
    float3 top = v00 * (1.0f - tx) + v10 * tx;
    float3 bot = v01 * (1.0f - tx) + v11 * tx;
    return top * (1.0f - ty) + bot * ty;
}

kernel void post_composite_aces_vignette(
    device const float4*  in_color   [[buffer(0)]],
    device const float4*  mip_arena  [[buffer(1)]],
    device float4*        out_color  [[buffer(2)]],
    constant const long*  pi         [[buffer(3)]],
    constant const float* pf         [[buffer(4)]],
    uint2                 gid        [[thread_position_in_grid]]
) {
    // pi: [0]=W, [1]=H, [2]=num_mips, [3]=do_aces (1=gamma, 2=srgb), [4]=do_vignette,
    //     [5..22] = (mip_off, mip_w, mip_h) x 6
    int W = int(pi[0]);
    int H = int(pi[1]);
    int px_i = int(gid.x);
    int py_i = int(gid.y);
    if (px_i >= W || py_i >= H) {
        return;
    }
    int pix = py_i * W + px_i;
    float4 src = in_color[pix];
    float3 rgb = src.xyz;

    int num_mips = int(pi[2]);
    if (num_mips > 0) {
        float3 bloom = float3(0.0f);
        for (int m = 0; m < num_mips; ++m) {
            int base = 5 + m * 3;
            bloom += sample_mip_bilinear(
                mip_arena,
                int(pi[base + 0]),
                int(pi[base + 1]),
                int(pi[base + 2]),
                W,
                H,
                px_i,
                py_i
            );
        }
        rgb += pf[0] * bloom;
    }

    if (pi[3] != 0) {
        float3 x = max(rgb * pf[1], float3(0.0f));
        float3 num = x * (2.51f * x + 0.03f);
        float3 den = x * (2.43f * x + 0.59f) + 0.14f;
        rgb = clamp(num / den, float3(0.0f), float3(1.0f));
        if (pi[3] == 2) {
            rgb = linear_to_srgb_msl(rgb);
        } else if (pf[2] != 0.0f) {
            rgb = pow(max(rgb, float3(1e-8f)), float3(pf[2]));
        }
    }

    if (pi[4] != 0) {
        float vx = (W > 1) ? (-1.0f + 2.0f * float(px_i) / float(W - 1)) : 0.0f;
        float vy = (H > 1) ? (-1.0f + 2.0f * float(py_i) / float(H - 1)) : 0.0f;
        float r2 = vx * vx + vy * vy;
        float factor = clamp(1.0f - pf[3] * r2 * 0.5f, 0.0f, 1.0f);
        rgb *= factor;
    }

    out_color[pix] = float4(rgb, src.w);
}

kernel void colorize_linear_depth_msl(
    device const float* depth_in   [[buffer(0)]],
    device float4*      out_color  [[buffer(1)]],
    constant int&       num_pixels [[buffer(2)]],
    constant float&     near_z     [[buffer(3)]],
    constant float&     far_z      [[buffer(4)]],
    constant float&     max_eye_z  [[buffer(5)]],
    uint                pix        [[thread_position_in_grid]]
) {
    if (int(pix) >= num_pixels) {
        return;
    }
    float d = clamp(depth_in[pix], 0.0f, 1.0f);
    if (d >= 0.9999f) {
        out_color[pix] = float4(0.03f, 0.04f, 0.07f, 1.0f);
        return;
    }
    float denom = max(far_z - d * (far_z - near_z), 1e-6f);
    float z_eye = (near_z * far_z) / denom;
    float t = clamp((z_eye - near_z) / max(max_eye_z - near_z, 1e-6f), 0.0f, 1.0f);
    float s = 1.0f - t;

    const float3 c0 = float3(0.14f, 0.07f, 0.36f);
    const float3 c1 = float3(0.07f, 0.48f, 0.84f);
    const float3 c2 = float3(0.16f, 0.88f, 0.72f);
    const float3 c3 = float3(0.98f, 0.84f, 0.32f);
    const float3 c4 = float3(1.00f, 0.98f, 0.86f);

    float3 col;
    if (s < 0.36f) {
        col = mix(c0, c1, s / 0.36f);
    } else if (s < 0.56f) {
        col = mix(c1, c2, (s - 0.36f) / 0.20f);
    } else if (s < 0.75f) {
        col = mix(c2, c3, (s - 0.56f) / 0.19f);
    } else {
        col = mix(c3, c4, (s - 0.75f) / 0.25f);
    }
    out_color[pix] = float4(col, 1.0f);
}

kernel void rgba_f32_to_u8_msl(
    device const float4* in_rgba    [[buffer(0)]],
    device uchar4*       out_u8     [[buffer(1)]],
    constant int&        num_pixels [[buffer(2)]],
    constant float&      inv_gamma  [[buffer(3)]],
    uint                 pix        [[thread_position_in_grid]]
) {
    if (int(pix) >= num_pixels) {
        return;
    }
    float4 c = clamp(in_rgba[pix], float4(0.0f), float4(1.0f));
    if (inv_gamma > 0.0f) {
        c.xyz = pow(max(c.xyz, float3(1e-8f)), float3(inv_gamma));
    }
    float4 scaled = c * 255.0f + 0.5f;
    out_u8[pix] = uchar4(
        uchar(clamp(scaled.x, 0.0f, 255.0f)),
        uchar(clamp(scaled.y, 0.0f, 255.0f)),
        uchar(clamp(scaled.z, 0.0f, 255.0f)),
        uchar(clamp(scaled.w, 0.0f, 255.0f))
    );
}
"""
)


@lru_cache(maxsize=1)
def get_metal_raster_library() -> Any:
    """JIT-compile and cache the TorchGFX MSL compute shader library."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("Metal compute shaders require an available MPS backend.")
    return torch.mps.compile_shader(_MSL_RASTER_SOURCE)


class _ScratchBuffers:
    """Per-device MPS scratch buffers for active triangles, prefix-sum tile lists, barycentrics, and bloom."""

    def __init__(self) -> None:
        self.capacity: int = 0
        self.tile_capacity: int = 0
        self.pair_capacity: int = 0
        self.pix_capacity: int = 0
        self.bloom_capacity: int = 0
        self.boxes: Tensor | None = None
        self.geom: Tensor | None = None
        self.inv_w: Tensor | None = None
        self.clip_w: Tensor | None = None
        self.counters: Tensor | None = None
        self.tile_counts: Tensor | None = None
        self.tile_offsets: Tensor | None = None
        self.tile_cursors: Tensor | None = None
        self.tile_pairs: Tensor | None = None
        self.dummy_f: Tensor | None = None
        self.dummy_f4x4: Tensor | None = None
        self.dummy_i64: Tensor | None = None
        self.bary_scratch: Tensor | None = None
        self.bloom_arena: Tensor | None = None
        self.bloom_tmp: Tensor | None = None

    def ensure(
        self, num_faces: int, num_tiles: int, device: torch.device
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, Tensor, Tensor, Tensor]:
        # Near-plane clipping can split 1 triangle into up to 3 sub-triangles
        need_slots = max(1, num_faces * 3)
        if self.boxes is None or self.boxes.device != device or self.capacity < need_slots:
            cap = max(8192, 1 << (need_slots - 1).bit_length())
            self.capacity = cap
            self.boxes = torch.empty((cap, 4), dtype=torch.int16, device=device)
            self.geom = torch.empty((cap * 3, 4), dtype=torch.float32, device=device)
            self.inv_w = torch.empty((cap, 4), dtype=torch.float32, device=device)
            self.clip_w = torch.empty((cap * 3, 4), dtype=torch.float32, device=device)
            self.counters = torch.zeros((4,), dtype=torch.int32, device=device)
            self.dummy_f = torch.zeros((4,), dtype=torch.float32, device=device)
            self.dummy_f4x4 = torch.zeros((4, 4), dtype=torch.float32, device=device)
            self.dummy_i64 = torch.zeros((1,), dtype=torch.int64, device=device)

        need_t = max(64, num_tiles)
        if self.tile_counts is None or self.tile_counts.device != device or self.tile_capacity < need_t:
            tcap = max(2048, 1 << (need_t - 1).bit_length())
            self.tile_capacity = tcap
            self.tile_counts = torch.zeros((tcap,), dtype=torch.int32, device=device)
            self.tile_offsets = torch.zeros((tcap + 1,), dtype=torch.int32, device=device)
            self.tile_cursors = torch.zeros((tcap,), dtype=torch.int32, device=device)

        need_p = max(524288, num_faces * 24, num_tiles * 64)
        if self.tile_pairs is None or self.tile_pairs.device != device or self.pair_capacity < need_p:
            pcap = max(524288, 1 << (need_p - 1).bit_length())
            self.pair_capacity = pcap
            self.tile_pairs = torch.empty((pcap,), dtype=torch.int32, device=device)

        assert (
            self.boxes is not None
            and self.geom is not None
            and self.inv_w is not None
            and self.clip_w is not None
            and self.counters is not None
            and self.tile_counts is not None
            and self.tile_offsets is not None
            and self.tile_cursors is not None
            and self.tile_pairs is not None
            and self.dummy_f is not None
            and self.dummy_f4x4 is not None
            and self.dummy_i64 is not None
        )
        return (
            self.boxes,
            self.geom,
            self.inv_w,
            self.clip_w,
            self.counters,
            self.tile_counts,
            self.tile_offsets,
            self.tile_cursors,
            self.tile_pairs,
            self.pair_capacity,
            self.dummy_f,
            self.dummy_f4x4,
            self.dummy_i64,
        )

    def ensure_bary(self, num_pixels: int, device: torch.device) -> Tensor:
        if self.bary_scratch is None or self.bary_scratch.device != device or self.pix_capacity < num_pixels:
            cap = max(262144, num_pixels)
            self.pix_capacity = cap
            self.bary_scratch = torch.empty((cap, 3), dtype=torch.float32, device=device)
        return self.bary_scratch[:num_pixels]

    def ensure_bloom(self, total_mip_texels: int, max_mip0_texels: int, device: torch.device) -> tuple[Tensor, Tensor]:
        need = max(total_mip_texels, max_mip0_texels, 4096)
        if self.bloom_arena is None or self.bloom_arena.device != device or self.bloom_capacity < need:
            cap = max(131072, need)
            self.bloom_capacity = cap
            self.bloom_arena = torch.empty((cap, 4), dtype=torch.float32, device=device)
            self.bloom_tmp = torch.empty((cap, 4), dtype=torch.float32, device=device)
        assert self.bloom_arena is not None and self.bloom_tmp is not None
        return self.bloom_arena, self.bloom_tmp


_SCRATCH_POOL: dict[tuple[str, int], _ScratchBuffers] = {}
_CULL_MAP = {"back": 0, "front": 1, "none": 2}


def _get_scratch(device: torch.device) -> _ScratchBuffers:
    key = (device.type, device.index or 0)
    buf = _SCRATCH_POOL.get(key)
    if buf is None:
        buf = _ScratchBuffers()
        _SCRATCH_POOL[key] = buf
    return buf


def clear_metal_caches() -> None:
    """Release all cached Metal scratch arenas and cached PBR Metal geometry/texture pools."""
    _SCRATCH_POOL.clear()
    pbr_mod = sys.modules.get("torchgfx.pbr")
    if pbr_mod is not None and hasattr(pbr_mod, "clear_pbr_caches"):
        pbr_mod.clear_pbr_caches()


def _as_contig_f32(t: Tensor) -> Tensor:
    d = t.detach()
    if d.dtype != torch.float32:
        d = d.to(dtype=torch.float32)
    return d if d.is_contiguous() else d.contiguous()


def _as_contig_i64(t: Tensor) -> Tensor:
    d = t.detach()
    if d.dtype != torch.int64:
        d = d.to(dtype=torch.int64)
    return d if d.is_contiguous() else d.contiguous()


def _bin_active_tiles(
    lib: Any,
    boxes: Tensor,
    counters: Tensor,
    tile_counts: Tensor,
    tile_offsets: Tensor,
    tile_cursors: Tensor,
    tile_pairs: Tensor,
    num_tx: int,
    num_tiles: int,
    max_active_slots: int,
    pair_cap: int,
) -> None:
    """Execute 3-stage GPU `count -> exclusive_prefix_sum -> scatter` tile binning with zero host syncs."""
    tile_counts[:num_tiles].zero_()
    act_threads = ((max(max_active_slots, 1) + 255) // 256) * 256
    lib.count_tile_overlaps(
        boxes,
        counters,
        tile_counts,
        num_tx,
        threads=act_threads,
        group_size=256,
    )
    lib.exclusive_prefix_sum_tiles(
        tile_counts,
        tile_offsets,
        tile_cursors,
        counters,
        num_tiles,
        int(pair_cap),
        threads=256,
        group_size=256,
    )
    lib.scatter_tile_tri_ids(
        boxes,
        counters,
        tile_cursors,
        tile_pairs,
        num_tx,
        threads=act_threads,
        group_size=256,
    )


def _metal_rasterize_vis_impl(
    clip_pos: Tensor,
    faces: Tensor,
    init_depth: Tensor,
    width: int,
    height: int,
    cull: str = "back",
    depth_test: bool = True,
    emit_depth: bool = True,
    clone_bary: bool = True,
) -> tuple[Tensor, Tensor, Tensor | None]:
    dev = clip_pos.device
    num_faces = int(faces.shape[0])
    lib = get_metal_raster_library()
    scratch = _get_scratch(dev)

    clip_c = _as_contig_f32(clip_pos)
    faces_c = _as_contig_i64(faces)
    depth_c = _as_contig_f32(init_depth)

    num_tx = (width + 15) // 16
    num_ty = (height + 15) // 16
    num_tiles = num_tx * num_ty

    (
        boxes,
        geom,
        inv_w,
        clip_w,
        counters,
        tile_counts,
        tile_offsets,
        tile_cursors,
        tile_pairs,
        pair_cap,
        dummy_f,
        _,
        _,
    ) = scratch.ensure(num_faces, num_tiles, dev)
    counters.zero_()
    cull_code = _CULL_MAP.get(cull, 2)

    setup_threads = ((max(num_faces, 1) + 255) // 256) * 256
    lib.setup_active_triangles(
        clip_c,
        faces_c,
        boxes,
        geom,
        inv_w,
        clip_w,
        counters,
        num_faces,
        width,
        height,
        num_tx,
        num_ty,
        cull_code,
        threads=setup_threads,
        group_size=256,
    )

    _bin_active_tiles(
        lib=lib,
        boxes=boxes,
        counters=counters,
        tile_counts=tile_counts,
        tile_offsets=tile_offsets,
        tile_cursors=tile_cursors,
        tile_pairs=tile_pairs,
        num_tx=num_tx,
        num_tiles=num_tiles,
        max_active_slots=num_faces * 3,
        pair_cap=pair_cap,
    )

    out_vis_tri = torch.empty((height, width), dtype=torch.int64, device=dev)
    bary_view = scratch.ensure_bary(height * width, dev)
    if emit_depth:
        out_depth = torch.empty((height, width), dtype=torch.float32, device=dev)
        depth_buf = out_depth
        write_depth_flag = 1
    else:
        out_depth = None
        depth_buf = dummy_f
        write_depth_flag = 0

    lib.rasterize_tiles(
        boxes,
        geom,
        inv_w,
        clip_w,
        counters,
        tile_offsets,
        tile_pairs,
        depth_c,
        out_vis_tri,
        bary_view,
        depth_buf,
        width,
        height,
        num_tx,
        1 if depth_test else 0,
        write_depth_flag,
        threads=(num_tx * 16, num_ty * 16),
        group_size=(16, 16),
    )

    out_bary = bary_view.clone() if clone_bary else bary_view
    return out_vis_tri, out_bary, out_depth


def metal_rasterize_vis(
    clip_pos: Tensor,
    faces: Tensor,
    init_depth: Tensor,
    width: int,
    height: int,
    cull: str = "back",
    depth_test: bool = True,
    emit_depth: bool = True,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Run prefix-sum 16x16 tile-binned MSL Visibility Buffer & barycentric rasterization on MPS."""
    return _metal_rasterize_vis_impl(
        clip_pos=clip_pos,
        faces=faces,
        init_depth=init_depth,
        width=width,
        height=height,
        cull=cull,
        depth_test=depth_test,
        emit_depth=emit_depth,
        clone_bary=True,
    )


def _vec3_arg(
    val: Any,
    default: tuple[float, float, float],
    allow_mps_buf: bool = True,
) -> tuple[bool, Tensor | None, tuple[float, float, float]] | None:
    """Classify a 3-vector uniform as an MPS float32 Tensor buffer or 3 Python floats."""
    if val is None:
        return False, None, default
    if isinstance(val, Tensor):
        if val.numel() < 3:
            return None
        if allow_mps_buf and val.device.type == "mps" and val.dtype == torch.float32:
            return True, (val.detach() if val.is_contiguous() else val.detach().contiguous()), (0.0, 0.0, 0.0)
        vals = val.detach().to(device="cpu", dtype=torch.float32).reshape(-1).tolist()
        return False, None, (float(vals[0]), float(vals[1]), float(vals[2]))
    if isinstance(val, (tuple, list)) and len(val) >= 3:
        return False, None, (float(val[0]), float(val[1]), float(val[2]))
    return None


def metal_rasterize_and_shade_standard(
    fb_color: Tensor,
    fb_depth: Tensor,
    fb_vis_tri_id: Tensor | None,
    clip_pos: Tensor,
    faces: Tensor,
    varyings: dict[str, Tensor],
    shader: Any,
    uniforms: dict[str, Any],
    shader_type: int,
    cull: str,
    depth_test: bool,
    depth_write: bool,
    blend: str,
) -> tuple[Tensor, Tensor, Tensor | None] | None:
    """Zero-sync MSL tile Visibility Buffer + deferred shading for Unlit (0), BlinnPhong (1), DepthOnly (2), and ShadowedBlinnPhong (3)."""
    dev = fb_color.device
    height, width = int(fb_color.shape[0]), int(fb_color.shape[1])
    num_faces = int(faces.shape[0])
    num_tx = (width + 15) // 16
    num_ty = (height + 15) // 16
    num_tiles = num_tx * num_ty

    scratch = _get_scratch(dev)
    (
        boxes,
        geom,
        inv_w,
        clip_w,
        counters,
        tile_counts,
        tile_offsets,
        tile_cursors,
        tile_pairs,
        pair_cap,
        dummy_f,
        dummy_f4x4,
        dummy_i64,
    ) = scratch.ensure(num_faces, num_tiles, dev)

    has_prev_vis = 1 if fb_vis_tri_id is not None else 0
    prev_vis_buf = (
        (fb_vis_tri_id if fb_vis_tri_id.is_contiguous() else fb_vis_tri_id.contiguous())
        if fb_vis_tri_id is not None
        else dummy_i64
    )

    # Fast single-pass path for DepthOnlyShader (shader_type == 2): skips deferred shading pass completely!
    if shader_type == 2:
        if blend != "opaque":
            return None
        lib = get_metal_raster_library()
        clip_c = _as_contig_f32(clip_pos)
        faces_c = _as_contig_i64(faces)
        depth_c = _as_contig_f32(fb_depth)
        in_color_c = _as_contig_f32(fb_color)

        counters.zero_()
        cull_code = _CULL_MAP.get(cull, 2)
        setup_threads = ((max(num_faces, 1) + 255) // 256) * 256
        lib.setup_active_triangles(
            clip_c,
            faces_c,
            boxes,
            geom,
            inv_w,
            clip_w,
            counters,
            num_faces,
            width,
            height,
            num_tx,
            num_ty,
            cull_code,
            threads=setup_threads,
            group_size=256,
        )
        _bin_active_tiles(
            lib=lib,
            boxes=boxes,
            counters=counters,
            tile_counts=tile_counts,
            tile_offsets=tile_offsets,
            tile_cursors=tile_cursors,
            tile_pairs=tile_pairs,
            num_tx=num_tx,
            num_tiles=num_tiles,
            max_active_slots=num_faces * 3,
            pair_cap=pair_cap,
        )

        out_vis_tri = torch.empty((height, width), dtype=torch.int64, device=dev)
        out_color = torch.empty((height, width, 4), dtype=torch.float32, device=dev)
        if depth_write:
            out_depth = torch.empty((height, width), dtype=torch.float32, device=dev)
            depth_buf = out_depth
            write_depth_flag = 1
        else:
            out_depth = None
            depth_buf = dummy_f
            write_depth_flag = 0

        lib.rasterize_depth_only_tiles(
            boxes,
            geom,
            inv_w,
            counters,
            tile_offsets,
            tile_pairs,
            depth_c,
            in_color_c,
            prev_vis_buf,
            out_vis_tri,
            depth_buf,
            out_color,
            width,
            height,
            num_tx,
            1 if depth_test else 0,
            write_depth_flag,
            has_prev_vis,
            threads=(num_tx * 16, num_ty * 16),
            group_size=(16, 16),
        )
        new_depth = out_depth if (depth_write and out_depth is not None) else fb_depth.clone()
        return out_color, new_depth, out_vis_tri

    wrap_str = uniforms.get("tex_wrap", "repeat")
    if wrap_str == "repeat":
        wrap_mode = 0
    elif wrap_str == "clamp":
        wrap_mode = 1
    elif wrap_str == "mirror":
        wrap_mode = 2
    else:
        return None

    uvs_t = varyings.get("uv")
    if uvs_t is None or uvs_t.ndim != 2 or uvs_t.shape[1] != 2 or uvs_t.dtype != torch.float32:
        return None

    vtx_col_t = varyings.get("color")
    if vtx_col_t is not None:
        if vtx_col_t.ndim != 2 or vtx_col_t.shape[1] < 3 or vtx_col_t.dtype != torch.float32:
            return None
        has_vtx_color = 1
        vtx_col_buf = vtx_col_t[:, :3].detach().contiguous()
    else:
        has_vtx_color = 0
        vtx_col_buf = dummy_f

    albedo_tex = uniforms.get("albedo_tex")
    if albedo_tex is not None:
        tex_t = albedo_tex.data if isinstance(albedo_tex, Texture2D) else albedo_tex
        if not isinstance(tex_t, Tensor) or tex_t.ndim != 3 or tex_t.dtype != torch.float32 or tex_t.device != dev:
            return None
        has_tex = 1
        tex_c, tex_h, tex_w = int(tex_t.shape[0]), int(tex_t.shape[1]), int(tex_t.shape[2])
        tex_buf = tex_t.detach() if tex_t.is_contiguous() else tex_t.detach().contiguous()
    else:
        has_tex = 0
        tex_c, tex_h, tex_w = 1, 1, 1
        tex_buf = dummy_f

    base_parsed = _vec3_arg(uniforms.get("base_color"), (1.0, 1.0, 1.0), allow_mps_buf=False)
    if base_parsed is None:
        return None
    base_rgb = base_parsed[2]

    has_shadow_map = 0
    sm_h, sm_w, pcf_radius = 1, 1, 1
    s_bias, sn_bias = 0.004, 0.015
    sm_depth_buf = dummy_f
    sm_vp_buf = dummy_f4x4
    sm_ldir_buf = dummy_f

    if shader_type in (1, 3):
        wpos_t = varyings.get("world_pos")
        wnorm_t = varyings.get("world_normal")
        if (
            wpos_t is None
            or wnorm_t is None
            or wpos_t.shape[-1] != 3
            or wnorm_t.shape[-1] != 3
            or wpos_t.dtype != torch.float32
            or wnorm_t.dtype != torch.float32
        ):
            return None
        wpos_buf = wpos_t.detach() if wpos_t.is_contiguous() else wpos_t.detach().contiguous()
        wnorm_buf = wnorm_t.detach() if wnorm_t.is_contiguous() else wnorm_t.detach().contiguous()

        shadow_map = uniforms.get("shadow_map") if shader_type == 3 else None
        raw_ld_arg = uniforms.get("light_dir")
        if raw_ld_arg is None and shadow_map is not None:
            raw_ld_arg = getattr(shadow_map, "light_dir", None)

        ld_parsed = _vec3_arg(raw_ld_arg, (0.6, 0.8, 0.5), allow_mps_buf=True)
        lcol_parsed = _vec3_arg(uniforms.get("light_color"), (1.35, 1.28, 1.18), allow_mps_buf=False)
        sky_parsed = _vec3_arg(uniforms.get("ambient_sky"), (0.20, 0.25, 0.36), allow_mps_buf=False)
        gnd_parsed = _vec3_arg(uniforms.get("ambient_ground"), (0.08, 0.06, 0.09), allow_mps_buf=False)
        rim_parsed = _vec3_arg(uniforms.get("rim_color"), (0.30, 0.55, 0.95), allow_mps_buf=False)
        em_parsed = _vec3_arg(uniforms.get("emission"), (0.0, 0.0, 0.0), allow_mps_buf=False)
        if (
            ld_parsed is None
            or lcol_parsed is None
            or sky_parsed is None
            or gnd_parsed is None
            or rim_parsed is None
            or em_parsed is None
        ):
            return None

        ldir_from_buf = 1 if ld_parsed[0] else 0
        ldir_buf = ld_parsed[1] if ld_parsed[1] is not None else dummy_f
        ldir_xyz = ld_parsed[2]
        lcol_rgb = lcol_parsed[2]
        sky_rgb = sky_parsed[2]
        gnd_rgb = gnd_parsed[2]
        rim_rgb = rim_parsed[2]
        em_rgb = em_parsed[2]

        cam_raw = uniforms.get("camera_pos")
        if cam_raw is not None:
            cam_parsed = _vec3_arg(cam_raw, (0.0, 0.0, 0.0), allow_mps_buf=True)
            if cam_parsed is None:
                return None
            has_cam = 1
            cam_from_buf = 1 if cam_parsed[0] else 0
            cam_buf = cam_parsed[1] if cam_parsed[1] is not None else dummy_f
            cam_xyz = cam_parsed[2]
        else:
            has_cam = 0
            cam_from_buf = 0
            cam_buf = dummy_f
            cam_xyz = (0.0, 0.0, 0.0)

        shin_raw = uniforms.get("shininess", getattr(shader, "shininess", 48.0))
        spec_raw = uniforms.get("specular_strength", getattr(shader, "specular_strength", 0.5))
        rim_raw = uniforms.get("rim_strength", getattr(shader, "rim_strength", 0.25))
        shininess = float(shin_raw.detach().item()) if isinstance(shin_raw, Tensor) else float(shin_raw)
        spec_str = float(spec_raw.detach().item()) if isinstance(spec_raw, Tensor) else float(spec_raw)
        rim_str = float(rim_raw.detach().item()) if isinstance(rim_raw, Tensor) else float(rim_raw)

        if shader_type == 3 and shadow_map is not None:
            sm_d = getattr(shadow_map, "depth", None)
            sm_vp = getattr(shadow_map, "light_vp", None)
            sm_ld = getattr(shadow_map, "light_dir", None)
            if (
                not isinstance(sm_d, Tensor)
                or not isinstance(sm_vp, Tensor)
                or not isinstance(sm_ld, Tensor)
                or sm_d.device != dev
                or sm_vp.device != dev
                or sm_ld.device != dev
                or sm_d.ndim != 2
                or sm_vp.shape != (4, 4)
            ):
                return None
            has_shadow_map = 1
            sm_h, sm_w = int(sm_d.shape[0]), int(sm_d.shape[1])
            pcf_radius = max(0, int(uniforms.get("pcf_radius", getattr(shader, "pcf_radius", 1))))
            s_bias = float(uniforms.get("shadow_bias", getattr(shader, "shadow_bias", 0.004)))
            sn_bias = float(uniforms.get("shadow_normal_bias", getattr(shader, "shadow_normal_bias", 0.015)))
            sm_depth_buf = _as_contig_f32(sm_d)
            sm_vp_buf = _as_contig_f32(sm_vp)
            sm_ldir_buf = _as_contig_f32(sm_ld)
    else:
        wpos_buf = dummy_f
        wnorm_buf = dummy_f
        ldir_from_buf = 0
        ldir_buf = dummy_f
        ldir_xyz = (0.0, 1.0, 0.0)
        lcol_rgb = (1.0, 1.0, 1.0)
        sky_rgb = (0.0, 0.0, 0.0)
        gnd_rgb = (0.0, 0.0, 0.0)
        rim_rgb = (0.0, 0.0, 0.0)
        em_rgb = (0.0, 0.0, 0.0)
        has_cam = 0
        cam_from_buf = 0
        cam_buf = dummy_f
        cam_xyz = (0.0, 0.0, 0.0)
        shininess = 1.0
        spec_str = 0.0
        rim_str = 0.0

    alpha_raw = uniforms.get("alpha", 1.0)
    alpha_val = float(alpha_raw.detach().item()) if isinstance(alpha_raw, Tensor) else float(alpha_raw)
    blend_alpha = 1 if blend == "alpha" else 0

    vis_tri_2d, bary_flat, metal_depth = _metal_rasterize_vis_impl(
        clip_pos=clip_pos,
        faces=faces,
        init_depth=fb_depth,
        width=width,
        height=height,
        cull=cull,
        depth_test=depth_test,
        emit_depth=depth_write,
        clone_bary=False,
    )

    in_color_c = _as_contig_f32(fb_color)
    faces_c = _as_contig_i64(faces)
    uvs_d = uvs_t.detach()
    uvs_c = uvs_d if uvs_d.is_contiguous() else uvs_d.contiguous()

    out_color = torch.empty((height, width, 4), dtype=torch.float32, device=dev)

    pi_list = [
        width,
        height,
        shader_type,
        has_tex,
        tex_c,
        tex_h,
        tex_w,
        wrap_mode,
        has_vtx_color,
        has_cam,
        cam_from_buf,
        ldir_from_buf,
        blend_alpha,
        has_prev_vis,
        has_shadow_map,
        sm_h,
        sm_w,
        pcf_radius,
    ]
    pf_list = [
        alpha_val,
        shininess,
        spec_str,
        rim_str,
        base_rgb[0],
        base_rgb[1],
        base_rgb[2],
        ldir_xyz[0],
        ldir_xyz[1],
        ldir_xyz[2],
        lcol_rgb[0],
        lcol_rgb[1],
        lcol_rgb[2],
        sky_rgb[0],
        sky_rgb[1],
        sky_rgb[2],
        gnd_rgb[0],
        gnd_rgb[1],
        gnd_rgb[2],
        rim_rgb[0],
        rim_rgb[1],
        rim_rgb[2],
        em_rgb[0],
        em_rgb[1],
        em_rgb[2],
        cam_xyz[0],
        cam_xyz[1],
        cam_xyz[2],
        s_bias,
        sn_bias,
    ]

    lib = get_metal_raster_library()
    lib.shade_deferred_standard(
        faces_c,
        vis_tri_2d,
        prev_vis_buf,
        counters,
        bary_flat,
        uvs_c,
        wpos_buf,
        wnorm_buf,
        vtx_col_buf,
        tex_buf,
        ldir_buf,
        cam_buf,
        sm_depth_buf,
        sm_vp_buf,
        sm_ldir_buf,
        in_color_c,
        out_color,
        pi_list,
        pf_list,
        threads=(num_tx * 16, num_ty * 16),
        group_size=(16, 16),
    )

    new_depth = metal_depth if (depth_write and metal_depth is not None) else fb_depth.clone()
    return out_color, new_depth, vis_tri_2d


def metal_render_hybrid_metaballs(
    fb: Framebuffer,
    camera: Any,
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
) -> Framebuffer:
    """Backward-compatibility shim delegating to Showcase 01's local Metal metaball kernel."""
    from pathlib import Path
    import importlib.util

    ex_path = Path(__file__).resolve().parent.parent / "examples" / "01_hybrid_scene.py"
    spec = importlib.util.spec_from_file_location("_torchgfx_ex01_compat", ex_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not locate {ex_path}")
    mod = sys.modules.get("_torchgfx_ex01_compat")
    if mod is None:
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_torchgfx_ex01_compat"] = mod
        spec.loader.exec_module(mod)
    return mod.render_hybrid_metaballs_metal(
        fb=fb,
        camera=camera,
        palette_buf=palette_buf,
        orb_centers=orb_centers,
        light_dir_t=light_dir_t,
        anim_t=anim_t,
        twist_s=twist_s,
        max_steps=max_steps,
        max_dist=max_dist,
        hit_eps=hit_eps,
        depth_test=depth_test,
        depth_write=depth_write,
    )


def metal_post_process(
    fb_color: Tensor,
    bloom_params: tuple[float, float, float, int] | None,
    aces_params: tuple[float, float] | tuple[float, float, bool] | None,
    vignette_strength: float | None,
) -> Tensor | None:
    """Zero-sync Metal multi-scale Bloom + ACES tonemapping (+ optional piecewise sRGB) + Vignette."""
    if bloom_params is not None and bloom_params[3] > 6:
        return None

    dev = fb_color.device
    height, width = int(fb_color.shape[0]), int(fb_color.shape[1])
    in_color_c = _as_contig_f32(fb_color)
    lib = get_metal_raster_library()
    scratch = _get_scratch(dev)

    mip_specs: list[tuple[int, int, int]] = []
    bloom_scale = 0.0
    if bloom_params is not None:
        threshold, soft_knee, intensity, levels = bloom_params
        curr_w, curr_h = width, height
        offset = 0
        for _ in range(levels):
            if curr_w < 8 or curr_h < 8:
                break
            curr_w //= 2
            curr_h //= 2
            mip_specs.append((offset, curr_w, curr_h))
            offset += curr_w * curr_h

        max_mip0 = mip_specs[0][1] * mip_specs[0][2] if mip_specs else 1
        arena, tmp_buf = scratch.ensure_bloom(offset, max_mip0, dev)
        knee = threshold * soft_knee + 1e-5

        for lvl, (m_off, mw, mh) in enumerate(mip_specs):
            mip_view = arena[m_off : m_off + mw * mh]
            tmp_view = tmp_buf[: mw * mh]
            gx = ((mw + 15) // 16) * 16
            gy = ((mh + 15) // 16) * 16
            if lvl == 0:
                lib.bloom_downsample_thresh(
                    in_color_c,
                    mip_view,
                    width,
                    mw,
                    mh,
                    float(threshold),
                    float(knee),
                    threads=(gx, gy),
                    group_size=(16, 16),
                )
            else:
                prev_off, pw, ph = mip_specs[lvl - 1]
                prev_view = arena[prev_off : prev_off + pw * ph]
                lib.bloom_downsample_2x(
                    prev_view,
                    mip_view,
                    pw,
                    mw,
                    mh,
                    threads=(gx, gy),
                    group_size=(16, 16),
                )
            lib.bloom_blur_h(mip_view, tmp_view, mw, mh, threads=(gx, gy), group_size=(16, 16))
            lib.bloom_blur_v(tmp_view, mip_view, mw, mh, threads=(gx, gy), group_size=(16, 16))

        if mip_specs:
            bloom_scale = float(intensity) / float(len(mip_specs))
    else:
        arena, _ = scratch.ensure_bloom(1, 1, dev)

    num_mips = len(mip_specs)
    padded_mips = list(mip_specs) + [(0, 1, 1)] * (6 - num_mips)
    flat_mip_ints: list[int] = []
    for m_off, mw, mh in padded_mips:
        flat_mip_ints.extend([m_off, mw, mh])

    if aces_params is not None:
        use_srgb = len(aces_params) >= 3 and bool(aces_params[2])
        do_aces = 2 if use_srgb else 1
        exposure = float(aces_params[0])
        gamma = float(aces_params[1])
        inv_gamma = (1.0 / gamma) if (not use_srgb and gamma != 1.0) else 0.0
    else:
        do_aces = 0
        exposure = 1.0
        inv_gamma = 0.0

    do_vig = 1 if vignette_strength is not None else 0
    vig_s = float(vignette_strength) if vignette_strength is not None else 0.0

    pi_list = [width, height, num_mips, do_aces, do_vig, *flat_mip_ints]
    pf_list = [bloom_scale, exposure, inv_gamma, vig_s]

    out_color = torch.empty((height, width, 4), dtype=torch.float32, device=dev)
    num_tx = (width + 15) // 16
    num_ty = (height + 15) // 16
    lib.post_composite_aces_vignette(
        in_color_c,
        arena,
        out_color,
        pi_list,
        pf_list,
        threads=(num_tx * 16, num_ty * 16),
        group_size=(16, 16),
    )
    return out_color


def colorize_linear_depth(
    depth: Tensor,
    near: float,
    far: float,
    max_eye_z: float = 10.0,
) -> Tensor:
    """Convert hyperbolic `[0, 1]` NDC depth into a high-contrast `(H, W, 4)` perceptual colormap."""
    dev = depth.device
    height, width = int(depth.shape[0]), int(depth.shape[1])

    if (
        METAL_ENABLED
        and dev.type == "mps"
        and torch.backends.mps.is_available()
        and not (torch.is_grad_enabled() and depth.requires_grad)
    ):
        lib = get_metal_raster_library()
        d_c = _as_contig_f32(depth)
        out_color = torch.empty((height, width, 4), dtype=torch.float32, device=dev)
        num_pixels = height * width
        threads = ((num_pixels + 255) // 256) * 256
        lib.colorize_linear_depth_msl(
            d_c,
            out_color,
            num_pixels,
            float(near),
            float(far),
            float(max_eye_z),
            threads=threads,
            group_size=256,
        )
        return out_color

    d = depth.clamp(0.0, 1.0)
    z_eye = (float(near) * float(far)) / (float(far) - d * (float(far) - float(near))).clamp(min=1e-6)
    t = ((z_eye - float(near)) / max(float(max_eye_z) - float(near), 1e-6)).clamp(0.0, 1.0)
    s = (1.0 - t).unsqueeze(-1)

    c0 = torch.tensor([0.14, 0.07, 0.36], dtype=torch.float32, device=dev)
    c1 = torch.tensor([0.07, 0.48, 0.84], dtype=torch.float32, device=dev)
    c2 = torch.tensor([0.16, 0.88, 0.72], dtype=torch.float32, device=dev)
    c3 = torch.tensor([0.98, 0.84, 0.32], dtype=torch.float32, device=dev)
    c4 = torch.tensor([1.00, 0.98, 0.86], dtype=torch.float32, device=dev)

    seg0 = c0 + (c1 - c0) * (s / 0.36).clamp(0.0, 1.0)
    seg1 = c1 + (c2 - c1) * ((s - 0.36) / 0.20).clamp(0.0, 1.0)
    seg2 = c2 + (c3 - c2) * ((s - 0.56) / 0.19).clamp(0.0, 1.0)
    seg3 = c3 + (c4 - c3) * ((s - 0.75) / 0.25).clamp(0.0, 1.0)
    fg_rgb = torch.where(
        s < 0.36,
        seg0,
        torch.where(s < 0.56, seg1, torch.where(s < 0.75, seg2, seg3)),
    )

    bg_rgb = torch.tensor([0.03, 0.04, 0.07], dtype=torch.float32, device=dev)
    rgb = torch.where((d < 0.9999).unsqueeze(-1), fg_rgb, bg_rgb)
    return torch.cat([rgb, torch.ones((height, width, 1), dtype=torch.float32, device=dev)], dim=-1)


def metal_rgba_f32_to_u8(
    fb_color: Tensor,
    out_u8: Tensor,
    gamma: float | None = None,
) -> None:
    """Fused Metal clamp + optional gamma + RGBA8 quantization directly into `out_u8` (`(H, W, 4)` uint8)."""
    num_pixels = int(fb_color.shape[0]) * int(fb_color.shape[1])
    if num_pixels == 0:
        return
    in_c = _as_contig_f32(fb_color)
    inv_gamma = (1.0 / float(gamma)) if (gamma is not None and float(gamma) != 1.0) else 0.0
    lib = get_metal_raster_library()
    threads = ((num_pixels + 255) // 256) * 256
    lib.rgba_f32_to_u8_msl(
        in_c,
        out_u8,
        num_pixels,
        float(inv_gamma),
        threads=threads,
        group_size=256,
    )


__all__ = [
    "METAL_ENABLED",
    "clear_metal_caches",
    "colorize_linear_depth",
    "get_metal_raster_library",
    "metal_enabled",
    "metal_post_process",
    "metal_rasterize_and_shade_standard",
    "metal_rasterize_vis",
    "metal_render_hybrid_metaballs",
    "metal_rgba_f32_to_u8",
]
