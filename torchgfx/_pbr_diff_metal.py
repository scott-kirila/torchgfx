"""JIT-compiled Metal forward+backward autograd kernels for differentiable PBR rendering on MPS."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any

import torch
from torch import Tensor
import torch.nn.functional as F

from .resources import Texture2D

_MSL_PBR_DIFF_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

constant float PI_F = 3.14159265358979323846f;
constant float INV_PI_F = 0.31830988618379067154f;
constant float INV_2PI_F = 0.15915494309189533577f;

inline int pos_mod(int a, int m) {
    int r = a % m;
    return (r < 0) ? (r + m) : r;
}

inline float3 load_planar_rgb(device const float* buf, long plane_off, int hw, int idx) {
    return float3(
        buf[plane_off + idx],
        buf[plane_off + long(hw) + idx],
        buf[plane_off + long(2 * hw) + idx]
    );
}

inline void atomic_add_planar_rgb(device atomic_float* buf, long plane_off, int hw, int idx, float3 val) {
    if (val.x != 0.0f) atomic_fetch_add_explicit(&buf[plane_off + idx], val.x, memory_order_relaxed);
    if (val.y != 0.0f) atomic_fetch_add_explicit(&buf[plane_off + long(hw) + idx], val.y, memory_order_relaxed);
    if (val.z != 0.0f) atomic_fetch_add_explicit(&buf[plane_off + long(2 * hw) + idx], val.z, memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// 1. Differentiable Trilinear Mipmapped Texture Sampling (Repeat Wrap)
// ---------------------------------------------------------------------------

inline float3 sample_mip_level_fwd(
    device const float* mip_buf,
    long                off,
    int                 mh,
    int                 mw,
    float               uw,
    float               vw
) {
    float ix = uw * float(mw) - 0.5f;
    float iy = (1.0f - vw) * float(mh) - 0.5f;
    int x0_i = int(floor(ix));
    int y0_i = int(floor(iy));
    float tx = ix - float(x0_i);
    float ty = iy - float(y0_i);

    int cx0 = pos_mod(x0_i, mw);
    int cx1 = (cx0 + 1 == mw) ? 0 : (cx0 + 1);
    int cy0 = pos_mod(y0_i, mh);
    int cy1 = (cy0 + 1 == mh) ? 0 : (cy0 + 1);

    int hw = mh * mw;
    float3 c00 = load_planar_rgb(mip_buf, off, hw, cy0 * mw + cx0);
    float3 c10 = load_planar_rgb(mip_buf, off, hw, cy0 * mw + cx1);
    float3 c01 = load_planar_rgb(mip_buf, off, hw, cy1 * mw + cx0);
    float3 c11 = load_planar_rgb(mip_buf, off, hw, cy1 * mw + cx1);

    float3 c0 = c00 + tx * (c10 - c00);
    float3 c1 = c01 + tx * (c11 - c01);
    return c0 + ty * (c1 - c0);
}

inline void sample_mip_level_bwd(
    device const float*  mip_buf,
    device atomic_float* d_mip_buf,
    long                 off,
    int                  mh,
    int                  mw,
    float                uw,
    float                vw,
    float3               g_lvl,
    int                  need_mip_grad,
    int                  need_uv_grad,
    thread float3&       out_c,
    thread float&        d_u,
    thread float&        d_v
) {
    float ix = uw * float(mw) - 0.5f;
    float iy = (1.0f - vw) * float(mh) - 0.5f;
    int x0_i = int(floor(ix));
    int y0_i = int(floor(iy));
    float tx = ix - float(x0_i);
    float ty = iy - float(y0_i);

    int cx0 = pos_mod(x0_i, mw);
    int cx1 = (cx0 + 1 == mw) ? 0 : (cx0 + 1);
    int cy0 = pos_mod(y0_i, mh);
    int cy1 = (cy0 + 1 == mh) ? 0 : (cy0 + 1);

    int hw = mh * mw;
    int r00 = cy0 * mw + cx0;
    int r10 = cy0 * mw + cx1;
    int r01 = cy1 * mw + cx0;
    int r11 = cy1 * mw + cx1;

    float3 c00 = load_planar_rgb(mip_buf, off, hw, r00);
    float3 c10 = load_planar_rgb(mip_buf, off, hw, r10);
    float3 c01 = load_planar_rgb(mip_buf, off, hw, r01);
    float3 c11 = load_planar_rgb(mip_buf, off, hw, r11);

    float3 c0 = c00 + tx * (c10 - c00);
    float3 c1 = c01 + tx * (c11 - c01);
    out_c = c0 + ty * (c1 - c0);

    if (need_uv_grad != 0) {
        float3 d_tx_v = (c10 - c00) * (1.0f - ty) + (c11 - c01) * ty;
        float3 d_ty_v = c1 - c0;
        d_u += dot(g_lvl, d_tx_v) * float(mw);
        d_v += -dot(g_lvl, d_ty_v) * float(mh);
    }

    if (need_mip_grad != 0) {
        float w00 = (1.0f - tx) * (1.0f - ty);
        float w10 = tx * (1.0f - ty);
        float w01 = (1.0f - tx) * ty;
        float w11 = tx * ty;
        atomic_add_planar_rgb(d_mip_buf, off, hw, r00, g_lvl * w00);
        atomic_add_planar_rgb(d_mip_buf, off, hw, r10, g_lvl * w10);
        atomic_add_planar_rgb(d_mip_buf, off, hw, r01, g_lvl * w01);
        atomic_add_planar_rgb(d_mip_buf, off, hw, r11, g_lvl * w11);
    }
}

kernel void sample_tex_trilinear_fwd_msl(
    device const float*  mip_buf  [[buffer(0)]],
    device const int*    mip_meta [[buffer(1)]],
    device const float2* uv       [[buffer(2)]],
    device const float*  clod     [[buffer(3)]],
    device float*        out_rgb  [[buffer(4)]],
    constant const long* pi       [[buffer(5)]],
    uint                 gid      [[thread_position_in_grid]]
) {
    int n_frag = int(pi[0]);
    if (int(gid) >= n_frag) {
        return;
    }
    int num_mips = int(pi[1]);
    float2 uv_i = uv[gid];
    float uw = uv_i.x - floor(uv_i.x);
    float vw = uv_i.y - floor(uv_i.y);

    float lod_v = clamp(clod[gid], 0.0f, float(num_mips - 1));
    int m_lo = clamp(int(floor(lod_v)), 0, num_mips - 1);
    int m_hi = min(m_lo + 1, num_mips - 1);
    float m_f = lod_v - float(m_lo);

    long off_lo = long(mip_meta[m_lo * 3 + 0]);
    int  mh_lo  = mip_meta[m_lo * 3 + 1];
    int  mw_lo  = mip_meta[m_lo * 3 + 2];
    float3 c_lo = sample_mip_level_fwd(mip_buf, off_lo, mh_lo, mw_lo, uw, vw);

    float3 rgb;
    if (m_hi == m_lo || m_f <= 0.0f) {
        rgb = c_lo;
    } else {
        long off_hi = long(mip_meta[m_hi * 3 + 0]);
        int  mh_hi  = mip_meta[m_hi * 3 + 1];
        int  mw_hi  = mip_meta[m_hi * 3 + 2];
        float3 c_hi = sample_mip_level_fwd(mip_buf, off_hi, mh_hi, mw_hi, uw, vw);
        rgb = c_lo + m_f * (c_hi - c_lo);
    }

    long b3 = long(gid) * 3;
    out_rgb[b3 + 0] = rgb.x;
    out_rgb[b3 + 1] = rgb.y;
    out_rgb[b3 + 2] = rgb.z;
}

kernel void sample_tex_trilinear_bwd_msl(
    device const float*  mip_buf   [[buffer(0)]],
    device const int*    mip_meta  [[buffer(1)]],
    device const float2* uv        [[buffer(2)]],
    device const float*  clod      [[buffer(3)]],
    device const float*  grad_out  [[buffer(4)]],
    device atomic_float* d_mip_buf [[buffer(5)]],
    device float2*       d_uv      [[buffer(6)]],
    device float*        d_clod    [[buffer(7)]],
    constant const long* pi        [[buffer(8)]],
    uint                 gid       [[thread_position_in_grid]]
) {
    // pi: [0]=n_frag, [1]=num_mips, [2]=need_mip_grad, [3]=need_uv_grad, [4]=need_clod_grad
    int n_frag = int(pi[0]);
    if (int(gid) >= n_frag) {
        return;
    }
    int num_mips       = int(pi[1]);
    int need_mip_grad  = int(pi[2]);
    int need_uv_grad   = int(pi[3]);
    int need_clod_grad = int(pi[4]);

    float2 uv_i = uv[gid];
    float uw = uv_i.x - floor(uv_i.x);
    float vw = uv_i.y - floor(uv_i.y);

    float lod_v = clamp(clod[gid], 0.0f, float(num_mips - 1));
    int m_lo = clamp(int(floor(lod_v)), 0, num_mips - 1);
    int m_hi = min(m_lo + 1, num_mips - 1);
    float m_f = lod_v - float(m_lo);

    long b3 = long(gid) * 3;
    float3 g_out = float3(grad_out[b3 + 0], grad_out[b3 + 1], grad_out[b3 + 2]);

    float d_u = 0.0f;
    float d_v = 0.0f;
    float3 c_lo = float3(0.0f);
    float3 c_hi = float3(0.0f);

    long off_lo = long(mip_meta[m_lo * 3 + 0]);
    int  mh_lo  = mip_meta[m_lo * 3 + 1];
    int  mw_lo  = mip_meta[m_lo * 3 + 2];

    if (m_hi == m_lo) {
        sample_mip_level_bwd(
            mip_buf, d_mip_buf, off_lo, mh_lo, mw_lo, uw, vw,
            g_out, need_mip_grad, need_uv_grad, c_lo, d_u, d_v
        );
        c_hi = c_lo;
    } else {
        sample_mip_level_bwd(
            mip_buf, d_mip_buf, off_lo, mh_lo, mw_lo, uw, vw,
            g_out * (1.0f - m_f), need_mip_grad, need_uv_grad, c_lo, d_u, d_v
        );
        long off_hi = long(mip_meta[m_hi * 3 + 0]);
        int  mh_hi  = mip_meta[m_hi * 3 + 1];
        int  mw_hi  = mip_meta[m_hi * 3 + 2];
        sample_mip_level_bwd(
            mip_buf, d_mip_buf, off_hi, mh_hi, mw_hi, uw, vw,
            g_out * m_f, need_mip_grad, need_uv_grad, c_hi, d_u, d_v
        );
    }

    if (need_uv_grad != 0) {
        d_uv[gid] = float2(d_u, d_v);
    }
    if (need_clod_grad != 0) {
        d_clod[gid] = dot(g_out, c_hi - c_lo);
    }
}

// ---------------------------------------------------------------------------
// 2. Differentiable Opaque PBR Lighting + Split-Sum IBL + Punctual Lights
// ---------------------------------------------------------------------------

inline float3 sample_equirect_fwd(device const float* tex, int h_e, int w_e, float3 raw_d) {
    float len_d = max(length(raw_d), 1e-8f);
    float3 d = raw_d / len_d;
    float u = atan2(d.z, d.x) * INV_2PI_F + 0.5f;
    float v = acos(clamp(d.y, -1.0f + 1e-7f, 1.0f - 1e-7f)) * INV_PI_F;
    float fx = u * float(w_e) - 0.5f;
    float fy = v * float(h_e) - 0.5f;
    int x0_i = int(floor(fx));
    int y0_i = int(floor(fy));
    float tx = fx - float(x0_i);
    float ty = fy - float(y0_i);

    int x0 = pos_mod(x0_i, w_e);
    int x1 = (x0 + 1 == w_e) ? 0 : (x0 + 1);
    int y0 = clamp(y0_i, 0, h_e - 1);
    int y1 = clamp(y0_i + 1, 0, h_e - 1);

    int hw = h_e * w_e;
    float3 c00 = load_planar_rgb(tex, 0, hw, y0 * w_e + x0);
    float3 c10 = load_planar_rgb(tex, 0, hw, y0 * w_e + x1);
    float3 c01 = load_planar_rgb(tex, 0, hw, y1 * w_e + x0);
    float3 c11 = load_planar_rgb(tex, 0, hw, y1 * w_e + x1);

    float3 top = c00 * (1.0f - tx) + c10 * tx;
    float3 bot = c01 * (1.0f - tx) + c11 * tx;
    return top * (1.0f - ty) + bot * ty;
}

inline void sample_equirect_bwd(
    device const float*  tex,
    device atomic_float* d_tex,
    int                  h_e,
    int                  w_e,
    float3               raw_d,
    float3               g_out,
    int                  need_tex_grad,
    thread float3&       d_raw_d
) {
    float raw_len = length(raw_d);
    float denom = max(raw_len, 1e-8f);
    float3 d = raw_d / denom;
    float y_c = clamp(d.y, -1.0f + 1e-7f, 1.0f - 1e-7f);
    float u = atan2(d.z, d.x) * INV_2PI_F + 0.5f;
    float v = acos(y_c) * INV_PI_F;
    float fx = u * float(w_e) - 0.5f;
    float fy = v * float(h_e) - 0.5f;
    int x0_i = int(floor(fx));
    int y0_i = int(floor(fy));
    float tx = fx - float(x0_i);
    float ty = fy - float(y0_i);

    int x0 = pos_mod(x0_i, w_e);
    int x1 = (x0 + 1 == w_e) ? 0 : (x0 + 1);
    int y0 = clamp(y0_i, 0, h_e - 1);
    int y1 = clamp(y0_i + 1, 0, h_e - 1);

    int hw = h_e * w_e;
    int r00 = y0 * w_e + x0;
    int r10 = y0 * w_e + x1;
    int r01 = y1 * w_e + x0;
    int r11 = y1 * w_e + x1;

    float3 c00 = load_planar_rgb(tex, 0, hw, r00);
    float3 c10 = load_planar_rgb(tex, 0, hw, r10);
    float3 c01 = load_planar_rgb(tex, 0, hw, r01);
    float3 c11 = load_planar_rgb(tex, 0, hw, r11);

    float d_tx = dot(g_out, (c10 - c00) * (1.0f - ty) + (c11 - c01) * ty);
    float d_ty = dot(g_out, (c01 - c00) * (1.0f - tx) + (c11 - c10) * tx);

    float d_u = d_tx * float(w_e);
    float d_v = d_ty * float(h_e);

    float r2 = d.x * d.x + d.z * d.z;
    float d_dx = 0.0f;
    float d_dz = 0.0f;
    if (r2 > 1e-12f) {
        float inv_r2 = INV_2PI_F / r2;
        d_dx = d_u * (-d.z * inv_r2);
        d_dz = d_u * ( d.x * inv_r2);
    }
    float d_dy = 0.0f;
    if (d.y > (-1.0f + 1e-7f) && d.y < (1.0f - 1e-7f)) {
        d_dy = d_v * (-INV_PI_F / sqrt(max(1.0f - y_c * y_c, 1e-12f)));
    }

    float3 d_d = float3(d_dx, d_dy, d_dz);
    d_raw_d += (raw_len >= 1e-8f) ? ((d_d - dot(d_d, d) * d) / raw_len) : (d_d / 1e-8f);

    if (need_tex_grad != 0) {
        atomic_add_planar_rgb(d_tex, 0, hw, r00, g_out * ((1.0f - tx) * (1.0f - ty)));
        atomic_add_planar_rgb(d_tex, 0, hw, r10, g_out * (tx * (1.0f - ty)));
        atomic_add_planar_rgb(d_tex, 0, hw, r01, g_out * ((1.0f - tx) * ty));
        atomic_add_planar_rgb(d_tex, 0, hw, r11, g_out * (tx * ty));
    }
}

inline float3 sample_prefiltered_fwd(
    device const float* pref_mips,
    int                 num_mips,
    int                 h_p,
    int                 w_p,
    float3              raw_d,
    float               rough
) {
    float lod = clamp(rough, 0.0f, 1.0f) * float(max(num_mips - 1, 0));
    int lo = clamp(int(floor(lod)), 0, num_mips - 1);
    int hi = min(lo + 1, num_mips - 1);
    float frac = lod - float(lo);

    float len_d = max(length(raw_d), 1e-8f);
    float3 d = raw_d / len_d;
    float u = atan2(d.z, d.x) * INV_2PI_F + 0.5f;
    float v = acos(clamp(d.y, -1.0f + 1e-7f, 1.0f - 1e-7f)) * INV_PI_F;
    float fx = u * float(w_p) - 0.5f;
    float fy = v * float(h_p) - 0.5f;
    int x0_i = int(floor(fx));
    int y0_i = int(floor(fy));
    float tx = fx - float(x0_i);
    float ty = fy - float(y0_i);

    int x0 = pos_mod(x0_i, w_p);
    int x1 = (x0 + 1 == w_p) ? 0 : (x0 + 1);
    int y0 = clamp(y0_i, 0, h_p - 1);
    int y1 = clamp(y0_i + 1, 0, h_p - 1);

    int hw = h_p * w_p;
    long mip_stride = long(3) * long(hw);
    int r00 = y0 * w_p + x0;
    int r10 = y0 * w_p + x1;
    int r01 = y1 * w_p + x0;
    int r11 = y1 * w_p + x1;

    long off_lo = long(lo) * mip_stride;
    float3 lo00 = load_planar_rgb(pref_mips, off_lo, hw, r00);
    float3 lo10 = load_planar_rgb(pref_mips, off_lo, hw, r10);
    float3 lo01 = load_planar_rgb(pref_mips, off_lo, hw, r01);
    float3 lo11 = load_planar_rgb(pref_mips, off_lo, hw, r11);
    float3 c_lo = (lo00 * (1.0f - tx) + lo10 * tx) * (1.0f - ty) + (lo01 * (1.0f - tx) + lo11 * tx) * ty;

    if (hi == lo) {
        return c_lo;
    }
    long off_hi = long(hi) * mip_stride;
    float3 hi00 = load_planar_rgb(pref_mips, off_hi, hw, r00);
    float3 hi10 = load_planar_rgb(pref_mips, off_hi, hw, r10);
    float3 hi01 = load_planar_rgb(pref_mips, off_hi, hw, r01);
    float3 hi11 = load_planar_rgb(pref_mips, off_hi, hw, r11);
    float3 c_hi = (hi00 * (1.0f - tx) + hi10 * tx) * (1.0f - ty) + (hi01 * (1.0f - tx) + hi11 * tx) * ty;
    return c_lo * (1.0f - frac) + c_hi * frac;
}

inline void sample_prefiltered_bwd(
    device const float*  pref_mips,
    device atomic_float* d_pref,
    int                  num_mips,
    int                  h_p,
    int                  w_p,
    float3               raw_d,
    float                rough,
    float3               g_out,
    int                  need_pref_grad,
    thread float3&       d_raw_d,
    thread float&        d_rough
) {
    float r_cl = clamp(rough, 0.0f, 1.0f);
    float max_lod = float(max(num_mips - 1, 0));
    float lod = r_cl * max_lod;
    int lo = clamp(int(floor(lod)), 0, num_mips - 1);
    int hi = min(lo + 1, num_mips - 1);
    float frac = lod - float(lo);

    float raw_len = length(raw_d);
    float denom = max(raw_len, 1e-8f);
    float3 d = raw_d / denom;
    float y_c = clamp(d.y, -1.0f + 1e-7f, 1.0f - 1e-7f);
    float u = atan2(d.z, d.x) * INV_2PI_F + 0.5f;
    float v = acos(y_c) * INV_PI_F;
    float fx = u * float(w_p) - 0.5f;
    float fy = v * float(h_p) - 0.5f;
    int x0_i = int(floor(fx));
    int y0_i = int(floor(fy));
    float tx = fx - float(x0_i);
    float ty = fy - float(y0_i);

    int x0 = pos_mod(x0_i, w_p);
    int x1 = (x0 + 1 == w_p) ? 0 : (x0 + 1);
    int y0 = clamp(y0_i, 0, h_p - 1);
    int y1 = clamp(y0_i + 1, 0, h_p - 1);

    int hw = h_p * w_p;
    long mip_stride = long(3) * long(hw);
    int r00 = y0 * w_p + x0;
    int r10 = y0 * w_p + x1;
    int r01 = y1 * w_p + x0;
    int r11 = y1 * w_p + x1;

    long off_lo = long(lo) * mip_stride;
    float3 lo00 = load_planar_rgb(pref_mips, off_lo, hw, r00);
    float3 lo10 = load_planar_rgb(pref_mips, off_lo, hw, r10);
    float3 lo01 = load_planar_rgb(pref_mips, off_lo, hw, r01);
    float3 lo11 = load_planar_rgb(pref_mips, off_lo, hw, r11);
    float3 c_lo = (lo00 * (1.0f - tx) + lo10 * tx) * (1.0f - ty) + (lo01 * (1.0f - tx) + lo11 * tx) * ty;

    float3 g_lo = g_out * (1.0f - frac);
    float d_tx = dot(g_lo, (lo10 - lo00) * (1.0f - ty) + (lo11 - lo01) * ty);
    float d_ty = dot(g_lo, (lo01 - lo00) * (1.0f - tx) + (lo11 - lo10) * tx);

    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;

    if (hi == lo) {
        if (need_pref_grad != 0) {
            atomic_add_planar_rgb(d_pref, off_lo, hw, r00, g_out * w00);
            atomic_add_planar_rgb(d_pref, off_lo, hw, r10, g_out * w10);
            atomic_add_planar_rgb(d_pref, off_lo, hw, r01, g_out * w01);
            atomic_add_planar_rgb(d_pref, off_lo, hw, r11, g_out * w11);
        }
        d_tx = dot(g_out, (lo10 - lo00) * (1.0f - ty) + (lo11 - lo01) * ty);
        d_ty = dot(g_out, (lo01 - lo00) * (1.0f - tx) + (lo11 - lo10) * tx);
    } else {
        long off_hi = long(hi) * mip_stride;
        float3 hi00 = load_planar_rgb(pref_mips, off_hi, hw, r00);
        float3 hi10 = load_planar_rgb(pref_mips, off_hi, hw, r10);
        float3 hi01 = load_planar_rgb(pref_mips, off_hi, hw, r01);
        float3 hi11 = load_planar_rgb(pref_mips, off_hi, hw, r11);
        float3 c_hi = (hi00 * (1.0f - tx) + hi10 * tx) * (1.0f - ty) + (hi01 * (1.0f - tx) + hi11 * tx) * ty;

        float3 g_hi = g_out * frac;
        d_tx += dot(g_hi, (hi10 - hi00) * (1.0f - ty) + (hi11 - hi01) * ty);
        d_ty += dot(g_hi, (hi01 - hi00) * (1.0f - tx) + (hi11 - hi10) * tx);

        if (rough > 0.0f && rough < 1.0f && num_mips > 1) {
            d_rough += dot(g_out, c_hi - c_lo) * max_lod;
        }
        if (need_pref_grad != 0) {
            atomic_add_planar_rgb(d_pref, off_lo, hw, r00, g_lo * w00);
            atomic_add_planar_rgb(d_pref, off_lo, hw, r10, g_lo * w10);
            atomic_add_planar_rgb(d_pref, off_lo, hw, r01, g_lo * w01);
            atomic_add_planar_rgb(d_pref, off_lo, hw, r11, g_lo * w11);
            atomic_add_planar_rgb(d_pref, off_hi, hw, r00, g_hi * w00);
            atomic_add_planar_rgb(d_pref, off_hi, hw, r10, g_hi * w10);
            atomic_add_planar_rgb(d_pref, off_hi, hw, r01, g_hi * w01);
            atomic_add_planar_rgb(d_pref, off_hi, hw, r11, g_hi * w11);
        }
    }

    float d_u = d_tx * float(w_p);
    float d_v = d_ty * float(h_p);
    float r2 = d.x * d.x + d.z * d.z;
    float d_dx = 0.0f;
    float d_dz = 0.0f;
    if (r2 > 1e-12f) {
        float inv_r2 = INV_2PI_F / r2;
        d_dx = d_u * (-d.z * inv_r2);
        d_dz = d_u * ( d.x * inv_r2);
    }
    float d_dy = 0.0f;
    if (d.y > (-1.0f + 1e-7f) && d.y < (1.0f - 1e-7f)) {
        d_dy = d_v * (-INV_PI_F / sqrt(max(1.0f - y_c * y_c, 1e-12f)));
    }
    float3 d_d = float3(d_dx, d_dy, d_dz);
    d_raw_d += (raw_len >= 1e-8f) ? ((d_d - dot(d_d, d) * d) / raw_len) : (d_d / 1e-8f);
}

inline float2 sample_brdf_fwd(device const float* lut, int h_l, int w_l, float ndotv, float rough) {
    float fx = clamp(clamp(ndotv, 0.0f, 1.0f) * float(w_l) - 0.5f, 0.0f, float(w_l - 1));
    float fy = clamp(clamp(rough, 0.0f, 1.0f) * float(h_l) - 0.5f, 0.0f, float(h_l - 1));
    int x0 = clamp(int(floor(fx)), 0, w_l - 1);
    int y0 = clamp(int(floor(fy)), 0, h_l - 1);
    int x1 = min(x0 + 1, w_l - 1);
    int y1 = min(y0 + 1, h_l - 1);
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    int hw = h_l * w_l;

    int r00 = y0 * w_l + x0;
    int r10 = y0 * w_l + x1;
    int r01 = y1 * w_l + x0;
    int r11 = y1 * w_l + x1;
    float2 c00 = float2(lut[r00], lut[hw + r00]);
    float2 c10 = float2(lut[r10], lut[hw + r10]);
    float2 c01 = float2(lut[r01], lut[hw + r01]);
    float2 c11 = float2(lut[r11], lut[hw + r11]);
    return (c00 * (1.0f - tx) + c10 * tx) * (1.0f - ty) + (c01 * (1.0f - tx) + c11 * tx) * ty;
}

inline void sample_brdf_bwd(
    device const float* lut,
    int                 h_l,
    int                 w_l,
    float               ndotv,
    float               rough,
    float2              g_ab,
    thread float&       d_ndotv,
    thread float&       d_rough
) {
    float nv_c = clamp(ndotv, 0.0f, 1.0f);
    float rg_c = clamp(rough, 0.0f, 1.0f);
    float fx_raw = nv_c * float(w_l) - 0.5f;
    float fy_raw = rg_c * float(h_l) - 0.5f;
    float fx = clamp(fx_raw, 0.0f, float(w_l - 1));
    float fy = clamp(fy_raw, 0.0f, float(h_l - 1));
    int x0 = clamp(int(floor(fx)), 0, w_l - 1);
    int y0 = clamp(int(floor(fy)), 0, h_l - 1);
    int x1 = min(x0 + 1, w_l - 1);
    int y1 = min(y0 + 1, h_l - 1);
    float tx = fx - float(x0);
    float ty = fy - float(y0);
    int hw = h_l * w_l;

    int r00 = y0 * w_l + x0;
    int r10 = y0 * w_l + x1;
    int r01 = y1 * w_l + x0;
    int r11 = y1 * w_l + x1;
    float2 c00 = float2(lut[r00], lut[hw + r00]);
    float2 c10 = float2(lut[r10], lut[hw + r10]);
    float2 c01 = float2(lut[r01], lut[hw + r01]);
    float2 c11 = float2(lut[r11], lut[hw + r11]);

    float d_tx = dot(g_ab, (c10 - c00) * (1.0f - ty) + (c11 - c01) * ty);
    float d_ty = dot(g_ab, (c01 - c00) * (1.0f - tx) + (c11 - c10) * tx);

    if (ndotv > 0.0f && ndotv < 1.0f && fx_raw > 0.0f && fx_raw < float(w_l - 1)) {
        d_ndotv += d_tx * float(w_l);
    }
    if (rough > 0.0f && rough < 1.0f && fy_raw > 0.0f && fy_raw < float(h_l - 1)) {
        d_rough += d_ty * float(h_l);
    }
}

inline float3 eval_ggx_direct_fwd(
    float3 n,
    float3 v,
    float3 l,
    float3 alb,
    float3 f0,
    float  metal,
    float  alpha2,
    float  k_dir,
    float  ndotv,
    float3 energy_comp,
    float3 radiance,
    float  weight
) {
    float3 hv = v + l;
    float3 h = hv / max(length(hv), 1e-8f);
    float ndotl = clamp(dot(n, l), 0.0f, 1.0f);
    float ndoth = clamp(dot(n, h), 0.0f, 1.0f);
    float vdoth = clamp(dot(v, h), 0.0f, 1.0f);

    float d_den = ndoth * ndoth * (alpha2 - 1.0f) + 1.0f;
    float d_ggx = alpha2 / (PI_F * d_den * d_den + 1e-7f);
    float vis = 0.25f / ((ndotv * (1.0f - k_dir) + k_dir) * (ndotl * (1.0f - k_dir) + k_dir));
    float omv = 1.0f - vdoth;
    float omv2 = omv * omv;
    float omv5 = omv2 * omv2 * omv;
    float3 f_dir = f0 + (1.0f - f0) * omv5;
    float3 kd_dir = (1.0f - f_dir) * (1.0f - metal);
    float3 brdf = kd_dir * alb * INV_PI_F + (d_ggx * vis) * f_dir * energy_comp;
    return brdf * radiance * (ndotl * weight);
}

inline void eval_ggx_direct_bwd(
    float3         n,
    float3         v,
    float3         l,
    float3         alb,
    float3         f0,
    float          metal,
    float          alpha2,
    float          k_dir,
    float          ndotv,
    float3         energy_comp,
    float3         radiance,
    float          weight,
    float3         g_hdr,
    thread float3& d_n,
    thread float3& d_v,
    thread float3& d_l,
    thread float3& d_alb,
    thread float3& d_f0,
    thread float&  d_metal,
    thread float&  d_alpha2,
    thread float&  d_k_dir,
    thread float&  d_ndotv,
    thread float3& d_energy_comp,
    thread float3& d_radiance,
    thread float&  d_weight
) {
    float3 hv = v + l;
    float hv_len = length(hv);
    float3 h = hv / max(hv_len, 1e-8f);

    float ndotl_raw = dot(n, l);
    float ndoth_raw = dot(n, h);
    float vdoth_raw = dot(v, h);
    float ndotl = clamp(ndotl_raw, 0.0f, 1.0f);
    float ndoth = clamp(ndoth_raw, 0.0f, 1.0f);
    float vdoth = clamp(vdoth_raw, 0.0f, 1.0f);

    float d_den = ndoth * ndoth * (alpha2 - 1.0f) + 1.0f;
    float d_denom = PI_F * d_den * d_den + 1e-7f;
    float d_ggx = alpha2 / d_denom;
    float gv_t = ndotv * (1.0f - k_dir) + k_dir;
    float gl_t = ndotl * (1.0f - k_dir) + k_dir;
    float vis = 0.25f / (gv_t * gl_t);

    float omv = 1.0f - vdoth;
    float omv2 = omv * omv;
    float omv4 = omv2 * omv2;
    float omv5 = omv4 * omv;
    float3 f_dir = f0 + (1.0f - f0) * omv5;
    float3 kd_dir = (1.0f - f_dir) * (1.0f - metal);
    float3 brdf = kd_dir * alb * INV_PI_F + (d_ggx * vis) * f_dir * energy_comp;

    float nw = ndotl * weight;
    float3 g_brdf = g_hdr * radiance * nw;
    d_radiance = g_hdr * brdf * nw;
    float g_nw = dot(g_hdr, brdf * radiance);
    d_weight = g_nw * ndotl;
    float d_ndotl = g_nw * weight;

    float3 d_kd = g_brdf * alb * INV_PI_F;
    d_alb += g_brdf * kd_dir * INV_PI_F;

    float dv = d_ggx * vis;
    float3 d_f = g_brdf * (dv * energy_comp) - d_kd * (1.0f - metal);
    d_metal += -dot(d_kd, 1.0f - f_dir);
    d_energy_comp += g_brdf * (dv * f_dir);

    float d_dv = dot(g_brdf, f_dir * energy_comp);
    float d_d_ggx = d_dv * vis;
    float d_vis = d_dv * d_ggx;

    d_f0 += d_f * (1.0f - omv5);
    float d_vdoth = dot(d_f, 1.0f - f0) * (-5.0f * omv4);

    float d_gv = -d_vis * (vis / gv_t);
    float d_gl = -d_vis * (vis / gl_t);
    d_ndotv += d_gv * (1.0f - k_dir);
    d_ndotl += d_gl * (1.0f - k_dir);
    d_k_dir += d_gv * (1.0f - ndotv) + d_gl * (1.0f - ndotl);

    float d_d_den = -d_d_ggx * alpha2 * (2.0f * PI_F * d_den) / (d_denom * d_denom);
    d_alpha2 += d_d_ggx / d_denom + d_d_den * (ndoth * ndoth);
    float d_ndoth = d_d_den * (2.0f * ndoth * (alpha2 - 1.0f));

    float g_nl = (ndotl_raw > 0.0f && ndotl_raw < 1.0f) ? d_ndotl : 0.0f;
    float g_nh = (ndoth_raw > 0.0f && ndoth_raw < 1.0f) ? d_ndoth : 0.0f;
    float g_vh = (vdoth_raw > 0.0f && vdoth_raw < 1.0f) ? d_vdoth : 0.0f;

    float3 d_h = g_nh * n + g_vh * v;
    float3 d_hv = (hv_len >= 1e-8f) ? ((d_h - dot(d_h, h) * h) / hv_len) : (d_h / 1e-8f);
    d_n += g_nl * l + g_nh * h;
    d_v += g_vh * h + d_hv;
    d_l += g_nl * n + d_hv;
}

kernel void pbr_shade_diff_fwd_msl(
    device const float4* frag_pos_ao     [[buffer(0)]],
    device const float4* frag_n_rgh      [[buffer(1)]],
    device const float4* frag_v_met      [[buffer(2)]],
    device const float4* frag_alb_f0     [[buffer(3)]],
    device const float4* frag_em_sh      [[buffer(4)]],
    device const float*  sun_dir         [[buffer(5)]],
    device const float*  sun_col         [[buffer(6)]],
    device const float4* punctual_params [[buffer(7)]],
    device const float*  irr_map         [[buffer(8)]],
    device const float*  pref_mips       [[buffer(9)]],
    device const float*  brdf_lut        [[buffer(10)]],
    device float*        out_hdr         [[buffer(11)]],
    constant const long* pi              [[buffer(12)]],
    uint                 gid             [[thread_position_in_grid]]
) {
    // pi: [0]=n_vis, [1]=num_punctual, [2]=irr_h, [3]=irr_w, [4]=pref_m, [5]=pref_h, [6]=pref_w, [7]=lut_h, [8]=lut_w
    int n_vis = int(pi[0]);
    if (int(gid) >= n_vis) {
        return;
    }
    int num_p  = int(pi[1]);
    int irr_h  = int(pi[2]);
    int irr_w  = int(pi[3]);
    int pref_m = int(pi[4]);
    int pref_h = int(pi[5]);
    int pref_w = int(pi[6]);
    int lut_h  = int(pi[7]);
    int lut_w  = int(pi[8]);

    float4 pa = frag_pos_ao[gid];
    float4 nr = frag_n_rgh[gid];
    float4 vm = frag_v_met[gid];
    float4 af = frag_alb_f0[gid];
    float4 es = frag_em_sh[gid];

    float3 pos   = pa.xyz;
    float  ao    = pa.w;
    float3 n     = nr.xyz;
    float  rough = nr.w;
    float3 v     = vm.xyz;
    float  metal = vm.w;
    float3 alb   = af.xyz;
    float  f0_d  = af.w;
    float3 em    = es.xyz;
    float  sh_v  = es.w;

    float3 f0 = float3(f0_d) * (1.0f - metal) + alb * metal;
    float ndotv = clamp(dot(n, v), 1e-4f, 1.0f);

    float2 brdf_ab = sample_brdf_fwd(brdf_lut, lut_h, lut_w, ndotv, rough);
    float3 f_ss_ess = f0 * brdf_ab.x + brdf_ab.y;
    float ess = clamp(brdf_ab.x + brdf_ab.y, 1e-4f, 1.0f);
    float ems = 1.0f - ess;
    float3 f_avg = f0 + (1.0f - f0) * (1.0f / 21.0f);
    float3 f_ms_ems = (f_ss_ess * f_avg / max(1.0f - ems * f_avg, float3(1e-5f))) * ems;
    float3 energy_comp = 1.0f + f0 * (1.0f / max(ess, 1e-3f) - 1.0f);

    float alpha = rough * rough;
    float alpha2 = max(alpha * alpha, 1e-6f);
    float k_dir = (rough + 1.0f) * (rough + 1.0f) * 0.125f;

    float3 l_dir = float3(sun_dir[0], sun_dir[1], sun_dir[2]);
    float3 s_col = float3(sun_col[0], sun_col[1], sun_col[2]);
    float3 lo_direct = eval_ggx_direct_fwd(
        n, v, l_dir, alb, f0, metal, alpha2, k_dir, ndotv, energy_comp, s_col, sh_v
    );

    for (int j = 0; j < num_p; ++j) {
        float4 p0 = punctual_params[j * 4 + 0];
        float4 p1 = punctual_params[j * 4 + 1];
        float4 p2 = punctual_params[j * 4 + 2];
        float4 p3 = punctual_params[j * 4 + 3];

        float3 l_pos = p0.xyz;
        float  l_rng = p0.w;
        float3 l_rad = p1.xyz;
        float  is_spot = p1.w;

        float3 to_l = l_pos - pos;
        float dist2 = dot(to_l, to_l);
        float rng2 = l_rng * l_rng;
        if (dist2 < rng2) {
            float3 pl_dir = to_l * rsqrt(max(dist2, 1e-8f));
            float d_ratio2 = dist2 / rng2;
            float win = clamp(1.0f - d_ratio2 * d_ratio2, 0.0f, 1.0f);
            float atten = (win * win) / (dist2 + 0.05f);
            if (is_spot > 0.5f) {
                float3 sp_dir = p2.xyz;
                float cos_out = p2.w;
                float inv_cd = p3.x;
                float cd = dot(-pl_dir, sp_dir);
                float spot_t = clamp((cd - cos_out) * inv_cd, 0.0f, 1.0f);
                atten *= (spot_t * spot_t);
            }
            lo_direct += eval_ggx_direct_fwd(
                n, v, pl_dir, alb, f0, metal, alpha2, k_dir, ndotv, energy_comp, l_rad, atten
            );
        }
    }

    float3 irr = sample_equirect_fwd(irr_map, irr_h, irr_w, n);
    float3 refl = 2.0f * dot(n, v) * n - v;
    float3 pref_col = sample_prefiltered_fwd(pref_mips, pref_m, pref_h, pref_w, refl, rough);
    float3 spec_ibl = pref_col * f_ss_ess;
    float3 kd_ibl = max(1.0f - (f_ss_ess + f_ms_ems), float3(0.0f)) * (1.0f - metal);
    float3 ibl_total = spec_ibl + (f_ms_ems + kd_ibl * alb) * irr;

    float3 hdr = lo_direct + ibl_total * ao + em;
    long b3 = long(gid) * 3;
    out_hdr[b3 + 0] = hdr.x;
    out_hdr[b3 + 1] = hdr.y;
    out_hdr[b3 + 2] = hdr.z;
}

inline void simd_atomic_add_float(device atomic_float* dst, float v, uint simd_lane) {
    float s = simd_sum(v);
    if (simd_lane == 0u && s != 0.0f) {
        atomic_fetch_add_explicit(dst, s, memory_order_relaxed);
    }
}

inline void simd_atomic_add_vec3(device atomic_float* dst, float3 v, uint simd_lane) {
    float sx = simd_sum(v.x);
    float sy = simd_sum(v.y);
    float sz = simd_sum(v.z);
    if (simd_lane == 0u) {
        if (sx != 0.0f) atomic_fetch_add_explicit(&dst[0], sx, memory_order_relaxed);
        if (sy != 0.0f) atomic_fetch_add_explicit(&dst[1], sy, memory_order_relaxed);
        if (sz != 0.0f) atomic_fetch_add_explicit(&dst[2], sz, memory_order_relaxed);
    }
}

kernel void pbr_shade_diff_bwd_msl(
    device const float4* frag_pos_ao     [[buffer(0)]],
    device const float4* frag_n_rgh      [[buffer(1)]],
    device const float4* frag_v_met      [[buffer(2)]],
    device const float4* frag_alb_f0     [[buffer(3)]],
    device const float4* frag_em_sh      [[buffer(4)]],
    device const float*  sun_dir         [[buffer(5)]],
    device const float*  sun_col         [[buffer(6)]],
    device const float4* punctual_params [[buffer(7)]],
    device const float*  irr_map         [[buffer(8)]],
    device const float*  pref_mips       [[buffer(9)]],
    device const float*  brdf_lut        [[buffer(10)]],
    device const float*  grad_hdr        [[buffer(11)]],
    device float4*       d_frag_pos_ao   [[buffer(12)]],
    device float4*       d_frag_n_rgh    [[buffer(13)]],
    device float4*       d_frag_v_met    [[buffer(14)]],
    device float4*       d_frag_alb_f0   [[buffer(15)]],
    device float4*       d_frag_em_sh    [[buffer(16)]],
    device atomic_float* d_sun_dir       [[buffer(17)]],
    device atomic_float* d_sun_col       [[buffer(18)]],
    device atomic_float* d_punctual      [[buffer(19)]],
    device atomic_float* d_irr           [[buffer(20)]],
    device atomic_float* d_pref          [[buffer(21)]],
    constant const long* pi              [[buffer(22)]],
    uint                 gid             [[thread_position_in_grid]],
    uint                 simd_lane       [[thread_index_in_simdgroup]]
) {
    // pi: [0]=n_vis, [1]=num_p, [2]=irr_h, [3]=irr_w, [4]=pref_m, [5]=pref_h, [6]=pref_w,
    //     [7]=lut_h, [8]=lut_w, [9]=need_sdir, [10]=need_scol, [11]=need_punc,
    //     [12]=need_irr, [13]=need_pref
    int n_vis     = int(pi[0]);
    int num_p     = int(pi[1]);
    int irr_h     = int(pi[2]);
    int irr_w     = int(pi[3]);
    int pref_m    = int(pi[4]);
    int pref_h    = int(pi[5]);
    int pref_w    = int(pi[6]);
    int lut_h     = int(pi[7]);
    int lut_w     = int(pi[8]);
    int need_sdir = int(pi[9]);
    int need_scol = int(pi[10]);
    int need_punc = int(pi[11]);
    int need_irr  = int(pi[12]);
    int need_pref = int(pi[13]);

    bool active = (int(gid) < n_vis);

    float3 pos = 0, n = float3(0, 1, 0), v = float3(0, 0, 1), alb = 0, em = 0, g_hdr = 0;
    float ao = 1.0f, rough = 0.5f, metal = 0.0f, f0_d = 0.04f, sh_v = 1.0f;

    if (active) {
        float4 pa = frag_pos_ao[gid];
        float4 nr = frag_n_rgh[gid];
        float4 vm = frag_v_met[gid];
        float4 af = frag_alb_f0[gid];
        float4 es = frag_em_sh[gid];
        pos   = pa.xyz; ao    = pa.w;
        n     = nr.xyz; rough = nr.w;
        v     = vm.xyz; metal = vm.w;
        alb   = af.xyz; f0_d  = af.w;
        em    = es.xyz; sh_v  = es.w;
        long b3 = long(gid) * 3;
        g_hdr = float3(grad_hdr[b3 + 0], grad_hdr[b3 + 1], grad_hdr[b3 + 2]);
    }

    float3 f0 = float3(f0_d) * (1.0f - metal) + alb * metal;
    float nv_raw = dot(n, v);
    float ndotv = clamp(nv_raw, 1e-4f, 1.0f);

    float2 brdf_ab = active ? sample_brdf_fwd(brdf_lut, lut_h, lut_w, ndotv, rough) : float2(0.5f, 0.0f);
    float3 f_ss_ess = f0 * brdf_ab.x + brdf_ab.y;
    float ess_raw = brdf_ab.x + brdf_ab.y;
    float ess = clamp(ess_raw, 1e-4f, 1.0f);
    float ems = 1.0f - ess;
    float3 f_avg = f0 + (1.0f - f0) * (1.0f / 21.0f);
    float3 den_ms_raw = 1.0f - ems * f_avg;
    float3 den_ms = max(den_ms_raw, float3(1e-5f));
    float3 inv_den_ms = 1.0f / den_ms;
    float3 f_ms_ems = (f_ss_ess * f_avg * inv_den_ms) * ems;
    float ess_e = max(ess, 1e-3f);
    float3 energy_comp = 1.0f + f0 * (1.0f / ess_e - 1.0f);

    float alpha = rough * rough;
    float rough4 = alpha * alpha;
    float alpha2 = max(rough4, 1e-6f);
    float k_dir = (rough + 1.0f) * (rough + 1.0f) * 0.125f;

    float3 d_pos = 0, d_n = 0, d_v = 0, d_alb = 0, d_f0 = 0, d_energy_comp = 0;
    float d_metal = 0.0f, d_alpha2 = 0.0f, d_k_dir = 0.0f, d_ndotv = 0.0f, d_rough = 0.0f;
    float d_sh_v = 0.0f;

    // 1. Sun direct light backward (uniform SIMD reduction for d_sun_dir, d_sun_col)
    float3 l_dir = float3(sun_dir[0], sun_dir[1], sun_dir[2]);
    float3 s_col = float3(sun_col[0], sun_col[1], sun_col[2]);
    float3 d_l_sun = float3(0.0f);
    float3 d_sc_sun = float3(0.0f);
    if (active) {
        eval_ggx_direct_bwd(
            n, v, l_dir, alb, f0, metal, alpha2, k_dir, ndotv, energy_comp, s_col, sh_v, g_hdr,
            d_n, d_v, d_l_sun, d_alb, d_f0, d_metal, d_alpha2, d_k_dir, d_ndotv, d_energy_comp,
            d_sc_sun, d_sh_v
        );
    }
    if (need_sdir != 0) simd_atomic_add_vec3(d_sun_dir, d_l_sun, simd_lane);
    if (need_scol != 0) simd_atomic_add_vec3(d_sun_col, d_sc_sun, simd_lane);

    // 2. Punctual lights backward (uniform loop across SIMD group for clean simd_sum!)
    for (int j = 0; j < num_p; ++j) {
        float4 p0 = punctual_params[j * 4 + 0];
        float4 p1 = punctual_params[j * 4 + 1];
        float4 p2 = punctual_params[j * 4 + 2];
        float4 p3 = punctual_params[j * 4 + 3];

        float3 d_lpos = 0, d_lrad = 0, d_spdir = 0;
        float d_lrng = 0.0f, d_cosout = 0.0f, d_invcd = 0.0f;

        if (active) {
            float3 l_pos = p0.xyz;
            float  l_rng = p0.w;
            float3 l_rad = p1.xyz;
            float  is_spot = p1.w;

            float3 to_l = l_pos - pos;
            float dist2 = dot(to_l, to_l);
            float rng2 = l_rng * l_rng;
            if (dist2 < rng2) {
                float inv_r = rsqrt(max(dist2, 1e-8f));
                float3 pl_dir = to_l * inv_r;
                float d_ratio2 = dist2 / rng2;
                float win_raw = 1.0f - d_ratio2 * d_ratio2;
                float win = clamp(win_raw, 0.0f, 1.0f);
                float inv_d05 = 1.0f / (dist2 + 0.05f);
                float atten_dist = (win * win) * inv_d05;

                float spot_raw = 1.0f, spot_t = 1.0f, spot_fac = 1.0f;
                float3 sp_dir = p2.xyz;
                float cos_out = p2.w;
                float inv_cd = p3.x;
                float cd = 0.0f;
                if (is_spot > 0.5f) {
                    cd = dot(-pl_dir, sp_dir);
                    spot_raw = (cd - cos_out) * inv_cd;
                    spot_t = clamp(spot_raw, 0.0f, 1.0f);
                    spot_fac = spot_t * spot_t;
                }
                float atten = atten_dist * spot_fac;

                float3 d_pl_dir = float3(0.0f);
                float d_atten = 0.0f;
                eval_ggx_direct_bwd(
                    n, v, pl_dir, alb, f0, metal, alpha2, k_dir, ndotv, energy_comp, l_rad, atten, g_hdr,
                    d_n, d_v, d_pl_dir, d_alb, d_f0, d_metal, d_alpha2, d_k_dir, d_ndotv, d_energy_comp,
                    d_lrad, d_atten
                );

                float d_atten_dist = d_atten * spot_fac;
                if (is_spot > 0.5f) {
                    float d_spot_t = 2.0f * spot_t * d_atten * atten_dist;
                    float d_spot_raw = (spot_raw > 0.0f && spot_raw < 1.0f) ? d_spot_t : 0.0f;
                    float d_cd = d_spot_raw * inv_cd;
                    d_cosout = -d_spot_raw * inv_cd;
                    d_invcd = d_spot_raw * (cd - cos_out);
                    d_spdir = (-pl_dir) * d_cd;
                    d_pl_dir += (-sp_dir) * d_cd;
                }

                float d_win = d_atten_dist * (2.0f * win * inv_d05);
                float d_dist2 = -d_atten_dist * (win * win) * (inv_d05 * inv_d05);
                if (win_raw > 0.0f && win_raw < 1.0f) {
                    float d_dr2 = d_win * (-2.0f * d_ratio2);
                    d_dist2 += d_dr2 / rng2;
                    d_lrng = d_dr2 * (-2.0f * dist2 / (rng2 * l_rng));
                }

                float3 d_to_l = d_pl_dir * inv_r;
                if (dist2 > 1e-8f) {
                    d_dist2 += -0.5f * dot(d_pl_dir, to_l) * (inv_r * inv_r * inv_r);
                }
                d_to_l += (2.0f * d_dist2) * to_l;
                d_lpos = d_to_l;
                d_pos += -d_to_l;
            }
        }

        if (need_punc != 0) {
            device atomic_float* dst = &d_punctual[j * 16];
            simd_atomic_add_vec3(&dst[0], d_lpos, simd_lane);
            simd_atomic_add_float(&dst[3], d_lrng, simd_lane);
            simd_atomic_add_vec3(&dst[4], d_lrad, simd_lane);
            if (p1.w > 0.5f) {
                simd_atomic_add_vec3(&dst[8], d_spdir, simd_lane);
                simd_atomic_add_float(&dst[11], d_cosout, simd_lane);
                simd_atomic_add_float(&dst[12], d_invcd, simd_lane);
            }
        }
    }

    if (!active) {
        return;
    }

    // 3. Split-Sum IBL backward
    float3 irr = sample_equirect_fwd(irr_map, irr_h, irr_w, n);
    float3 refl = 2.0f * nv_raw * n - v;
    float3 pref_col = sample_prefiltered_fwd(pref_mips, pref_m, pref_h, pref_w, refl, rough);
    float3 kd_raw = 1.0f - (f_ss_ess + f_ms_ems);
    float3 kd_cl = max(kd_raw, float3(0.0f));
    float3 kd_ibl = kd_cl * (1.0f - metal);
    float3 ibl_total = pref_col * f_ss_ess + (f_ms_ems + kd_ibl * alb) * irr;

    float d_ao = dot(g_hdr, ibl_total);
    float3 g_ibl = g_hdr * ao;

    float3 g_pref = g_ibl * f_ss_ess;
    float3 g_f_ss = g_ibl * pref_col;
    float3 g_irr  = g_ibl * (f_ms_ems + kd_ibl * alb);
    float3 g_f_ms = g_ibl * irr;
    float3 g_kd_ibl = g_ibl * (irr * alb);
    d_alb += g_ibl * (irr * kd_ibl);

    d_metal += -dot(g_kd_ibl, kd_cl);
    float3 g_kd_raw = select(float3(0.0f), g_kd_ibl * (1.0f - metal), kd_raw > 0.0f);
    g_f_ss += -g_kd_raw;
    g_f_ms += -g_kd_raw;

    float3 d_refl = float3(0.0f);
    sample_prefiltered_bwd(
        pref_mips, d_pref, pref_m, pref_h, pref_w, refl, rough, g_pref, need_pref, d_refl, d_rough
    );
    float g_nv_refl = 2.0f * dot(d_refl, n);
    d_n += g_nv_refl * v + (2.0f * nv_raw) * d_refl;
    d_v += g_nv_refl * n - d_refl;

    sample_equirect_bwd(irr_map, d_irr, irr_h, irr_w, n, g_irr, need_irr, d_n);

    // 4. Multi-scatter GGX energy compensation & BRDF LUT backward
    d_f0 += d_energy_comp * (1.0f / ess_e - 1.0f);
    float d_ess = (ess > 1e-3f) ? (-dot(d_energy_comp, f0) / (ess_e * ess_e)) : 0.0f;

    float3 num_ms = f_ss_ess * f_avg * ems;
    g_f_ss += g_f_ms * (f_avg * ems * inv_den_ms);
    float3 g_den_ms = select(float3(0.0f), -g_f_ms * num_ms * (inv_den_ms * inv_den_ms), den_ms_raw > 1e-5f);
    float3 g_f_avg = g_f_ms * (f_ss_ess * ems * inv_den_ms) - g_den_ms * ems;
    float d_ems = dot(g_f_ms, f_ss_ess * f_avg * inv_den_ms) - dot(g_den_ms, f_avg);
    d_ess += -d_ems;
    d_f0 += g_f_avg * (20.0f / 21.0f);

    float d_ess_raw = (ess_raw > 1e-4f && ess_raw < 1.0f) ? d_ess : 0.0f;
    d_f0 += g_f_ss * brdf_ab.x;
    float g_brdf_a = dot(g_f_ss, f0) + d_ess_raw;
    float g_brdf_b = g_f_ss.x + g_f_ss.y + g_f_ss.z + d_ess_raw;

    sample_brdf_bwd(brdf_lut, lut_h, lut_w, ndotv, rough, float2(g_brdf_a, g_brdf_b), d_ndotv, d_rough);

    // 5. Final fragment scalar/vector chain rule
    float g_nv_cl = (nv_raw > 1e-4f && nv_raw < 1.0f) ? d_ndotv : 0.0f;
    d_n += g_nv_cl * v;
    d_v += g_nv_cl * n;

    if (rough4 > 1e-6f) {
        d_rough += d_alpha2 * (4.0f * rough * rough * rough);
    }
    d_rough += d_k_dir * (0.25f * (rough + 1.0f));

    float d_f0_d = dot(d_f0, float3(1.0f - metal));
    d_alb += d_f0 * metal;
    d_metal += dot(d_f0, alb - float3(f0_d));

    d_frag_pos_ao[gid] = float4(d_pos, d_ao);
    d_frag_n_rgh[gid]  = float4(d_n, d_rough);
    d_frag_v_met[gid]  = float4(d_v, d_metal);
    d_frag_alb_f0[gid] = float4(d_alb, d_f0_d);
    d_frag_em_sh[gid]  = float4(g_hdr, d_sh_v);
}

// ---------------------------------------------------------------------------
// 3. Differentiable Equirectangular Sky Background Pass (Perspective & Ortho)
// ---------------------------------------------------------------------------

kernel void sample_sky_diff_fwd_msl(
    device const float*  env_map  [[buffer(0)]],
    device const float*  view_3x3 [[buffer(1)]],
    device const float*  tan_half [[buffer(2)]],
    device float4*       out_rgba [[buffer(3)]],
    constant const long* pi       [[buffer(4)]],
    constant const float* pf      [[buffer(5)]],
    uint2                gid      [[thread_position_in_grid]]
) {
    // pi: [0]=W, [1]=H, [2]=env_h, [3]=env_w, [4]=is_ortho
    // pf: [0]=aspect
    int W = int(pi[0]);
    int H = int(pi[1]);
    int px = int(gid.x);
    int py = int(gid.y);
    if (px >= W || py >= H) {
        return;
    }
    int env_h = int(pi[2]);
    int env_w = int(pi[3]);
    int is_ortho = int(pi[4]);
    float aspect = pf[0];

    float3 r0 = float3(view_3x3[0], view_3x3[1], view_3x3[2]);
    float3 r1 = float3(view_3x3[3], view_3x3[4], view_3x3[5]);
    float3 r2 = float3(view_3x3[6], view_3x3[7], view_3x3[8]);

    float3 raw_d;
    if (is_ortho != 0) {
        raw_d = -r2;
    } else {
        float x_ndc = ((float(px) + 0.5f) / float(W)) * 2.0f - 1.0f;
        float y_ndc = 1.0f - ((float(py) + 0.5f) / float(H)) * 2.0f;
        float th = tan_half[0];
        float3 dv = float3(x_ndc * aspect * th, y_ndc * th, -1.0f);
        dv = dv / max(length(dv), 1e-8f);
        raw_d = dv.x * r0 + dv.y * r1 + dv.z * r2;
    }
    float3 rgb = sample_equirect_fwd(env_map, env_h, env_w, raw_d);
    out_rgba[py * W + px] = float4(rgb, 1.0f);
}

kernel void sample_sky_diff_bwd_msl(
    device const float*   env_map   [[buffer(0)]],
    device const float*   view_3x3  [[buffer(1)]],
    device const float*   tan_half  [[buffer(2)]],
    device const float4*  grad_rgba [[buffer(3)]],
    device atomic_float*  d_env_map [[buffer(4)]],
    device atomic_float*  d_view3x3 [[buffer(5)]],
    device atomic_float*  d_tanhalf [[buffer(6)]],
    constant const long*  pi        [[buffer(7)]],
    constant const float* pf        [[buffer(8)]],
    uint2                 gid       [[thread_position_in_grid]],
    uint                  simd_lane [[thread_index_in_simdgroup]]
) {
    // pi: [0]=W, [1]=H, [2]=env_h, [3]=env_w, [4]=is_ortho, [5]=need_env, [6]=need_view, [7]=need_th
    int W = int(pi[0]);
    int H = int(pi[1]);
    int px = int(gid.x);
    int py = int(gid.y);
    bool active = (px < W) && (py < H);

    int env_h     = int(pi[2]);
    int env_w     = int(pi[3]);
    int is_ortho  = int(pi[4]);
    int need_env  = int(pi[5]);
    int need_view = int(pi[6]);
    int need_th   = int(pi[7]);
    float aspect  = pf[0];

    float3 r0 = float3(view_3x3[0], view_3x3[1], view_3x3[2]);
    float3 r1 = float3(view_3x3[3], view_3x3[4], view_3x3[5]);
    float3 r2 = float3(view_3x3[6], view_3x3[7], view_3x3[8]);

    float3 d_r0 = 0, d_r1 = 0, d_r2 = 0;
    float d_th = 0.0f;

    if (active) {
        float3 g_rgb = grad_rgba[py * W + px].xyz;
        if (g_rgb.x != 0.0f || g_rgb.y != 0.0f || g_rgb.z != 0.0f) {
            if (is_ortho != 0) {
                float3 d_raw_d = float3(0.0f);
                sample_equirect_bwd(env_map, d_env_map, env_h, env_w, -r2, g_rgb, need_env, d_raw_d);
                d_r2 = -d_raw_d;
            } else {
                float x_ndc = ((float(px) + 0.5f) / float(W)) * 2.0f - 1.0f;
                float y_ndc = 1.0f - ((float(py) + 0.5f) / float(H)) * 2.0f;
                float th = tan_half[0];
                float3 dv_raw = float3(x_ndc * aspect * th, y_ndc * th, -1.0f);
                float dv_len = length(dv_raw);
                float3 dv = dv_raw / max(dv_len, 1e-8f);
                float3 raw_d = dv.x * r0 + dv.y * r1 + dv.z * r2;

                float3 d_raw_d = float3(0.0f);
                sample_equirect_bwd(env_map, d_env_map, env_h, env_w, raw_d, g_rgb, need_env, d_raw_d);

                if (need_view != 0) {
                    d_r0 = dv.x * d_raw_d;
                    d_r1 = dv.y * d_raw_d;
                    d_r2 = dv.z * d_raw_d;
                }
                if (need_th != 0) {
                    float3 d_dv = float3(dot(d_raw_d, r0), dot(d_raw_d, r1), dot(d_raw_d, r2));
                    float3 d_dv_raw = (dv_len >= 1e-8f) ? ((d_dv - dot(d_dv, dv) * dv) / dv_len) : (d_dv / 1e-8f);
                    d_th = d_dv_raw.x * (x_ndc * aspect) + d_dv_raw.y * y_ndc;
                }
            }
        }
    }

    if (need_view != 0) {
        simd_atomic_add_vec3(&d_view3x3[0], d_r0, simd_lane);
        simd_atomic_add_vec3(&d_view3x3[3], d_r1, simd_lane);
        simd_atomic_add_vec3(&d_view3x3[6], d_r2, simd_lane);
    }
    if (need_th != 0) {
        simd_atomic_add_float(&d_tanhalf[0], d_th, simd_lane);
    }
}

// ---------------------------------------------------------------------------
// 4. Fused Non-Grad Fragment Geometry + TBN + Olano-Greer UV Derivative Interp
// ---------------------------------------------------------------------------

kernel void interp_gbuffer_geom_msl(
    device const long*   cov_pix   [[buffer(0)]],
    device const long*   vis_op    [[buffer(1)]],
    device const long*   all_faces [[buffer(2)]],
    device const float*  w_bary    [[buffer(3)]],
    device const float*  wpos_all  [[buffer(4)]],
    device const float*  wnrm_all  [[buffer(5)]],
    device const float4* wtng_all  [[buffer(6)]],
    device const float2* uv_all    [[buffer(7)]],
    device const float4* clip_all  [[buffer(8)]],
    device const float*  cam_eye   [[buffer(9)]],
    device const float*  ortho_vd  [[buffer(10)]],
    device float*        out_pos   [[buffer(11)]],
    device float*        out_gn    [[buffer(12)]],
    device float*        out_tt    [[buffer(13)]],
    device float*        out_bb    [[buffer(14)]],
    device float2*       out_uv    [[buffer(15)]],
    device float*        out_dudx  [[buffer(16)]],
    device float*        out_dudy  [[buffer(17)]],
    device float*        out_dvdx  [[buffer(18)]],
    device float*        out_dvdy  [[buffer(19)]],
    device float*        out_vdir  [[buffer(20)]],
    constant const long* pi        [[buffer(21)]],
    uint                 gid       [[thread_position_in_grid]]
) {
    // pi: [0]=n_vis, [1]=W, [2]=H, [3]=is_ortho
    int n_vis = int(pi[0]);
    if (int(gid) >= n_vis) {
        return;
    }
    int W = int(pi[1]);
    int H = int(pi[2]);
    int is_ortho = int(pi[3]);

    long pix = cov_pix[gid];
    long gtri = vis_op[pix];
    long i0 = all_faces[gtri * 3 + 0];
    long i1 = all_faces[gtri * 3 + 1];
    long i2 = all_faces[gtri * 3 + 2];

    long b3 = long(gid) * 3;
    float w0 = w_bary[b3 + 0];
    float w1 = w_bary[b3 + 1];
    float w2 = w_bary[b3 + 2];

    float3 p0 = float3(wpos_all[i0 * 3 + 0], wpos_all[i0 * 3 + 1], wpos_all[i0 * 3 + 2]);
    float3 p1 = float3(wpos_all[i1 * 3 + 0], wpos_all[i1 * 3 + 1], wpos_all[i1 * 3 + 2]);
    float3 p2 = float3(wpos_all[i2 * 3 + 0], wpos_all[i2 * 3 + 1], wpos_all[i2 * 3 + 2]);
    float3 pos = w0 * p0 + w1 * p1 + w2 * p2;

    float3 n0 = float3(wnrm_all[i0 * 3 + 0], wnrm_all[i0 * 3 + 1], wnrm_all[i0 * 3 + 2]);
    float3 n1 = float3(wnrm_all[i1 * 3 + 0], wnrm_all[i1 * 3 + 1], wnrm_all[i1 * 3 + 2]);
    float3 n2 = float3(wnrm_all[i2 * 3 + 0], wnrm_all[i2 * 3 + 1], wnrm_all[i2 * 3 + 2]);
    float3 gn_raw = w0 * n0 + w1 * n1 + w2 * n2;
    float3 gn = gn_raw / max(length(gn_raw), 1e-8f);

    float4 tg = w0 * wtng_all[i0] + w1 * wtng_all[i1] + w2 * wtng_all[i2];
    float3 t_ortho = tg.xyz - gn * dot(gn, tg.xyz);
    float t_len = length(t_ortho);
    float3 tt;
    if (t_len >= 1e-6f) {
        tt = t_ortho / max(t_len, 1e-8f);
    } else {
        float3 up = (fabs(gn.y) < 0.99f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
        float3 cr = cross(up, gn);
        tt = cr / max(length(cr), 1e-8f);
    }
    float hand = (tg.w < 0.0f) ? -1.0f : 1.0f;
    float3 bb = hand * cross(gn, tt);

    float2 uv0 = uv_all[i0];
    float2 uv1 = uv_all[i1];
    float2 uv2 = uv_all[i2];
    float2 uv = w0 * uv0 + w1 * uv1 + w2 * uv2;

    // Olano-Greer homogeneous UV derivatives
    int py_i = int(pix / long(W));
    int px_i = int(pix - long(py_i) * long(W));
    float x_ndc = ((float(px_i) + 0.5f) * 2.0f) / float(W) - 1.0f;
    float y_ndc = 1.0f - ((float(py_i) + 0.5f) * 2.0f) / float(H);

    float4 cp0 = clip_all[i0];
    float4 cp1 = clip_all[i1];
    float4 cp2 = clip_all[i2];
    float3 q0 = float3(cp0.x, cp0.y, cp0.w);
    float3 q1 = float3(cp1.x, cp1.y, cp1.w);
    float3 q2 = float3(cp2.x, cp2.y, cp2.w);
    float3 e0 = cross(q1, q2);
    float3 e1 = cross(q2, q0);
    float3 e2 = cross(q0, q1);
    float3 e_sum = e0 + e1 + e2;
    float denom = e_sum.x * x_ndc + e_sum.y * y_ndc + e_sum.z;
    float inv_den = (fabs(denom) > 1e-12f) ? (1.0f / denom) : 0.0f;

    float2 fu = uv0.x * e0.xy + uv1.x * e1.xy + uv2.x * e2.xy;
    float2 fv = uv0.y * e0.xy + uv1.y * e1.xy + uv2.y * e2.xy;
    float dx_ndc = 2.0f / float(W);
    float dy_ndc = -2.0f / float(H);

    out_dudx[gid] = (fu.x - uv.x * e_sum.x) * inv_den * dx_ndc;
    out_dudy[gid] = (fu.y - uv.x * e_sum.y) * inv_den * dy_ndc;
    out_dvdx[gid] = (fv.x - uv.y * e_sum.x) * inv_den * dx_ndc;
    out_dvdy[gid] = (fv.y - uv.y * e_sum.y) * inv_den * dy_ndc;

    float3 vd;
    if (is_ortho != 0) {
        vd = float3(ortho_vd[0], ortho_vd[1], ortho_vd[2]);
    } else {
        float3 to_eye = float3(cam_eye[0], cam_eye[1], cam_eye[2]) - pos;
        vd = to_eye / max(length(to_eye), 1e-8f);
    }

    out_pos[b3 + 0] = pos.x; out_pos[b3 + 1] = pos.y; out_pos[b3 + 2] = pos.z;
    out_gn[b3 + 0]  = gn.x;  out_gn[b3 + 1]  = gn.y;  out_gn[b3 + 2]  = gn.z;
    out_tt[b3 + 0]  = tt.x;  out_tt[b3 + 1]  = tt.y;  out_tt[b3 + 2]  = tt.z;
    out_bb[b3 + 0]  = bb.x;  out_bb[b3 + 1]  = bb.y;  out_bb[b3 + 2]  = bb.z;
    out_uv[gid]     = uv;
    out_vdir[b3 + 0] = vd.x; out_vdir[b3 + 1] = vd.y; out_vdir[b3 + 2] = vd.z;
}
"""


@lru_cache(maxsize=1)
def get_metal_pbr_diff_library() -> Any:
    """JIT-compile and cache the Metal differentiable PBR autograd kernel library."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("Metal differentiable PBR shaders require an available MPS backend.")
    return torch.mps.compile_shader(_MSL_PBR_DIFF_SOURCE)


def _build_or_cache_packed_mips(tex: Texture2D) -> tuple[Tensor, Tensor, int]:
    """Return `(mip_buf_flat, mip_meta_i32 (M, 3), num_mips)`, caching frozen textures with zero ABA aliasing."""
    td = tex.data.to(dtype=torch.float32)
    if td.shape[0] == 1:
        td = td.expand(3, -1, -1).contiguous()
    elif td.shape[0] > 3:
        td = td[:3].contiguous()
    else:
        td = td.contiguous()

    can_cache = not (td.requires_grad and torch.is_grad_enabled())
    cache_key = (tex.data.data_ptr(), tex.data._version, td.device)
    cached = getattr(tex, "_metal_trilinear_cache", None)
    if can_cache and cached is not None and cached[0] == cache_key and cached[1] is tex.data:
        return cached[2], cached[3], cached[4]

    base_h, base_w = int(td.shape[1]), int(td.shape[2])
    mips: list[Tensor] = [td]
    meta_rows: list[list[int]] = [[0, base_h, base_w]]
    off = 3 * base_h * base_w
    cur = td
    mh, mw = base_h, base_w
    while mh >= 2 and mw >= 2:
        if (mh & 1) == 0 and (mw & 1) == 0:
            cur = F.avg_pool2d(cur.unsqueeze(0), kernel_size=2, stride=2).squeeze(0)
        else:
            cur = F.interpolate(
                cur.unsqueeze(0), size=(mh >> 1, mw >> 1), mode="bilinear", align_corners=False
            ).squeeze(0)
        mh >>= 1
        mw >>= 1
        mips.append(cur)
        meta_rows.append([off, mh, mw])
        off += 3 * mh * mw

    mip_buf = torch.cat([m.reshape(-1) for m in mips], dim=0).contiguous()
    mip_meta = torch.tensor(meta_rows, dtype=torch.int32, device=td.device).contiguous()
    num_mips = len(mips)

    if can_cache:
        tex._metal_trilinear_cache = (cache_key, tex.data, mip_buf, mip_meta, num_mips)  # type: ignore[attr-defined]
    return mip_buf, mip_meta, num_mips


class _MetalSampleTexTrilinearFn(torch.autograd.Function):
    """Fused Metal trilinear mipmap sampler with zero CPU syncs and atomic mip-pyramid backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        mip_buf: Tensor,
        uv: Tensor,
        clod: Tensor,
        mip_meta: Tensor,
        num_mips: int,
    ) -> Tensor:
        n_frag = int(uv.shape[0])
        dev = uv.device
        mip_c = mip_buf.detach().contiguous()
        uv_c = uv.detach().contiguous()
        clod_c = clod.detach().contiguous()
        out_rgb = torch.empty((n_frag, 3), dtype=torch.float32, device=dev)

        lib = get_metal_pbr_diff_library()
        threads = ((n_frag + 255) // 256) * 256
        lib.sample_tex_trilinear_fwd_msl(
            mip_c,
            mip_meta,
            uv_c,
            clod_c,
            out_rgb,
            [n_frag, num_mips],
            threads=threads,
            group_size=256,
        )
        ctx.save_for_backward(mip_c, mip_meta, uv_c, clod_c)
        ctx.meta = (n_frag, num_mips)
        return out_rgb

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_out: Tensor,
    ) -> tuple[Tensor | None, ...]:
        mip_c, mip_meta, uv_c, clod_c = ctx.saved_tensors
        n_frag, num_mips = ctx.meta
        dev = uv_c.device

        need_mip = 1 if ctx.needs_input_grad[0] else 0
        need_uv = 1 if ctx.needs_input_grad[1] else 0
        need_clod = 1 if ctx.needs_input_grad[2] else 0

        dummy = torch.zeros((4,), dtype=torch.float32, device=dev)
        d_mip = torch.zeros_like(mip_c) if need_mip else dummy
        d_uv = torch.empty((n_frag, 2), dtype=torch.float32, device=dev) if need_uv else dummy
        d_clod = torch.empty((n_frag,), dtype=torch.float32, device=dev) if need_clod else dummy

        lib = get_metal_pbr_diff_library()
        threads = ((n_frag + 255) // 256) * 256
        lib.sample_tex_trilinear_bwd_msl(
            mip_c,
            mip_meta,
            uv_c,
            clod_c,
            grad_out.contiguous(),
            d_mip,
            d_uv,
            d_clod,
            [n_frag, num_mips, need_mip, need_uv, need_clod],
            threads=threads,
            group_size=256,
        )
        return (
            d_mip if need_mip else None,
            d_uv if need_uv else None,
            d_clod if need_clod else None,
            None,
            None,
        )


def sample_tex_trilinear_metal(
    tex: Texture2D,
    uv: Tensor,
    du_dx: Tensor,
    dv_dx: Tensor,
    du_dy: Tensor,
    dv_dy: Tensor,
    mip_bias: float = 0.0,
) -> Tensor:
    """Zero-sync Metal differentiable trilinear mipmap lookup matching `_sample_tex_trilinear_repeat_pytorch`."""
    mip_buf, mip_meta, num_mips = _build_or_cache_packed_mips(tex)
    base_h, base_w = int(tex.data.shape[1]), int(tex.data.shape[2])
    tw_f = float(base_w)
    th_f = float(base_h)
    rx2 = (du_dx * tw_f).square() + (dv_dx * th_f).square()
    ry2 = (du_dy * tw_f).square() + (dv_dy * th_f).square()
    raw_lod = 0.5 * torch.log2(torch.maximum(rx2, ry2).clamp(min=1e-8)) + float(mip_bias)
    clod = raw_lod.clamp(0.0, float(max(num_mips - 1, 0)))
    return _MetalSampleTexTrilinearFn.apply(mip_buf, uv, clod, mip_meta, num_mips)


class _MetalPBRShadeFn(torch.autograd.Function):
    """Fused Metal opaque PBR + Split-Sum IBL + punctual lights forward/backward pass."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        frag_pos_ao: Tensor,
        frag_n_rgh: Tensor,
        frag_v_met: Tensor,
        frag_alb_f0: Tensor,
        frag_em_sh: Tensor,
        sun_dir: Tensor,
        sun_col: Tensor,
        punctual_params: Tensor,
        irr_map: Tensor,
        pref_mips: Tensor,
        brdf_lut: Tensor,
        num_punctual: int,
    ) -> Tensor:
        n_vis = int(frag_pos_ao.shape[0])
        dev = frag_pos_ao.device

        pa_c = frag_pos_ao.detach().contiguous()
        nr_c = frag_n_rgh.detach().contiguous()
        vm_c = frag_v_met.detach().contiguous()
        af_c = frag_alb_f0.detach().contiguous()
        es_c = frag_em_sh.detach().contiguous()
        sd_c = sun_dir.detach().contiguous()
        sc_c = sun_col.detach().contiguous()
        pp_c = punctual_params.detach().contiguous()
        irr_c = irr_map.detach().contiguous()
        pref_c = pref_mips.detach().contiguous()
        lut_c = brdf_lut.detach().contiguous()

        irr_h, irr_w = int(irr_c.shape[1]), int(irr_c.shape[2])
        pref_m, pref_h, pref_w = int(pref_c.shape[0]), int(pref_c.shape[2]), int(pref_c.shape[3])
        lut_h, lut_w = int(lut_c.shape[1]), int(lut_c.shape[2])

        out_hdr = torch.empty((n_vis, 3), dtype=torch.float32, device=dev)
        lib = get_metal_pbr_diff_library()
        threads = ((n_vis + 255) // 256) * 256
        pi_list = [n_vis, num_punctual, irr_h, irr_w, pref_m, pref_h, pref_w, lut_h, lut_w]
        lib.pbr_shade_diff_fwd_msl(
            pa_c,
            nr_c,
            vm_c,
            af_c,
            es_c,
            sd_c,
            sc_c,
            pp_c,
            irr_c,
            pref_c,
            lut_c,
            out_hdr,
            pi_list,
            threads=threads,
            group_size=256,
        )

        ctx.save_for_backward(pa_c, nr_c, vm_c, af_c, es_c, sd_c, sc_c, pp_c, irr_c, pref_c, lut_c)
        ctx.meta = (n_vis, num_punctual, irr_h, irr_w, pref_m, pref_h, pref_w, lut_h, lut_w)
        return out_hdr

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_hdr: Tensor,
    ) -> tuple[Tensor | None, ...]:
        pa_c, nr_c, vm_c, af_c, es_c, sd_c, sc_c, pp_c, irr_c, pref_c, lut_c = ctx.saved_tensors
        n_vis, num_p, irr_h, irr_w, pref_m, pref_h, pref_w, lut_h, lut_w = ctx.meta
        dev = pa_c.device

        need_sdir = 1 if ctx.needs_input_grad[5] else 0
        need_scol = 1 if ctx.needs_input_grad[6] else 0
        need_punc = 1 if (num_p > 0 and ctx.needs_input_grad[7]) else 0
        need_irr = 1 if ctx.needs_input_grad[8] else 0
        need_pref = 1 if ctx.needs_input_grad[9] else 0

        d_pa = torch.empty_like(pa_c)
        d_nr = torch.empty_like(nr_c)
        d_vm = torch.empty_like(vm_c)
        d_af = torch.empty_like(af_c)
        d_es = torch.empty_like(es_c)

        dummy = torch.zeros((4,), dtype=torch.float32, device=dev)
        d_sd = torch.zeros_like(sd_c) if need_sdir else dummy
        d_sc = torch.zeros_like(sc_c) if need_scol else dummy
        d_pp = torch.zeros_like(pp_c) if need_punc else dummy
        d_irr = torch.zeros_like(irr_c) if need_irr else dummy
        d_pref = torch.zeros_like(pref_c) if need_pref else dummy

        lib = get_metal_pbr_diff_library()
        threads = ((n_vis + 255) // 256) * 256
        pi_list = [
            n_vis,
            num_p,
            irr_h,
            irr_w,
            pref_m,
            pref_h,
            pref_w,
            lut_h,
            lut_w,
            need_sdir,
            need_scol,
            need_punc,
            need_irr,
            need_pref,
        ]
        lib.pbr_shade_diff_bwd_msl(
            pa_c,
            nr_c,
            vm_c,
            af_c,
            es_c,
            sd_c,
            sc_c,
            pp_c,
            irr_c,
            pref_c,
            lut_c,
            grad_hdr.contiguous(),
            d_pa,
            d_nr,
            d_vm,
            d_af,
            d_es,
            d_sd,
            d_sc,
            d_pp,
            d_irr,
            d_pref,
            pi_list,
            threads=threads,
            group_size=256,
        )
        return (
            d_pa if ctx.needs_input_grad[0] else None,
            d_nr if ctx.needs_input_grad[1] else None,
            d_vm if ctx.needs_input_grad[2] else None,
            d_af if ctx.needs_input_grad[3] else None,
            d_es if ctx.needs_input_grad[4] else None,
            d_sd if need_sdir else None,
            d_sc if need_scol else None,
            d_pp if need_punc else None,
            d_irr if need_irr else None,
            d_pref if need_pref else None,
            None,
            None,
        )


def pack_punctual_lights_diff(
    point_lights: Any,
    spot_lights: Any,
    device: torch.device,
) -> tuple[Tensor, int]:
    """Differentiably pack up to 32 `PointLight`/`SpotLight` objects into a `(P, 16)` float32 tensor."""
    all_p = [(False, pl) for pl in point_lights] + [(True, sl) for sl in spot_lights]
    all_p = all_p[:32]
    if not all_p:
        return torch.zeros((1, 16), dtype=torch.float32, device=device), 0

    rows: list[Tensor] = []
    zero1 = torch.zeros((1,), dtype=torch.float32, device=device)
    one1 = torch.ones((1,), dtype=torch.float32, device=device)
    zero3 = torch.zeros((3,), dtype=torch.float32, device=device)
    def_dir = torch.tensor([0.0, -1.0, 0.0], dtype=torch.float32, device=device)

    for is_spot, light in all_p:
        l_pos = torch.as_tensor(light.position, dtype=torch.float32, device=device).reshape(3)
        l_col = torch.as_tensor(light.color, dtype=torch.float32, device=device).reshape(3)
        l_int = torch.as_tensor(light.intensity, dtype=torch.float32, device=device).reshape(1)
        l_rng = torch.as_tensor(light.range, dtype=torch.float32, device=device).clamp(min=1e-3).reshape(1)
        l_rad = l_col * l_int
        if is_spot:
            raw_d = torch.as_tensor(light.direction, dtype=torch.float32, device=device).reshape(3)
            sp_dir = raw_d / torch.linalg.vector_norm(raw_d).clamp(min=1e-8)
            in_rad = torch.as_tensor(light.inner_cone_deg, dtype=torch.float32, device=device).reshape(1) * (
                math.pi / 180.0
            )
            out_rad = torch.as_tensor(light.outer_cone_deg, dtype=torch.float32, device=device).reshape(1) * (
                math.pi / 180.0
            )
            cos_in = torch.cos(in_rad)
            cos_out = torch.cos(out_rad)
            inv_cd = 1.0 / (cos_in - cos_out).clamp(min=1e-4)
            row = torch.cat([l_pos, l_rng, l_rad, one1, sp_dir, cos_out, inv_cd, zero3], dim=0)
        else:
            row = torch.cat([l_pos, l_rng, l_rad, zero1, def_dir, -one1, one1, zero3], dim=0)
        rows.append(row)

    return torch.stack(rows, dim=0).contiguous(), len(rows)


def shade_pbr_opaque_metal(
    pos: Tensor,
    final_n: Tensor,
    v_dir: Tensor,
    final_albedo: Tensor,
    final_rough: Tensor,
    final_metal: Tensor,
    final_f0_d: Tensor,
    final_ao: Tensor,
    final_em: Tensor,
    sh_vis: Tensor | float,
    l_dir: Tensor,
    s_col: Tensor,
    point_lights: Any,
    spot_lights: Any,
    env: Any,
) -> Tensor:
    """Fused Metal differentiable opaque PBR + Split-Sum IBL + punctual lights shading."""
    n_vis = int(pos.shape[0])
    dev = pos.device
    if isinstance(sh_vis, Tensor):
        sh_t = sh_vis.reshape(n_vis, 1)
    else:
        sh_t = torch.full((n_vis, 1), float(sh_vis), dtype=torch.float32, device=dev)

    frag_pos_ao = torch.cat([pos, final_ao], dim=-1)
    frag_n_rgh = torch.cat([final_n, final_rough], dim=-1)
    frag_v_met = torch.cat([v_dir, final_metal], dim=-1)
    frag_alb_f0 = torch.cat([final_albedo, final_f0_d], dim=-1)
    frag_em_sh = torch.cat([final_em, sh_t], dim=-1)

    punctual_params, num_p = pack_punctual_lights_diff(point_lights, spot_lights, dev)
    return _MetalPBRShadeFn.apply(
        frag_pos_ao,
        frag_n_rgh,
        frag_v_met,
        frag_alb_f0,
        frag_em_sh,
        l_dir.reshape(3),
        s_col.reshape(3),
        punctual_params,
        env.irradiance_map,
        env.prefiltered_mips,
        env.brdf_lut,
        num_p,
    )


class _MetalSampleSkyFn(torch.autograd.Function):
    """Fused Metal equirectangular sky background pass with exact env_map, camera.view & fov_y backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        env_map: Tensor,
        view_3x3: Tensor,
        tan_half: Tensor,
        width: int,
        height: int,
        aspect: float,
        is_ortho: int,
    ) -> Tensor:
        dev = env_map.device
        env_c = env_map.detach().contiguous()
        v3_c = view_3x3.detach().contiguous()
        th_c = tan_half.detach().reshape(1).contiguous()
        env_h, env_w = int(env_c.shape[1]), int(env_c.shape[2])

        out_rgba = torch.empty((height, width, 4), dtype=torch.float32, device=dev)
        lib = get_metal_pbr_diff_library()
        gx = ((width + 15) // 16) * 16
        gy = ((height + 15) // 16) * 16
        lib.sample_sky_diff_fwd_msl(
            env_c,
            v3_c,
            th_c,
            out_rgba,
            [width, height, env_h, env_w, is_ortho],
            [float(aspect)],
            threads=(gx, gy),
            group_size=(16, 16),
        )
        ctx.save_for_backward(env_c, v3_c, th_c)
        ctx.meta = (width, height, env_h, env_w, float(aspect), is_ortho)
        return out_rgba

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_rgba: Tensor,
    ) -> tuple[Tensor | None, ...]:
        env_c, v3_c, th_c = ctx.saved_tensors
        width, height, env_h, env_w, aspect, is_ortho = ctx.meta
        dev = env_c.device

        need_env = 1 if ctx.needs_input_grad[0] else 0
        need_view = 1 if ctx.needs_input_grad[1] else 0
        need_th = 1 if (is_ortho == 0 and ctx.needs_input_grad[2]) else 0

        dummy = torch.zeros((4,), dtype=torch.float32, device=dev)
        d_env = torch.zeros_like(env_c) if need_env else dummy
        d_v3 = torch.zeros_like(v3_c) if need_view else dummy
        d_th = torch.zeros_like(th_c) if need_th else dummy

        if need_env or need_view or need_th:
            lib = get_metal_pbr_diff_library()
            gx = ((width + 15) // 16) * 16
            gy = ((height + 15) // 16) * 16
            lib.sample_sky_diff_bwd_msl(
                env_c,
                v3_c,
                th_c,
                grad_rgba.contiguous(),
                d_env,
                d_v3,
                d_th,
                [width, height, env_h, env_w, is_ortho, need_env, need_view, need_th],
                [aspect],
                threads=(gx, gy),
                group_size=(16, 16),
            )
        return (
            d_env if need_env else None,
            d_v3 if need_view else None,
            d_th.squeeze(0) if need_th else None,
            None,
            None,
            None,
            None,
        )


def sample_sky_rgba_metal(
    env_map: Tensor,
    camera: Any,
    width: int,
    height: int,
    is_ortho: bool,
) -> Tensor:
    """Fused Metal `(H, W, 4)` sky RGBA background matching `Camera.generate_rays + sample_equirect`."""
    dev = env_map.device
    view_3x3 = camera.view[:3, :3]
    if is_ortho:
        tan_half = torch.ones((1,), dtype=torch.float32, device=dev)
    elif isinstance(camera.fov_y, Tensor):
        tan_half = torch.tan(camera.fov_y.to(device=dev, dtype=torch.float32) * 0.5)
    else:
        tan_half = torch.tensor(math.tan(float(camera.fov_y) * 0.5), dtype=torch.float32, device=dev)
    return _MetalSampleSkyFn.apply(
        env_map,
        view_3x3,
        tan_half,
        width,
        height,
        float(camera.aspect),
        1 if is_ortho else 0,
    )


@torch.no_grad()
def interp_gbuffer_geom_metal(
    cov_pix: Tensor,
    vis_op: Tensor,
    all_faces: Tensor,
    w_bary: Tensor,
    wpos_all: Tensor,
    wnrm_all: Tensor,
    wtng_all: Tensor,
    uv_all: Tensor,
    clip_all: Tensor,
    camera: Any,
    width: int,
    height: int,
    is_ortho: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Single-dispatch Metal interpolation of fragment geometry, TBN, Olano-Greer UV derivs, and view dir."""
    dev = cov_pix.device
    n_vis = int(cov_pix.shape[0])
    out_pos = torch.empty((n_vis, 3), dtype=torch.float32, device=dev)
    out_gn = torch.empty((n_vis, 3), dtype=torch.float32, device=dev)
    out_tt = torch.empty((n_vis, 3), dtype=torch.float32, device=dev)
    out_bb = torch.empty((n_vis, 3), dtype=torch.float32, device=dev)
    out_uv = torch.empty((n_vis, 2), dtype=torch.float32, device=dev)
    out_dudx = torch.empty((n_vis,), dtype=torch.float32, device=dev)
    out_dudy = torch.empty((n_vis,), dtype=torch.float32, device=dev)
    out_dvdx = torch.empty((n_vis,), dtype=torch.float32, device=dev)
    out_dvdy = torch.empty((n_vis,), dtype=torch.float32, device=dev)
    out_vdir = torch.empty((n_vis, 3), dtype=torch.float32, device=dev)

    cam_eye_c = camera.eye.detach().to(device=dev, dtype=torch.float32).reshape(3).contiguous()
    if is_ortho:
        ovd = -camera.view.detach().to(device=dev, dtype=torch.float32)[2, :3]
        ortho_vd_c = (ovd / torch.linalg.vector_norm(ovd).clamp(min=1e-8)).contiguous()
    else:
        ortho_vd_c = cam_eye_c

    lib = get_metal_pbr_diff_library()
    threads = ((n_vis + 255) // 256) * 256
    lib.interp_gbuffer_geom_msl(
        cov_pix.contiguous(),
        vis_op.reshape(-1).contiguous(),
        all_faces.contiguous(),
        w_bary.contiguous(),
        wpos_all.contiguous(),
        wnrm_all.contiguous(),
        wtng_all.contiguous(),
        uv_all.contiguous(),
        clip_all.contiguous(),
        cam_eye_c,
        ortho_vd_c,
        out_pos,
        out_gn,
        out_tt,
        out_bb,
        out_uv,
        out_dudx,
        out_dudy,
        out_dvdx,
        out_dvdy,
        out_vdir,
        [n_vis, width, height, 1 if is_ortho else 0],
        threads=threads,
        group_size=256,
    )
    return out_pos, out_gn, out_tt, out_bb, out_uv, out_dudx, out_dudy, out_dvdx, out_dvdy, out_vdir

