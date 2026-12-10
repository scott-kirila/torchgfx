#include <metal_stdlib>
using namespace metal;

// Each 8x8 workgroup walks its tile's ordered splats. The backward pass replays
// exactly the forward coverage decisions and reduces gradients within each SIMD group.
template<bool backward>
inline void blend(device const float *s, device const int *list, device const int *ends,
                  device const float *bg, device float *out, device const float *grad,
                  device atomic_float *ds, int width, int height, uint2 xy, uint lane) {
    bool valid = xy.x < uint(width) && xy.y < uint(height);
    int pix = int(xy.y)*width + int(xy.x);
    int tile = int(xy.y/8)*((width+7)/8) + int(xy.x/8);
    int start = tile ? ends[tile-1] : 0;
    float3 acc = 0, target = 0, upstream = 0;
    float T = 1;
    if (backward && valid) {
        target = float3(out[3*pix],out[3*pix+1],out[3*pix+2]);
        upstream = float3(grad[3*pix],grad[3*pix+1],grad[3*pix+2]);
    }
    for (int j=start; j<ends[tile]; ++j) {
        if (simd_all(!valid || T < 1e-4f)) break;
        int base = 9*list[j];
        float dx = float(xy.x)+.5f-s[base], dy = float(xy.y)+.5f-s[base+1];
        float a=s[base+2], b=s[base+3], c=s[base+4], opacity=s[base+5];
        float q=dx*(a*dx+b*dy)+dy*(b*dx+c*dy);
        float g = exp(-.5f*max(q,0.f));
        bool hit = valid && T >= 1e-4f && q <= 18.f;
        float alpha = hit ? min(.99999f,opacity*g) : 0;
        float w = T*alpha;
        float3 col=float3(s[base+6],s[base+7],s[base+8]);
        acc += w*col;
        if (backward) {
            // target - acc is the already-attenuated contribution behind this splat.
            float da = hit && opacity*g < .99999f ? dot(upstream, T*col-(target-acc)/(1-alpha)) : 0;
            float dp = da*alpha;
            float deriv[9] = {dp*(a*dx+b*dy), dp*(b*dx+c*dy),
                -.5f*dp*dx*dx, -dp*dx*dy, -.5f*dp*dy*dy, da*g,
                w*upstream.x,w*upstream.y,w*upstream.z};
            for(int k=0;k<9;++k) {
                float v=simd_sum(deriv[k]);
                if(lane==0 && v!=0) atomic_fetch_add_explicit(ds+base+k,v,memory_order_relaxed);
            }
        }
        T *= 1-alpha;
    }
    if(!backward && valid) {
        acc += T*float3(bg[0],bg[1],bg[2]);
        out[3*pix]=acc.x; out[3*pix+1]=acc.y; out[3*pix+2]=acc.z;
    }
}

kernel void splat_rgb(device const float *s, device const int *list, device const int *ends,
                      device const float *bg, device float *out, constant int &w, constant int &h,
                      uint2 xy [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    blend<false>(s,list,ends,bg,out,nullptr,nullptr,w,h,xy,lane);
}
kernel void splat_grad(device const float *s, device const int *list, device const int *ends,
                       device const float *bg, device float *out, device const float *grad,
                       device atomic_float *ds, constant int &w, constant int &h,
                       uint2 xy [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    blend<true>(s,list,ends,bg,out,grad,ds,w,h,xy,lane);
}
