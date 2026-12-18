#ifndef ERGO_METAL_COMMON_H
#define ERGO_METAL_COMMON_H

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// common.metal — Shared MXFP4, BF16, FP32 reductions, activations & striping
// ============================================================================

// Exact FP4 E2M1 pair LUT: 256 packed bytes -> half2(lo_nibble, hi_nibble) (1 KiB in L0 constant cache).
// OCP MXFP4 E2M1 table: {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}.
#define FP4_PAIR_ROW(H) \
    half2( 0.0h, H), half2( 0.5h, H), half2( 1.0h, H), half2( 1.5h, H), \
    half2( 2.0h, H), half2( 3.0h, H), half2( 4.0h, H), half2( 6.0h, H), \
    half2(-0.0h, H), half2(-0.5h, H), half2(-1.0h, H), half2(-1.5h, H), \
    half2(-2.0h, H), half2(-3.0h, H), half2(-4.0h, H), half2(-6.0h, H)

constant constexpr half2 FP4_PAIR_H[256] = {
    FP4_PAIR_ROW( 0.0h), FP4_PAIR_ROW( 0.5h), FP4_PAIR_ROW( 1.0h), FP4_PAIR_ROW( 1.5h),
    FP4_PAIR_ROW( 2.0h), FP4_PAIR_ROW( 3.0h), FP4_PAIR_ROW( 4.0h), FP4_PAIR_ROW( 6.0h),
    FP4_PAIR_ROW(-0.0h), FP4_PAIR_ROW(-0.5h), FP4_PAIR_ROW(-1.0h), FP4_PAIR_ROW(-1.5h),
    FP4_PAIR_ROW(-2.0h), FP4_PAIR_ROW(-3.0h), FP4_PAIR_ROW(-4.0h), FP4_PAIR_ROW(-6.0h)
};

// Exact OCP MXFP4 UE8M0 scale decode: 2^(e8m0 - 127).
// For 1 <= e8m0 <= 254, (uint)e8m0 << 23 is the exact IEEE 754 float32 bit pattern!
inline float ue8m0_to_float(uchar e8m0) {
    if (e8m0 == 0u) return 5.87747175e-39f; // 2^-127
    if (e8m0 == 255u) return 0.0f;
    return as_type<float>((uint)e8m0 << 23);
}

// Dot product of 8 FP4 nibbles (packed uint32) with 8 floats (float4 x0, x1)
inline float fp4_dot8_f4(uint p32, float4 x0, float4 x1) {
    uchar4 b = as_type<uchar4>(p32);
    float4 w0 = float4(half4(FP4_PAIR_H[b.x], FP4_PAIR_H[b.y]));
    float4 w1 = float4(half4(FP4_PAIR_H[b.z], FP4_PAIR_H[b.w]));
    return dot(w0, x0) + dot(w1, x1);
}

// Dot product of one full 32-element MXFP4 block (16 packed bytes = uint4) with 32 BF16 activations
inline float mxfp4_dot32_bf16(uint4 w16, uchar scale_u8, device const bfloat* xp) {
    ulong2 xr0 = *(device const ulong2*)(xp);
    ulong2 xr1 = *(device const ulong2*)(xp + 8u);
    ulong2 xr2 = *(device const ulong2*)(xp + 16u);
    ulong2 xr3 = *(device const ulong2*)(xp + 24u);
    float s = fp4_dot8_f4(w16.x, float4(as_type<bfloat4>(xr0.x)), float4(as_type<bfloat4>(xr0.y)));
    s +=      fp4_dot8_f4(w16.y, float4(as_type<bfloat4>(xr1.x)), float4(as_type<bfloat4>(xr1.y)));
    s +=      fp4_dot8_f4(w16.z, float4(as_type<bfloat4>(xr2.x)), float4(as_type<bfloat4>(xr2.y)));
    s +=      fp4_dot8_f4(w16.w, float4(as_type<bfloat4>(xr3.x)), float4(as_type<bfloat4>(xr3.y)));
    return s * ue8m0_to_float(scale_u8);
}

// Same 32-element MXFP4 block dot product with pre-loaded float4 x[0..7] (amortizes x loads across multi-row!)
inline float mxfp4_dot32_preloaded(
    uint4 w16, uchar scale_u8,
    float4 x0, float4 x1, float4 x2, float4 x3,
    float4 x4, float4 x5, float4 x6, float4 x7
) {
    float s = fp4_dot8_f4(w16.x, x0, x1);
    s +=      fp4_dot8_f4(w16.y, x2, x3);
    s +=      fp4_dot8_f4(w16.z, x4, x5);
    s +=      fp4_dot8_f4(w16.w, x6, x7);
    return s * ue8m0_to_float(scale_u8);
}

// Activations
inline float relu2_f32(float x) {
    float r = max(x, 0.0f);
    return r * r;
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline float silu_f32(float x) {
    return x / (1.0f + metal::precise::exp(-x));
}

// Apple M5 Ultra UltraFusion dual-die memory-controller striping bijection (32 bands).
inline uint stripe_tile_id(uint tgid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tgid;
    uint q = num_tiles / S;
    uint r = num_tiles - q * S;
    uint col = tgid % S;
    uint row = tgid / S;
    return col * q + min(col, r) + row;
}

// Threadgroup reduction sum (TG <= 1024, power of 2 >= 32)
template <int TG>
inline float block_sum(float v, threadgroup float* buf, uint lane, uint sg) {
    v = simd_sum(v);
    if (TG > 32) {
        if (lane == 0u) buf[sg] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = simd_sum(lane < (uint)(TG / 32) ? buf[lane] : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return v;
}

#endif // ERGO_METAL_COMMON_H
