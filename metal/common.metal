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

// High-precision 64-bit fixed-point RoPE turns table for D=128, rope_theta=1,000,000.0:
//   ROPE_TURNS_1M[k] = round( (1000000^(-2k/128) / (2*pi)) * 2^64 )
// Eliminates FP32 angle catastrophic cancellation at pos = 100K..1M (max cos/sin error
// drops from 6.8e-2 to 2.7e-7 across all 64 dims up to 1,048,576, and avoids pow() ALU!).
constant constexpr uint64_t ROPE_TURNS_1M[64] = {
    0x28be60db9391054aull, 0x20d53d2925f67455ull, 0x1a754bcdf1528959ull, 0x1552352f8941b08dull,
    0x112e743e936615eeull, 0x0dd875b948b28eadull, 0x0b28467931a8dd3dull, 0x08fdb50634ad64e9ull,
    0x073ed00d7f5d2561ull, 0x05d6afb33f733a7bull, 0x04b47b368f3b0d41ull, 0x03ca9f315c34f772ull,
    0x030e2b042f8045f4ull, 0x02764dd2da302666ull, 0x01fbecf10dbdd0deull, 0x01994ece8966ef84ull,
    0x0149d66800919d8cull, 0x0109cc07b015a4ebull, 0x00d630c00191eafbull, 0x00ac9a8b11cb9296ull,
    0x008b176173e0158cull, 0x007015edf6892b10ull, 0x005a52c769d29a9full, 0x0048c94f8f79e94eull,
    0x003aa782077acd6full, 0x002f442137d117bbull, 0x002616cb87806cceull, 0x001eb19a1cf78363ull,
    0x0018bbfcb87996fdull, 0x0013ee9518d1aadcull, 0x00100fe04cd6d8faull, 0x000cf185f65ff0feull,
    0x000a6e2d468c2d51ull, 0x000867bdbcb5c01eull, 0x0006c5f6bbe3aaa2ull, 0x0005754d1a81587full,
    0x000466011629d480ull, 0x00038b61b8a6110aull, 0x0002db34db71109bull, 0x00024d3cad9ee4b5ull,
    0x0001dad5016848ffull, 0x00017ea3c3643613ull, 0x00013458e2f59024ull, 0x0000f87aac61553dull,
    0x0000c83c2a081074ull, 0x0000a15b9a548735ull, 0x0000820768b7bde8ull, 0x000068c8660680c0ull,
    0x000054703b647f64ull, 0x0000440b458d556aull, 0x000036d52f1b06a3ull, 0x00002c2fc14c3c4eull,
    0x0000239b7d4cc4a1ull, 0x00001cb1a55dd54bull, 0x0000171f6e711b4aull, 0x000012a220a7cd4aull,
    0x00000f03f853d5b6ull, 0x00000c19a21a93bcull, 0x000009c0341a7f16ull, 0x000007db8bce124full,
    0x00000654fd1ccb29ull, 0x0000051a42d73feaull, 0x0000041ca3eab5faull, 0x00000350430ff7cbull
};

inline float rope_angle_d128(uint pos, uint pair_idx, float rope_theta) {
    if (rope_theta == 1000000.0f) {
        uint64_t frac64 = (uint64_t)pos * ROPE_TURNS_1M[pair_idx];
        int32_t sturns = as_type<int32_t>((uint32_t)(frac64 >> 32));
        return (float)sturns * 1.4629180792671596e-9f; // 2*pi / 2^32 -> exact angle in [-pi, pi)
    }
    return (float)pos / metal::precise::pow(rope_theta, (float)(2u * pair_idx) * (1.0f / 128.0f));
}

#endif // ERGO_METAL_COMMON_H
