#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_prefill.metal — Metal 4.1 NAX Tensor-Core GEMM, FlashPrefill & MoE
// ============================================================================

struct GemmNaxParams {
    int32_t M;
    int32_t N;
    int32_t K;
    uint32_t flags; // bit0: apply relu2_f32
};

// Exact dequant of one 16-element MXFP4 half-block (uint2 = 8 bytes + 1 UE8M0 scale) into BF16[16]
inline void dequant_mxfp4_16_to_bf16(uint2 w8, uchar scale_u8, threadgroup bfloat* dst) {
    float sc = ue8m0_to_float(scale_u8);
    uchar4 b0 = as_type<uchar4>(w8.x);
    uchar4 b1 = as_type<uchar4>(w8.y);
    float4 v0 = float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y])) * sc;
    float4 v1 = float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w])) * sc;
    float4 v2 = float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y])) * sc;
    float4 v3 = float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w])) * sc;
    *(threadgroup bfloat4*)(dst)       = bfloat4((bfloat)v0.x, (bfloat)v0.y, (bfloat)v0.z, (bfloat)v0.w);
    *(threadgroup bfloat4*)(dst + 4u)  = bfloat4((bfloat)v1.x, (bfloat)v1.y, (bfloat)v1.z, (bfloat)v1.w);
    *(threadgroup bfloat4*)(dst + 8u)  = bfloat4((bfloat)v2.x, (bfloat)v2.y, (bfloat)v2.z, (bfloat)v2.w);
    *(threadgroup bfloat4*)(dst + 12u) = bfloat4((bfloat)v3.x, (bfloat)v3.y, (bfloat)v3.z, (bfloat)v3.w);
}

// ----------------------------------------------------------------------------
// 1. gemm_bf16_nax: C[M, N] = A[M, K] @ B[N, K]^T (64x64 NAX, optional ReLU^2)
// Dispatch: grid = (ceil(N/64), ceil(M/64), 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void gemm_bf16_nax(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device bfloat* C          [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    int32_t m0 = (int32_t)(tgid.y * 64u);
    int32_t n0 = (int32_t)(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);

    bool do_relu2 = ((p.flags & 1u) != 0u);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                float v = cT[i];
                if (do_relu2) v = relu2_f32((float)(bfloat)v);
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)v;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 2. gemm_bf16_to_f32_nax: C[M, N] FP32 = A[M, K] @ B[N, K]^T (64x64 NAX)
// Used for shared_down_proj, router_gemm, and sharded lm_head!
// Dispatch: grid = (ceil(N/64), ceil(M/64), 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void gemm_bf16_to_f32_nax(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device float* C           [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    int32_t m0 = (int32_t)(tgid.y * 64u);
    int32_t n0 = (int32_t)(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto tC = tensor<device float,  dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto mC = tC.slice(n0, m0);
    op.run(mA, mB, mC);
}

// ----------------------------------------------------------------------------
// 3. Small-tile 16x32 NAX BF16 GEMM (2 SGs -> high occupancy for B=4..16 verify!)
// Dispatch: grid = (ceil(N/32), ceil(M/16), 1), tg = (64, 1, 1)
// ----------------------------------------------------------------------------
kernel void gemm_bf16_nax_16x32(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device bfloat* C          [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint num_n = ((uint)p.N + 31u) >> 5;
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, num_n) * 32u);
    int32_t m0 = (int32_t)(tgid.y * 16u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        16, 32, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<2>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);

    bool do_relu2 = ((p.flags & 1u) != 0u);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                float v = cT[i];
                if (do_relu2) v = relu2_f32((float)(bfloat)v);
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)v;
            }
        }
    }
}

kernel void gemm_bf16_to_f32_nax_16x32(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device float* C           [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint num_n = ((uint)p.N + 31u) >> 5;
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, num_n) * 32u);
    int32_t m0 = (int32_t)(tgid.y * 16u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        16, 32, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<2>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto tC = tensor<device float,  dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto mC = tC.slice(n0, m0);
    op.run(mA, mB, mC);
}

// ----------------------------------------------------------------------------
// 3b. Split-K=4 Striped BF16 NAX 16x64 sg4 (631-677 GB/s across all dense projections for M=7..15!)
// Dispatch: grid = (ceil(N/64), ceil(M/16), 4), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void gemm_bf16_nax_16x64_sk4(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device float* P           [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint3 tgid                [[threadgroup_position_in_grid]]
) {
    uint nt = ((uint)p.N + 63u) >> 6;
    int32_t m0 = (int32_t)(tgid.y * 16u);
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, nt) * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    int32_t qk = p.K >> 2;
    int32_t k0 = (int32_t)tgid.z * qk;

    constexpr auto desc = matmul2d_descriptor(16, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A + (int64_t)k0, dextents<int32_t, 2>(qk, p.M), array<int32_t, 2>{1, p.K});
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B + (int64_t)k0, dextents<int32_t, 2>(qk, p.N), array<int32_t, 2>{1, p.K});
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    op.run(mA, mB, cT);

    uint64_t slice_off = (uint64_t)tgid.z * (uint64_t)p.M * (uint64_t)p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                P[slice_off + (uint64_t)row * (uint64_t)p.N + (uint64_t)col] = cT[i];
            }
        }
    }
}

// Vectorized Split-K=4 FP32 partial reducer -> BF16 C[M, N] (with optional ReLU^2!)
// Dispatch: grid = (ceil((M*N)/1024), 1, 1), tg = (256, 1, 1)
kernel void reduce_sk4_f32_to_bf16(
    device const float* P     [[buffer(0)]],
    device bfloat* C          [[buffer(1)]],
    constant GemmNaxParams& p [[buffer(2)]],
    uint gid                  [[thread_position_in_grid]]
) {
    uint total = (uint)p.M * (uint)p.N;
    uint idx = gid * 4u;
    bool do_relu2 = ((p.flags & 1u) != 0u);
    if (idx + 4u <= total) {
        float4 a = *(device const float4*)(P + idx);
        float4 b = *(device const float4*)(P + total + idx);
        float4 c = *(device const float4*)(P + 2u * total + idx);
        float4 d = *(device const float4*)(P + 3u * total + idx);
        float4 s = (a + b) + (c + d);
        if (do_relu2) {
            s.x = relu2_f32((float)(bfloat)s.x);
            s.y = relu2_f32((float)(bfloat)s.y);
            s.z = relu2_f32((float)(bfloat)s.z);
            s.w = relu2_f32((float)(bfloat)s.w);
        }
        *(device ulong*)(C + idx) = as_type<ulong>(bfloat4((bfloat)s.x, (bfloat)s.y, (bfloat)s.z, (bfloat)s.w));
    } else {
        for (uint j = 0u; j < 4u && (idx + j) < total; ++j) {
            float v = (P[idx + j] + P[total + idx + j]) + (P[2u * total + idx + j] + P[3u * total + idx + j]);
            if (do_relu2) v = relu2_f32((float)(bfloat)v);
            C[idx + j] = (bfloat)v;
        }
    }
}

// Vectorized Split-K=4 FP32 partial reducer -> FP32 C[M, N]
// Dispatch: grid = (ceil((M*N)/1024), 1, 1), tg = (256, 1, 1)
kernel void reduce_sk4_f32_to_f32(
    device const float* P     [[buffer(0)]],
    device float* C           [[buffer(1)]],
    constant GemmNaxParams& p [[buffer(2)]],
    uint gid                  [[thread_position_in_grid]]
) {
    uint total = (uint)p.M * (uint)p.N;
    uint idx = gid * 4u;
    if (idx + 4u <= total) {
        float4 a = *(device const float4*)(P + idx);
        float4 b = *(device const float4*)(P + total + idx);
        float4 c = *(device const float4*)(P + 2u * total + idx);
        float4 d = *(device const float4*)(P + 3u * total + idx);
        *(device float4*)(C + idx) = (a + b) + (c + d);
    } else {
        for (uint j = 0u; j < 4u && (idx + j) < total; ++j) {
            C[idx + j] = (P[idx + j] + P[total + idx + j]) + (P[2u * total + idx + j] + P[3u * total + idx + j]);
        }
    }
}

// Large-N Striped 16x64 NAX BF16 -> FP32 (for sharded lm_head N=131072, 2048 N-tiles -> zero split-K needed!)
// Dispatch: grid = (ceil(N/64), ceil(M/16), 1), tg = (128, 1, 1)
kernel void gemm_bf16_to_f32_nax_16x64(
    device bfloat* A          [[buffer(0)]],
    device bfloat* B          [[buffer(1)]],
    device float* C           [[buffer(2)]],
    constant GemmNaxParams& p [[buffer(3)]],
    uint2 tgid                [[threadgroup_position_in_grid]]
) {
    uint num_n = ((uint)p.N + 63u) >> 6;
    int32_t n0 = (int32_t)(stripe_tile_id(tgid.x, num_n) * 64u);
    int32_t m0 = (int32_t)(tgid.y * 16u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(
        16, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto tC = tensor<device float,  dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto mC = tC.slice(n0, m0);
    op.run(mA, mB, mC);
}

// ----------------------------------------------------------------------------
// 4. NAX FlashPrefill GQA v2 (D = 128, BQ = 32, BK = 32, cooperative register cO, unmasked interior!)
// Threadgroup memory: smQ[32][128](8KB) + smKV[32][128](8KB) + smS[32][32](4KB)
//                   + smP[32][32](2KB) + sm_alpha[32](128B) + sm_inv_l[32](128B) = 22.25 KiB!
//   - Halves KV DRAM reads (BQ=32 vs 16), eliminates smO TG traffic, skips masks on interior tiles!
// Dispatch: grid = (ceil(B/32), HQ, 1), tg = (128, 1, 1) [4 SIMD groups]
// ----------------------------------------------------------------------------
struct FlashPrefillParams {
    uint32_t B;
    uint32_t HQ;          // 32
    uint32_t HK;          // 4
    uint32_t pos_offset;
    uint32_t kv_cap;      // 2048 for SWA, max_ctx for global
    uint32_t window_size; // 512 for SWA, 0 for global
    uint32_t is_local;
    float scale;          // 1/sqrt(128)
};

kernel void flash_prefill_gqa_d128_nax(
    device const bfloat* Q         [[buffer(0)]], // [B, HQ, 128]
    device const bfloat* k_cache   [[buffer(1)]], // [HK, kv_cap, 128]
    device const bfloat* v_cache   [[buffer(2)]], // [HK, kv_cap, 128]
    device bfloat* attn_out        [[buffer(3)]], // [B, HQ * 128]
    constant FlashPrefillParams& p [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint q_base = tgid.x * 32u;
    uint qh = tgid.y;
    if (q_base >= p.B || qh >= p.HQ) return;

    uint kh = qh / (p.HQ / p.HK);
    uint q_cnt = min(32u, p.B - q_base);

    uint p_min = (p.is_local != 0u && (p.pos_offset + q_base + 1u) > p.window_size)
                     ? (p.pos_offset + q_base + 1u - p.window_size)
                     : 0u;
    uint p_max = p.pos_offset + q_base + q_cnt;
    uint q_pos_min = p.pos_offset + q_base;
    uint q_pos_max = p.pos_offset + q_base + q_cnt - 1u;

    constexpr auto desc_qk = matmul2d_descriptor(
        32, 32, 128,
        false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 128, 32,
        false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    threadgroup bfloat smQ[32][128];
    threadgroup bfloat smKV[32][128];
    threadgroup float  smS[32][32];
    threadgroup bfloat smP[32][32];
    threadgroup float  sm_alpha[32];
    threadgroup float  sm_inv_l[32];

    auto tQ  = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smQ[0][0],  extents<int32_t, 128, 32>());
    auto tKV = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 128, 32>());
    auto tS  = tensor<threadgroup float,  extents<int32_t, 32, 32>,  tensor_inline>(&smS[0][0],  extents<int32_t, 32, 32>());
    auto tP  = tensor<threadgroup bfloat, extents<int32_t, 32, 32>,  tensor_inline>(&smP[0][0],  extents<int32_t, 32, 32>());

    auto cO = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    // Load smQ[32][128] (128 threads x 32 bfloats = 4096 elements = exact!)
    uint kv_r = tid >> 2;         // 0..31
    uint kv_c = (tid & 3u) << 5;  // 0, 32, 64, 96
    if (kv_r < q_cnt) {
        uint64_t q_off = ((uint64_t)(q_base + kv_r) * p.HQ + qh) * 128ull + kv_c;
        *(threadgroup ulong2*)&smQ[kv_r][kv_c]       = *(device const ulong2*)(Q + q_off);
        *(threadgroup ulong2*)&smQ[kv_r][kv_c + 8u]  = *(device const ulong2*)(Q + q_off + 8u);
        *(threadgroup ulong2*)&smQ[kv_r][kv_c + 16u] = *(device const ulong2*)(Q + q_off + 16u);
        *(threadgroup ulong2*)&smQ[kv_r][kv_c + 24u] = *(device const ulong2*)(Q + q_off + 24u);
    } else {
        *(threadgroup ulong2*)&smQ[kv_r][kv_c]       = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[kv_r][kv_c + 8u]  = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[kv_r][kv_c + 16u] = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[kv_r][kv_c + 24u] = ulong2(0ull);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t kh_base = (uint64_t)kh * (uint64_t)p.kv_cap * 128ull;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    constexpr float LOG2E = 1.4426950408889634f;
    float qscale = p.scale * LOG2E;

    float m0[8], l0[8];
    for (uint i = 0u; i < 8u; ++i) { m0[i] = -1e38f; l0[i] = 0.0f; }

    for (uint k_base = p_min; k_base < p_max; k_base += 32u) {
        uint k_cnt = min(32u, p_max - k_base);

        // 1. Load K[32][128]
        if (kv_r < k_cnt) {
            uint pos = k_base + kv_r;
            uint slot = (p.is_local != 0u) ? (pos % p.kv_cap) : pos;
            uint64_t off = kh_base + (uint64_t)slot * 128ull + kv_c;
            *(threadgroup ulong2*)&smKV[kv_r][kv_c]       = *(device const ulong2*)(k_cache + off);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 8u]  = *(device const ulong2*)(k_cache + off + 8u);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 16u] = *(device const ulong2*)(k_cache + off + 16u);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 24u] = *(device const ulong2*)(k_cache + off + 24u);
        } else {
            *(threadgroup ulong2*)&smKV[kv_r][kv_c]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S[32][32] = Q[32][128] @ K[32][128]^T via NAX!
        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax (8 rows/SG x 32 lanes) with unmasked interior fast path!
        bool full_interior = (k_cnt == 32u) && (k_base + 31u <= q_pos_min) &&
                             ((p.is_local == 0u) || (q_pos_max < k_base + p.window_size));
        if (full_interior) {
            for (uint i = 0u; i < 8u; ++i) {
                uint r = sg * 8u + i;
                if (r < q_cnt) {
                    float s = smS[r][lane] * qscale;
                    float m_new = max(m0[i], simd_max(s));
                    float alpha = (m0[i] > -1e30f) ? exp2(m0[i] - m_new) : 0.0f;
                    float p_val = exp2(s - m_new);
                    l0[i] = l0[i] * alpha + simd_sum(p_val);
                    m0[i] = m_new;
                    if (lane == 0u) sm_alpha[r] = alpha;
                    smP[r][lane] = (bfloat)p_val;
                } else {
                    if (lane == 0u) sm_alpha[r] = 1.0f;
                    smP[r][lane] = (bfloat)0.0f;
                }
            }
        } else {
            uint k_pos = k_base + lane;
            for (uint i = 0u; i < 8u; ++i) {
                uint r = sg * 8u + i;
                if (r < q_cnt) {
                    uint q_pos = p.pos_offset + q_base + r;
                    bool valid_k = (lane < k_cnt) && (k_pos <= q_pos) &&
                                   ((p.is_local == 0u) || (q_pos < k_pos + p.window_size));
                    float s = valid_k ? (smS[r][lane] * qscale) : -1e38f;
                    float m_new = max(m0[i], simd_max(s));
                    float alpha = (m0[i] > -1e30f && m_new > -1e30f) ? exp2(m0[i] - m_new) : 0.0f;
                    float p_val = (valid_k && m_new > -1e30f) ? exp2(s - m_new) : 0.0f;
                    l0[i] = l0[i] * alpha + simd_sum(p_val);
                    m0[i] = m_new;
                    if (lane == 0u) sm_alpha[r] = alpha;
                    smP[r][lane] = (bfloat)p_val;
                } else {
                    if (lane == 0u) sm_alpha[r] = 1.0f;
                    smP[r][lane] = (bfloat)0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Rescale cooperative cO AND load V[32][128] concurrently before ONE barrier!
        if (k_base > p_min) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= sm_alpha[(uint)idx[1]];
                }
            }
        }
        if (kv_r < k_cnt) {
            uint pos = k_base + kv_r;
            uint slot = (p.is_local != 0u) ? (pos % p.kv_cap) : pos;
            uint64_t off = kh_base + (uint64_t)slot * 128ull + kv_c;
            *(threadgroup ulong2*)&smKV[kv_r][kv_c]       = *(device const ulong2*)(v_cache + off);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 8u]  = *(device const ulong2*)(v_cache + off + 8u);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 16u] = *(device const ulong2*)(v_cache + off + 16u);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 24u] = *(device const ulong2*)(v_cache + off + 24u);
        } else {
            *(threadgroup ulong2*)&smKV[kv_r][kv_c]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. cO[32][128] += P[32][32] @ V[32][128] via NAX!
        op_pv.run(tP, tKV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Finalize & write attn_out[B, HQ * 128] directly from cooperative cO!
    if (lane == 0u) {
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg * 8u + i;
            sm_inv_l[r] = (l0[i] > 0.0f) ? (1.0f / l0[i]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint col = (uint)idx[0];
            uint r   = (uint)idx[1];
            if (r < q_cnt && col < 128u) {
                uint64_t dst_off = ((uint64_t)(q_base + r) * p.HQ + qh) * 128ull + col;
                attn_out[dst_off] = (bfloat)(cO[i] * sm_inv_l[r]);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Flat Tile-Parallel 4-SG NAX MXFP4 MoE Prefill (Dynamic BM=64 / BM=32, BN=64, BK=32)
// Reads pre-built 64-token work_tiles[tgid.y] via indirect dispatch:
//   - Zero empty expert threadgroups, zero hot-expert serial stragglers!
//   - 128 threads (4 SGs) dequant 64x32 MXFP4 in parallel (16 elems/thread = 2 threads/row)
//   - 8.25 KiB TG memory (2x M5 Ultra core occupancy vs 16.25 KiB BK=64!)
// Dispatch: indirect(ceil(N/64), n_tiles, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
struct MoePrefillParams {
    uint32_t B;
    uint32_t N;               // up: 4096; down: 8192
    uint32_t K;               // up: 8192; down: 4096
    uint32_t top_k;           // 8
    uint32_t n_local_experts; // 128
    uint32_t flags;           // bit0: apply relu2 + X indexed by route/top_k (up_proj)
};

kernel void moe_prefill_mxfp4_nax(
    device const bfloat* A           [[buffer(0)]], // up: X[B, H]; down: mid[B*8, I]
    device const uint32_t* offsets   [[buffer(1)]], // [129]
    device const uint32_t* sorted_r  [[buffer(2)]], // [B*8]
    device const uint2* work_tiles   [[buffer(3)]], // [n_tiles] (expert_id, base_offset)
    device const uchar* W            [[buffer(4)]], // [128, N, K/2]
    device const uchar* S            [[buffer(5)]], // [128, N, K/32]
    device bfloat* C                 [[buffer(6)]], // [B*8, N]
    constant MoePrefillParams& p     [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x;
    uint base = tile.y;
    if (e >= p.n_local_experts) return;
    uint end = offsets[e + 1u];
    if (base >= end) return;
    uint cnt = min(64u, end - base);

    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    threadgroup bfloat smA[64][32];
    threadgroup bfloat smW[64][32];
    threadgroup uint   sm_rts[64];

    if (tid < cnt) sm_rts[tid] = sorted_r[base + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t kb = (uint64_t)(p.K >> 1);
    uint64_t kg = (uint64_t)(p.K >> 5);
    uint64_t exp_w_base = (uint64_t)e * p.N * kb;
    uint64_t exp_s_base = (uint64_t)e * p.N * kg;

    // 128 threads load & dequant 64x32 MXFP4 W (2 threads/row x 16 elems/thread = 1 full 32-elem MXFP4 block!)
    uint w_r = tid >> 1;          // 0..63
    uint w_col = (tid & 1u) << 4; // 0, 16
    uint row_g = n0 + w_r;
    bool valid_w = (row_g < p.N);
    uint64_t row_w_off = exp_w_base + (uint64_t)row_g * kb;
    uint64_t row_s_off = exp_s_base + (uint64_t)row_g * kg;

    // 128 threads load 64x32 BF16 A (2 threads/row x 16 bfloats/thread = 2 x ulong2)
    uint a_r = tid >> 1;          // 0..63
    uint a_c = (tid & 1u) << 4;   // 0, 16
    bool is_up = ((p.flags & 1u) != 0u);
    uint a_idx = (a_r < cnt) ? (is_up ? (sm_rts[a_r] / p.top_k) : sm_rts[a_r]) : 0u;

    auto tW = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 32, 64>());

    if (cnt <= 32u) {
        constexpr auto desc32 = matmul2d_descriptor(
            32, 64, 32,
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc32, execution_simdgroups<4>> op32;
        auto tA32 = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 32>());
        auto cT = op32.get_destination_cooperative_tensor<decltype(tA32), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        for (uint k = 0u; k < p.K; k += 32u) {
            if (a_r < 32u) {
                if (a_r < cnt) {
                    uint64_t a_off = (uint64_t)a_idx * p.K + k + a_c;
                    *(threadgroup ulong2*)&smA[a_r][a_c]      = *(device const ulong2*)(A + a_off);
                    *(threadgroup ulong2*)&smA[a_r][a_c + 8u] = *(device const ulong2*)(A + a_off + 8u);
                } else {
                    *(threadgroup ulong2*)&smA[a_r][a_c]      = ulong2(0ull);
                    *(threadgroup ulong2*)&smA[a_r][a_c + 8u] = ulong2(0ull);
                }
            }

            uint k_col = k + w_col;
            if (valid_w) {
                uint2 w8 = *(device const uint2*)(W + row_w_off + (k_col >> 1));
                uchar sc = S[row_s_off + (k >> 5)];
                dequant_mxfp4_16_to_bf16(w8, sc, &smW[w_r][w_col]);
            } else {
                *(threadgroup ulong2*)&smW[w_r][w_col]      = ulong2(0ull);
                *(threadgroup ulong2*)&smW[w_r][w_col + 8u] = ulong2(0ull);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            op32.run(tA32, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float v = cT[i];
                    if (is_up) v = relu2_f32((float)(bfloat)v);
                    C[(uint64_t)sm_rts[r] * p.N + col] = (bfloat)v;
                }
            }
        }
    } else {
        constexpr auto desc64 = matmul2d_descriptor(
            64, 64, 32,
            false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc64, execution_simdgroups<4>> op64;
        auto tA64 = tensor<threadgroup bfloat, extents<int32_t, 32, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 32, 64>());
        auto cT = op64.get_destination_cooperative_tensor<decltype(tA64), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        for (uint k = 0u; k < p.K; k += 32u) {
            if (a_r < cnt) {
                uint64_t a_off = (uint64_t)a_idx * p.K + k + a_c;
                *(threadgroup ulong2*)&smA[a_r][a_c]      = *(device const ulong2*)(A + a_off);
                *(threadgroup ulong2*)&smA[a_r][a_c + 8u] = *(device const ulong2*)(A + a_off + 8u);
            } else {
                *(threadgroup ulong2*)&smA[a_r][a_c]      = ulong2(0ull);
                *(threadgroup ulong2*)&smA[a_r][a_c + 8u] = ulong2(0ull);
            }

            uint k_col = k + w_col;
            if (valid_w) {
                uint2 w8 = *(device const uint2*)(W + row_w_off + (k_col >> 1));
                uchar sc = S[row_s_off + (k >> 5)];
                dequant_mxfp4_16_to_bf16(w8, sc, &smW[w_r][w_col]);
            } else {
                *(threadgroup ulong2*)&smW[w_r][w_col]      = ulong2(0ull);
                *(threadgroup ulong2*)&smW[w_r][w_col + 8u] = ulong2(0ull);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            op64.run(tA64, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0];
                uint r   = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float v = cT[i];
                    if (is_up) v = relu2_f32((float)(bfloat)v);
                    C[(uint64_t)sm_rts[r] * p.N + col] = (bfloat)v;
                }
            }
        }
    }
}
