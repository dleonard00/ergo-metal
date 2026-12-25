#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r3.metal — Amazon-FMR/Ergo Move 37 Round 3 M5 Ultra Super-Kernels
//
// Features:
//   1. Software-pipelined Strided-SG BM=128 BN=64 BK=128 MXFP4 NAX MoE (direct FP32 LUT)
//   2. Split-Pointer Zero-Copy BF16 MoE Finalize (for Move 37 5-Stage Overlapping Prefill)
//   3. High-Occupancy TG=128 (4 SGs x 2 rows) B=1 BF16 GEMV
//   4. Fused 1-TG Router Top-K + Dynamic EP Balance (B=1) & Fused Balance + EP Buckets (B=2..64)
//   5. Hardware fast::exp2 GQA-8 Split-K FlashDecode + Elastic Contiguous Global KV Multi-Slot Kernels
// ============================================================================

#define R3_FP4_ROW_F(H) \
    float2( 0.0f, H), float2( 0.5f, H), float2( 1.0f, H), float2( 1.5f, H), \
    float2( 2.0f, H), float2( 3.0f, H), float2( 4.0f, H), float2( 6.0f, H), \
    float2(-0.0f, H), float2(-0.5f, H), float2(-1.0f, H), float2(-1.5f, H), \
    float2(-2.0f, H), float2(-3.0f, H), float2(-4.0f, H), float2(-6.0f, H)

constant constexpr float2 R3_FP4_PAIR_F[256] = {
    R3_FP4_ROW_F( 0.0f), R3_FP4_ROW_F( 0.5f), R3_FP4_ROW_F( 1.0f), R3_FP4_ROW_F( 1.5f),
    R3_FP4_ROW_F( 2.0f), R3_FP4_ROW_F( 3.0f), R3_FP4_ROW_F( 4.0f), R3_FP4_ROW_F( 6.0f),
    R3_FP4_ROW_F(-0.0f), R3_FP4_ROW_F(-0.5f), R3_FP4_ROW_F(-1.0f), R3_FP4_ROW_F(-1.5f),
    R3_FP4_ROW_F(-2.0f), R3_FP4_ROW_F(-3.0f), R3_FP4_ROW_F(-4.0f), R3_FP4_ROW_F(-6.0f)
};

inline uint r3_stripe_bijection(uint tid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tid;
    const uint q = num_tiles / S;
    const uint r = num_tiles - q * S;
    const uint col = tid % S;
    const uint row = tid / S;
    return col * q + min(col, r) + row;
}

inline short2 r3_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm);
}

inline void r3_dequant_mxfp4_32_bf4(uint4 v, float sc, threadgroup bfloat4* d) {
    const uchar4 b0 = as_type<uchar4>(v.x), b1 = as_type<uchar4>(v.y);
    const uchar4 b2 = as_type<uchar4>(v.z), b3 = as_type<uchar4>(v.w);
    d[0] = bfloat4(float4(R3_FP4_PAIR_F[b0.x], R3_FP4_PAIR_F[b0.y]) * sc);
    d[1] = bfloat4(float4(R3_FP4_PAIR_F[b0.z], R3_FP4_PAIR_F[b0.w]) * sc);
    d[2] = bfloat4(float4(R3_FP4_PAIR_F[b1.x], R3_FP4_PAIR_F[b1.y]) * sc);
    d[3] = bfloat4(float4(R3_FP4_PAIR_F[b1.z], R3_FP4_PAIR_F[b1.w]) * sc);
    d[4] = bfloat4(float4(R3_FP4_PAIR_F[b2.x], R3_FP4_PAIR_F[b2.y]) * sc);
    d[5] = bfloat4(float4(R3_FP4_PAIR_F[b2.z], R3_FP4_PAIR_F[b2.w]) * sc);
    d[6] = bfloat4(float4(R3_FP4_PAIR_F[b3.x], R3_FP4_PAIR_F[b3.y]) * sc);
    d[7] = bfloat4(float4(R3_FP4_PAIR_F[b3.z], R3_FP4_PAIR_F[b3.w]) * sc);
}

template <typename P>
inline void r3_load_b_tg(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
    const threadgroup bfloat* q0 = Ws + (tn + home.y) * ld + (koff + home.x);
    const bfloat4 r0 = *(const threadgroup bfloat4*)q0;
    const bfloat4 r1 = *(const threadgroup bfloat4*)(q0 + 8 * ld);
    const threadgroup bfloat* q1 = Ws + (tn + 16 + home.y) * ld + (koff + home.x);
    const bfloat4 r2 = *(const threadgroup bfloat4*)q1;
    const bfloat4 r3 = *(const threadgroup bfloat4*)(q1 + 8 * ld);
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pb[j] = r0[j]; pb[4 + j] = r1[j];
        pb[8 + j] = r2[j]; pb[12 + j] = r3[j];
    }
}

template <typename P>
inline void r3_load_a_dev(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j] = r0[j]; pa[4 + j] = r1[j];
    }
}

// ============================================================================
// 1. Software-Pipelined Strided-SG BM=128 BN=64 BK=128 MXFP4 MoE Prefill
//    - Direct FP32 LUT (R3_FP4_PAIR_F) eliminates half2->half4->float4 ALU
//    - Register prefetch of next kb+128 MXFP4 (uint4 + scale) behind 16 NAX MMAs
//    - Strided 16-row SG assignment (tm0=sg_m*16, tm1=64+sg_m*16) keeps ALL 8 SGs
//      active on medium-occupancy expert tiles (mc=32..64)!
//    Dispatch: indirect(N/64, n_tiles, 1), tg = (256, 1, 1) [8 SGs]
// ============================================================================
struct MoeSeg128R3Params {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t top_k;
    uint32_t n_local_experts;
    uint32_t flags; // bit0: apply relu2
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_up_seg128_r3(
    device const bfloat* X           [[buffer(0)]],
    device const uint32_t* offsets   [[buffer(1)]],
    device const uint32_t* sorted_r  [[buffer(2)]],
    device const uint2* work_tiles   [[buffer(3)]],
    device const uchar* W            [[buffer(4)]],
    device const uchar* S            [[buffer(5)]],
    device bfloat* mid_sorted        [[buffer(6)]],
    constant MoeSeg128R3Params& p    [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r3_stripe_bijection(tgid.x, p.N >> 6);
    const uint2 tile  = work_tiles[m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    if (e >= p.n_local_experts) return;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(128u, end - m0);
    const uint n0     = n_tile * 64u;
    if (n0 >= p.N) return;

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm0  = 16 * sg_m;
    const int tm1  = 64 + 16 * sg_m;
    const int tn   = 32 * sg_n;
    const int live0 = clamp(mc - tm0, 0, 16);
    const int live1 = clamp(mc - tm1, 0, 16);
    const short2 home = r3_frag_home(lane);

    uint64_t a0_off[2], a1_off[2];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const int r0 = min(tm0 + home.y + i * 8, mc - 1);
        const int r1 = min(tm1 + home.y + i * 8, mc - 1);
        a0_off[i] = (uint64_t)(sorted_r[m0 + (uint)r0] / p.top_k) * (uint64_t)p.K + (uint64_t)home.x;
        a1_off[i] = (uint64_t)(sorted_r[m0 + (uint)r1] / p.top_k) * (uint64_t)p.K + (uint64_t)home.x;
    }

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint row_g = n0 + rw;
    const bool valid_w = (row_g < p.N);
    const uint64_t wrow = (uint64_t)e * (uint64_t)p.N + (uint64_t)(valid_w ? row_g : (p.N - 1u));
    const uint64_t kb_stride = (uint64_t)(p.K >> 1);
    const uint64_t kg_stride = (uint64_t)(p.K >> 5);
    device const uchar* wbase = W + wrow * kb_stride + (uint64_t)(ch << 4);
    device const uchar* sbase = S + wrow * kg_stride + (uint64_t)ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    uint4 v_cur = *(device const uint4*)wbase;
    float sc_cur = valid_w ? ue8m0_to_float(sbase[0]) : 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r3_dequant_mxfp4_32_bf4(v_cur, sc_cur, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint kb_next = kb + 128u;
        uint4 v_next = v_cur;
        float sc_next = sc_cur;
        if (kb_next < p.K) {
            v_next = *(device const uint4*)(wbase + (kb_next >> 1));
            sc_next = valid_w ? ue8m0_to_float(sbase[kb_next >> 5]) : 0.0f;
        }

        if (live0 > 0) {
            device const bfloat* xg = X + kb;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r3_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r3_load_a_dev(pa, xg + koff + a0_off[0], xg + koff + a0_off[1]);
                    mma_op.run(pa, pb, c0_acc);
                    if (live1 > 0) {
                        r3_load_a_dev(pa, xg + koff + a1_off[0], xg + koff + a1_off[1]);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
        v_cur = v_next;
        sc_cur = sc_next;
    }

    if (live0 > 0) {
        const uint col0 = n0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        const bool do_relu2 = ((p.flags & 1u) != 0u);
        auto pack4 = [&](float v0, float v1, float v2, float v3) -> bfloat4 {
            if (do_relu2) {
                v0 = relu2_f32((float)(bfloat)v0);
                v1 = relu2_f32((float)(bfloat)v1);
                v2 = relu2_f32((float)(bfloat)v2);
                v3 = relu2_f32((float)(bfloat)v3);
            }
            return bfloat4((bfloat)v0, (bfloat)v1, (bfloat)v2, (bfloat)v3);
        };
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live0) {
                device bfloat* yrow = mid_sorted + (uint64_t)(m0 + (uint)(tm0 + rr)) * (uint64_t)p.N;
                if (col0 + 3u < p.N) *(device bfloat4*)(yrow + col0) = pack4(c0_acc[i*4+0], c0_acc[i*4+1], c0_acc[i*4+2], c0_acc[i*4+3]);
                if (col1 + 3u < p.N) *(device bfloat4*)(yrow + col1) = pack4(c0_acc[8+i*4+0], c0_acc[8+i*4+1], c0_acc[8+i*4+2], c0_acc[8+i*4+3]);
            }
        }
        if (live1 > 0) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = home.y + i * 8;
                if (rr < live1) {
                    device bfloat* yrow = mid_sorted + (uint64_t)(m0 + (uint)(tm1 + rr)) * (uint64_t)p.N;
                    if (col0 + 3u < p.N) *(device bfloat4*)(yrow + col0) = pack4(c1_acc[i*4+0], c1_acc[i*4+1], c1_acc[i*4+2], c1_acc[i*4+3]);
                    if (col1 + 3u < p.N) *(device bfloat4*)(yrow + col1) = pack4(c1_acc[8+i*4+0], c1_acc[8+i*4+1], c1_acc[8+i*4+2], c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_dn_seg128_r3(
    device const bfloat* mid_sorted  [[buffer(0)]],
    device const uint32_t* offsets   [[buffer(1)]],
    device const uint32_t* sorted_r  [[buffer(2)]],
    device const uint2* work_tiles   [[buffer(3)]],
    device const uchar* W            [[buffer(4)]],
    device const uchar* S            [[buffer(5)]],
    device bfloat* exp_out           [[buffer(6)]],
    constant MoeSeg128R3Params& p    [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r3_stripe_bijection(tgid.x, p.N >> 6);
    const uint2 tile  = work_tiles[m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    if (e >= p.n_local_experts) return;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(128u, end - m0);
    const uint h0     = n_tile * 64u;
    if (h0 >= p.N) return;

    threadgroup bfloat Ws[64 * 136];

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm0  = 16 * sg_m;
    const int tm1  = 64 + 16 * sg_m;
    const int tn   = 32 * sg_n;
    const int live0 = clamp(mc - tm0, 0, 16);
    const int live1 = clamp(mc - tm1, 0, 16);
    const short2 home = r3_frag_home(lane);

    const int r0 = min(tm0 + home.y, mc - 1);
    const int r1 = min(tm0 + home.y + 8, mc - 1);
    const int r2 = min(tm1 + home.y, mc - 1);
    const int r3 = min(tm1 + home.y + 8, mc - 1);
    device const bfloat* xr0 = mid_sorted + (uint64_t)(m0 + (uint)r0) * (uint64_t)p.K + (uint64_t)home.x;
    device const bfloat* xr1 = mid_sorted + (uint64_t)(m0 + (uint)r1) * (uint64_t)p.K + (uint64_t)home.x;
    device const bfloat* xr2 = mid_sorted + (uint64_t)(m0 + (uint)r2) * (uint64_t)p.K + (uint64_t)home.x;
    device const bfloat* xr3 = mid_sorted + (uint64_t)(m0 + (uint)r3) * (uint64_t)p.K + (uint64_t)home.x;

    const uint rw = tid >> 2;
    const uint ch = tid & 3u;
    const uint row_g = h0 + rw;
    const bool valid_w = (row_g < p.N);
    const uint64_t wrow = (uint64_t)e * (uint64_t)p.N + (uint64_t)(valid_w ? row_g : (p.N - 1u));
    const uint64_t kb_stride = (uint64_t)(p.K >> 1);
    const uint64_t kg_stride = (uint64_t)(p.K >> 5);
    device const uchar* wbase = W + wrow * kb_stride + (uint64_t)(ch << 4);
    device const uchar* sbase = S + wrow * kg_stride + (uint64_t)ch;
    threadgroup bfloat4* wdst = (threadgroup bfloat4*)(Ws + rw * 136u + ch * 32u);

    constexpr auto mma_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mma_desc, execution_simdgroup> mma_op;
    auto pa = mma_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto pb = mma_op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c0_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto c1_acc = mma_op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) { c0_acc[i] = 0.0f; c1_acc[i] = 0.0f; }

    uint4 v_cur = *(device const uint4*)wbase;
    float sc_cur = valid_w ? ue8m0_to_float(sbase[0]) : 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r3_dequant_mxfp4_32_bf4(v_cur, sc_cur, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint kb_next = kb + 128u;
        uint4 v_next = v_cur;
        float sc_next = sc_cur;
        if (kb_next < p.K) {
            v_next = *(device const uint4*)(wbase + (kb_next >> 1));
            sc_next = valid_w ? ue8m0_to_float(sbase[kb_next >> 5]) : 0.0f;
        }

        if (live0 > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r3_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r3_load_a_dev(pa, xr0 + kb + koff, xr1 + kb + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live1 > 0) {
                        r3_load_a_dev(pa, xr2 + kb + koff, xr3 + kb + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
        v_cur = v_next;
        sc_cur = sc_next;
    }

    if (live0 > 0) {
        const uint col0 = h0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live0) {
                const uint dst_r = sorted_r[m0 + (uint)(tm0 + rr)];
                device bfloat* yrow = exp_out + (uint64_t)dst_r * (uint64_t)p.N;
                if (col0 + 3u < p.N) *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                if (col1 + 3u < p.N) *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live1 > 0) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = home.y + i * 8;
                if (rr < live1) {
                    const uint dst_r = sorted_r[m0 + (uint)(tm1 + rr)];
                    device bfloat* yrow = exp_out + (uint64_t)dst_r * (uint64_t)p.N;
                    if (col0 + 3u < p.N) *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    if (col1 + 3u < p.N) *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 2. Split-Pointer Zero-Copy BF16 MoE Finalize (for Move 37 5-Stage Overlapping Prefill!)
//    routed_a/b live in RDMA Slot 1, shared_a/b live in RDMA Slot 0!
//    Dispatch: grid = (B_sub, 1, 1), tg = (256, 1, 1)
// ============================================================================
struct SplitZcResidualNormR3Params {
    uint32_t B;
    uint32_t H;
    float eps;
    uint32_t save_aux;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_finalize_split_bf16_zc_r3(
    device const bfloat* routed_a        [[buffer(0)]],
    device const bfloat* routed_b        [[buffer(1)]],
    device const bfloat* shared_a        [[buffer(2)]],
    device const bfloat* shared_b        [[buffer(3)]],
    device const float* shared_norm_w    [[buffer(4)]],
    device float* h_res                  [[buffer(5)]],
    device const float* post_ffn_w       [[buffer(6)]],
    device const float* branch_coeff     [[buffer(7)]],
    device const float* res_coeff        [[buffer(8)]],
    device const float* next_norm_w      [[buffer(9)]],
    device bfloat* next_in               [[buffer(10)]],
    device bfloat* aux_out               [[buffer(11)]],
    constant SplitZcResidualNormR3Params& p [[buffer(12)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    const uint b = tgid;
    if (b >= p.B) return;
    const uint64_t row = (uint64_t)b * (uint64_t)p.H;
    device const bfloat* rta = routed_a + row;
    device const bfloat* rtb = routed_b + row;
    device const bfloat* sha = shared_a + row;
    device const bfloat* shb = shared_b + row;
    device float* hr = h_res + row;
    device bfloat* nx = next_in + row;

    threadgroup float sm[8];

    float ss_sh = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 s = float4(*(device const bfloat4*)(sha + i)) + float4(*(device const bfloat4*)(shb + i));
        float4 sv = float4(bfloat4((bfloat)s.x, (bfloat)s.y, (bfloat)s.z, (bfloat)s.w));
        ss_sh += dot(sv, sv);
    }
    const float inv_rms_sh = metal::precise::rsqrt(block_sum<256>(ss_sh, sm, lane, sg) / (float)p.H + p.eps);

    float ss_ffn = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 rs = float4(*(device const bfloat4*)(rta + i)) + float4(*(device const bfloat4*)(rtb + i));
        float4 rv = float4(bfloat4((bfloat)rs.x, (bfloat)rs.y, (bfloat)rs.z, (bfloat)rs.w));
        float4 ss = float4(*(device const bfloat4*)(sha + i)) + float4(*(device const bfloat4*)(shb + i));
        float4 sv = float4(bfloat4((bfloat)ss.x, (bfloat)ss.y, (bfloat)ss.z, (bfloat)ss.w));
        float4 sw = *(device const float4*)(shared_norm_w + i);
        float4 sn = sv * inv_rms_sh * sw;
        float4 sn_b = float4(bfloat4((bfloat)sn.x, (bfloat)sn.y, (bfloat)sn.z, (bfloat)sn.w));
        float4 comb = float4(bfloat4((bfloat)(rv.x + sn_b.x), (bfloat)(rv.y + sn_b.y),
                                     (bfloat)(rv.z + sn_b.z), (bfloat)(rv.w + sn_b.w)));
        ss_ffn += dot(comb, comb);
    }
    const float inv_rms_ffn = metal::precise::rsqrt(block_sum<256>(ss_ffn, sm, lane, sg) / (float)p.H + p.eps);

    float ss_h = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 rs = float4(*(device const bfloat4*)(rta + i)) + float4(*(device const bfloat4*)(rtb + i));
        float4 rv = float4(bfloat4((bfloat)rs.x, (bfloat)rs.y, (bfloat)rs.z, (bfloat)rs.w));
        float4 ss = float4(*(device const bfloat4*)(sha + i)) + float4(*(device const bfloat4*)(shb + i));
        float4 sv = float4(bfloat4((bfloat)ss.x, (bfloat)ss.y, (bfloat)ss.z, (bfloat)ss.w));
        float4 sw = *(device const float4*)(shared_norm_w + i);
        float4 sn = sv * inv_rms_sh * sw;
        float4 sn_b = float4(bfloat4((bfloat)sn.x, (bfloat)sn.y, (bfloat)sn.z, (bfloat)sn.w));
        float4 comb = float4(bfloat4((bfloat)(rv.x + sn_b.x), (bfloat)(rv.y + sn_b.y),
                                     (bfloat)(rv.z + sn_b.z), (bfloat)(rv.w + sn_b.w)));
        float4 pw = *(device const float4*)(post_ffn_w + i);
        float4 bc = *(device const float4*)(branch_coeff + i);
        float4 rc = *(device const float4*)(res_coeff + i);
        float4 hv = *(device const float4*)(hr + i);

        float4 bn = comb * inv_rms_ffn * pw;
        float4 nh = fma(bc, bn, rc * hv);
        *(device float4*)(hr + i) = nh;
        ss_h += dot(nh, nh);
        if (p.save_aux != 0u) {
            uint64_t aux_off = ((uint64_t)b * 5ull + (uint64_t)(p.save_aux - 1u)) * (uint64_t)p.H + i;
            *(device bfloat4*)(aux_out + aux_off) = bfloat4((bfloat)nh.x, (bfloat)nh.y, (bfloat)nh.z, (bfloat)nh.w);
        }
    }
    const float inv_rms_h = metal::precise::rsqrt(block_sum<256>(ss_h, sm, lane, sg) / (float)p.H + p.eps);

    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 nh = *(device const float4*)(hr + i);
        float4 nw = *(device const float4*)(next_norm_w + i);
        float4 o = nh * inv_rms_h * nw;
        *(device bfloat4*)(nx + i) = bfloat4((bfloat)o.x, (bfloat)o.y, (bfloat)o.z, (bfloat)o.w);
    }
}

// ============================================================================
// 3. High-Occupancy TG=128 (4 SGs x 2 rows/SG = 8 rows/TG) B=1 BF16 GEMV
//    Doubles SIMD wave occupancy on N=4096..8192 with 0-ULP identical k-order!
//    Dispatch: grid = (ceil(N/8), 1, 1), tg = (128, 1, 1)
// ============================================================================
struct GemvB1R3Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit0: relu2
};

[[max_total_threads_per_threadgroup(128)]]
kernel void gemv_bf16_b1_r3(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]],
    device bfloat* Y           [[buffer(2)]],
    constant GemvB1R3Params& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    if (p.N == 0u) return;
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = r3_stripe_bijection(tgid, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 xr = *(device const ulong2*)(X + k);
        float4 x0 = float4(as_type<bfloat4>(xr.x));
        float4 x1 = float4(as_type<bfloat4>(xr.y));
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
        a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
    }
    float s0 = simd_sum(a0), s1 = simd_sum(a1);
    if ((p.flags & 1u) != 0u) {
        s0 = relu2_f32((float)(bfloat)s0);
        s1 = relu2_f32((float)(bfloat)s1);
    }
    if (lane == 0u) {
        Y[r0] = (bfloat)s0;
        if (rb + 1u < p.N) Y[r1] = (bfloat)s1;
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void gemv_bf16_to_f32_b1_r3(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]],
    device float* Y            [[buffer(2)]],
    constant GemvB1R3Params& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    if (p.N == 0u) return;
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = r3_stripe_bijection(tgid, num_tiles) * 8u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 xr = *(device const ulong2*)(X + k);
        float4 x0 = float4(as_type<bfloat4>(xr.x));
        float4 x1 = float4(as_type<bfloat4>(xr.y));
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
        a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
    }
    float s0 = simd_sum(a0), s1 = simd_sum(a1);
    if (lane == 0u) {
        Y[r0] = s0;
        if (rb + 1u < p.N) Y[r1] = s1;
    }
}

// ============================================================================
// 4. Fused 1-TG Router Top-K + Dynamic EP Balance (B=1)
//    Eliminates 1 serial 1-TG dispatch + 1 barrier per MoE layer (-63 each)!
//    Dispatch: grid = (1, 1, 1), tg = (256, 1, 1)
// ============================================================================
struct RouterTopkBalB1R3Params {
    uint32_t E;             // 256
    uint32_t top_k;         // 8
    uint32_t rank;          // 0 or 1
    float routed_scale;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void router_topk_balance_b1_r3(
    device const float* logits          [[buffer(0)]],
    device const float* router_bias     [[buffer(1)]],
    device const uint32_t* rep_map      [[buffer(2)]],
    device uint32_t* out_local_eid      [[buffer(3)]],
    device float* out_weights           [[buffer(4)]],
    device uint32_t* b1_compact_eid     [[buffer(5)]],
    device float* b1_compact_w          [[buffer(6)]],
    device uint32_t* b1_num_local       [[buffer(7)]],
    constant RouterTopkBalB1R3Params& p [[buffer(8)]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    threadgroup float sm_scores[256];
    threadgroup float sm_choice[256];
    threadgroup uint  sm_taken[256];

    if (tid < p.E) {
        float sc = sigmoid_f32(logits[tid]);
        sm_scores[tid] = sc;
        sm_choice[tid] = sc + router_bias[tid];
        sm_taken[tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint chosen_id[8];
        float chosen_sc[8];
        float wsum = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            float best_val = -1e38f;
            uint best_e = 0u;
            for (uint e = 0u; e < p.E; ++e) {
                if (sm_taken[e] == 0u && sm_choice[e] > best_val) {
                    best_val = sm_choice[e];
                    best_e = e;
                }
            }
            sm_taken[best_e] = 1u;
            chosen_id[k] = best_e;
            chosen_sc[k] = sm_scores[best_e];
            wsum += chosen_sc[k];
        }
        float inv_sum = (wsum > 0.0f) ? (p.routed_scale / wsum) : 0.0f;

        // Exact same 2-pass deterministic balance order as router_ep_balance_assign (ascending global g)!
        uint active_mask[8];
        for (uint i = 0u; i < 8u; ++i) active_mask[i] = 0u;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint g = chosen_id[k];
            active_mask[g >> 5] |= (1u << (g & 31u));
        }

        uint c0 = 0u, c1 = 0u;
        uint32_t my_slot[8];
        for (uint k = 0u; k < p.top_k; ++k) my_slot[k] = 0xFFFFFFFFu;

        // Pass 1: non-replicated
        for (uint g = 0u; g < p.E; ++g) {
            if (((active_mask[g >> 5] >> (g & 31u)) & 1u) == 0u) continue;
            uint packed = rep_map[g];
            uint s0 = packed & 0xFFFFu;
            uint s1 = packed >> 16;
            if (s0 != 0xFFFFu && s1 == 0xFFFFu) {
                c0++;
                if (p.rank == 0u) {
                    for (uint k = 0u; k < p.top_k; ++k) if (chosen_id[k] == g) my_slot[k] = s0;
                }
            } else if (s1 != 0xFFFFu && s0 == 0xFFFFu) {
                c1++;
                if (p.rank == 1u) {
                    for (uint k = 0u; k < p.top_k; ++k) if (chosen_id[k] == g) my_slot[k] = s1;
                }
            }
        }
        // Pass 2: replicated -> argmin(c0, c1) in ascending global g order
        for (uint g = 0u; g < p.E; ++g) {
            if (((active_mask[g >> 5] >> (g & 31u)) & 1u) == 0u) continue;
            uint packed = rep_map[g];
            uint s0 = packed & 0xFFFFu;
            uint s1 = packed >> 16;
            if (s0 != 0xFFFFu && s1 != 0xFFFFu) {
                if (c0 <= c1) {
                    c0++;
                    if (p.rank == 0u) {
                        for (uint k = 0u; k < p.top_k; ++k) if (chosen_id[k] == g) my_slot[k] = s0;
                    }
                } else {
                    c1++;
                    if (p.rank == 1u) {
                        for (uint k = 0u; k < p.top_k; ++k) if (chosen_id[k] == g) my_slot[k] = s1;
                    }
                }
            }
        }

        uint n_loc = 0u;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint s = my_slot[k];
            float w = (s != 0xFFFFFFFFu) ? (chosen_sc[k] * inv_sum) : 0.0f;
            out_local_eid[k] = s;
            out_weights[k] = w;
            if (s != 0xFFFFFFFFu) {
                b1_compact_eid[n_loc] = s;
                b1_compact_w[n_loc] = w;
                n_loc++;
            }
        }
        b1_num_local[0] = n_loc;
    }
}

// ============================================================================
// 5. Fused 1-TG Dynamic EP Balance + EP Bucket Builder (B = 2..64)
//    Eliminates 1 serial 1-TG dispatch + 1 barrier per MoE layer for c4/c8/c16/verify!
//    Dispatch: grid = (1, 1, 1), tg = (256, 1, 1)
// ============================================================================
struct RouterBalBktR3Params {
    uint32_t B;
    uint32_t E;
    uint32_t top_k;
    uint32_t rank;
    uint32_t n_local_experts;
    uint32_t up_grid_x;
    uint32_t dn_grid_x;
    uint32_t pad;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void router_balance_and_buckets_r3(
    device uint32_t* local_eid       [[buffer(0)]],
    device float* topk_w             [[buffer(1)]],
    device const uint32_t* rep_map   [[buffer(2)]],
    device uint32_t* offsets         [[buffer(3)]],
    device uint32_t* sorted_routes   [[buffer(4)]],
    device uint2* work_tiles         [[buffer(5)]],
    device uint32_t* indirect_up     [[buffer(6)]],
    device uint32_t* indirect_dn     [[buffer(7)]],
    constant RouterBalBktR3Params& p [[buffer(8)]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint active[256];
    threadgroup uint32_t my_slot[256];
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];

    if (tid < 256u) {
        atomic_store_explicit(&active[tid], 0u, memory_order_relaxed);
        my_slot[tid] = 0xFFFFFFFFu;
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_routes = p.B * p.top_k;
    for (uint r = tid; r < total_routes; r += 256u) {
        uint g = local_eid[r];
        if (g < p.E) atomic_store_explicit(&active[g], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint c0 = 0u, c1 = 0u;
        for (uint g = 0u; g < p.E; ++g) {
            if (atomic_load_explicit(&active[g], memory_order_relaxed) == 0u) continue;
            uint packed = rep_map[g];
            uint s0 = packed & 0xFFFFu;
            uint s1 = packed >> 16;
            if (s0 != 0xFFFFu && s1 == 0xFFFFu) {
                c0++;
                if (p.rank == 0u) my_slot[g] = s0;
            } else if (s1 != 0xFFFFu && s0 == 0xFFFFu) {
                c1++;
                if (p.rank == 1u) my_slot[g] = s1;
            }
        }
        for (uint g = 0u; g < p.E; ++g) {
            if (atomic_load_explicit(&active[g], memory_order_relaxed) == 0u) continue;
            uint packed = rep_map[g];
            uint s0 = packed & 0xFFFFu;
            uint s1 = packed >> 16;
            if (s0 != 0xFFFFu && s1 != 0xFFFFu) {
                if (c0 <= c1) {
                    c0++;
                    if (p.rank == 0u) my_slot[g] = s0;
                } else {
                    c1++;
                    if (p.rank == 1u) my_slot[g] = s1;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < total_routes; r += 256u) {
        uint g = local_eid[r];
        uint s = (g < p.E) ? my_slot[g] : 0xFFFFFFFFu;
        local_eid[r] = s;
        if (s == 0xFFFFFFFFu) topk_w[r] = 0.0f;
        else if (s < p.n_local_experts) atomic_fetch_add_explicit(&counts[s], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint sum = 0u, n_tiles = 0u;
        for (uint e = 0u; e < p.n_local_experts; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = sum;
            atomic_store_explicit(&cursors[e], sum, memory_order_relaxed);
            for (uint off = 0u; off < c; off += 64u) {
                work_tiles[n_tiles++] = uint2(e, sum + off);
            }
            sum += c;
        }
        offsets[p.n_local_experts] = sum;
        indirect_up[0] = p.up_grid_x; indirect_up[1] = n_tiles; indirect_up[2] = 1u;
        indirect_dn[0] = p.dn_grid_x; indirect_dn[1] = n_tiles; indirect_dn[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < total_routes; r += 256u) {
        uint s = local_eid[r];
        if (s < p.n_local_experts) {
            uint pos = atomic_fetch_add_explicit(&cursors[s], 1u, memory_order_relaxed);
            sorted_routes[pos] = r;
        }
    }
}

// ============================================================================
// 6. Hardware fast::exp2 GQA-8 Split-K FlashDecode (single-slot + tree)
//    Exports m * LN2 so flash_decode_d128_reduce works UNCHANGED!
//    Dispatch: grid = (HK, B, num_splits), tg = (256, 1, 1)
// ============================================================================
struct FlashDecR3Params {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t pos_offset;
    uint32_t kv_cap;
    uint32_t window_size;
    uint32_t is_local;
    uint32_t num_splits;
    float scale;
    uint32_t _pad;
    uint32_t is_tree;
    uint32_t _pad2;
    uint32_t tree_pos[16];
    uint32_t tree_anc_mask[16];
};

[[max_total_threads_per_threadgroup(256)]]
kernel void flash_decode_d128_gqa8_splitk_r3(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* k_cache  [[buffer(1)]],
    device const bfloat* v_cache  [[buffer(2)]],
    device float* partial_out     [[buffer(3)]],
    device float* partial_ml      [[buffer(4)]],
    constant FlashDecR3Params& p  [[buffer(5)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x;
    uint b  = tgid.y;
    uint sp = tgid.z;
    if (kh >= p.HK || b >= p.B || sp >= p.num_splits) return;
    uint qh = kh * 8u + sg;

    uint q_pos = (p.is_tree != 0u) ? p.tree_pos[b] : (p.pos_offset + b);
    uint kv_end = (p.is_tree != 0u) ? (p.pos_offset + b + 1u) : (q_pos + 1u);
    uint kv_start = (p.is_local != 0u && (q_pos + 1u) > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    if (p.is_tree != 0u && kv_start > p.pos_offset) kv_start = p.pos_offset;
    uint total_kv = kv_end - kv_start;

    uint chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
    uint s_begin = kv_start + sp * chunk;
    uint s_end = min(kv_end, s_begin + chunk);

    uint64_t ml_idx = (((uint64_t)b * p.HQ + qh) * p.num_splits + sp) * 2ull;
    uint64_t out_base = (((uint64_t)b * p.HQ + qh) * p.num_splits + sp) * 128ull;

    if (s_begin >= s_end) {
        if (lane == 0u) {
            partial_ml[ml_idx] = -1e38f;
            partial_ml[ml_idx + 1u] = 0.0f;
        }
        return;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    const float sc2 = p.scale * LOG2E;

    device const bfloat* qp = Q + ((uint64_t)b * p.HQ + qh) * 128ull;
    float4 qv = float4(*(device const bfloat4*)(qp + lane * 4u));

    float m = -1e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    uint64_t kh_base = (uint64_t)kh * (uint64_t)p.kv_cap * 128ull;
    uint anc_mask = (p.is_tree != 0u) ? p.tree_anc_mask[b] : 0u;

    threadgroup bfloat smK[8][128];
    threadgroup bfloat smV[8][128];
    threadgroup uint   sm_valid[8];

    for (uint base = s_begin; base < s_end; base += 8u) {
        uint pos = base + sg;
        uint valid = 0u;
        if (pos < s_end) {
            valid = 1u;
            if (p.is_tree != 0u && pos >= p.pos_offset) {
                uint j = pos - p.pos_offset;
                if (((anc_mask >> j) & 1u) == 0u) valid = 0u;
                else if (p.is_local != 0u && (p.tree_pos[j] + p.window_size) <= q_pos) valid = 0u;
            }
        }
        if (lane == 0u) sm_valid[sg] = valid;
        if (valid != 0u) {
            uint slot = (p.is_local != 0u) ? (pos % p.kv_cap) : pos;
            uint64_t off = kh_base + (uint64_t)slot * 128ull + lane * 4u;
            *(threadgroup bfloat4*)(&smK[sg][lane * 4u]) = *(device const bfloat4*)(k_cache + off);
            *(threadgroup bfloat4*)(&smV[sg][lane * 4u]) = *(device const bfloat4*)(v_cache + off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cnt = min(8u, s_end - base);
        for (uint t = 0u; t < cnt; ++t) {
            if (sm_valid[t] == 0u) continue;
            float4 kv = float4(*(threadgroup const bfloat4*)(&smK[t][lane * 4u]));
            float score = simd_sum(dot(qv, kv)) * sc2;
            float4 vv = float4(*(threadgroup const bfloat4*)(&smV[t][lane * 4u]));
            float m_new = max(m, score);
            float alpha = (m > -1e30f) ? fast::exp2(m - m_new) : 0.0f;
            float beta = fast::exp2(score - m_new);
            acc = acc * alpha + vv * beta;
            l = l * alpha + beta;
            m = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    *(device float4*)(partial_out + out_base + lane * 4u) = acc;
    if (lane == 0u) {
        partial_ml[ml_idx] = (m > -1e30f) ? (m * LN2) : -1e38f;
        partial_ml[ml_idx + 1u] = l;
    }
}

// ============================================================================
// 7. Elastic Contiguous Global KV Pool Multi-Slot Kernels (Wave 3)
//    - SWA (is_local=1): [num_slots, HK, swa_ring_cap, 128]
//    - Global (is_local=0): [HK, pool_tokens, 128] where slot starts at slot * sub_ctx!
//      (Supports c1 @ 128K [span=8], c4 @ 64K [span=4], c8 @ 32K [span=2], c16 @ 16K [span=1]
//       in HALF the Global KV memory: 8.0 GiB vs 16.0 GiB!)
//    - Also supports multi-slot batched prefill (PREFILL_BATCH / TokGuard) with up to 256 tokens
//      via device buffers slot_ids_buf / slot_pos_buf!
// ============================================================================
struct SlotAttnR3Params {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t kv_cap;      // swa_ring_cap if local, pool_tokens if global
    uint32_t sub_ctx;     // global sub-slot stride in tokens (e.g. 16384)
    uint32_t window_size;
    uint32_t is_local;
    uint32_t num_splits;
    float scale;
    float rope_theta;
    float eps;
    uint32_t pad;
    uint32_t slot_ids[16];
    uint32_t slot_pos[16];
};

kernel void qk_norm_rope_kv_write_slots_r3(
    device const bfloat* qkv      [[buffer(0)]],
    device const float* q_norm_w  [[buffer(1)]],
    device const float* k_norm_w  [[buffer(2)]],
    device bfloat* q_out          [[buffer(3)]],
    device bfloat* k_cache        [[buffer(4)]],
    device bfloat* v_cache        [[buffer(5)]],
    constant SlotAttnR3Params& p  [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint h_idx = tgid.x;
    uint b = tgid.y;
    if (b >= p.B || h_idx >= (p.HQ + p.HK)) return;

    uint qkv_stride = (p.HQ + 2u * p.HK) * 128u;
    device const bfloat* row = qkv + (uint64_t)b * (uint64_t)qkv_stride;

    uint i0 = lane * 2u;
    uint i1 = (lane + 32u) * 2u;
    bool is_q = (h_idx < p.HQ);
    device const bfloat* src = is_q
        ? (row + (uint64_t)h_idx * 128ull)
        : (row + (uint64_t)(p.HQ + (h_idx - p.HQ)) * 128ull);
    device const float* nw = is_q ? q_norm_w : k_norm_w;

    float a0 = (float)src[i0],     a1 = (float)src[i0 + 1u];
    float b0 = (float)src[i1],     b1 = (float)src[i1 + 1u];

    float ss = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
    float inv_rms = metal::precise::rsqrt(simd_sum(ss) * (1.0f / 128.0f) + p.eps);

    a0 = (float)(bfloat)(a0 * inv_rms * nw[i0]);
    a1 = (float)(bfloat)(a1 * inv_rms * nw[i0 + 1u]);
    b0 = (float)(bfloat)(b0 * inv_rms * nw[i1]);
    b1 = (float)(bfloat)(b1 * inv_rms * nw[i1 + 1u]);

    uint pos = p.slot_pos[b];
    if (p.is_local != 0u) {
        float ang0 = rope_angle_d128(pos, lane, p.rope_theta);
        float ang1 = rope_angle_d128(pos, lane + 32u, p.rope_theta);
        float c0 = metal::precise::cos(ang0), s0 = metal::precise::sin(ang0);
        float c1 = metal::precise::cos(ang1), s1 = metal::precise::sin(ang1);
        float ra0 = a0 * c0 - a1 * s0;
        float ra1 = a0 * s0 + a1 * c0;
        float rb0 = b0 * c1 - b1 * s1;
        float rb1 = b0 * s1 + b1 * c1;
        a0 = ra0; a1 = ra1; b0 = rb0; b1 = rb1;
    }

    if (is_q) {
        device bfloat* dst = q_out + ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)h_idx) * 128ull;
        dst[i0] = (bfloat)a0;     dst[i0 + 1u] = (bfloat)a1;
        dst[i1] = (bfloat)b0;     dst[i1 + 1u] = (bfloat)b1;
    } else {
        uint kh = h_idx - p.HQ;
        uint slot = p.slot_ids[b];
        uint64_t kv_off;
        if (p.is_local != 0u) {
            uint kv_pos = pos % p.kv_cap;
            uint64_t slot_stride = (uint64_t)p.HK * (uint64_t)p.kv_cap * 128ull;
            kv_off = (uint64_t)slot * slot_stride + ((uint64_t)kh * (uint64_t)p.kv_cap + (uint64_t)kv_pos) * 128ull;
        } else {
            uint64_t kv_pos = (uint64_t)slot * (uint64_t)p.sub_ctx + (uint64_t)pos;
            kv_off = ((uint64_t)kh * (uint64_t)p.kv_cap + kv_pos) * 128ull;
        }
        device bfloat* kdst = k_cache + kv_off;
        kdst[i0] = (bfloat)a0;     kdst[i0 + 1u] = (bfloat)a1;
        kdst[i1] = (bfloat)b0;     kdst[i1 + 1u] = (bfloat)b1;

        device const bfloat* vsrc = row + (uint64_t)(p.HQ + p.HK + kh) * 128ull;
        device bfloat* vdst = v_cache + kv_off;
        vdst[i0] = vsrc[i0];       vdst[i0 + 1u] = vsrc[i0 + 1u];
        vdst[i1] = vsrc[i1];       vdst[i1 + 1u] = vsrc[i1 + 1u];
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void flash_decode_d128_gqa8_slots_r3(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* k_cache  [[buffer(1)]],
    device const bfloat* v_cache  [[buffer(2)]],
    device float* partial_out     [[buffer(3)]],
    device float* partial_ml      [[buffer(4)]],
    constant SlotAttnR3Params& p  [[buffer(5)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x;
    uint b  = tgid.y;
    uint sp = tgid.z;
    if (kh >= p.HK || b >= p.B || sp >= p.num_splits) return;

    uint qh = kh * 8u + sg;
    uint q_pos = p.slot_pos[b];
    uint kv_end = q_pos + 1u;
    uint kv_start = (p.is_local != 0u && kv_end > p.window_size) ? (kv_end - p.window_size) : 0u;
    uint total_kv = kv_end - kv_start;

    uint chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
    uint s_begin = kv_start + sp * chunk;
    uint s_end = min(kv_end, s_begin + chunk);

    uint64_t ml_idx = (((uint64_t)b * p.HQ + qh) * p.num_splits + sp) * 2ull;
    uint64_t out_base = (((uint64_t)b * p.HQ + qh) * p.num_splits + sp) * 128ull;

    if (s_begin >= s_end) {
        if (lane == 0u) {
            partial_ml[ml_idx] = -1e38f;
            partial_ml[ml_idx + 1u] = 0.0f;
        }
        return;
    }

    device const bfloat* qp = Q + ((uint64_t)b * p.HQ + qh) * 128ull;
    float4 qv = float4(*(device const bfloat4*)(qp + lane * 4u));

    float m = -1e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    uint slot = p.slot_ids[b];
    uint64_t kh_base;
    if (p.is_local != 0u) {
        uint64_t slot_stride = (uint64_t)p.HK * (uint64_t)p.kv_cap * 128ull;
        kh_base = (uint64_t)slot * slot_stride + (uint64_t)kh * (uint64_t)p.kv_cap * 128ull;
    } else {
        kh_base = ((uint64_t)kh * (uint64_t)p.kv_cap + (uint64_t)slot * (uint64_t)p.sub_ctx) * 128ull;
    }

    threadgroup bfloat smK[8][128];
    threadgroup bfloat smV[8][128];

    for (uint base = s_begin; base < s_end; base += 8u) {
        uint pos = base + sg;
        if (pos < s_end) {
            uint kv_pos = (p.is_local != 0u) ? (pos % p.kv_cap) : pos;
            uint64_t off = kh_base + (uint64_t)kv_pos * 128ull + lane * 4u;
            *(threadgroup bfloat4*)(&smK[sg][lane * 4u]) = *(device const bfloat4*)(k_cache + off);
            *(threadgroup bfloat4*)(&smV[sg][lane * 4u]) = *(device const bfloat4*)(v_cache + off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cnt = min(8u, s_end - base);
        for (uint t = 0u; t < cnt; ++t) {
            float4 kv = float4(*(threadgroup const bfloat4*)(&smK[t][lane * 4u]));
            float score = simd_sum(dot(qv, kv)) * p.scale;
            float4 vv = float4(*(threadgroup const bfloat4*)(&smV[t][lane * 4u]));
            float m_new = max(m, score);
            float alpha = (m > -1e30f) ? metal::precise::exp(m - m_new) : 0.0f;
            float beta = metal::precise::exp(score - m_new);
            acc = acc * alpha + vv * beta;
            l = l * alpha + beta;
            m = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    *(device float4*)(partial_out + out_base + lane * 4u) = acc;
    if (lane == 0u) {
        partial_ml[ml_idx] = m;
        partial_ml[ml_idx + 1u] = l;
    }
}

kernel void flash_decode_d128_slots_r3(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* k_cache  [[buffer(1)]],
    device const bfloat* v_cache  [[buffer(2)]],
    device float* partial_out     [[buffer(3)]],
    device float* partial_ml      [[buffer(4)]],
    constant SlotAttnR3Params& p  [[buffer(5)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint b  = tgid.y;
    uint sp = tgid.z;
    if (qh >= p.HQ || b >= p.B || sp >= p.num_splits) return;

    uint q_pos = p.slot_pos[b];
    uint kv_end = q_pos + 1u;
    uint kv_start = (p.is_local != 0u && kv_end > p.window_size) ? (kv_end - p.window_size) : 0u;
    uint total_kv = kv_end - kv_start;
    uint chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
    uint s_begin = kv_start + sp * chunk;
    uint s_end = min(kv_end, s_begin + chunk);

    uint64_t ml_idx = (((uint64_t)b * p.HQ + qh) * p.num_splits + sp) * 2ull;
    uint64_t out_base = (((uint64_t)b * p.HQ + qh) * p.num_splits + sp) * 128ull;

    if (s_begin >= s_end) {
        if (sg == 0u && lane == 0u) { partial_ml[ml_idx] = -1e38f; partial_ml[ml_idx + 1u] = 0.0f; }
        return;
    }

    uint kh = qh / (p.HQ / p.HK);
    device const bfloat* qp = Q + ((uint64_t)b * p.HQ + qh) * 128ull;
    float4 qv = float4(*(device const bfloat4*)(qp + lane * 4u));
    float m = -1e38f, l = 0.0f;
    float4 acc = float4(0.0f);
    uint slot = p.slot_ids[b];
    uint64_t kh_base;
    if (p.is_local != 0u) {
        uint64_t slot_stride = (uint64_t)p.HK * (uint64_t)p.kv_cap * 128ull;
        kh_base = (uint64_t)slot * slot_stride + (uint64_t)kh * (uint64_t)p.kv_cap * 128ull;
    } else {
        kh_base = ((uint64_t)kh * (uint64_t)p.kv_cap + (uint64_t)slot * (uint64_t)p.sub_ctx) * 128ull;
    }

    for (uint pos = s_begin + sg; pos < s_end; pos += 4u) {
        uint kv_pos = (p.is_local != 0u) ? (pos % p.kv_cap) : pos;
        uint64_t off = kh_base + (uint64_t)kv_pos * 128ull + lane * 4u;
        float4 kv = float4(*(device const bfloat4*)(k_cache + off));
        float score = simd_sum(dot(qv, kv)) * p.scale;
        float4 vv = float4(*(device const bfloat4*)(v_cache + off));
        float m_new = max(m, score);
        float alpha = (m > -1e30f) ? metal::precise::exp(m - m_new) : 0.0f;
        float beta = metal::precise::exp(score - m_new);
        acc = acc * alpha + vv * beta;
        l = l * alpha + beta;
        m = m_new;
    }
    threadgroup float sm_m[4], sm_l[4];
    threadgroup float4 sm_acc[4][32];
    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_acc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float gl = 0.0f; float4 gacc = float4(0.0f);
        for (uint i = 0u; i < 4u; ++i) {
            if (sm_l[i] > 0.0f) {
                float w = metal::precise::exp(sm_m[i] - gm);
                gl += sm_l[i] * w; gacc += sm_acc[i][lane] * w;
            }
        }
        *(device float4*)(partial_out + out_base + lane * 4u) = gacc;
        if (lane == 0u) {
            partial_ml[ml_idx] = gm;
            partial_ml[ml_idx + 1u] = gl;
        }
    }
}

// ============================================================================
// 8. Move 37 Varlen Multi-Slot Batched Prefill Kernels (PREFILL_BATCH / TokGuard)
//    Packs N_req concurrent cold/warm prompts (up to B <= 1024 total tokens) into
//    ONE 64-layer target pass (4x-12x faster c4/c8/c16 TTFT, 0-ULP bit-exact!).
// ============================================================================
struct VarlenAttnR3Params {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t kv_cap;      // swa_ring_cap if local, pool_tokens if global
    uint32_t sub_ctx;     // global sub-slot stride in tokens
    uint32_t window_size;
    uint32_t is_local;
    float scale;
    float rope_theta;
    float eps;
    uint32_t pad0, pad1;
};

// Dispatch: grid = (HQ + HK, B, 1), tg = (32, 1, 1)
kernel void qk_norm_rope_kv_write_varlen_r3(
    device const bfloat* qkv      [[buffer(0)]],
    device const float* q_norm_w  [[buffer(1)]],
    device const float* k_norm_w  [[buffer(2)]],
    device bfloat* q_out          [[buffer(3)]],
    device bfloat* k_cache        [[buffer(4)]],
    device bfloat* v_cache        [[buffer(5)]],
    device const uint32_t* r_slot [[buffer(6)]],
    device const uint32_t* r_pos  [[buffer(7)]],
    constant VarlenAttnR3Params& p [[buffer(8)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint h_idx = tgid.x;
    uint b = tgid.y;
    if (b >= p.B || h_idx >= (p.HQ + p.HK)) return;

    uint qkv_stride = (p.HQ + 2u * p.HK) * 128u;
    device const bfloat* row = qkv + (uint64_t)b * (uint64_t)qkv_stride;
    uint i0 = lane * 2u, i1 = (lane + 32u) * 2u;
    bool is_q = (h_idx < p.HQ);
    device const bfloat* src = is_q
        ? (row + (uint64_t)h_idx * 128ull)
        : (row + (uint64_t)(p.HQ + (h_idx - p.HQ)) * 128ull);
    device const float* nw = is_q ? q_norm_w : k_norm_w;

    float a0 = (float)src[i0], a1 = (float)src[i0 + 1u];
    float b0 = (float)src[i1], b1 = (float)src[i1 + 1u];
    float ss = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
    float inv_rms = metal::precise::rsqrt(simd_sum(ss) * (1.0f / 128.0f) + p.eps);

    a0 = (float)(bfloat)(a0 * inv_rms * nw[i0]);
    a1 = (float)(bfloat)(a1 * inv_rms * nw[i0 + 1u]);
    b0 = (float)(bfloat)(b0 * inv_rms * nw[i1]);
    b1 = (float)(bfloat)(b1 * inv_rms * nw[i1 + 1u]);

    uint pos = r_pos[b];
    if (p.is_local != 0u) {
        float ang0 = rope_angle_d128(pos, lane, p.rope_theta);
        float ang1 = rope_angle_d128(pos, lane + 32u, p.rope_theta);
        float c0 = metal::precise::cos(ang0), s0 = metal::precise::sin(ang0);
        float c1 = metal::precise::cos(ang1), s1 = metal::precise::sin(ang1);
        float ra0 = a0 * c0 - a1 * s0, ra1 = a0 * s0 + a1 * c0;
        float rb0 = b0 * c1 - b1 * s1, rb1 = b0 * s1 + b1 * c1;
        a0 = ra0; a1 = ra1; b0 = rb0; b1 = rb1;
    }

    if (is_q) {
        device bfloat* dst = q_out + ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)h_idx) * 128ull;
        dst[i0] = (bfloat)a0; dst[i0 + 1u] = (bfloat)a1;
        dst[i1] = (bfloat)b0; dst[i1 + 1u] = (bfloat)b1;
    } else {
        uint kh = h_idx - p.HQ;
        uint slot = r_slot[b];
        uint64_t kv_off;
        if (p.is_local != 0u) {
            uint kv_pos = pos % p.kv_cap;
            uint64_t slot_stride = (uint64_t)p.HK * (uint64_t)p.kv_cap * 128ull;
            kv_off = (uint64_t)slot * slot_stride + ((uint64_t)kh * (uint64_t)p.kv_cap + (uint64_t)kv_pos) * 128ull;
        } else {
            uint64_t kv_pos = (uint64_t)slot * (uint64_t)p.sub_ctx + (uint64_t)pos;
            kv_off = ((uint64_t)kh * (uint64_t)p.kv_cap + kv_pos) * 128ull;
        }
        device bfloat* kdst = k_cache + kv_off;
        kdst[i0] = (bfloat)a0; kdst[i0 + 1u] = (bfloat)a1;
        kdst[i1] = (bfloat)b0; kdst[i1 + 1u] = (bfloat)b1;

        device const bfloat* vsrc = row + (uint64_t)(p.HQ + p.HK + kh) * 128ull;
        device bfloat* vdst = v_cache + kv_off;
        vdst[i0] = vsrc[i0]; vdst[i0 + 1u] = vsrc[i0 + 1u];
        vdst[i1] = vsrc[i1]; vdst[i1 + 1u] = vsrc[i1 + 1u];
    }
}

// Dispatch: grid = (HK, B, 1), tg = (256, 1, 1) [8 SGs = 8 Q heads share K,V in TG SRAM!]
[[max_total_threads_per_threadgroup(256)]]
kernel void flash_prefill_varlen_gqa8_r3(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* k_cache  [[buffer(1)]],
    device const bfloat* v_cache  [[buffer(2)]],
    device bfloat* attn_out       [[buffer(3)]],
    device const uint32_t* r_slot [[buffer(4)]],
    device const uint32_t* r_pos  [[buffer(5)]],
    constant VarlenAttnR3Params& p [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x;
    uint b  = tgid.y;
    if (kh >= p.HK || b >= p.B) return;
    uint qh = kh * 8u + sg;

    uint q_pos = r_pos[b];
    uint kv_end = q_pos + 1u;
    uint kv_start = (p.is_local != 0u && kv_end > p.window_size) ? (kv_end - p.window_size) : 0u;
    uint slot = r_slot[b];

    uint64_t kh_base;
    if (p.is_local != 0u) {
        uint64_t slot_stride = (uint64_t)p.HK * (uint64_t)p.kv_cap * 128ull;
        kh_base = (uint64_t)slot * slot_stride + (uint64_t)kh * (uint64_t)p.kv_cap * 128ull;
    } else {
        kh_base = ((uint64_t)kh * (uint64_t)p.kv_cap + (uint64_t)slot * (uint64_t)p.sub_ctx) * 128ull;
    }

    device const bfloat* qp = Q + ((uint64_t)b * p.HQ + qh) * 128ull;
    float4 qv = float4(*(device const bfloat4*)(qp + lane * 4u));
    float m = -1e38f, l = 0.0f;
    float4 acc = float4(0.0f);

    threadgroup bfloat smK[8][128];
    threadgroup bfloat smV[8][128];

    for (uint base = kv_start; base < kv_end; base += 8u) {
        uint pos = base + sg;
        if (pos < kv_end) {
            uint kv_pos = (p.is_local != 0u) ? (pos % p.kv_cap) : pos;
            uint64_t off = kh_base + (uint64_t)kv_pos * 128ull + lane * 4u;
            *(threadgroup bfloat4*)(&smK[sg][lane * 4u]) = *(device const bfloat4*)(k_cache + off);
            *(threadgroup bfloat4*)(&smV[sg][lane * 4u]) = *(device const bfloat4*)(v_cache + off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cnt = min(8u, kv_end - base);
        for (uint t = 0u; t < cnt; ++t) {
            float4 kv = float4(*(threadgroup const bfloat4*)(&smK[t][lane * 4u]));
            float score = simd_sum(dot(qv, kv)) * p.scale;
            float4 vv = float4(*(threadgroup const bfloat4*)(&smV[t][lane * 4u]));
            float m_new = max(m, score);
            float alpha = (m > -1e30f) ? metal::precise::exp(m - m_new) : 0.0f;
            float beta = metal::precise::exp(score - m_new);
            acc = acc * alpha + vv * beta;
            l = l * alpha + beta;
            m = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float4 res = (l > 0.0f) ? (acc * (1.0f / l)) : float4(0.0f);
    device bfloat* dst = attn_out + ((uint64_t)b * p.HQ + qh) * 128ull + lane * 4u;
    *(device bfloat4*)dst = bfloat4((bfloat)res.x, (bfloat)res.y, (bfloat)res.z, (bfloat)res.w);
}

// Gather N_req tail rows from src[tail_idx[r], H] into dst[r, H] for batched LM head!
// Dispatch: grid = (N_req, 1, 1), tg = (256, 1, 1)
struct GatherRowsR3Params {
    uint32_t N_req;
    uint32_t H;
    uint32_t tail_idx[16];
};

[[max_total_threads_per_threadgroup(256)]]
kernel void gather_rows_bf16_r3(
    device const bfloat* src      [[buffer(0)]],
    device bfloat* dst            [[buffer(1)]],
    constant GatherRowsR3Params& p [[buffer(2)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.N_req) return;
    const uint64_t src_row = (uint64_t)p.tail_idx[tgid] * (uint64_t)p.H;
    const uint64_t dst_row = (uint64_t)tgid * (uint64_t)p.H;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        *(device bfloat4*)(dst + dst_row + i) = *(device const bfloat4*)(src + src_row + i);
    }
}

// ============================================================================
// 9. Lazy 16K-Paged Global KV Pool Kernels (up to 1,048,576 native BF16 tokens!)
//    Each physical page is one 512 MiB unified MTLBuffer laid out as:
//      [num_global_layers, 2 (K,V), HK, page_tokens, 128] BF16
//    where page_tokens = 16,384 (power of 2, multiple of 64) in production!
//    - Within every 16K page, each KV head's [16384, 128] BF16 slice is 100%
//      contiguous -> Direct-KV 8-SG NAX FlashPrefill v4 runs at full speed!
//    - Zero fragmentation across 16 concurrent slots; lazy on-demand growth
//      from 8.0 GiB (16 warm pages = 262K) up to 32.0 GiB (64 pages = 1M)!
// ============================================================================
struct GlobalKvPagePtrR3 {
    device bfloat* base;
};

struct QkNormKvPagedR3Params {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t pos_offset;
    uint32_t page_tokens;
    uint32_t page_shift;
    uint32_t global_layer_idx;
    float eps;
    uint32_t is_tree;
    uint32_t q_hm_layout; // 0 = [B, HQ, 128]; 1 = [HQ, B, 128]
};

// Dispatch: grid = (HQ + HK, B, 1), tg = (32, 1, 1)
kernel void qk_norm_kv_write_global_paged_r3(
    device const bfloat* qkv               [[buffer(0)]],
    device const float* q_norm_w           [[buffer(1)]],
    device const float* k_norm_w           [[buffer(2)]],
    device bfloat* q_out                   [[buffer(3)]],
    device const GlobalKvPagePtrR3* ptab   [[buffer(4)]], // [MAX_PAGES_PER_SLOT] for active slot
    constant QkNormKvPagedR3Params& p      [[buffer(5)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    uint h_idx = tgid.x;
    uint b = tgid.y;
    if (b >= p.B || h_idx >= (p.HQ + p.HK)) return;

    uint qkv_stride = (p.HQ + 2u * p.HK) * 128u;
    device const bfloat* row = qkv + (uint64_t)b * (uint64_t)qkv_stride;

    uint i0 = lane * 2u;
    uint i1 = (lane + 32u) * 2u;
    bool is_q = (h_idx < p.HQ);
    device const bfloat* src = is_q
        ? (row + (uint64_t)h_idx * 128ull)
        : (row + (uint64_t)(p.HQ + (h_idx - p.HQ)) * 128ull);
    device const float* nw = is_q ? q_norm_w : k_norm_w;

    float a0 = (float)src[i0],     a1 = (float)src[i0 + 1u];
    float b0 = (float)src[i1],     b1 = (float)src[i1 + 1u];

    float ss = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
    float inv_rms = metal::precise::rsqrt(simd_sum(ss) * (1.0f / 128.0f) + p.eps);

    bfloat oa0 = (bfloat)(a0 * inv_rms * nw[i0]);
    bfloat oa1 = (bfloat)(a1 * inv_rms * nw[i0 + 1u]);
    bfloat ob0 = (bfloat)(b0 * inv_rms * nw[i1]);
    bfloat ob1 = (bfloat)(b1 * inv_rms * nw[i1 + 1u]);

    if (is_q) {
        device bfloat* dst = (p.q_hm_layout != 0u)
            ? (q_out + ((uint64_t)h_idx * (uint64_t)p.B + (uint64_t)b) * 128ull)
            : (q_out + ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)h_idx) * 128ull);
        dst[i0] = oa0;     dst[i0 + 1u] = oa1;
        dst[i1] = ob0;     dst[i1 + 1u] = ob1;
    } else {
        uint kh = h_idx - p.HQ;
        uint slot_pos = p.pos_offset + b;
        uint pg = slot_pos >> p.page_shift;
        uint off_in_pg = slot_pos & (p.page_tokens - 1u);
        uint64_t g_layer_elems = (uint64_t)p.HK * (uint64_t)p.page_tokens * 128ull;
        uint64_t head_tok_off = ((uint64_t)kh * (uint64_t)p.page_tokens + (uint64_t)off_in_pg) * 128ull;
        device bfloat* pg_base = ptab[pg].base;
        device bfloat* kdst = pg_base + (uint64_t)(2u * p.global_layer_idx) * g_layer_elems + head_tok_off;
        device bfloat* vdst = kdst + g_layer_elems;

        kdst[i0] = oa0;     kdst[i0 + 1u] = oa1;
        kdst[i1] = ob0;     kdst[i1 + 1u] = ob1;

        device const bfloat* vsrc = row + (uint64_t)(p.HQ + p.HK + kh) * 128ull;
        vdst[i0] = vsrc[i0];       vdst[i0 + 1u] = vsrc[i0 + 1u];
        vdst[i1] = vsrc[i1];       vdst[i1 + 1u] = vsrc[i1 + 1u];
    }
}

struct FlashPrefillV4PagedR3Params {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t pos_offset;
    uint32_t page_tokens; // power-of-2, multiple of 64 (16384 in serve)
    uint32_t page_shift;
    uint32_t global_layer_idx;
    float scale;
};

// Direct-KV 8-SG NAX FlashPrefill v4 over 16K-Paged Global KV (zero copy, nested page loop!)
// Dispatch: grid = (HQ, ceil(B / 64), 1), tg = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void flash_prefill_gqa_d128_v4_paged_r3(
    device bfloat* q_hm                      [[buffer(0)]], // [HQ, B, 128]
    device const GlobalKvPagePtrR3* ptab     [[buffer(1)]], // [MAX_PAGES_PER_SLOT]
    device bfloat* attn_out                  [[buffer(2)]], // [B, HQ * 128]
    constant FlashPrefillV4PagedR3Params& p  [[buffer(3)]],
    uint2 tgid                               [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_index_in_threadgroup]],
    uint sg                                  [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint qb0 = tgid.y * 64u;
    if (h >= p.HQ || qb0 >= p.B) return;
    const uint q_cnt = min(64u, p.B - qb0);
    const uint kvh = h / (p.HQ / p.HK);

    const uint q_pos_min = p.pos_offset + qb0;
    const uint kv_span = q_pos_min + q_cnt;
    const uint num_pages = (kv_span + p.page_tokens - 1u) >> p.page_shift;

    threadgroup float  smS[64][64];
    threadgroup bfloat* smP_base = (threadgroup bfloat*)(&smS[0][0]);
    threadgroup float  sm_m[64];
    threadgroup float  sm_l[64];
    threadgroup float  sm_alpha[64];
    threadgroup uint   sm_any_rescale;

    if (tid < 64u) {
        sm_m[tid] = -1e38f;
        sm_l[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float LOG2E = 1.4426950408889634f;
    const float sc2 = p.scale * LOG2E;

    device bfloat* q_base = q_hm + (uint64_t)h * (uint64_t)p.B * 128ull;
    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(128, (int32_t)p.B));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smP_base, extents<int32_t, 64, 64>());

    constexpr auto descQK = matmul2d_descriptor(64, 64, 128, false, true, false);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto tV_proto = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(ptab[0].base, dextents<int32_t, 2>(128, (int32_t)p.page_tokens));
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV_proto.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    const uint64_t g_layer_elems = (uint64_t)p.HK * (uint64_t)p.page_tokens * 128ull;
    const uint64_t k_head_off = (uint64_t)(2u * p.global_layer_idx) * g_layer_elems
                              + (uint64_t)kvh * (uint64_t)p.page_tokens * 128ull;
    const uint64_t v_head_off = k_head_off + g_layer_elems;

    for (uint pg = 0u; pg < num_pages; ++pg) {
        const uint pg_start_pos = pg << p.page_shift;
        const uint pg_valid_rows = min(p.page_tokens, kv_span - pg_start_pos);
        device bfloat* pg_base = ptab[pg].base;
        device bfloat* k_base = pg_base + k_head_off;
        device bfloat* v_base = pg_base + v_head_off;

        auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(128, (int32_t)pg_valid_rows));
        auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(128, (int32_t)pg_valid_rows));

        for (uint off_in_pg = 0u; off_in_pg < pg_valid_rows; off_in_pg += 64u) {
            const uint k_base_pos = pg_start_pos + off_in_pg;
            const uint k_cnt = min(64u, pg_valid_rows - off_in_pg);
            const bool full_interior = (k_cnt == 64u) && (k_base_pos + 63u <= q_pos_min);
            const bool not_first = (k_base_pos > 0u);

            auto mK = tK.slice(0, (int32_t)off_in_pg);
            auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
            opQK.run(mQ, mK, cS);
            if (not_first) threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
                if (cS.is_valid_element(i)) {
                    auto idx = cS.get_multidimensional_index(i);
                    smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * sc2;
                }
            }
            if (tid == 0u) sm_any_rescale = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bfloat rp0[8], rp1[8];
            uint local_changed = 0u;
            if (full_interior) {
                #pragma clang loop unroll(full)
                for (uint ri = 0u; ri < 8u; ++ri) {
                    const uint rr = sg + ri * 8u;
                    const float s0 = smS[rr][lane];
                    const float s1 = smS[rr][lane + 32u];
                    const float row_max = simd_max(max(s0, s1));
                    const float m_old = sm_m[rr];
                    const float m_new = max(m_old, row_max);
                    const float alpha = (m_old <= -1e30f) ? 0.0f : ((m_new == m_old) ? 1.0f : exp2(m_old - m_new));
                    if (alpha != 1.0f) local_changed = 1u;
                    const float p0 = exp2(s0 - m_new);
                    const float p1 = exp2(s1 - m_new);
                    const float p_sum = simd_sum(p0 + p1);
                    rp0[ri] = (bfloat)p0;
                    rp1[ri] = (bfloat)p1;
                    if (lane == 0u) {
                        sm_alpha[rr] = alpha;
                        sm_l[rr] = sm_l[rr] * alpha + p_sum;
                        sm_m[rr] = m_new;
                    }
                }
            } else {
                local_changed = 1u;
                const uint c0 = lane, c1 = lane + 32u;
                const uint kp0 = k_base_pos + c0;
                const uint kp1 = k_base_pos + c1;
                #pragma clang loop unroll(full)
                for (uint ri = 0u; ri < 8u; ++ri) {
                    const uint rr = sg + ri * 8u;
                    const uint qpos = p.pos_offset + qb0 + rr;
                    const bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (kp0 <= qpos);
                    const bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (kp1 <= qpos);
                    const float s0 = v0 ? smS[rr][c0] : -1e38f;
                    const float s1 = v1 ? smS[rr][c1] : -1e38f;
                    const float row_max = simd_max(max(s0, s1));
                    const float m_old = sm_m[rr];
                    const float m_new = max(m_old, row_max);
                    const float alpha = (m_old > -1e30f && m_new > -1e30f) ? exp2(m_old - m_new) : 0.0f;
                    const float p0 = (v0 && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                    const float p1 = (v1 && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                    const float p_sum = simd_sum(p0 + p1);
                    rp0[ri] = (bfloat)p0;
                    rp1[ri] = (bfloat)p1;
                    if (lane == 0u) {
                        sm_alpha[rr] = alpha;
                        sm_l[rr] = sm_l[rr] * alpha + p_sum;
                        sm_m[rr] = m_new;
                    }
                }
            }
            if (lane == 0u && local_changed) sm_any_rescale = 1u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint ri = 0u; ri < 8u; ++ri) {
                const uint rr = sg + ri * 8u;
                smP_base[rr * 64u + lane]       = rp0[ri];
                smP_base[rr * 64u + lane + 32u] = rp1[ri];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (not_first && sm_any_rescale != 0u) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                    if (cO.is_valid_element(i)) {
                        auto idx = cO.get_multidimensional_index(i);
                        cO[i] *= sm_alpha[(uint)idx[1]];
                    }
                }
            }
            auto mV = tV.slice(0, (int32_t)off_in_pg);
            opPV.run(tP, mV, cO);
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            const uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                const float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                attn_out[((uint64_t)(qb0 + rr) * p.HQ + h) * 128ull + col] = (bfloat)(cO[i] * inv_l);
            }
        }
    }
}

struct FlashDecPagedR3Params {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t pos_offset;
    uint32_t page_tokens;
    uint32_t page_shift;
    uint32_t global_layer_idx;
    uint32_t num_splits;
    float scale;
    uint32_t is_tree;
    uint32_t tree_pos[16];
    uint32_t tree_anc_mask[16];
};

// Single-slot + Tree GQA-8 Split-K FlashDecode over 16K-Paged Global KV
// Dispatch: grid = (HK, B, num_splits), tg = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void flash_decode_d128_gqa8_splitk_paged_r3(
    device const bfloat* Q                [[buffer(0)]],
    device const GlobalKvPagePtrR3* ptab  [[buffer(1)]],
    device float* partial_out             [[buffer(2)]],
    device float* partial_ml              [[buffer(3)]],
    constant FlashDecPagedR3Params& p     [[buffer(4)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x;
    uint b  = tgid.y;
    uint sp = tgid.z;
    if (kh >= p.HK || b >= p.B || sp >= p.num_splits) return;
    uint qh = kh * 8u + sg;

    uint kv_end = p.pos_offset + b + 1u;
    uint chunk = (kv_end + p.num_splits - 1u) / p.num_splits;
    uint s_begin = sp * chunk;
    uint s_end = min(kv_end, s_begin + chunk);

    uint64_t ml_idx = (((uint64_t)b * p.HQ + qh) * p.num_splits + sp) * 2ull;
    uint64_t out_base = (((uint64_t)b * p.HQ + qh) * p.num_splits + sp) * 128ull;

    if (s_begin >= s_end) {
        if (lane == 0u) {
            partial_ml[ml_idx] = -1e38f;
            partial_ml[ml_idx + 1u] = 0.0f;
        }
        return;
    }

    device const bfloat* qp = Q + ((uint64_t)b * p.HQ + qh) * 128ull;
    float4 qv = float4(*(device const bfloat4*)(qp + lane * 4u));

    float m = -1e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    const uint64_t g_layer_elems = (uint64_t)p.HK * (uint64_t)p.page_tokens * 128ull;
    const uint64_t k_head_off = (uint64_t)(2u * p.global_layer_idx) * g_layer_elems
                              + (uint64_t)kh * (uint64_t)p.page_tokens * 128ull;
    const uint64_t v_head_off = k_head_off + g_layer_elems;
    const uint page_mask = p.page_tokens - 1u;
    const uint anc_mask = (p.is_tree != 0u) ? p.tree_anc_mask[b] : 0u;

    threadgroup bfloat smK[8][128];
    threadgroup bfloat smV[8][128];
    threadgroup uint   sm_valid[8];

    for (uint base = s_begin; base < s_end; base += 8u) {
        uint pos = base + sg;
        uint valid = 0u;
        if (pos < s_end) {
            valid = 1u;
            if (p.is_tree != 0u && pos >= p.pos_offset) {
                uint j = pos - p.pos_offset;
                if (((anc_mask >> j) & 1u) == 0u) valid = 0u;
            }
        }
        if (lane == 0u) sm_valid[sg] = valid;
        if (valid != 0u) {
            uint pg = pos >> p.page_shift;
            uint off_in_pg = pos & page_mask;
            device const bfloat* pg_base = ptab[pg].base;
            uint64_t off = (uint64_t)off_in_pg * 128ull + lane * 4u;
            *(threadgroup bfloat4*)(&smK[sg][lane * 4u]) = *(device const bfloat4*)(pg_base + k_head_off + off);
            *(threadgroup bfloat4*)(&smV[sg][lane * 4u]) = *(device const bfloat4*)(pg_base + v_head_off + off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cnt = min(8u, s_end - base);
        for (uint t = 0u; t < cnt; ++t) {
            if (sm_valid[t] == 0u) continue;
            float4 kv = float4(*(threadgroup const bfloat4*)(&smK[t][lane * 4u]));
            float score = simd_sum(dot(qv, kv)) * p.scale;
            float4 vv = float4(*(threadgroup const bfloat4*)(&smV[t][lane * 4u]));
            float m_new = max(m, score);
            float alpha = (m > -1e30f) ? metal::precise::exp(m - m_new) : 0.0f;
            float beta = metal::precise::exp(score - m_new);
            acc = acc * alpha + vv * beta;
            l = l * alpha + beta;
            m = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    *(device float4*)(partial_out + out_base + lane * 4u) = acc;
    if (lane == 0u) {
        partial_ml[ml_idx] = m;
        partial_ml[ml_idx + 1u] = l;
    }
}

// Single-slot + Tree Fallback Split-K FlashDecode over 16K-Paged Global KV (when HQ != 8 * HK)
// Dispatch: grid = (HQ, B, num_splits), tg = (128, 1, 1)
kernel void flash_decode_d128_splitk_paged_r3(
    device const bfloat* Q                [[buffer(0)]],
    device const GlobalKvPagePtrR3* ptab  [[buffer(1)]],
    device float* partial_out             [[buffer(2)]],
    device float* partial_ml              [[buffer(3)]],
    constant FlashDecPagedR3Params& p     [[buffer(4)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint b  = tgid.y;
    uint sp = tgid.z;
    if (qh >= p.HQ || b >= p.B || sp >= p.num_splits) return;

    uint kv_end = p.pos_offset + b + 1u;
    uint chunk = (kv_end + p.num_splits - 1u) / p.num_splits;
    uint s_begin = sp * chunk;
    uint s_end = min(kv_end, s_begin + chunk);

    uint64_t ml_idx = (((uint64_t)b * p.HQ + qh) * p.num_splits + sp) * 2ull;
    uint64_t out_base = (((uint64_t)b * p.HQ + qh) * p.num_splits + sp) * 128ull;

    if (s_begin >= s_end) {
        if (sg == 0u && lane == 0u) {
            partial_ml[ml_idx] = -1e38f;
            partial_ml[ml_idx + 1u] = 0.0f;
        }
        return;
    }

    uint kh = qh / (p.HQ / p.HK);
    device const bfloat* qp = Q + ((uint64_t)b * p.HQ + qh) * 128ull;
    float4 qv = float4(*(device const bfloat4*)(qp + lane * 4u));

    float m = -1e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    const uint64_t g_layer_elems = (uint64_t)p.HK * (uint64_t)p.page_tokens * 128ull;
    const uint64_t k_head_off = (uint64_t)(2u * p.global_layer_idx) * g_layer_elems
                              + (uint64_t)kh * (uint64_t)p.page_tokens * 128ull;
    const uint64_t v_head_off = k_head_off + g_layer_elems;
    const uint page_mask = p.page_tokens - 1u;
    const uint anc_mask = (p.is_tree != 0u) ? p.tree_anc_mask[b] : 0u;

    for (uint pos = s_begin + sg; pos < s_end; pos += 4u) {
        if (p.is_tree != 0u && pos >= p.pos_offset) {
            uint j = pos - p.pos_offset;
            if (((anc_mask >> j) & 1u) == 0u) continue;
        }
        uint pg = pos >> p.page_shift;
        uint off_in_pg = pos & page_mask;
        device const bfloat* pg_base = ptab[pg].base;
        uint64_t off = (uint64_t)off_in_pg * 128ull + lane * 4u;
        float4 kv = float4(*(device const bfloat4*)(pg_base + k_head_off + off));
        float score = simd_sum(dot(qv, kv)) * p.scale;

        float4 vv = float4(*(device const bfloat4*)(pg_base + v_head_off + off));
        float m_new = max(m, score);
        float alpha = (m > -1e30f) ? metal::precise::exp(m - m_new) : 0.0f;
        float beta = metal::precise::exp(score - m_new);
        acc = acc * alpha + vv * beta;
        l = l * alpha + beta;
        m = m_new;
    }

    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float4 sm_acc[4][32];
    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_acc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float gl = 0.0f;
        float4 gacc = float4(0.0f);
        for (uint i = 0u; i < 4u; ++i) {
            if (sm_l[i] > 0.0f) {
                float w = metal::precise::exp(sm_m[i] - gm);
                gl += sm_l[i] * w;
                gacc += sm_acc[i][lane] * w;
            }
        }
        *(device float4*)(partial_out + out_base + lane * 4u) = gacc;
        if (lane == 0u) {
            partial_ml[ml_idx] = gm;
            partial_ml[ml_idx + 1u] = gl;
        }
    }
}

struct SlotAttnPagedR3Params {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t page_tokens;
    uint32_t page_shift;
    uint32_t max_pages_per_slot;
    uint32_t global_layer_idx;
    uint32_t num_splits;
    float scale;
    float eps;
    uint32_t pad0, pad1;
    uint32_t slot_ids[16];
    uint32_t slot_pos[16];
};

// Multi-Slot Continuous Batching Global NoPE QK-Norm + Paged KV Write
// Dispatch: grid = (HQ + HK, B, 1), tg = (32, 1, 1)
kernel void qk_norm_kv_write_slots_paged_r3(
    device const bfloat* qkv               [[buffer(0)]],
    device const float* q_norm_w           [[buffer(1)]],
    device const float* k_norm_w           [[buffer(2)]],
    device bfloat* q_out                   [[buffer(3)]],
    device const GlobalKvPagePtrR3* ptab   [[buffer(4)]], // [num_slots * max_pages_per_slot]
    constant SlotAttnPagedR3Params& p      [[buffer(5)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    uint h_idx = tgid.x;
    uint b = tgid.y;
    if (b >= p.B || h_idx >= (p.HQ + p.HK)) return;

    uint qkv_stride = (p.HQ + 2u * p.HK) * 128u;
    device const bfloat* row = qkv + (uint64_t)b * (uint64_t)qkv_stride;
    uint i0 = lane * 2u, i1 = (lane + 32u) * 2u;
    bool is_q = (h_idx < p.HQ);
    device const bfloat* src = is_q
        ? (row + (uint64_t)h_idx * 128ull)
        : (row + (uint64_t)(p.HQ + (h_idx - p.HQ)) * 128ull);
    device const float* nw = is_q ? q_norm_w : k_norm_w;

    float a0 = (float)src[i0],     a1 = (float)src[i0 + 1u];
    float b0 = (float)src[i1],     b1 = (float)src[i1 + 1u];
    float ss = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
    float inv_rms = metal::precise::rsqrt(simd_sum(ss) * (1.0f / 128.0f) + p.eps);

    bfloat oa0 = (bfloat)(a0 * inv_rms * nw[i0]);
    bfloat oa1 = (bfloat)(a1 * inv_rms * nw[i0 + 1u]);
    bfloat ob0 = (bfloat)(b0 * inv_rms * nw[i1]);
    bfloat ob1 = (bfloat)(b1 * inv_rms * nw[i1 + 1u]);

    if (is_q) {
        device bfloat* dst = q_out + ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)h_idx) * 128ull;
        dst[i0] = oa0; dst[i0 + 1u] = oa1;
        dst[i1] = ob0; dst[i1 + 1u] = ob1;
    } else {
        uint kh = h_idx - p.HQ;
        uint slot = p.slot_ids[b];
        uint pos = p.slot_pos[b];
        uint pg = pos >> p.page_shift;
        uint off_in_pg = pos & (p.page_tokens - 1u);
        uint64_t g_layer_elems = (uint64_t)p.HK * (uint64_t)p.page_tokens * 128ull;
        uint64_t head_tok_off = ((uint64_t)kh * (uint64_t)p.page_tokens + (uint64_t)off_in_pg) * 128ull;
        device bfloat* pg_base = ptab[(uint64_t)slot * p.max_pages_per_slot + pg].base;
        device bfloat* kdst = pg_base + (uint64_t)(2u * p.global_layer_idx) * g_layer_elems + head_tok_off;
        device bfloat* vdst = kdst + g_layer_elems;

        kdst[i0] = oa0; kdst[i0 + 1u] = oa1;
        kdst[i1] = ob0; kdst[i1 + 1u] = ob1;

        device const bfloat* vsrc = row + (uint64_t)(p.HQ + p.HK + kh) * 128ull;
        vdst[i0] = vsrc[i0]; vdst[i0 + 1u] = vsrc[i0 + 1u];
        vdst[i1] = vsrc[i1]; vdst[i1 + 1u] = vsrc[i1 + 1u];
    }
}

// Multi-Slot GQA-8 Split-K FlashDecode over 16K-Paged Global KV
// Dispatch: grid = (HK, B, num_splits), tg = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void flash_decode_d128_gqa8_slots_paged_r3(
    device const bfloat* Q                [[buffer(0)]],
    device const GlobalKvPagePtrR3* ptab  [[buffer(1)]],
    device float* partial_out             [[buffer(2)]],
    device float* partial_ml              [[buffer(3)]],
    constant SlotAttnPagedR3Params& p     [[buffer(4)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x;
    uint b  = tgid.y;
    uint sp = tgid.z;
    if (kh >= p.HK || b >= p.B || sp >= p.num_splits) return;

    uint qh = kh * 8u + sg;
    uint kv_end = p.slot_pos[b] + 1u;
    uint chunk = (kv_end + p.num_splits - 1u) / p.num_splits;
    uint s_begin = sp * chunk;
    uint s_end = min(kv_end, s_begin + chunk);

    uint64_t ml_idx = (((uint64_t)b * p.HQ + qh) * p.num_splits + sp) * 2ull;
    uint64_t out_base = (((uint64_t)b * p.HQ + qh) * p.num_splits + sp) * 128ull;

    if (s_begin >= s_end) {
        if (lane == 0u) {
            partial_ml[ml_idx] = -1e38f;
            partial_ml[ml_idx + 1u] = 0.0f;
        }
        return;
    }

    device const bfloat* qp = Q + ((uint64_t)b * p.HQ + qh) * 128ull;
    float4 qv = float4(*(device const bfloat4*)(qp + lane * 4u));

    float m = -1e38f, l = 0.0f;
    float4 acc = float4(0.0f);

    uint slot = p.slot_ids[b];
    device const GlobalKvPagePtrR3* slot_pt = ptab + (uint64_t)slot * p.max_pages_per_slot;
    const uint64_t g_layer_elems = (uint64_t)p.HK * (uint64_t)p.page_tokens * 128ull;
    const uint64_t k_head_off = (uint64_t)(2u * p.global_layer_idx) * g_layer_elems
                              + (uint64_t)kh * (uint64_t)p.page_tokens * 128ull;
    const uint64_t v_head_off = k_head_off + g_layer_elems;
    const uint page_mask = p.page_tokens - 1u;

    threadgroup bfloat smK[8][128];
    threadgroup bfloat smV[8][128];

    for (uint base = s_begin; base < s_end; base += 8u) {
        uint pos = base + sg;
        if (pos < s_end) {
            uint pg = pos >> p.page_shift;
            uint off_in_pg = pos & page_mask;
            device const bfloat* pg_base = slot_pt[pg].base;
            uint64_t off = (uint64_t)off_in_pg * 128ull + lane * 4u;
            *(threadgroup bfloat4*)(&smK[sg][lane * 4u]) = *(device const bfloat4*)(pg_base + k_head_off + off);
            *(threadgroup bfloat4*)(&smV[sg][lane * 4u]) = *(device const bfloat4*)(pg_base + v_head_off + off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cnt = min(8u, s_end - base);
        for (uint t = 0u; t < cnt; ++t) {
            float4 kv = float4(*(threadgroup const bfloat4*)(&smK[t][lane * 4u]));
            float score = simd_sum(dot(qv, kv)) * p.scale;
            float4 vv = float4(*(threadgroup const bfloat4*)(&smV[t][lane * 4u]));
            float m_new = max(m, score);
            float alpha = (m > -1e30f) ? metal::precise::exp(m - m_new) : 0.0f;
            float beta = metal::precise::exp(score - m_new);
            acc = acc * alpha + vv * beta;
            l = l * alpha + beta;
            m = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    *(device float4*)(partial_out + out_base + lane * 4u) = acc;
    if (lane == 0u) {
        partial_ml[ml_idx] = m;
        partial_ml[ml_idx + 1u] = l;
    }
}

// Multi-Slot Fallback Split-K FlashDecode over 16K-Paged Global KV (when HQ != 8 * HK)
// Dispatch: grid = (HQ, B, num_splits), tg = (128, 1, 1)
kernel void flash_decode_d128_slots_paged_r3(
    device const bfloat* Q                [[buffer(0)]],
    device const GlobalKvPagePtrR3* ptab  [[buffer(1)]],
    device float* partial_out             [[buffer(2)]],
    device float* partial_ml              [[buffer(3)]],
    constant SlotAttnPagedR3Params& p     [[buffer(4)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint b  = tgid.y;
    uint sp = tgid.z;
    if (qh >= p.HQ || b >= p.B || sp >= p.num_splits) return;

    uint kv_end = p.slot_pos[b] + 1u;
    uint chunk = (kv_end + p.num_splits - 1u) / p.num_splits;
    uint s_begin = sp * chunk;
    uint s_end = min(kv_end, s_begin + chunk);

    uint64_t ml_idx = (((uint64_t)b * p.HQ + qh) * p.num_splits + sp) * 2ull;
    uint64_t out_base = (((uint64_t)b * p.HQ + qh) * p.num_splits + sp) * 128ull;

    if (s_begin >= s_end) {
        if (sg == 0u && lane == 0u) { partial_ml[ml_idx] = -1e38f; partial_ml[ml_idx + 1u] = 0.0f; }
        return;
    }

    uint kh = qh / (p.HQ / p.HK);
    device const bfloat* qp = Q + ((uint64_t)b * p.HQ + qh) * 128ull;
    float4 qv = float4(*(device const bfloat4*)(qp + lane * 4u));
    float m = -1e38f, l = 0.0f;
    float4 acc = float4(0.0f);

    uint slot = p.slot_ids[b];
    device const GlobalKvPagePtrR3* slot_pt = ptab + (uint64_t)slot * p.max_pages_per_slot;
    const uint64_t g_layer_elems = (uint64_t)p.HK * (uint64_t)p.page_tokens * 128ull;
    const uint64_t k_head_off = (uint64_t)(2u * p.global_layer_idx) * g_layer_elems
                              + (uint64_t)kh * (uint64_t)p.page_tokens * 128ull;
    const uint64_t v_head_off = k_head_off + g_layer_elems;
    const uint page_mask = p.page_tokens - 1u;

    for (uint pos = s_begin + sg; pos < s_end; pos += 4u) {
        uint pg = pos >> p.page_shift;
        uint off_in_pg = pos & page_mask;
        device const bfloat* pg_base = slot_pt[pg].base;
        uint64_t off = (uint64_t)off_in_pg * 128ull + lane * 4u;
        float4 kv = float4(*(device const bfloat4*)(pg_base + k_head_off + off));
        float score = simd_sum(dot(qv, kv)) * p.scale;
        float4 vv = float4(*(device const bfloat4*)(pg_base + v_head_off + off));
        float m_new = max(m, score);
        float alpha = (m > -1e30f) ? metal::precise::exp(m - m_new) : 0.0f;
        float beta = metal::precise::exp(score - m_new);
        acc = acc * alpha + vv * beta;
        l = l * alpha + beta;
        m = m_new;
    }

    threadgroup float sm_m[4], sm_l[4];
    threadgroup float4 sm_acc[4][32];
    if (lane == 0u) { sm_m[sg] = m; sm_l[sg] = l; }
    sm_acc[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float gl = 0.0f; float4 gacc = float4(0.0f);
        for (uint i = 0u; i < 4u; ++i) {
            if (sm_l[i] > 0.0f) {
                float w = metal::precise::exp(sm_m[i] - gm);
                gl += sm_l[i] * w; gacc += sm_acc[i][lane] * w;
            }
        }
        *(device float4*)(partial_out + out_base + lane * 4u) = gacc;
        if (lane == 0u) { partial_ml[ml_idx] = gm; partial_ml[ml_idx + 1u] = gl; }
    }
}

struct VarlenAttnPagedR3Params {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t page_tokens;
    uint32_t page_shift;
    uint32_t max_pages_per_slot;
    uint32_t global_layer_idx;
    float scale;
    float eps;
    uint32_t pad0, pad1, pad2;
};

// Varlen Batched Prefill Global NoPE QK-Norm + Paged KV Write
// Dispatch: grid = (HQ + HK, B, 1), tg = (32, 1, 1)
kernel void qk_norm_kv_write_varlen_paged_r3(
    device const bfloat* qkv               [[buffer(0)]],
    device const float* q_norm_w           [[buffer(1)]],
    device const float* k_norm_w           [[buffer(2)]],
    device bfloat* q_out                   [[buffer(3)]],
    device const GlobalKvPagePtrR3* ptab   [[buffer(4)]],
    device const uint32_t* r_slot          [[buffer(5)]],
    device const uint32_t* r_pos           [[buffer(6)]],
    constant VarlenAttnPagedR3Params& p    [[buffer(7)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint lane                              [[thread_index_in_simdgroup]]
) {
    uint h_idx = tgid.x;
    uint b = tgid.y;
    if (b >= p.B || h_idx >= (p.HQ + p.HK)) return;

    uint qkv_stride = (p.HQ + 2u * p.HK) * 128u;
    device const bfloat* row = qkv + (uint64_t)b * (uint64_t)qkv_stride;
    uint i0 = lane * 2u, i1 = (lane + 32u) * 2u;
    bool is_q = (h_idx < p.HQ);
    device const bfloat* src = is_q
        ? (row + (uint64_t)h_idx * 128ull)
        : (row + (uint64_t)(p.HQ + (h_idx - p.HQ)) * 128ull);
    device const float* nw = is_q ? q_norm_w : k_norm_w;

    float a0 = (float)src[i0], a1 = (float)src[i0 + 1u];
    float b0 = (float)src[i1], b1 = (float)src[i1 + 1u];
    float ss = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
    float inv_rms = metal::precise::rsqrt(simd_sum(ss) * (1.0f / 128.0f) + p.eps);

    bfloat oa0 = (bfloat)(a0 * inv_rms * nw[i0]);
    bfloat oa1 = (bfloat)(a1 * inv_rms * nw[i0 + 1u]);
    bfloat ob0 = (bfloat)(b0 * inv_rms * nw[i1]);
    bfloat ob1 = (bfloat)(b1 * inv_rms * nw[i1 + 1u]);

    if (is_q) {
        device bfloat* dst = q_out + ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)h_idx) * 128ull;
        dst[i0] = oa0; dst[i0 + 1u] = oa1;
        dst[i1] = ob0; dst[i1 + 1u] = ob1;
    } else {
        uint kh = h_idx - p.HQ;
        uint slot = r_slot[b];
        uint pos = r_pos[b];
        uint pg = pos >> p.page_shift;
        uint off_in_pg = pos & (p.page_tokens - 1u);
        uint64_t g_layer_elems = (uint64_t)p.HK * (uint64_t)p.page_tokens * 128ull;
        uint64_t head_tok_off = ((uint64_t)kh * (uint64_t)p.page_tokens + (uint64_t)off_in_pg) * 128ull;
        device bfloat* pg_base = ptab[(uint64_t)slot * p.max_pages_per_slot + pg].base;
        device bfloat* kdst = pg_base + (uint64_t)(2u * p.global_layer_idx) * g_layer_elems + head_tok_off;
        device bfloat* vdst = kdst + g_layer_elems;

        kdst[i0] = oa0; kdst[i0 + 1u] = oa1;
        kdst[i1] = ob0; kdst[i1 + 1u] = ob1;

        device const bfloat* vsrc = row + (uint64_t)(p.HQ + p.HK + kh) * 128ull;
        vdst[i0] = vsrc[i0]; vdst[i0 + 1u] = vsrc[i0 + 1u];
        vdst[i1] = vsrc[i1]; vdst[i1 + 1u] = vsrc[i1 + 1u];
    }
}

// Varlen Batched Prefill GQA-8 Attention over 16K-Paged Global KV
// Dispatch: grid = (HK, B, 1), tg = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void flash_prefill_varlen_gqa8_paged_r3(
    device const bfloat* Q                [[buffer(0)]],
    device const GlobalKvPagePtrR3* ptab  [[buffer(1)]],
    device bfloat* attn_out               [[buffer(2)]],
    device const uint32_t* r_slot         [[buffer(3)]],
    device const uint32_t* r_pos          [[buffer(4)]],
    constant VarlenAttnPagedR3Params& p   [[buffer(5)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x;
    uint b  = tgid.y;
    if (kh >= p.HK || b >= p.B) return;
    uint qh = kh * 8u + sg;

    uint kv_end = r_pos[b] + 1u;
    uint slot = r_slot[b];
    device const GlobalKvPagePtrR3* slot_pt = ptab + (uint64_t)slot * p.max_pages_per_slot;
    const uint64_t g_layer_elems = (uint64_t)p.HK * (uint64_t)p.page_tokens * 128ull;
    const uint64_t k_head_off = (uint64_t)(2u * p.global_layer_idx) * g_layer_elems
                              + (uint64_t)kh * (uint64_t)p.page_tokens * 128ull;
    const uint64_t v_head_off = k_head_off + g_layer_elems;
    const uint page_mask = p.page_tokens - 1u;

    device const bfloat* qp = Q + ((uint64_t)b * p.HQ + qh) * 128ull;
    float4 qv = float4(*(device const bfloat4*)(qp + lane * 4u));
    float m = -1e38f, l = 0.0f;
    float4 acc = float4(0.0f);

    threadgroup bfloat smK[8][128];
    threadgroup bfloat smV[8][128];

    for (uint base = 0u; base < kv_end; base += 8u) {
        uint pos = base + sg;
        if (pos < kv_end) {
            uint pg = pos >> p.page_shift;
            uint off_in_pg = pos & page_mask;
            device const bfloat* pg_base = slot_pt[pg].base;
            uint64_t off = (uint64_t)off_in_pg * 128ull + lane * 4u;
            *(threadgroup bfloat4*)(&smK[sg][lane * 4u]) = *(device const bfloat4*)(pg_base + k_head_off + off);
            *(threadgroup bfloat4*)(&smV[sg][lane * 4u]) = *(device const bfloat4*)(pg_base + v_head_off + off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cnt = min(8u, kv_end - base);
        for (uint t = 0u; t < cnt; ++t) {
            float4 kv = float4(*(threadgroup const bfloat4*)(&smK[t][lane * 4u]));
            float score = simd_sum(dot(qv, kv)) * p.scale;
            float4 vv = float4(*(threadgroup const bfloat4*)(&smV[t][lane * 4u]));
            float m_new = max(m, score);
            float alpha = (m > -1e30f) ? metal::precise::exp(m - m_new) : 0.0f;
            float beta = metal::precise::exp(score - m_new);
            acc = acc * alpha + vv * beta;
            l = l * alpha + beta;
            m = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float4 res = (l > 0.0f) ? (acc * (1.0f / l)) : float4(0.0f);
    device bfloat* dst = attn_out + ((uint64_t)b * p.HQ + qh) * 128ull + lane * 4u;
    *(device bfloat4*)dst = bfloat4((bfloat)res.x, (bfloat)res.y, (bfloat)res.z, (bfloat)res.w);
}

struct KvCompactGlobalPagedR3Params {
    uint32_t num_global_layers;
    uint32_t HK;
    uint32_t pos_offset;
    uint32_t n_commit;
    uint32_t page_tokens;
    uint32_t page_shift;
    uint32_t pad0, pad1;
    uint32_t win_idx[16];
};

// In-place speculative tree winning-path compaction over 16K-Paged Global KV (slot 0)
// Dispatch: grid = (num_global_layers, HK, 1), tg = (128, 1, 1)
kernel void kv_compact_global_paged_r3(
    device const GlobalKvPagePtrR3* ptab        [[buffer(0)]], // slot 0 page table
    constant KvCompactGlobalPagedR3Params& p    [[buffer(1)]],
    uint2 tgid                                  [[threadgroup_position_in_grid]],
    uint tid                                    [[thread_index_in_threadgroup]]
) {
    uint g_idx = tgid.x;
    uint kh = tgid.y;
    if (g_idx >= p.num_global_layers || kh >= p.HK || tid >= 128u) return;

    const uint64_t g_layer_elems = (uint64_t)p.HK * (uint64_t)p.page_tokens * 128ull;
    const uint64_t k_head_off = (uint64_t)(2u * g_idx) * g_layer_elems
                              + (uint64_t)kh * (uint64_t)p.page_tokens * 128ull;
    const uint64_t v_head_off = k_head_off + g_layer_elems;
    const uint page_mask = p.page_tokens - 1u;

    for (uint k = 0u; k < p.n_commit; ++k) {
        uint src_b = p.win_idx[k];
        if (src_b == k) continue;
        uint src_pos = p.pos_offset + src_b;
        uint dst_pos = p.pos_offset + k;
        uint src_pg = src_pos >> p.page_shift;
        uint dst_pg = dst_pos >> p.page_shift;
        uint64_t src_off = (uint64_t)(src_pos & page_mask) * 128ull + tid;
        uint64_t dst_off = (uint64_t)(dst_pos & page_mask) * 128ull + tid;
        device const bfloat* src_base = ptab[src_pg].base;
        device bfloat* dst_base = ptab[dst_pg].base;
        dst_base[k_head_off + dst_off] = src_base[k_head_off + src_off];
        dst_base[v_head_off + dst_off] = src_base[v_head_off + src_off];
    }
}

