#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_r2.metal — Amazon-FMR/Ergo Move 37 Round 2 M5 Ultra Super-Kernels
//
// Credits:
//   - Direct-Gather BM=128 BN=64 BK=128 Padded Ws[64*136] 8-SG NAX MoE layout
//     adapted from @LazyLocalLLM (opt-v8b, https://github.com/LazyLocalLLM/glm53-m5-ultra)
//     building on @u1tra_instinct (drowzeys) and @ashxhart (TensorFold).
//   - BQ=64 BK=64 Direct-KV 8-SG NAX FlashPrefill v4 & N-Outer Swizzled 64x128
//     BF16 NAX adapted from FlashAttention-2 (Dao, 2023) & Metal 4.1 NAX idioms.
// ============================================================================

inline uint r2_stripe_bijection(uint tid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tid;
    const uint q = num_tiles / S;
    const uint r = num_tiles - q * S;
    const uint col = tid % S;
    const uint row = tid / S;
    return col * q + min(col, r) + row;
}

inline short2 r2_frag_home(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    return short2(fn, fm); // .x = col (0,4,8,12), .y = row (0..7)
}

inline void r2_dequant_mxfp4_32_bf4(uint4 v, float sc, threadgroup bfloat4* d) {
    const uchar4 b0 = as_type<uchar4>(v.x), b1 = as_type<uchar4>(v.y);
    const uchar4 b2 = as_type<uchar4>(v.z), b3 = as_type<uchar4>(v.w);
    d[0] = bfloat4(float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y])) * sc);
    d[1] = bfloat4(float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w])) * sc);
    d[2] = bfloat4(float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y])) * sc);
    d[3] = bfloat4(float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w])) * sc);
    d[4] = bfloat4(float4(half4(FP4_PAIR_H[b2.x], FP4_PAIR_H[b2.y])) * sc);
    d[5] = bfloat4(float4(half4(FP4_PAIR_H[b2.z], FP4_PAIR_H[b2.w])) * sc);
    d[6] = bfloat4(float4(half4(FP4_PAIR_H[b3.x], FP4_PAIR_H[b3.y])) * sc);
    d[7] = bfloat4(float4(half4(FP4_PAIR_H[b3.z], FP4_PAIR_H[b3.w])) * sc);
}

template <typename P>
inline void r2_load_b_tg(thread P& pb, const threadgroup bfloat* Ws, int ld, int tn, int koff, short2 home) {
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
inline void r2_load_a_dev(thread P& pa, const device bfloat* p0, const device bfloat* p1) {
    const bfloat4 r0 = *(const device bfloat4*)p0;
    const bfloat4 r1 = *(const device bfloat4*)p1;
    #pragma clang loop unroll(full)
    for (short j = 0; j < 4; ++j) {
        pa[j] = r0[j]; pa[4 + j] = r1[j];
    }
}

// ============================================================================
// 1. 2D Indirect Bucket Builder for BM=128 MXFP4 MoE Prefill
//    Dispatch: grid = (1, 1, 1), tg = (256, 1, 1)
// ============================================================================
struct MoeBkt128R2Params {
    uint32_t total_routes;    // B * top_k
    uint32_t n_local_experts; // 128..144
    uint32_t up_grid_x;       // ceil(Im / 64)
    uint32_t dn_grid_x;       // ceil(H / 64)
};

[[max_total_threads_per_threadgroup(256)]]
kernel void moe_build_ep_buckets_128_r2(
    device const uint32_t* local_eid [[buffer(0)]],
    device uint32_t* offsets         [[buffer(1)]],
    device uint32_t* sorted_routes   [[buffer(2)]],
    device uint2* work_tiles         [[buffer(3)]],
    device uint32_t* indirect_up     [[buffer(4)]],
    device uint32_t* indirect_dn     [[buffer(5)]],
    constant MoeBkt128R2Params& p    [[buffer(6)]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    if (tid < 256u) {
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < p.total_routes; r += 256u) {
        const uint e = local_eid[r];
        if (e < p.n_local_experts) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint sum = 0u, n_tiles = 0u;
        for (uint e = 0u; e < p.n_local_experts; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = sum;
            atomic_store_explicit(&cursors[e], sum, memory_order_relaxed);
            for (uint off = 0u; off < c; off += 128u) {
                work_tiles[n_tiles++] = uint2(e, sum + off);
            }
            sum += c;
        }
        offsets[p.n_local_experts] = sum;
        indirect_up[0] = p.up_grid_x; indirect_up[1] = n_tiles; indirect_up[2] = 1u;
        indirect_dn[0] = p.dn_grid_x; indirect_dn[1] = n_tiles; indirect_dn[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < p.total_routes; r += 256u) {
        const uint e = local_eid[r];
        if (e < p.n_local_experts) {
            const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_routes[pos] = r;
        }
    }
}

struct MoeSeg128R2Params {
    uint32_t B;
    uint32_t N;               // up: 4096 (Im); down: 8192 (H)
    uint32_t K;               // up: 8192 (H);  down: 4096 (Im)
    uint32_t top_k;           // 8 (or 4 in tiny parity test)
    uint32_t n_local_experts; // 128..144
    uint32_t flags;           // bit0: apply relu2
};

// ============================================================================
// 2. Direct-Gather BM=128 BN=64 BK=128 Padded Ws[64*136] 8-SG MXFP4 Up+ReLU^2
//    Reads X[sorted_r[m0+r] / top_k, k] directly from L1/L2 (zero smA!),
//    dequants 64x128 MXFP4 into padded Ws[64*136] (zero bank conflicts, 4x fewer barriers!),
//    applies relu2 in-register, writes sorted-contiguous mid_sorted[m0+r, col]!
//    Dispatch: indirect(N/64, n_tiles, 1), tg = (256, 1, 1) [8 SGs]
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_up_seg128_r2(
    device const bfloat* X           [[buffer(0)]], // [B, K]
    device const uint32_t* offsets   [[buffer(1)]], // [n_local + 1]
    device const uint32_t* sorted_r  [[buffer(2)]], // [B * top_k]
    device const uint2* work_tiles   [[buffer(3)]], // (e, base)
    device const uchar* W            [[buffer(4)]], // [n_local, N, K/2]
    device const uchar* S            [[buffer(5)]], // [n_local, N, K/32]
    device bfloat* mid_sorted        [[buffer(6)]], // [B * top_k, N] sorted-contiguous!
    constant MoeSeg128R2Params& p    [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r2_stripe_bijection(tgid.x, p.N >> 6);
    const uint2 tile  = work_tiles[m_tile];
    const uint e      = tile.x;
    const uint m0     = tile.y;
    if (e >= p.n_local_experts) return;
    const uint end    = offsets[e + 1u];
    if (m0 >= end) return;
    const int mc      = (int)min(128u, end - m0);
    const uint n0     = n_tile * 64u;
    if (n0 >= p.N) return;

    threadgroup bfloat Ws[64 * 136]; // 17.0 KiB, padded stride 136 = zero bank conflicts

    const uint tid = sg * 32u + lane;
    const int sg_m = int(sg >> 1);
    const int sg_n = int(sg & 1u);
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r2_frag_home(lane);

    uint64_t a_off[2][2];
    #pragma clang loop unroll(full)
    for (short m = 0; m < 2; ++m) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int r = min(tm + m * 16 + home.y + i * 8, mc - 1);
            const uint tok = sorted_r[m0 + (uint)r] / p.top_k;
            a_off[m][i] = (uint64_t)tok * (uint64_t)p.K + (uint64_t)home.x;
        }
    }

    const uint rw = tid >> 2; // 0..63
    const uint ch = tid & 3u; // 0..3 (32-elem MXFP4 block)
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

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        const uint4 v = *(device const uint4*)(wbase + (kb >> 1));
        const float sc = valid_w ? ue8m0_to_float(sbase[kb >> 5]) : 0.0f;
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r2_dequant_mxfp4_32_bf4(v, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            device const bfloat* xg = X + kb;
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r2_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r2_load_a_dev(pa, xg + koff + a_off[0][0], xg + koff + a_off[0][1]);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r2_load_a_dev(pa, xg + koff + a_off[1][0], xg + koff + a_off[1][1]);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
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
            if (rr < live) {
                device bfloat* yrow = mid_sorted + (uint64_t)(m0 + (uint)(tm + rr)) * (uint64_t)p.N;
                if (col0 + 3u < p.N) *(device bfloat4*)(yrow + col0) = pack4(c0_acc[i*4+0], c0_acc[i*4+1], c0_acc[i*4+2], c0_acc[i*4+3]);
                if (col1 + 3u < p.N) *(device bfloat4*)(yrow + col1) = pack4(c0_acc[8+i*4+0], c0_acc[8+i*4+1], c0_acc[8+i*4+2], c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    device bfloat* yrow = mid_sorted + (uint64_t)(m0 + (uint)(tm + rr)) * (uint64_t)p.N;
                    if (col0 + 3u < p.N) *(device bfloat4*)(yrow + col0) = pack4(c1_acc[i*4+0], c1_acc[i*4+1], c1_acc[i*4+2], c1_acc[i*4+3]);
                    if (col1 + 3u < p.N) *(device bfloat4*)(yrow + col1) = pack4(c1_acc[8+i*4+0], c1_acc[8+i*4+1], c1_acc[8+i*4+2], c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 3. BM=128 BN=64 BK=128 Padded Ws[64*136] 8-SG MXFP4 Down (direct scatter!)
//    Reads sorted-contiguous mid_sorted[m0+r, k] sequentially, scatters to exp_out[sorted_r[m0+r], col]!
//    Dispatch: indirect(N/64, n_tiles, 1), tg = (256, 1, 1) [8 SGs]
// ============================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mxfp4_dn_seg128_r2(
    device const bfloat* mid_sorted  [[buffer(0)]], // [B * top_k, K]
    device const uint32_t* offsets   [[buffer(1)]], // [n_local + 1]
    device const uint32_t* sorted_r  [[buffer(2)]], // [B * top_k]
    device const uint2* work_tiles   [[buffer(3)]], // (e, base)
    device const uchar* W            [[buffer(4)]], // [n_local, N, K/2]
    device const uchar* S            [[buffer(5)]], // [n_local, N, K/32]
    device bfloat* exp_out           [[buffer(6)]], // [B * top_k, N]
    constant MoeSeg128R2Params& p    [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint m_tile = tgid.y;
    const uint n_tile = r2_stripe_bijection(tgid.x, p.N >> 6);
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
    const int tm   = 32 * sg_m;
    const int tn   = 32 * sg_n;
    const int live = clamp(mc - tm, 0, 32);
    const short2 home = r2_frag_home(lane);

    const int r0 = min(tm + home.y, mc - 1);
    const int r1 = min(tm + home.y + 8, mc - 1);
    const int r2 = min(tm + 16 + home.y, mc - 1);
    const int r3 = min(tm + 16 + home.y + 8, mc - 1);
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

    for (uint kb = 0u; kb < p.K; kb += 128u) {
        const uint4 v = *(device const uint4*)(wbase + (kb >> 1));
        const float sc = valid_w ? ue8m0_to_float(sbase[kb >> 5]) : 0.0f;
        if (kb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        r2_dequant_mxfp4_32_bf4(v, sc, wdst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (live > 0) {
            #pragma clang loop unroll(disable)
            for (int kk = 0; kk < 128; kk += 32) {
                #pragma clang loop unroll(full)
                for (short sub = 0; sub < 2; ++sub) {
                    const int koff = kk + sub * 16;
                    r2_load_b_tg(pb, Ws, 136, tn, koff, home);
                    r2_load_a_dev(pa, xr0 + kb + koff, xr1 + kb + koff);
                    mma_op.run(pa, pb, c0_acc);
                    if (live > 16) {
                        r2_load_a_dev(pa, xr2 + kb + koff, xr3 + kb + koff);
                        mma_op.run(pa, pb, c1_acc);
                    }
                }
            }
        }
    }

    if (live > 0) {
        const uint col0 = h0 + (uint)tn + (uint)home.x;
        const uint col1 = col0 + 16u;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            const int rr = home.y + i * 8;
            if (rr < live) {
                const uint dst_r = sorted_r[m0 + (uint)(tm + rr)];
                device bfloat* yrow = exp_out + (uint64_t)dst_r * (uint64_t)p.N;
                if (col0 + 3u < p.N) *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c0_acc[i*4+0], (bfloat)c0_acc[i*4+1], (bfloat)c0_acc[i*4+2], (bfloat)c0_acc[i*4+3]);
                if (col1 + 3u < p.N) *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c0_acc[8+i*4+0], (bfloat)c0_acc[8+i*4+1], (bfloat)c0_acc[8+i*4+2], (bfloat)c0_acc[8+i*4+3]);
            }
        }
        if (live > 16) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const int rr = 16 + home.y + i * 8;
                if (rr < live) {
                    const uint dst_r = sorted_r[m0 + (uint)(tm + rr)];
                    device bfloat* yrow = exp_out + (uint64_t)dst_r * (uint64_t)p.N;
                    if (col0 + 3u < p.N) *(device bfloat4*)(yrow + col0) = bfloat4((bfloat)c1_acc[i*4+0], (bfloat)c1_acc[i*4+1], (bfloat)c1_acc[i*4+2], (bfloat)c1_acc[i*4+3]);
                    if (col1 + 3u < p.N) *(device bfloat4*)(yrow + col1) = bfloat4((bfloat)c1_acc[8+i*4+0], (bfloat)c1_acc[8+i*4+1], (bfloat)c1_acc[8+i*4+2], (bfloat)c1_acc[8+i*4+3]);
                }
            }
        }
    }
}

// ============================================================================
// 4. BQ=64 BK=64 8-SG Direct-KV + Direct-Q [HQ, B, 128] NAX FlashPrefill v4
//    Zero smQ copy, zero smKV copy, in-place smS/smP aliasing (16.75 KiB TG!),
//    finite -1e38f masking (-ffast-math safe), supports Global NoPE & contiguous SWA-512!
//    Dispatch: grid = (HQ, ceil(B / 64), 1), tg = (256, 1, 1) [8 SGs]
// ============================================================================
struct FlashPrefillV4Params {
    uint32_t B;
    uint32_t HQ;          // 32
    uint32_t HK;          // 4
    uint32_t pos_offset;
    uint32_t kv_cap;      // swa_ring_cap or max_ctx
    uint32_t window_size; // 512 for SWA, 0 for global
    uint32_t is_local;
    float scale;          // 1/sqrt(128) * global_scale
};

[[max_total_threads_per_threadgroup(256)]]
kernel void flash_prefill_gqa_d128_v4_r2(
    device bfloat* q_hm             [[buffer(0)]], // [HQ, B, 128]
    device bfloat* k_cache          [[buffer(1)]], // [HK, kv_cap, 128]
    device bfloat* v_cache          [[buffer(2)]], // [HK, kv_cap, 128]
    device bfloat* attn_out         [[buffer(3)]], // [B, HQ * 128]
    constant FlashPrefillV4Params& p [[buffer(4)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint h = tgid.x;
    const uint qb0 = tgid.y * 64u;
    if (h >= p.HQ || qb0 >= p.B) return;
    const uint q_cnt = min(64u, p.B - qb0);
    const uint kvh = h / (p.HQ / p.HK);

    const uint q_pos_min = p.pos_offset + qb0;
    const uint q_pos_max = q_pos_min + q_cnt - 1u;
    const uint p_min = (p.is_local != 0u && (q_pos_min + 1u) > p.window_size)
                           ? (q_pos_min + 1u - p.window_size)
                           : 0u;
    const uint p_max = q_pos_min + q_cnt;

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

    // For contiguous SWA (no wrap across kv_cap), shift base by p_min % kv_cap and run relative [0 .. span)!
    const uint kv_phys_off = (p.is_local != 0u) ? (p_min % p.kv_cap) : p_min;
    const uint kv_span = p_max - p_min;

    device bfloat* q_base = q_hm + (uint64_t)h * (uint64_t)p.B * 128ull;
    device bfloat* k_base = k_cache + ((uint64_t)kvh * (uint64_t)p.kv_cap + (uint64_t)kv_phys_off) * 128ull;
    device bfloat* v_base = v_cache + ((uint64_t)kvh * (uint64_t)p.kv_cap + (uint64_t)kv_phys_off) * 128ull;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(128, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(128, (int32_t)kv_span));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(128, (int32_t)kv_span));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smP_base, extents<int32_t, 64, 64>());

    constexpr auto descQK = matmul2d_descriptor(64, 64, 128, false, true, false);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

    for (uint rel_k = 0u; rel_k < kv_span; rel_k += 64u) {
        const uint k_base_pos = p_min + rel_k;
        const uint k_cnt = min(64u, kv_span - rel_k);
        const bool full_interior = (k_cnt == 64u) && (k_base_pos + 63u <= q_pos_min) &&
                                   ((p.is_local == 0u) || (q_pos_max < k_base_pos + p.window_size));

        auto mK = tK.slice(0, (int32_t)rel_k);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        if (rel_k > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);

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
                const bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (kp0 <= qpos) &&
                                ((p.is_local == 0u) || (qpos < kp0 + p.window_size));
                const bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (kp1 <= qpos) &&
                                ((p.is_local == 0u) || (qpos < kp1 + p.window_size));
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

        if (rel_k > 0u && sm_any_rescale != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= sm_alpha[(uint)idx[1]];
                }
            }
        }
        auto mV = tV.slice(0, (int32_t)rel_k);
        opPV.run(tP, mV, cO);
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

// ============================================================================
// 5. N-Outer, M-Inner Swizzled 64x128 4-SG BF16 NAX Prefill GEMM
//    Keeps 128-row weight strips hot in M5 Ultra SLC/L2 across all M-tiles!
//    flags: bit0 = out_is_bf16 (0 => FP32), bit1 = apply relu2_f32 (bf16 out)
//    Dispatch: grid = (ceil(M/64), ceil(N/128), 1), tg = (128, 1, 1) [4 SGs]
// ============================================================================
struct Bf16Swiz64x128Params {
    int32_t M;
    int32_t N;
    int32_t K;
    uint32_t flags;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void gemm_bf16_nax_swiz_64x128_r2(
    device bfloat* A                   [[buffer(0)]],
    device bfloat* B                   [[buffer(1)]],
    device void* C                     [[buffer(2)]],
    constant Bf16Swiz64x128Params& p   [[buffer(3)]],
    uint2 tgid                         [[threadgroup_position_in_grid]]
) {
    const uint num_nx = (uint)((p.N + 127) >> 7);
    const int32_t m0 = (int32_t)tgid.x * 64;
    const int32_t n0 = (int32_t)r2_stripe_bijection(tgid.y, num_nx) * 128;
    if (m0 >= p.M || n0 >= p.N) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(64, 128, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);

    const bool is_bf = ((p.flags & 1u) != 0u);
    const bool do_relu2 = ((p.flags & 2u) != 0u);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                const uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (is_bf) {
                    if (do_relu2) v = relu2_f32((float)(bfloat)v);
                    ((device bfloat*)C)[off] = (bfloat)v;
                } else {
                    ((device float*)C)[off] = v;
                }
            }
        }
    }
}

// ============================================================================
// 6. Zero-Copy GPU-Fused Prefill RDMA Finalize Kernels (Wave 3)
//    Eliminates CPU memcpy + CPU NEON BF16 add on 64-128 MiB prefill tensors!
//    Directly sums (send_buf + recv_buf) on 80 GPU cores inside norm/residual!
// ============================================================================
struct ZcResidualNormParams {
    uint32_t B;
    uint32_t H;
    float eps;
    uint32_t save_aux;
};

kernel void post_norm_residual_next_norm_zc_r2(
    device const bfloat* branch_a    [[buffer(0)]], // rdma_send_buf [B, H]
    device const bfloat* branch_b    [[buffer(1)]], // rdma_recv_buf [B, H]
    device float* h_res              [[buffer(2)]],
    device const float* post_norm_w  [[buffer(3)]],
    device const float* branch_coeff [[buffer(4)]],
    device const float* res_coeff    [[buffer(5)]],
    device const float* next_norm_w  [[buffer(6)]],
    device bfloat* next_in           [[buffer(7)]],
    device bfloat* aux_out           [[buffer(8)]],
    constant ZcResidualNormParams& p [[buffer(9)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint b = tgid;
    if (b >= p.B) return;
    const uint64_t row = (uint64_t)b * (uint64_t)p.H;
    device const bfloat* ba = branch_a + row;
    device const bfloat* bb = branch_b + row;
    device float* hr = h_res + row;
    device bfloat* nx = next_in + row;

    threadgroup float sm[8];

    float ss_br = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 va = float4(*(device const bfloat4*)(ba + i));
        float4 vb = float4(*(device const bfloat4*)(bb + i));
        float4 s = va + vb;
        float4 sb = float4(bfloat4((bfloat)s.x, (bfloat)s.y, (bfloat)s.z, (bfloat)s.w));
        ss_br += dot(sb, sb);
    }
    const float inv_rms_br = metal::precise::rsqrt(block_sum<256>(ss_br, sm, lane, sg) / (float)p.H + p.eps);

    float ss_h = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 va = float4(*(device const bfloat4*)(ba + i));
        float4 vb = float4(*(device const bfloat4*)(bb + i));
        float4 s = va + vb;
        float4 bv = float4(bfloat4((bfloat)s.x, (bfloat)s.y, (bfloat)s.z, (bfloat)s.w));
        float4 pw = *(device const float4*)(post_norm_w + i);
        float4 bc = *(device const float4*)(branch_coeff + i);
        float4 rc = *(device const float4*)(res_coeff + i);
        float4 rv = *(device const float4*)(hr + i);

        float4 bn = bv * inv_rms_br * pw;
        float4 nh = fma(bc, bn, rc * rv);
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

kernel void moe_finalize_residual_next_norm_bf16_zc_r2(
    device const bfloat* pair_a        [[buffer(0)]], // rdma_send_buf: [routed(B,H), shared(B,H)] BF16
    device const bfloat* pair_b        [[buffer(1)]], // rdma_recv_buf: [routed(B,H), shared(B,H)] BF16
    device const float* shared_norm_w  [[buffer(2)]],
    device float* h_res                [[buffer(3)]],
    device const float* post_ffn_w     [[buffer(4)]],
    device const float* branch_coeff   [[buffer(5)]],
    device const float* res_coeff      [[buffer(6)]],
    device const float* next_norm_w    [[buffer(7)]],
    device bfloat* next_in             [[buffer(8)]],
    device bfloat* aux_out             [[buffer(9)]],
    constant ZcResidualNormParams& p   [[buffer(10)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    const uint b = tgid;
    if (b >= p.B) return;
    const uint64_t row = (uint64_t)b * (uint64_t)p.H;
    const uint64_t sh_off = (uint64_t)p.B * (uint64_t)p.H + row;
    device const bfloat* rta = pair_a + row;
    device const bfloat* rtb = pair_b + row;
    device const bfloat* sha = pair_a + sh_off;
    device const bfloat* shb = pair_b + sh_off;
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

// Also FP32 Zero-Copy MoE Finalize for decode/verify Zero-Barrier Ping-Pong Streamed RDMA!
kernel void moe_finalize_residual_next_norm_f32_zc_r2(
    device const float* pair_a         [[buffer(0)]], // rdma_send_slot1: [routed(B,H), shared(B,H)] FP32
    device const float* pair_b         [[buffer(1)]], // rdma_recv_slot1: [routed(B,H), shared(B,H)] FP32
    device const float* shared_norm_w  [[buffer(2)]],
    device float* h_res                [[buffer(3)]],
    device const float* post_ffn_w     [[buffer(4)]],
    device const float* branch_coeff   [[buffer(5)]],
    device const float* res_coeff      [[buffer(6)]],
    device const float* next_norm_w    [[buffer(7)]],
    device bfloat* next_in             [[buffer(8)]],
    device bfloat* aux_out             [[buffer(9)]],
    constant ZcResidualNormParams& p   [[buffer(10)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    const uint b = tgid;
    if (b >= p.B) return;
    const uint64_t row = (uint64_t)b * (uint64_t)p.H;
    const uint64_t sh_off = (uint64_t)p.B * (uint64_t)p.H + row;
    device const float* rta = pair_a + row;
    device const float* rtb = pair_b + row;
    device const float* sha = pair_a + sh_off;
    device const float* shb = pair_b + sh_off;
    device float* hr = h_res + row;
    device bfloat* nx = next_in + row;

    threadgroup float sm[8];

    float ss_sh = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 sv = *(device const float4*)(sha + i) + *(device const float4*)(shb + i);
        ss_sh += dot(sv, sv);
    }
    const float inv_rms_sh = metal::precise::rsqrt(block_sum<256>(ss_sh, sm, lane, sg) / (float)p.H + p.eps);

    float ss_ffn = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 rv = *(device const float4*)(rta + i) + *(device const float4*)(rtb + i);
        float4 sv = *(device const float4*)(sha + i) + *(device const float4*)(shb + i);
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
        float4 rv = *(device const float4*)(rta + i) + *(device const float4*)(rtb + i);
        float4 sv = *(device const float4*)(sha + i) + *(device const float4*)(shb + i);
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
// 7. Hoisted-LUT Unpack-Once MXFP4 Verify Kernels (B=2..127, 100% bit-exact!)
//    Hoists FP4_PAIR_H LUT decode OUTSIDE the NB token loop (up to 8x less ALU!)
//    and processes up to NB=8 tokens in ONE single weight DRAM pass!
//    Dispatch: indirect(ceil(N/4), n_tiles, 1), tg = (64, 1, 1) [2 SGs x 2 rows]
// ============================================================================
struct MoeVerifyR2Params {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t top_k;
    uint32_t n_local_experts;
    uint32_t flags; // bit0: up_proj (x indexed by route/top_k + apply relu2)
};

template <uint NB, bool IS_UP>
inline void r2_moe_verify_2r_hoisted(
    device const bfloat* X, device const uint32_t* sorted_r,
    device const uchar* w0, device const uchar* s0,
    device const uchar* w1, device const uchar* s1,
    device bfloat* out, uint base, uint r0, uint r1, bool has_r1,
    constant MoeVerifyR2Params& p, uint lane
) {
    float a0[NB], a1[NB];
    uint rts[NB];
    uint xrows[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        a0[i] = 0.0f; a1[i] = 0.0f;
        rts[i] = sorted_r[base + i];
        xrows[i] = IS_UP ? (rts[i] / p.top_k) : rts[i];
    }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        const uint off = k >> 1, g = k >> 5;
        const uint4 vw0 = *(device const uint4*)(w0 + off);
        const uint4 vw1 = *(device const uint4*)(w1 + off);
        const float sc0 = ue8m0_to_float(s0[g]);
        const float sc1 = ue8m0_to_float(s1[g]);
        const uint c0[4] = {vw0.x, vw0.y, vw0.z, vw0.w};
        const uint c1[4] = {vw1.x, vw1.y, vw1.z, vw1.w};
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            const uchar4 b0 = as_type<uchar4>(c0[c]);
            const uchar4 b1 = as_type<uchar4>(c1[c]);
            const float4 w0a = float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y])) * sc0;
            const float4 w0b = float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w])) * sc0;
            const float4 w1a = float4(half4(FP4_PAIR_H[b1.x], FP4_PAIR_H[b1.y])) * sc1;
            const float4 w1b = float4(half4(FP4_PAIR_H[b1.z], FP4_PAIR_H[b1.w])) * sc1;
            const uint kc = k + c * 8u;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                const ulong2 xr = *(device const ulong2*)(X + (uint64_t)xrows[i] * (uint64_t)p.K + kc);
                const float4 x0 = float4(as_type<bfloat4>(xr.x));
                const float4 x1 = float4(as_type<bfloat4>(xr.y));
                a0[i] += dot(w0a, x0) + dot(w0b, x1);
                a1[i] += dot(w1a, x0) + dot(w1b, x1);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]);
        float o1 = simd_sum(a1[i]);
        if (IS_UP) {
            o0 = relu2_f32((float)(bfloat)o0);
            o1 = relu2_f32((float)(bfloat)o1);
        }
        if (lane == 0u) {
            device bfloat* d = out + (uint64_t)rts[i] * (uint64_t)p.N;
            d[r0] = (bfloat)o0;
            if (has_r1) d[r1] = (bfloat)o1;
        }
    }
}

template <uint NB, bool IS_UP>
inline void r2_moe_verify_1r_hoisted(
    device const bfloat* X, device const uint32_t* sorted_r,
    device const uchar* w0, device const uchar* s0,
    device bfloat* out, uint base, uint r0,
    constant MoeVerifyR2Params& p, uint lane
) {
    float a0[NB];
    uint rts[NB];
    uint xrows[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        a0[i] = 0.0f;
        rts[i] = sorted_r[base + i];
        xrows[i] = IS_UP ? (rts[i] / p.top_k) : rts[i];
    }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        const uint off = k >> 1, g = k >> 5;
        const uint4 vw0 = *(device const uint4*)(w0 + off);
        const float sc0 = ue8m0_to_float(s0[g]);
        const uint c0[4] = {vw0.x, vw0.y, vw0.z, vw0.w};
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            const uchar4 b0 = as_type<uchar4>(c0[c]);
            const float4 w0a = float4(half4(FP4_PAIR_H[b0.x], FP4_PAIR_H[b0.y])) * sc0;
            const float4 w0b = float4(half4(FP4_PAIR_H[b0.z], FP4_PAIR_H[b0.w])) * sc0;
            const uint kc = k + c * 8u;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < NB; ++i) {
                const ulong2 xr = *(device const ulong2*)(X + (uint64_t)xrows[i] * (uint64_t)p.K + kc);
                const float4 x0 = float4(as_type<bfloat4>(xr.x));
                const float4 x1 = float4(as_type<bfloat4>(xr.y));
                a0[i] += dot(w0a, x0) + dot(w0b, x1);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float o0 = simd_sum(a0[i]);
        if (IS_UP) o0 = relu2_f32((float)(bfloat)o0);
        if (lane == 0u) out[(uint64_t)rts[i] * (uint64_t)p.N + r0] = (bfloat)o0;
    }
}

template <bool IS_UP>
inline void r2_moe_verify_dispatch(
    device const bfloat* X, device const uint32_t* offsets,
    device const uint32_t* sorted_r, device const uint2* work_tiles,
    device const uchar* W, device const uchar* S, device bfloat* out,
    constant MoeVerifyR2Params& p, uint2 tgid, uint sg, uint lane
) {
    const uint2 tile = work_tiles[tgid.y];
    const uint e = tile.x, t_start = tile.y;
    if (e >= p.n_local_experts) return;
    const uint e_end = offsets[e + 1u];
    if (t_start >= e_end) return;
    const uint end = min(t_start + 64u, e_end);
    const uint cnt = end - t_start;

    const uint num_tiles = (p.N + 3u) >> 2;
    const uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    const uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    const bool has_r1 = (rb + 1u < p.N);

    const uint64_t kb = (uint64_t)(p.K >> 1), kg = (uint64_t)(p.K >> 5);
    device const uchar* w0 = W + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* w1 = W + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* s0 = S + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* s1 = S + ((uint64_t)e * p.N + r1) * kg;

    if (cnt <= 4u) {
        if (cnt == 1u)      r2_moe_verify_2r_hoisted<1u, IS_UP>(X, sorted_r, w0, s0, w1, s1, out, t_start, r0, r1, has_r1, p, lane);
        else if (cnt == 2u) r2_moe_verify_2r_hoisted<2u, IS_UP>(X, sorted_r, w0, s0, w1, s1, out, t_start, r0, r1, has_r1, p, lane);
        else if (cnt == 3u) r2_moe_verify_2r_hoisted<3u, IS_UP>(X, sorted_r, w0, s0, w1, s1, out, t_start, r0, r1, has_r1, p, lane);
        else                r2_moe_verify_2r_hoisted<4u, IS_UP>(X, sorted_r, w0, s0, w1, s1, out, t_start, r0, r1, has_r1, p, lane);
        return;
    }

    for (uint off = 0u; off < cnt; ) {
        const uint rem = cnt - off;
        if (rem >= 8u) {
            r2_moe_verify_1r_hoisted<8u, IS_UP>(X, sorted_r, w0, s0, out, t_start + off, r0, p, lane);
            if (has_r1) r2_moe_verify_1r_hoisted<8u, IS_UP>(X, sorted_r, w1, s1, out, t_start + off, r1, p, lane);
            off += 8u;
        } else if (rem == 7u) {
            r2_moe_verify_1r_hoisted<7u, IS_UP>(X, sorted_r, w0, s0, out, t_start + off, r0, p, lane);
            if (has_r1) r2_moe_verify_1r_hoisted<7u, IS_UP>(X, sorted_r, w1, s1, out, t_start + off, r1, p, lane);
            off += 7u;
        } else if (rem == 6u) {
            r2_moe_verify_1r_hoisted<6u, IS_UP>(X, sorted_r, w0, s0, out, t_start + off, r0, p, lane);
            if (has_r1) r2_moe_verify_1r_hoisted<6u, IS_UP>(X, sorted_r, w1, s1, out, t_start + off, r1, p, lane);
            off += 6u;
        } else if (rem == 5u) {
            r2_moe_verify_1r_hoisted<5u, IS_UP>(X, sorted_r, w0, s0, out, t_start + off, r0, p, lane);
            if (has_r1) r2_moe_verify_1r_hoisted<5u, IS_UP>(X, sorted_r, w1, s1, out, t_start + off, r1, p, lane);
            off += 5u;
        } else if (rem == 4u) {
            r2_moe_verify_2r_hoisted<4u, IS_UP>(X, sorted_r, w0, s0, w1, s1, out, t_start + off, r0, r1, has_r1, p, lane);
            off += 4u;
        } else if (rem == 3u) {
            r2_moe_verify_2r_hoisted<3u, IS_UP>(X, sorted_r, w0, s0, w1, s1, out, t_start + off, r0, r1, has_r1, p, lane);
            off += 3u;
        } else if (rem == 2u) {
            r2_moe_verify_2r_hoisted<2u, IS_UP>(X, sorted_r, w0, s0, w1, s1, out, t_start + off, r0, r1, has_r1, p, lane);
            off += 2u;
        } else {
            r2_moe_verify_2r_hoisted<1u, IS_UP>(X, sorted_r, w0, s0, w1, s1, out, t_start + off, r0, r1, has_r1, p, lane);
            off += 1u;
        }
    }
}

kernel void moe_mxfp4_verify_up_r2(
    device const bfloat* X           [[buffer(0)]],
    device const uint32_t* offsets   [[buffer(1)]],
    device const uint32_t* sorted_r  [[buffer(2)]],
    device const uint2* work_tiles   [[buffer(3)]],
    device const uchar* up_w         [[buffer(4)]],
    device const uchar* up_s         [[buffer(5)]],
    device bfloat* mid               [[buffer(6)]],
    constant MoeVerifyR2Params& p    [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) { r2_moe_verify_dispatch<true>(X, offsets, sorted_r, work_tiles, up_w, up_s, mid, p, tgid, sg, lane); }

kernel void moe_mxfp4_verify_down_r2(
    device const bfloat* mid         [[buffer(0)]],
    device const uint32_t* offsets   [[buffer(1)]],
    device const uint32_t* sorted_r  [[buffer(2)]],
    device const uint2* work_tiles   [[buffer(3)]],
    device const uchar* down_w       [[buffer(4)]],
    device const uchar* down_s       [[buffer(5)]],
    device bfloat* out               [[buffer(6)]],
    constant MoeVerifyR2Params& p    [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) { r2_moe_verify_dispatch<false>(mid, offsets, sorted_r, work_tiles, down_w, down_s, out, p, tgid, sg, lane); }

// ============================================================================
// 8. Wave 4: 8 KB Narrow BN=32 Split-K=4 BF16 NAX Verify GEMM (M <= 16)
//    Doubles N-tile grid parallelism vs BN=64 (keeps all 80 GPU cores busy!)
//    Dispatch: grid = (ceil(N/32), ceil(M/16), 4), tg = (64, 1, 1) [2 SGs]
// ============================================================================
struct GemmSk4Bn32Params {
    int32_t M;
    int32_t N;
    int32_t K;
    uint32_t flags;
};

[[max_total_threads_per_threadgroup(64)]]
kernel void gemm_bf16_nax_16x32_sk4_r2(
    device bfloat* A              [[buffer(0)]],
    device bfloat* B              [[buffer(1)]],
    device float* P               [[buffer(2)]],
    constant GemmSk4Bn32Params& p [[buffer(3)]],
    uint3 tgid                    [[threadgroup_position_in_grid]]
) {
    uint nt = ((uint)p.N + 31u) >> 5;
    int32_t m0 = (int32_t)(tgid.y * 16u);
    int32_t n0 = (int32_t)(r2_stripe_bijection(tgid.x, nt) * 32u);
    if (m0 >= p.M || n0 >= p.N) return;

    int32_t qk = p.K >> 2;
    int32_t k0 = (int32_t)tgid.z * qk;

    constexpr auto desc = matmul2d_descriptor(16, 32, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<2>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A + (int64_t)k0, dextents<int32_t, 2>(qk, p.M), array<int32_t, 2>{1, p.K});
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B + (int64_t)k0, dextents<int32_t, 2>(qk, p.N), array<int32_t, 2>{1, p.K});
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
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

// ============================================================================
// 9. Wave 4: Fused Q8 Markov Top-64 Phase 2 for T > 0 DSpark Drafting!
//    Reduces partials[4096] from dspark_markov_top4_phase1_q8 directly into
//    LocalTopKOutput (64 entries) -> ZERO s_step_logits_ DRAM round-trip,
//    2x smaller Q8 Markov weights, 32x smaller Phase 2!
//    Dispatch: grid = (1, 1, 1), tg = (1024, 1, 1)
// ============================================================================
struct R2TopKEntry {
    float logit;
    uint32_t token_id;
};

struct R2LocalTopKOutput {
    float max_logit;
    float sum_exp;
    uint32_t count;
    uint32_t _pad;
    R2TopKEntry entries[64];
};

[[max_total_threads_per_threadgroup(1024)]]
kernel void dspark_markov_top64_phase2_r2(
    device const R2TopKEntry* partials [[buffer(0)]], // [4096] from dspark_markov_top4_phase1_q8
    device R2LocalTopKOutput* out      [[buffer(1)]], // [1]
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    // Each of 1024 threads holds 4 sorted partials (total = 4096 exact!)
    float tv[4];
    uint32_t ti[4];
    const uint base = tid * 4u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        R2TopKEntry e = partials[base + j];
        tv[j] = e.logit;
        ti[j] = e.token_id;
    }
    // Sort local 4 descending (already sorted by phase1, safeguard for robustness)
    for (uint i = 0u; i < 3u; ++i) {
        for (uint j = i + 1u; j < 4u; ++j) {
            if ((tv[j] > tv[i]) || (tv[j] == tv[i] && ti[j] < ti[i])) {
                float fv = tv[i]; uint32_t fi = ti[i];
                tv[i] = tv[j]; ti[i] = ti[j];
                tv[j] = fv; ti[j] = fi;
            }
        }
    }

    threadgroup float sm_val[32];
    threadgroup uint32_t sm_id[32];
    uint cur = 0u;

    for (uint k = 0u; k < 64u; ++k) {
        float bv = (cur < 4u) ? tv[cur] : -1e38f;
        uint32_t bi = (cur < 4u) ? ti[cur] : 0xFFFFFFFFu;
        float smax = simd_max(bv);
        uint32_t smin_id = simd_min((bv == smax) ? bi : 0xFFFFFFFFu);
        if (lane == 0u) { sm_val[sg] = smax; sm_id[sg] = smin_id; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tmax = simd_max(sm_val[lane]);
        uint32_t tmin_id = simd_min((sm_val[lane] == tmax) ? sm_id[lane] : 0xFFFFFFFFu);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            out[0].entries[k].logit = tmax;
            out[0].entries[k].token_id = tmin_id;
            if (k == 0u) out[0].max_logit = tmax;
        }
        if (cur < 4u && tv[cur] == tmax && ti[cur] == tmin_id) {
            cur++;
        }
    }
    if (tid == 0u) {
        out[0].sum_exp = 0.0f;
        out[0].count = 64u;
    }
}

// ============================================================================
// 10. Wave 4: Multi-Slot Continuous Batching QK-Norm/RoPE/KV + GQA-8 FlashDecode
//     Bit-exact identical math to single-slot c1 kernels -> exact c1 == c4!
//     Slot KV stride = HK * kv_cap * 128 elements per slot.
// ============================================================================
struct SlotAttnParams {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t kv_cap;
    uint32_t window_size;
    uint32_t is_local;
    uint32_t num_splits;
    float scale;
    float rope_theta;
    float eps;
    uint32_t slot_ids[16];
    uint32_t slot_pos[16];
};

// Dispatch: grid = (HQ + HK, B, 1), tg = (32, 1, 1)
kernel void qk_norm_rope_kv_write_slots_r2(
    device const bfloat* qkv    [[buffer(0)]],
    device const float* q_norm_w [[buffer(1)]],
    device const float* k_norm_w [[buffer(2)]],
    device bfloat* q_out        [[buffer(3)]],
    device bfloat* k_cache      [[buffer(4)]], // [num_slots, HK, kv_cap, 128]
    device bfloat* v_cache      [[buffer(5)]], // [num_slots, HK, kv_cap, 128]
    constant SlotAttnParams& p  [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]]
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
        float freq0 = 1.0f / metal::precise::pow(p.rope_theta, (float)i0 * (1.0f / 128.0f));
        float freq1 = 1.0f / metal::precise::pow(p.rope_theta, (float)i1 * (1.0f / 128.0f));
        float ang0 = (float)pos * freq0;
        float ang1 = (float)pos * freq1;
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
        uint kv_pos = (p.is_local != 0u) ? (pos % p.kv_cap) : pos;
        uint64_t slot_stride = (uint64_t)p.HK * (uint64_t)p.kv_cap * 128ull;
        uint64_t kv_off = (uint64_t)slot * slot_stride + ((uint64_t)kh * (uint64_t)p.kv_cap + (uint64_t)kv_pos) * 128ull;
        device bfloat* kdst = k_cache + kv_off;
        kdst[i0] = (bfloat)a0;     kdst[i0 + 1u] = (bfloat)a1;
        kdst[i1] = (bfloat)b0;     kdst[i1 + 1u] = (bfloat)b1;

        device const bfloat* vsrc = row + (uint64_t)(p.HQ + p.HK + kh) * 128ull;
        device bfloat* vdst = v_cache + kv_off;
        vdst[i0] = vsrc[i0];       vdst[i0 + 1u] = vsrc[i0 + 1u];
        vdst[i1] = vsrc[i1];       vdst[i1 + 1u] = vsrc[i1 + 1u];
    }
}

// Multi-Slot GQA-8 Shared-KV Split-K FlashDecode (HQ == 8 * HK)
// Dispatch: grid = (HK, B, num_splits), tg = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void flash_decode_d128_gqa8_slots_r2(
    device const bfloat* Q      [[buffer(0)]], // [B, HQ, 128]
    device const bfloat* k_cache [[buffer(1)]], // [num_slots, HK, kv_cap, 128]
    device const bfloat* v_cache [[buffer(2)]], // [num_slots, HK, kv_cap, 128]
    device float* partial_out   [[buffer(3)]], // [B, HQ, num_splits, 128]
    device float* partial_ml    [[buffer(4)]], // [B, HQ, num_splits, 2]
    constant SlotAttnParams& p  [[buffer(5)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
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
    uint64_t slot_stride = (uint64_t)p.HK * (uint64_t)p.kv_cap * 128ull;
    uint64_t kh_base = (uint64_t)slot * slot_stride + (uint64_t)kh * (uint64_t)p.kv_cap * 128ull;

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

// Multi-Slot Fallback Split-K FlashDecode (when HQ != 8 * HK)
// Dispatch: grid = (HQ, B, num_splits), tg = (128, 1, 1)
kernel void flash_decode_d128_slots_r2(
    device const bfloat* Q      [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device float* partial_out   [[buffer(3)]],
    device float* partial_ml    [[buffer(4)]],
    constant SlotAttnParams& p  [[buffer(5)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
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
    uint64_t slot_stride = (uint64_t)p.HK * (uint64_t)p.kv_cap * 128ull;
    uint64_t kh_base = (uint64_t)slot * slot_stride + (uint64_t)kh * (uint64_t)p.kv_cap * 128ull;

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
        if (lane == 0u) { partial_ml[ml_idx] = gm; partial_ml[ml_idx + 1u] = gl; }
    }
}

// ============================================================================
// 11. Move 37C: Zero-RDMA Whole-Expert Prefill EP Load Balancer (B > 64)
//     Uses already-resident ep_rep hot peer experts to balance token/tile load
//     across Rank 0 & Rank 1 deterministically in ~15 us with ZERO RDMA!
//     Preserves full BM=128 NAX tile density by moving whole experts (LPT).
//     Dispatch: grid = (1, 1, 1), tg = (256, 1, 1)
// ============================================================================
struct RouterPrefillBalParams {
    uint32_t B;
    uint32_t E;     // 256
    uint32_t top_k; // 8
    uint32_t rank;  // 0 or 1
};

[[max_total_threads_per_threadgroup(256)]]
kernel void router_ep_balance_prefill_r2(
    device uint32_t* local_eid            [[buffer(0)]], // [B * 8] in: global eid, out: local slot or 0xFFFFFFFF
    device float* topk_w                  [[buffer(1)]], // [B * 8] in: raw w, out: w if owned else 0.0
    device const uint32_t* rep_map        [[buffer(2)]], // [E] packed (slot_r1 << 16) | slot_r0
    constant RouterPrefillBalParams& p    [[buffer(3)]],
    uint tid                              [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint cnt[256];
    threadgroup uint32_t my_slot[256];

    if (tid < 256u) {
        atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
        my_slot[tid] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_routes = p.B * p.top_k;
    for (uint r = tid; r < total_routes; r += 256u) {
        uint g = local_eid[r];
        if (g < p.E) atomic_fetch_add_explicit(&cnt[g], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint load0 = 0u, load1 = 0u;
        uint rep_eids[64];
        uint rep_cnts[64];
        uint n_rep = 0u;

        // Pass 1: count non-replicated expert load on each rank (weighted by BM=128 tile cost = ceil(c/128)*128 + c)
        for (uint g = 0u; g < p.E; ++g) {
            uint c = atomic_load_explicit(&cnt[g], memory_order_relaxed);
            if (c == 0u) continue;
            uint packed = rep_map[g];
            uint s0 = packed & 0xFFFFu;
            uint s1 = packed >> 16;
            uint cost = ((c + 127u) & ~127u) + c;
            if (s0 != 0xFFFFu && s1 == 0xFFFFu) {
                load0 += cost;
                if (p.rank == 0u) my_slot[g] = s0;
            } else if (s1 != 0xFFFFu && s0 == 0xFFFFu) {
                load1 += cost;
                if (p.rank == 1u) my_slot[g] = s1;
            } else if (s0 != 0xFFFFu && s1 != 0xFFFFu && n_rep < 64u) {
                rep_eids[n_rep] = g;
                rep_cnts[n_rep] = cost;
                n_rep++;
            }
        }

        // Insertion sort replicated experts descending by cost (LPT makespan heuristic, <= 64 items!)
        for (uint i = 1u; i < n_rep; ++i) {
            uint kg = rep_eids[i], kc = rep_cnts[i];
            int j = (int)i - 1;
            while (j >= 0 && rep_cnts[j] < kc) {
                rep_eids[j + 1] = rep_eids[j];
                rep_cnts[j + 1] = rep_cnts[j];
                --j;
            }
            rep_eids[j + 1] = kg;
            rep_cnts[j + 1] = kc;
        }

        // Pass 2: greedily assign heaviest replicated experts to argmin(load0, load1) deterministically!
        for (uint i = 0u; i < n_rep; ++i) {
            uint g = rep_eids[i];
            uint cost = rep_cnts[i];
            uint packed = rep_map[g];
            uint s0 = packed & 0xFFFFu;
            uint s1 = packed >> 16;
            if (load0 <= load1) {
                load0 += cost;
                if (p.rank == 0u) my_slot[g] = s0;
            } else {
                load1 += cost;
                if (p.rank == 1u) my_slot[g] = s1;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = tid; r < total_routes; r += 256u) {
        uint g = local_eid[r];
        uint s = (g < p.E) ? my_slot[g] : 0xFFFFFFFFu;
        local_eid[r] = s;
        if (s == 0xFFFFFFFFu) topk_w[r] = 0.0f;
    }
}

// ============================================================================
// 12. Move 37D: Zero-Copy GPU-Fused DSpark RMSNorm (for TP=2 Ping-Pong Stream!)
//     Sums (delta_a + delta_b) from RDMA send/recv slots directly on 80 GPU cores
//     -> 1 barrier for all 10 AllReduces across 5 DSpark layers + 0 CPU NEON adds!
//     Dispatch: grid = (B, 1, 1), tg = (256, 1, 1)
// ============================================================================
struct DsparkRmsZcParams {
    uint32_t B;
    uint32_t H;
    uint32_t _pad;
    float eps;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void dspark_rms_norm_zc_r2(
    device bfloat* h_io            [[buffer(0)]],
    device const bfloat* delta_a   [[buffer(1)]],
    device const bfloat* delta_b   [[buffer(2)]],
    device const bfloat* norm_w    [[buffer(3)]],
    device bfloat* y_out           [[buffer(4)]],
    constant DsparkRmsZcParams& p  [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint64_t row = (uint64_t)b * (uint64_t)p.H;
    device bfloat* hp = h_io + row;
    device const bfloat* da = delta_a + row;
    device const bfloat* db = delta_b + row;
    device bfloat* yp = y_out + row;

    threadgroup float sm[8];
    float ss = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 hv = float4(*(device const bfloat4*)(hp + i));
        float4 ds = float4(*(device const bfloat4*)(da + i)) + float4(*(device const bfloat4*)(db + i));
        float4 dv = float4(bfloat4((bfloat)ds.x, (bfloat)ds.y, (bfloat)ds.z, (bfloat)ds.w));
        float4 s  = hv + dv;
        bfloat4 sb = bfloat4((bfloat)s.x, (bfloat)s.y, (bfloat)s.z, (bfloat)s.w);
        *(device bfloat4*)(hp + i) = sb;
        float4 sf = float4(sb);
        ss += dot(sf, sf);
    }
    float inv_rms = metal::precise::rsqrt(block_sum<256>(ss, sm, lane, sg) / (float)p.H + p.eps);
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 hv = float4(*(device const bfloat4*)(hp + i));
        float4 wv = float4(*(device const bfloat4*)(norm_w + i));
        float4 o  = hv * inv_rms * wv;
        *(device bfloat4*)(yp + i) = bfloat4((bfloat)o.x, (bfloat)o.y, (bfloat)o.z, (bfloat)o.w);
    }
}

// ============================================================================
// 13. Wave 5B: Zero-Branch M=4 2-Row-Per-SG BF16 GEMV (for c4 Continuous Batching!)
//     Exact same k=lane*8..K reduction order as gemv_bf16_b1 -> 100% bit-exact c1==c4!
//     Loads X[0..3] ONCE per 2 weight rows, 0 inner-loop branches!
//     Dispatch: grid = (ceil(N/4), 1, 1), tg = (64, 1, 1) [2 SGs x 2 rows/SG = 4 rows/TG]
// ============================================================================
struct GemvM4R2Params {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t flags;
};

[[max_total_threads_per_threadgroup(64)]]
kernel void gemv_bf16_m4_2r_r2(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]],
    device bfloat* Y           [[buffer(2)]],
    constant GemvM4R2Params& p [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row0 = r2_stripe_bijection(tgid.x, num_tiles) * 4u + sg * 2u;
    if (row0 >= p.N) return;
    bool has_r1 = (row0 + 1u) < p.N;
    uint row1 = has_r1 ? (row0 + 1u) : row0;

    uint64_t K64 = (uint64_t)p.K;
    uint64_t N64 = (uint64_t)p.N;
    device const bfloat* wA = W + (uint64_t)row0 * K64;
    device const bfloat* wB = W + (uint64_t)row1 * K64;
    device const bfloat* x0 = X + 0ull * K64;
    device const bfloat* x1 = X + 1ull * K64;
    device const bfloat* x2 = X + 2ull * K64;
    device const bfloat* x3 = X + 3ull * K64;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 wrA = *(device const ulong2*)(wA + k);
        ulong2 wrB = *(device const ulong2*)(wB + k);
        float4 wA0 = float4(as_type<bfloat4>(wrA.x)), wA1 = float4(as_type<bfloat4>(wrA.y));
        float4 wB0 = float4(as_type<bfloat4>(wrB.x)), wB1 = float4(as_type<bfloat4>(wrB.y));
        { ulong2 xr = *(device const ulong2*)(x0 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a0 += dot(wA0, xl) + dot(wA1, xh); c0 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x1 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a1 += dot(wA0, xl) + dot(wA1, xh); c1 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x2 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a2 += dot(wA0, xl) + dot(wA1, xh); c2 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x3 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a3 += dot(wA0, xl) + dot(wA1, xh); c3 += dot(wB0, xl) + dot(wB1, xh); }
    }
    bool do_relu2 = ((p.flags & 1u) != 0u);
    float r0 = simd_sum(a0), r1 = simd_sum(a1), r2 = simd_sum(a2), r3 = simd_sum(a3);
    float s0 = simd_sum(c0), s1 = simd_sum(c1), s2 = simd_sum(c2), s3 = simd_sum(c3);
    if (do_relu2) {
        r0 = relu2_f32((float)(bfloat)r0); r1 = relu2_f32((float)(bfloat)r1);
        r2 = relu2_f32((float)(bfloat)r2); r3 = relu2_f32((float)(bfloat)r3);
        s0 = relu2_f32((float)(bfloat)s0); s1 = relu2_f32((float)(bfloat)s1);
        s2 = relu2_f32((float)(bfloat)s2); s3 = relu2_f32((float)(bfloat)s3);
    }
    if (lane == 0u) {
        Y[0ull * N64 + row0] = (bfloat)r0; Y[1ull * N64 + row0] = (bfloat)r1;
        Y[2ull * N64 + row0] = (bfloat)r2; Y[3ull * N64 + row0] = (bfloat)r3;
        if (has_r1) {
            Y[0ull * N64 + row1] = (bfloat)s0; Y[1ull * N64 + row1] = (bfloat)s1;
            Y[2ull * N64 + row1] = (bfloat)s2; Y[3ull * N64 + row1] = (bfloat)s3;
        }
    }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void gemv_bf16_f32_m4_2r_r2(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]],
    device float* Y            [[buffer(2)]],
    constant GemvM4R2Params& p [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row0 = r2_stripe_bijection(tgid.x, num_tiles) * 4u + sg * 2u;
    if (row0 >= p.N) return;
    bool has_r1 = (row0 + 1u) < p.N;
    uint row1 = has_r1 ? (row0 + 1u) : row0;

    uint64_t K64 = (uint64_t)p.K;
    uint64_t N64 = (uint64_t)p.N;
    device const bfloat* wA = W + (uint64_t)row0 * K64;
    device const bfloat* wB = W + (uint64_t)row1 * K64;
    device const bfloat* x0 = X + 0ull * K64;
    device const bfloat* x1 = X + 1ull * K64;
    device const bfloat* x2 = X + 2ull * K64;
    device const bfloat* x3 = X + 3ull * K64;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 wrA = *(device const ulong2*)(wA + k);
        ulong2 wrB = *(device const ulong2*)(wB + k);
        float4 wA0 = float4(as_type<bfloat4>(wrA.x)), wA1 = float4(as_type<bfloat4>(wrA.y));
        float4 wB0 = float4(as_type<bfloat4>(wrB.x)), wB1 = float4(as_type<bfloat4>(wrB.y));
        { ulong2 xr = *(device const ulong2*)(x0 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a0 += dot(wA0, xl) + dot(wA1, xh); c0 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x1 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a1 += dot(wA0, xl) + dot(wA1, xh); c1 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x2 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a2 += dot(wA0, xl) + dot(wA1, xh); c2 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x3 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a3 += dot(wA0, xl) + dot(wA1, xh); c3 += dot(wB0, xl) + dot(wB1, xh); }
    }
    float r0 = simd_sum(a0), r1 = simd_sum(a1), r2 = simd_sum(a2), r3 = simd_sum(a3);
    float s0 = simd_sum(c0), s1 = simd_sum(c1), s2 = simd_sum(c2), s3 = simd_sum(c3);
    if (lane == 0u) {
        Y[0ull * N64 + row0] = r0; Y[1ull * N64 + row0] = r1;
        Y[2ull * N64 + row0] = r2; Y[3ull * N64 + row0] = r3;
        if (has_r1) {
            Y[0ull * N64 + row1] = s0; Y[1ull * N64 + row1] = s1;
            Y[2ull * N64 + row1] = s2; Y[3ull * N64 + row1] = s3;
        }
    }
}
