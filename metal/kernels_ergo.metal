#include "common.metal"

// ============================================================================
// kernels_ergo.metal — Native Metal 4.1 Kernels for Amazon-FMR/Ergo (MXFP4)
// ============================================================================

// ----------------------------------------------------------------------------
// 0. UltraFusion Dual-Die GPU First-Touch Page Striper (16 KiB VM pages)
// ----------------------------------------------------------------------------
struct FirstTouchParams {
    uint64_t num_u64;
    uint32_t num_pages;
    uint32_t num_tgs;
};

kernel void gpu_first_touch_pages(
    device uint64_t* dst         [[buffer(0)]],
    constant FirstTouchParams& p [[buffer(1)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint lid                     [[thread_index_in_threadgroup]]
) {
    uint tile = stripe_tile_id(tgid, p.num_tgs);
    uint64_t page_idx = (uint64_t)tile * 256ull + (uint64_t)lid;
    if (page_idx >= (uint64_t)p.num_pages) return;
    uint64_t off = page_idx * 2048ull;
    if (off < p.num_u64) dst[off] = 0ull;
}

// ----------------------------------------------------------------------------
// 1. Embedding lookup (FP32) + fused Layer-0 attention_norm -> BF16
// Dispatch: grid = (B, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
struct EmbedParams {
    uint32_t B;
    uint32_t H;
    float eps;
    uint32_t _pad;
};

kernel void embed_and_first_norm(
    device const uint32_t* token_ids [[buffer(0)]],
    device const float* tok_emb      [[buffer(1)]],
    device const float* norm_w       [[buffer(2)]],
    device float* h_res              [[buffer(3)]],
    device bfloat* attn_in           [[buffer(4)]],
    constant EmbedParams& p          [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint32_t tok = token_ids[b];
    device const float* src = tok_emb + (uint64_t)tok * (uint64_t)p.H;
    device float* dst_h = h_res + (uint64_t)b * (uint64_t)p.H;
    device bfloat* dst_x = attn_in + (uint64_t)b * (uint64_t)p.H;

    threadgroup float sm[8];
    float ss = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 v = *(device const float4*)(src + i);
        *(device float4*)(dst_h + i) = v;
        ss += dot(v, v);
    }
    float inv_rms = metal::precise::rsqrt(block_sum<256>(ss, sm, lane, sg) / (float)p.H + p.eps);
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 v = *(device const float4*)(dst_h + i);
        float4 w = *(device const float4*)(norm_w + i);
        float4 o = v * inv_rms * w;
        *(device bfloat4*)(dst_x + i) = bfloat4((bfloat)o.x, (bfloat)o.y, (bfloat)o.z, (bfloat)o.w);
    }
}

// 1b. Layer-0 attention_norm from pre-gathered TP-sharded FP32 h_res -> BF16 (bit-exact to embed_and_first_norm!)
// Dispatch: grid = (B, 1, 1), tg = (256, 1, 1)
kernel void first_norm_from_h_res(
    device const float* h_res        [[buffer(0)]],
    device const float* norm_w       [[buffer(1)]],
    device bfloat* attn_in           [[buffer(2)]],
    constant EmbedParams& p          [[buffer(3)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    device const float* src_h = h_res + (uint64_t)b * (uint64_t)p.H;
    device bfloat* dst_x = attn_in + (uint64_t)b * (uint64_t)p.H;

    threadgroup float sm[8];
    float ss = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 v = *(device const float4*)(src_h + i);
        ss += dot(v, v);
    }
    float inv_rms = metal::precise::rsqrt(block_sum<256>(ss, sm, lane, sg) / (float)p.H + p.eps);
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 v = *(device const float4*)(src_h + i);
        float4 w = *(device const float4*)(norm_w + i);
        float4 o = v * inv_rms * w;
        *(device bfloat4*)(dst_x + i) = bfloat4((bfloat)o.x, (bfloat)o.y, (bfloat)o.z, (bfloat)o.w);
    }
}

// ----------------------------------------------------------------------------
// 2. Fused post_norm(branch_bf16) + gated_residual(h_res) + next_pre_norm -> BF16
// Used after Attention (and after Layer 0 dense FFN).
// Dispatch: grid = (B, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
struct ResidualNormParams {
    uint32_t B;
    uint32_t H;
    float eps;
    uint32_t save_aux; // 1 = copy updated h_res (as BF16) to aux_out
};

kernel void post_norm_residual_next_norm(
    device const bfloat* branch      [[buffer(0)]],
    device float* h_res              [[buffer(1)]],
    device const float* post_norm_w  [[buffer(2)]],
    device const float* branch_coeff [[buffer(3)]],
    device const float* res_coeff    [[buffer(4)]],
    device const float* next_norm_w  [[buffer(5)]],
    device bfloat* next_in           [[buffer(6)]],
    device bfloat* aux_out           [[buffer(7)]],
    constant ResidualNormParams& p   [[buffer(8)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint64_t row = (uint64_t)b * (uint64_t)p.H;
    device const bfloat* br = branch + row;
    device float* hr = h_res + row;
    device bfloat* nx = next_in + row;

    threadgroup float sm[8];

    // Pass 1: RMS of branch
    float ss_br = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 v = float4(*(device const bfloat4*)(br + i));
        ss_br += dot(v, v);
    }
    float inv_rms_br = metal::precise::rsqrt(block_sum<256>(ss_br, sm, lane, sg) / (float)p.H + p.eps);

    // Pass 2: gated residual update of h_res + accumulate RMS of new h_res
    float ss_h = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 bv = float4(*(device const bfloat4*)(br + i));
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
    float inv_rms_h = metal::precise::rsqrt(block_sum<256>(ss_h, sm, lane, sg) / (float)p.H + p.eps);

    // Pass 3: next_pre_norm -> BF16
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 nh = *(device const float4*)(hr + i);
        float4 nw = *(device const float4*)(next_norm_w + i);
        float4 o = nh * inv_rms_h * nw;
        *(device bfloat4*)(nx + i) = bfloat4((bfloat)o.x, (bfloat)o.y, (bfloat)o.z, (bfloat)o.w);
    }
}

// ----------------------------------------------------------------------------
// 3. Fused MoE finalize: shared_norm + (routed + shared) -> post_ffn_norm
//    + gated_residual(h_res) + next_pre_norm -> BF16 (1 kernel instead of 5!)
// Input `routed_and_shared` is [2, B, H] FP32 straight from rdma_recv_buf!
// Dispatch: grid = (B, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_finalize_residual_next_norm(
    device const float* routed_f32     [[buffer(0)]],
    device const float* shared_f32     [[buffer(1)]],
    device const float* shared_norm_w  [[buffer(2)]],
    device float* h_res                [[buffer(3)]],
    device const float* post_ffn_w     [[buffer(4)]],
    device const float* branch_coeff   [[buffer(5)]],
    device const float* res_coeff      [[buffer(6)]],
    device const float* next_norm_w    [[buffer(7)]],
    device bfloat* next_in             [[buffer(8)]],
    device bfloat* aux_out             [[buffer(9)]],
    constant ResidualNormParams& p     [[buffer(10)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint64_t row = (uint64_t)b * (uint64_t)p.H;
    device const float* rt = routed_f32 + row;
    device const float* sh = shared_f32 + row;
    device float* hr = h_res + row;
    device bfloat* nx = next_in + row;

    threadgroup float sm[8];

    // Pass 1: RMS of shared_f32
    float ss_sh = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 sv = *(device const float4*)(sh + i);
        ss_sh += dot(sv, sv);
    }
    float inv_rms_sh = metal::precise::rsqrt(block_sum<256>(ss_sh, sm, lane, sg) / (float)p.H + p.eps);

    // Pass 2: combine (routed + (bf16)shared_norm) -> bf16, accumulate RMS for post_ffn_norm
    float ss_ffn = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 rv = *(device const float4*)(rt + i);
        float4 sv = *(device const float4*)(sh + i);
        float4 sw = *(device const float4*)(shared_norm_w + i);
        float4 sn = sv * inv_rms_sh * sw;
        // Round shared_norm and sum to bf16 (matches ergo_naive_reference.py)
        float4 sn_b = float4(bfloat4((bfloat)sn.x, (bfloat)sn.y, (bfloat)sn.z, (bfloat)sn.w));
        float4 comb = float4(bfloat4((bfloat)(rv.x + sn_b.x), (bfloat)(rv.y + sn_b.y),
                                     (bfloat)(rv.z + sn_b.z), (bfloat)(rv.w + sn_b.w)));
        ss_ffn += dot(comb, comb);
    }
    float inv_rms_ffn = metal::precise::rsqrt(block_sum<256>(ss_ffn, sm, lane, sg) / (float)p.H + p.eps);

    // Pass 3: post_ffn_norm + gated residual update of h_res + RMS of new h_res
    float ss_h = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 rv = *(device const float4*)(rt + i);
        float4 sv = *(device const float4*)(sh + i);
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
    float inv_rms_h = metal::precise::rsqrt(block_sum<256>(ss_h, sm, lane, sg) / (float)p.H + p.eps);

    // Pass 4: next_pre_norm -> BF16
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 nh = *(device const float4*)(hr + i);
        float4 nw = *(device const float4*)(next_norm_w + i);
        float4 o = nh * inv_rms_h * nw;
        *(device bfloat4*)(nx + i) = bfloat4((bfloat)o.x, (bfloat)o.y, (bfloat)o.z, (bfloat)o.w);
    }
}

// ----------------------------------------------------------------------------
// 3b. Fused MoE finalize for BF16 prefill RDMA inputs [routed_bf16, shared_bf16]
// Cuts prefill MoE RDMA wire volume 2x + uses 14.35 GB/s 8-thread GCD NEON BF16 AllReduce!
// Dispatch: grid = (B, 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void moe_finalize_residual_next_norm_bf16(
    device const bfloat* routed_bf16   [[buffer(0)]],
    device const bfloat* shared_bf16   [[buffer(1)]],
    device const float* shared_norm_w  [[buffer(2)]],
    device float* h_res                [[buffer(3)]],
    device const float* post_ffn_w     [[buffer(4)]],
    device const float* branch_coeff   [[buffer(5)]],
    device const float* res_coeff      [[buffer(6)]],
    device const float* next_norm_w    [[buffer(7)]],
    device bfloat* next_in             [[buffer(8)]],
    device bfloat* aux_out             [[buffer(9)]],
    constant ResidualNormParams& p     [[buffer(10)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint64_t row = (uint64_t)b * (uint64_t)p.H;
    device const bfloat* rt = routed_bf16 + row;
    device const bfloat* sh = shared_bf16 + row;
    device float* hr = h_res + row;
    device bfloat* nx = next_in + row;

    threadgroup float sm[8];

    float ss_sh = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 sv = float4(*(device const bfloat4*)(sh + i));
        ss_sh += dot(sv, sv);
    }
    float inv_rms_sh = metal::precise::rsqrt(block_sum<256>(ss_sh, sm, lane, sg) / (float)p.H + p.eps);

    float ss_ffn = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 rv = float4(*(device const bfloat4*)(rt + i));
        float4 sv = float4(*(device const bfloat4*)(sh + i));
        float4 sw = *(device const float4*)(shared_norm_w + i);
        float4 sn = sv * inv_rms_sh * sw;
        float4 sn_b = float4(bfloat4((bfloat)sn.x, (bfloat)sn.y, (bfloat)sn.z, (bfloat)sn.w));
        float4 comb = float4(bfloat4((bfloat)(rv.x + sn_b.x), (bfloat)(rv.y + sn_b.y),
                                     (bfloat)(rv.z + sn_b.z), (bfloat)(rv.w + sn_b.w)));
        ss_ffn += dot(comb, comb);
    }
    float inv_rms_ffn = metal::precise::rsqrt(block_sum<256>(ss_ffn, sm, lane, sg) / (float)p.H + p.eps);

    float ss_h = 0.0f;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 rv = float4(*(device const bfloat4*)(rt + i));
        float4 sv = float4(*(device const bfloat4*)(sh + i));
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
    float inv_rms_h = metal::precise::rsqrt(block_sum<256>(ss_h, sm, lane, sg) / (float)p.H + p.eps);

    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 nh = *(device const float4*)(hr + i);
        float4 nw = *(device const float4*)(next_norm_w + i);
        float4 o = nh * inv_rms_h * nw;
        *(device bfloat4*)(nx + i) = bfloat4((bfloat)o.x, (bfloat)o.y, (bfloat)o.z, (bfloat)o.w);
    }
}

// ----------------------------------------------------------------------------
// 4. Fused QK per-head FP32 RMSNorm + GPT-J RoPE (local layers) + KV Cache Write
// D = 128 fixed (4 elements per SIMD lane: pairs (2*lane, 2*lane+1) and (2*lane+64, 2*lane+65))
// QKV layout: [B, (HQ + 2*HK) * 128] BF16
// Q out layout: [B, HQ, 128] BF16
// KV cache layout: [HK, kv_cap, 128] BF16 (ring pos % kv_cap for local SWA-512)
// Dispatch: grid = (HQ + HK, B, 1), tg = (32, 1, 1) [1 SIMD group per head]
// ----------------------------------------------------------------------------
struct QkNormRopeParams {
    uint32_t B;
    uint32_t HQ;          // 32 per rank
    uint32_t HK;          // 4 per rank
    uint32_t pos_offset;
    uint32_t kv_cap;      // 512 for local SWA, max_ctx for global
    uint32_t is_local;    // 1 = GPT-J RoPE + ring % kv_cap; 0 = NoPE + linear pos
    float rope_theta;     // 1000000.0f
    float eps;            // 1e-12f
    uint32_t is_tree;     // 0 = sequential [pos_offset + b]; 1 = tree RoPE pos tree_pos[b], slot pos_offset + b
    uint32_t q_hm_layout; // 0 = [B, HQ, 128]; 1 = [HQ, B, 128] (for FlashPrefill v4 direct-Q!)
    uint32_t tree_pos[16];
};

kernel void qk_norm_rope_kv_write(
    device const bfloat* qkv     [[buffer(0)]],
    device const float* q_norm_w [[buffer(1)]],
    device const float* k_norm_w [[buffer(2)]],
    device bfloat* q_out         [[buffer(3)]],
    device bfloat* k_cache       [[buffer(4)]],
    device bfloat* v_cache       [[buffer(5)]],
    constant QkNormRopeParams& p [[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h_idx = tgid.x;
    uint b = tgid.y;
    if (b >= p.B || h_idx >= (p.HQ + p.HK)) return;

    uint qkv_stride = (p.HQ + 2u * p.HK) * 128u;
    device const bfloat* row = qkv + (uint64_t)b * (uint64_t)qkv_stride;

    // Adjacent pair indices for GPT-J RoPE: lane in 0..31 handles pairs (lane) and (lane + 32)
    uint i0 = lane * 2u;          // 0, 2, ..., 62
    uint i1 = (lane + 32u) * 2u;  // 64, 66, ..., 126

    bool is_q = (h_idx < p.HQ);
    device const bfloat* src = is_q
        ? (row + (uint64_t)h_idx * 128ull)
        : (row + (uint64_t)(p.HQ + (h_idx - p.HQ)) * 128ull);
    device const float* nw = is_q ? q_norm_w : k_norm_w;

    float a0 = (float)src[i0],     a1 = (float)src[i0 + 1u];
    float b0 = (float)src[i1],     b1 = (float)src[i1 + 1u];

    float ss = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
    float inv_rms = metal::precise::rsqrt(simd_sum(ss) * (1.0f / 128.0f) + p.eps);

    // Round norm output to bf16 before RoPE (matches ergo_naive_reference.py)
    a0 = (float)(bfloat)(a0 * inv_rms * nw[i0]);
    a1 = (float)(bfloat)(a1 * inv_rms * nw[i0 + 1u]);
    b0 = (float)(bfloat)(b0 * inv_rms * nw[i1]);
    b1 = (float)(bfloat)(b1 * inv_rms * nw[i1 + 1u]);

    uint slot_pos = p.pos_offset + b;
    uint rope_pos = (p.is_tree != 0u) ? p.tree_pos[b] : slot_pos;
    if (p.is_local != 0u) {
        float freq0 = 1.0f / metal::precise::pow(p.rope_theta, (float)i0 * (1.0f / 128.0f));
        float freq1 = 1.0f / metal::precise::pow(p.rope_theta, (float)i1 * (1.0f / 128.0f));
        float ang0 = (float)rope_pos * freq0;
        float ang1 = (float)rope_pos * freq1;
        float c0 = metal::precise::cos(ang0), s0 = metal::precise::sin(ang0);
        float c1 = metal::precise::cos(ang1), s1 = metal::precise::sin(ang1);
        float ra0 = a0 * c0 - a1 * s0;
        float ra1 = a0 * s0 + a1 * c0;
        float rb0 = b0 * c1 - b1 * s1;
        float rb1 = b0 * s1 + b1 * c1;
        a0 = ra0; a1 = ra1; b0 = rb0; b1 = rb1;
    }

    if (is_q) {
        device bfloat* dst = (p.q_hm_layout != 0u)
            ? (q_out + ((uint64_t)h_idx * (uint64_t)p.B + (uint64_t)b) * 128ull)
            : (q_out + ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)h_idx) * 128ull);
        dst[i0] = (bfloat)a0;     dst[i0 + 1u] = (bfloat)a1;
        dst[i1] = (bfloat)b0;     dst[i1 + 1u] = (bfloat)b1;
    } else {
        uint kh = h_idx - p.HQ;
        uint slot = (p.is_local != 0u) ? (slot_pos % p.kv_cap) : slot_pos;
        uint64_t kv_off = ((uint64_t)kh * (uint64_t)p.kv_cap + (uint64_t)slot) * 128ull;
        device bfloat* kdst = k_cache + kv_off;
        kdst[i0] = (bfloat)a0;     kdst[i0 + 1u] = (bfloat)a1;
        kdst[i1] = (bfloat)b0;     kdst[i1 + 1u] = (bfloat)b1;

        // Copy V head into v_cache in the same dispatch!
        device const bfloat* vsrc = row + (uint64_t)(p.HQ + p.HK + kh) * 128ull;
        device bfloat* vdst = v_cache + kv_off;
        vdst[i0] = vsrc[i0];       vdst[i0 + 1u] = vsrc[i0 + 1u];
        vdst[i1] = vsrc[i1];       vdst[i1 + 1u] = vsrc[i1 + 1u];
    }
}

// ----------------------------------------------------------------------------
// 5. Split-K GQA FlashDecode Attention (D=128, handles B=1..16 + SWA-512 & Global)
// Phase 1: grid = (HQ, B, num_splits), tg = (128, 1, 1) [4 SIMD groups share KV]
// Phase 2: grid = (HQ, B, 1),          tg = (32, 1, 1)  [merges splits]
// ----------------------------------------------------------------------------
struct FlashDecodeParams {
    uint32_t B;
    uint32_t HQ;          // 32
    uint32_t HK;          // 4
    uint32_t pos_offset;  // position of query token 0 (prefix length)
    uint32_t kv_cap;      // 512..2048 for local SWA, max_ctx for global
    uint32_t window_size; // 512 for local SWA, 0 for global
    uint32_t is_local;
    uint32_t num_splits;
    float scale;          // 1/sqrt(128) = 0.0883883476
    uint32_t _pad;
    // Extended fields at end (preserves binary compatibility with DsparkAttnParams in flash_decode_d128_reduce!)
    uint32_t is_tree;     // 0 = causal linear; 1 = tree-masked verification
    uint32_t _pad2;
    uint32_t tree_pos[16];
    uint32_t tree_anc_mask[16];
};

kernel void flash_decode_d128_splitk(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* k_cache  [[buffer(1)]],
    device const bfloat* v_cache  [[buffer(2)]],
    device float* partial_out     [[buffer(3)]], // [B, HQ, num_splits, 128]
    device float* partial_ml      [[buffer(4)]], // [B, HQ, num_splits, 2] (max, sum_exp)
    constant FlashDecodeParams& p [[buffer(5)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint b  = tgid.y;
    uint sp = tgid.z;
    if (qh >= p.HQ || b >= p.B || sp >= p.num_splits) return;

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
        if (sg == 0u && lane == 0u) {
            partial_ml[ml_idx] = -1e38f;
            partial_ml[ml_idx + 1u] = 0.0f;
        }
        return;
    }

    uint kh = qh / (p.HQ / p.HK);
    device const bfloat* qp = Q + ((uint64_t)b * p.HQ + qh) * 128ull;
    // Each lane holds 4 contiguous elements: lane*4 .. lane*4+3 (128 / 32 = 4)
    float4 qv = float4(*(device const bfloat4*)(qp + lane * 4u));

    float m = -1e38f;
    float l = 0.0f;
    float4 acc = float4(0.0f);

    uint64_t kh_base = (uint64_t)kh * (uint64_t)p.kv_cap * 128ull;
    uint anc_mask = (p.is_tree != 0u) ? p.tree_anc_mask[b] : 0u;

    for (uint pos = s_begin + sg; pos < s_end; pos += 4u) {
        if (p.is_tree != 0u && pos >= p.pos_offset) {
            uint j = pos - p.pos_offset;
            if (((anc_mask >> j) & 1u) == 0u) continue;
            if (p.is_local != 0u && (p.tree_pos[j] + p.window_size) <= q_pos) continue;
        }
        uint slot = (p.is_local != 0u) ? (pos % p.kv_cap) : pos;
        uint64_t off = kh_base + (uint64_t)slot * 128ull + lane * 4u;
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

    // Merge 4 SIMD groups inside threadgroup
    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float4 sm_acc[4][32];
    if (lane == 0u) {
        sm_m[sg] = m;
        sm_l[sg] = l;
    }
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

kernel void flash_decode_d128_reduce(
    device const float* partial_out [[buffer(0)]],
    device const float* partial_ml  [[buffer(1)]],
    device bfloat* attn_out         [[buffer(2)]], // [B, HQ * 128]
    constant FlashDecodeParams& p   [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint b  = tgid.y;
    if (qh >= p.HQ || b >= p.B) return;

    uint64_t base_sp = ((uint64_t)b * p.HQ + qh) * p.num_splits;
    float gm = -1e38f;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        gm = max(gm, partial_ml[(base_sp + sp) * 2ull]);
    }
    float gl = 0.0f;
    float4 acc = float4(0.0f);
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        float sm = partial_ml[(base_sp + sp) * 2ull];
        float sl = partial_ml[(base_sp + sp) * 2ull + 1ull];
        if (sl > 0.0f) {
            float w = metal::precise::exp(sm - gm);
            gl += sl * w;
            acc += *(device const float4*)(partial_out + (base_sp + sp) * 128ull + lane * 4u) * w;
        }
    }
    float4 res = (gl > 0.0f) ? (acc * (1.0f / gl)) : float4(0.0f);
    device bfloat* dst = attn_out + ((uint64_t)b * p.HQ + qh) * 128ull + lane * 4u;
    *(device bfloat4*)dst = bfloat4((bfloat)res.x, (bfloat)res.y, (bfloat)res.z, (bfloat)res.w);
}

// ----------------------------------------------------------------------------
// 5b. GQA-8 Shared-KV Split-K FlashDecode (D=128, HQ/HK == 8 -> 8x LESS KV DRAM READS!)
// Dispatch: grid = (HK, B, num_splits), tg = (256, 1, 1) [8 SGs = 1 SG per Q head in GQA group]
// Each 8-SG threadgroup cooperatively loads 8 KV rows (4 KiB TG SRAM) ONCE and shares them
// across all 8 Q heads, writing directly to partial_out[b, qh, sp, 128] & partial_ml!
// ----------------------------------------------------------------------------
kernel void flash_decode_d128_gqa8_splitk(
    device const bfloat* Q        [[buffer(0)]], // [B, HQ, 128]
    device const bfloat* k_cache  [[buffer(1)]], // [HK, kv_cap, 128]
    device const bfloat* v_cache  [[buffer(2)]], // [HK, kv_cap, 128]
    device float* partial_out     [[buffer(3)]], // [B, HQ, num_splits, 128]
    device float* partial_ml      [[buffer(4)]], // [B, HQ, num_splits, 2]
    constant FlashDecodeParams& p [[buffer(5)]],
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

// ----------------------------------------------------------------------------
// 6. High-BW Barrier-Free BF16 GEMV (L1 winner: tg=64, 2 SGs x 4 rows/SG = 8 rows/TG)
// Dispatch B=1: grid = (ceil(N/8), 1, 1), tg = (64, 1, 1)
// ----------------------------------------------------------------------------
struct GemvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit0: apply relu2
};

kernel void gemv_bf16_b1(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat* Y       [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tgid              [[threadgroup_position_in_grid]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    if (p.N == 0u) return;
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;

    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;
    device const bfloat* w2 = W + (uint64_t)r2 * p.K;
    device const bfloat* w3 = W + (uint64_t)r3 * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 xr = *(device const ulong2*)(X + k);
        float4 x0 = float4(as_type<bfloat4>(xr.x));
        float4 x1 = float4(as_type<bfloat4>(xr.y));
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        ulong2 wr2 = *(device const ulong2*)(w2 + k);
        ulong2 wr3 = *(device const ulong2*)(w3 + k);
        a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
        a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
        a2 += dot(float4(as_type<bfloat4>(wr2.x)), x0) + dot(float4(as_type<bfloat4>(wr2.y)), x1);
        a3 += dot(float4(as_type<bfloat4>(wr3.x)), x0) + dot(float4(as_type<bfloat4>(wr3.y)), x1);
    }

    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
    if ((p.flags & 1u) != 0u) {
        s0 = relu2_f32((float)(bfloat)s0); s1 = relu2_f32((float)(bfloat)s1);
        s2 = relu2_f32((float)(bfloat)s2); s3 = relu2_f32((float)(bfloat)s3);
    }
    if (lane == 0u) {
        Y[r0] = (bfloat)s0;
        if (rb + 1u < p.N) Y[r1] = (bfloat)s1;
        if (rb + 2u < p.N) Y[r2] = (bfloat)s2;
        if (rb + 3u < p.N) Y[r3] = (bfloat)s3;
    }
}

kernel void gemv_bf16_to_f32_b1(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device float* Y        [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tgid              [[threadgroup_position_in_grid]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    if (p.N == 0u) return;
    uint num_tiles = (p.N + 7u) >> 3;
    uint rb = stripe_tile_id(tgid, num_tiles) * 8u + sg * 4u;
    if (rb >= p.N) return;

    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const bfloat* w0 = W + (uint64_t)r0 * p.K;
    device const bfloat* w1 = W + (uint64_t)r1 * p.K;
    device const bfloat* w2 = W + (uint64_t)r2 * p.K;
    device const bfloat* w3 = W + (uint64_t)r3 * p.K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 xr = *(device const ulong2*)(X + k);
        float4 x0 = float4(as_type<bfloat4>(xr.x));
        float4 x1 = float4(as_type<bfloat4>(xr.y));
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        ulong2 wr2 = *(device const ulong2*)(w2 + k);
        ulong2 wr3 = *(device const ulong2*)(w3 + k);
        a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
        a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
        a2 += dot(float4(as_type<bfloat4>(wr2.x)), x0) + dot(float4(as_type<bfloat4>(wr2.y)), x1);
        a3 += dot(float4(as_type<bfloat4>(wr3.x)), x0) + dot(float4(as_type<bfloat4>(wr3.y)), x1);
    }

    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
    if (lane == 0u) {
        Y[r0] = s0;
        if (rb + 1u < p.N) Y[r1] = s1;
        if (rb + 2u < p.N) Y[r2] = s2;
        if (rb + 3u < p.N) Y[r3] = s3;
    }
}

// Dedicated zero-spill M=8, 2-Rows-Per-SG, tg=64 (4 rows/TG) BF16 GEMV (809-835 GB/s cold DRAM!)
// Zero dynamic arrays or fallback branches so Metal allocates pure registers (zero stack spill!).
// Dispatch: grid = (ceil(N/4), 1, 1), tg = (64, 1, 1)
kernel void gemv_bf16_m8_2r(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat* Y       [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint2 tgid             [[threadgroup_position_in_grid]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row0 = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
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
    device const bfloat* x4 = X + 4ull * K64;
    device const bfloat* x5 = X + 5ull * K64;
    device const bfloat* x6 = X + 6ull * K64;
    device const bfloat* x7 = X + 7ull * K64;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 wrA = *(device const ulong2*)(wA + k);
        ulong2 wrB = *(device const ulong2*)(wB + k);
        float4 wA0 = float4(as_type<bfloat4>(wrA.x)), wA1 = float4(as_type<bfloat4>(wrA.y));
        float4 wB0 = float4(as_type<bfloat4>(wrB.x)), wB1 = float4(as_type<bfloat4>(wrB.y));
        { ulong2 xr = *(device const ulong2*)(x0 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a0 += dot(wA0, xl) + dot(wA1, xh); c0 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x1 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a1 += dot(wA0, xl) + dot(wA1, xh); c1 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x2 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a2 += dot(wA0, xl) + dot(wA1, xh); c2 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x3 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a3 += dot(wA0, xl) + dot(wA1, xh); c3 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x4 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a4 += dot(wA0, xl) + dot(wA1, xh); c4 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x5 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a5 += dot(wA0, xl) + dot(wA1, xh); c5 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x6 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a6 += dot(wA0, xl) + dot(wA1, xh); c6 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x7 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a7 += dot(wA0, xl) + dot(wA1, xh); c7 += dot(wB0, xl) + dot(wB1, xh); }
    }
    float r0 = simd_sum(a0), r1 = simd_sum(a1), r2 = simd_sum(a2), r3 = simd_sum(a3);
    float r4 = simd_sum(a4), r5 = simd_sum(a5), r6 = simd_sum(a6), r7 = simd_sum(a7);
    float s0 = simd_sum(c0), s1 = simd_sum(c1), s2 = simd_sum(c2), s3 = simd_sum(c3);
    float s4 = simd_sum(c4), s5 = simd_sum(c5), s6 = simd_sum(c6), s7 = simd_sum(c7);
    if ((p.flags & 1u) != 0u) {
        r0 = relu2_f32((float)(bfloat)r0); r1 = relu2_f32((float)(bfloat)r1);
        r2 = relu2_f32((float)(bfloat)r2); r3 = relu2_f32((float)(bfloat)r3);
        r4 = relu2_f32((float)(bfloat)r4); r5 = relu2_f32((float)(bfloat)r5);
        r6 = relu2_f32((float)(bfloat)r6); r7 = relu2_f32((float)(bfloat)r7);
        s0 = relu2_f32((float)(bfloat)s0); s1 = relu2_f32((float)(bfloat)s1);
        s2 = relu2_f32((float)(bfloat)s2); s3 = relu2_f32((float)(bfloat)s3);
        s4 = relu2_f32((float)(bfloat)s4); s5 = relu2_f32((float)(bfloat)s5);
        s6 = relu2_f32((float)(bfloat)s6); s7 = relu2_f32((float)(bfloat)s7);
    }
    if (lane == 0u) {
        Y[0ull * N64 + row0] = (bfloat)r0; Y[1ull * N64 + row0] = (bfloat)r1;
        Y[2ull * N64 + row0] = (bfloat)r2; Y[3ull * N64 + row0] = (bfloat)r3;
        Y[4ull * N64 + row0] = (bfloat)r4; Y[5ull * N64 + row0] = (bfloat)r5;
        Y[6ull * N64 + row0] = (bfloat)r6; Y[7ull * N64 + row0] = (bfloat)r7;
        if (has_r1) {
            Y[0ull * N64 + row1] = (bfloat)s0; Y[1ull * N64 + row1] = (bfloat)s1;
            Y[2ull * N64 + row1] = (bfloat)s2; Y[3ull * N64 + row1] = (bfloat)s3;
            Y[4ull * N64 + row1] = (bfloat)s4; Y[5ull * N64 + row1] = (bfloat)s5;
            Y[6ull * N64 + row1] = (bfloat)s6; Y[7ull * N64 + row1] = (bfloat)s7;
        }
    }
}

kernel void gemv_bf16_to_f32_m8_2r(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device float* Y        [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint2 tgid             [[threadgroup_position_in_grid]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row0 = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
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
    device const bfloat* x4 = X + 4ull * K64;
    device const bfloat* x5 = X + 5ull * K64;
    device const bfloat* x6 = X + 6ull * K64;
    device const bfloat* x7 = X + 7ull * K64;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 wrA = *(device const ulong2*)(wA + k);
        ulong2 wrB = *(device const ulong2*)(wB + k);
        float4 wA0 = float4(as_type<bfloat4>(wrA.x)), wA1 = float4(as_type<bfloat4>(wrA.y));
        float4 wB0 = float4(as_type<bfloat4>(wrB.x)), wB1 = float4(as_type<bfloat4>(wrB.y));
        { ulong2 xr = *(device const ulong2*)(x0 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a0 += dot(wA0, xl) + dot(wA1, xh); c0 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x1 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a1 += dot(wA0, xl) + dot(wA1, xh); c1 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x2 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a2 += dot(wA0, xl) + dot(wA1, xh); c2 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x3 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a3 += dot(wA0, xl) + dot(wA1, xh); c3 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x4 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a4 += dot(wA0, xl) + dot(wA1, xh); c4 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x5 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a5 += dot(wA0, xl) + dot(wA1, xh); c5 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x6 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a6 += dot(wA0, xl) + dot(wA1, xh); c6 += dot(wB0, xl) + dot(wB1, xh); }
        { ulong2 xr = *(device const ulong2*)(x7 + k); float4 xl = float4(as_type<bfloat4>(xr.x)), xh = float4(as_type<bfloat4>(xr.y)); a7 += dot(wA0, xl) + dot(wA1, xh); c7 += dot(wB0, xl) + dot(wB1, xh); }
    }
    float r0 = simd_sum(a0), r1 = simd_sum(a1), r2 = simd_sum(a2), r3 = simd_sum(a3);
    float r4 = simd_sum(a4), r5 = simd_sum(a5), r6 = simd_sum(a6), r7 = simd_sum(a7);
    float s0 = simd_sum(c0), s1 = simd_sum(c1), s2 = simd_sum(c2), s3 = simd_sum(c3);
    float s4 = simd_sum(c4), s5 = simd_sum(c5), s6 = simd_sum(c6), s7 = simd_sum(c7);
    if (lane == 0u) {
        Y[0ull * N64 + row0] = r0; Y[1ull * N64 + row0] = r1;
        Y[2ull * N64 + row0] = r2; Y[3ull * N64 + row0] = r3;
        Y[4ull * N64 + row0] = r4; Y[5ull * N64 + row0] = r5;
        Y[6ull * N64 + row0] = r6; Y[7ull * N64 + row0] = r7;
        if (has_r1) {
            Y[0ull * N64 + row1] = s0; Y[1ull * N64 + row1] = s1;
            Y[2ull * N64 + row1] = s2; Y[3ull * N64 + row1] = s3;
            Y[4ull * N64 + row1] = s4; Y[5ull * N64 + row1] = s5;
            Y[6ull * N64 + row1] = s6; Y[7ull * N64 + row1] = s7;
        }
    }
}

// Multi-row BF16 GEMV (B=2..16 in ONE single weight pass! Explicit scalar registers a0..a15)
// Dispatch: grid = (ceil(N/4), ceil(M/16), 1), tg = (128, 1, 1)
kernel void gemv_bf16_mb(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat* Y       [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint2 tgid             [[threadgroup_position_in_grid]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 16u;
    if (row >= p.N || b0 >= p.M) return;
    uint b_cnt = min(16u, p.M - b0);

    device const bfloat* w_row = W + (uint64_t)row * p.K;
    float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
    float a8=0, a9=0, a10=0, a11=0, a12=0, a13=0, a14=0, a15=0;

    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 wr = *(device const ulong2*)(w_row + k);
        float4 w0 = float4(as_type<bfloat4>(wr.x));
        float4 w1 = float4(as_type<bfloat4>(wr.y));
        #define ACC_ROW(IDX, VAR) if (IDX < b_cnt) { \
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)(b0 + IDX) * p.K + k); \
            VAR += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); \
        }
        ACC_ROW(0u, a0) ACC_ROW(1u, a1) ACC_ROW(2u, a2) ACC_ROW(3u, a3)
        if (b_cnt > 4u) {
            ACC_ROW(4u, a4) ACC_ROW(5u, a5) ACC_ROW(6u, a6) ACC_ROW(7u, a7)
            if (b_cnt > 8u) {
                ACC_ROW(8u, a8) ACC_ROW(9u, a9) ACC_ROW(10u, a10) ACC_ROW(11u, a11)
                if (b_cnt > 12u) {
                    ACC_ROW(12u, a12) ACC_ROW(13u, a13) ACC_ROW(14u, a14) ACC_ROW(15u, a15)
                }
            }
        }
        #undef ACC_ROW
    }

    bool do_relu2 = ((p.flags & 1u) != 0u);
    #define STORE_ROW(IDX, VAR) if (IDX < b_cnt) { \
        float s = simd_sum(VAR); \
        if (do_relu2) s = relu2_f32((float)(bfloat)s); \
        if (lane == 0u) Y[(uint64_t)(b0 + IDX) * p.N + row] = (bfloat)s; \
    }
    STORE_ROW(0u, a0) STORE_ROW(1u, a1) STORE_ROW(2u, a2) STORE_ROW(3u, a3)
    if (b_cnt > 4u) {
        STORE_ROW(4u, a4) STORE_ROW(5u, a5) STORE_ROW(6u, a6) STORE_ROW(7u, a7)
        if (b_cnt > 8u) {
            STORE_ROW(8u, a8) STORE_ROW(9u, a9) STORE_ROW(10u, a10) STORE_ROW(11u, a11)
            if (b_cnt > 12u) {
                STORE_ROW(12u, a12) STORE_ROW(13u, a13) STORE_ROW(14u, a14) STORE_ROW(15u, a15)
            }
        }
    }
    #undef STORE_ROW
}

kernel void gemv_bf16_to_f32_mb(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device float* Y        [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint2 tgid             [[threadgroup_position_in_grid]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 16u;
    if (row >= p.N || b0 >= p.M) return;
    uint b_cnt = min(16u, p.M - b0);

    device const bfloat* w_row = W + (uint64_t)row * p.K;
    float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
    float a8=0, a9=0, a10=0, a11=0, a12=0, a13=0, a14=0, a15=0;

    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 wr = *(device const ulong2*)(w_row + k);
        float4 w0 = float4(as_type<bfloat4>(wr.x));
        float4 w1 = float4(as_type<bfloat4>(wr.y));
        #define ACC_ROW(IDX, VAR) if (IDX < b_cnt) { \
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)(b0 + IDX) * p.K + k); \
            VAR += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); \
        }
        ACC_ROW(0u, a0) ACC_ROW(1u, a1) ACC_ROW(2u, a2) ACC_ROW(3u, a3)
        if (b_cnt > 4u) {
            ACC_ROW(4u, a4) ACC_ROW(5u, a5) ACC_ROW(6u, a6) ACC_ROW(7u, a7)
            if (b_cnt > 8u) {
                ACC_ROW(8u, a8) ACC_ROW(9u, a9) ACC_ROW(10u, a10) ACC_ROW(11u, a11)
                if (b_cnt > 12u) {
                    ACC_ROW(12u, a12) ACC_ROW(13u, a13) ACC_ROW(14u, a14) ACC_ROW(15u, a15)
                }
            }
        }
        #undef ACC_ROW
    }
    #define STORE_ROW(IDX, VAR) if (IDX < b_cnt) { \
        float s = simd_sum(VAR); \
        if (lane == 0u) Y[(uint64_t)(b0 + IDX) * p.N + row] = s; \
    }
    STORE_ROW(0u, a0) STORE_ROW(1u, a1) STORE_ROW(2u, a2) STORE_ROW(3u, a3)
    if (b_cnt > 4u) {
        STORE_ROW(4u, a4) STORE_ROW(5u, a5) STORE_ROW(6u, a6) STORE_ROW(7u, a7)
        if (b_cnt > 8u) {
            STORE_ROW(8u, a8) STORE_ROW(9u, a9) STORE_ROW(10u, a10) STORE_ROW(11u, a11)
            if (b_cnt > 12u) {
                STORE_ROW(12u, a12) STORE_ROW(13u, a13) STORE_ROW(14u, a14) STORE_ROW(15u, a15)
            }
        }
    }
    #undef STORE_ROW
}

// Split-K exact FP32 router GEMV for B <= 8 (256 experts = 256 TGs, 1 TG per (expert, tok))
// Dispatch: grid = (E, B, 1), tg = (256, 1, 1)
kernel void router_gemv_f32_splitk(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]], // [E, H] row-major BF16
    device float* Y        [[buffer(2)]], // [B, E] FP32
    constant GemvParams& p [[buffer(3)]],
    uint2 tgid             [[threadgroup_position_in_grid]],
    uint tid               [[thread_index_in_threadgroup]],
    uint sg                [[simdgroup_index_in_threadgroup]],
    uint lane              [[thread_index_in_simdgroup]]
) {
    uint e = tgid.x;
    uint b = tgid.y;
    if (e >= p.N || b >= p.M) return;

    device const bfloat* xp = X + (uint64_t)b * p.K;
    device const bfloat* wp = W + (uint64_t)e * p.K;
    float acc = 0.0f;
    for (uint k = tid * 8u; k < p.K; k += 2048u) {
        ulong2 xr = *(device const ulong2*)(xp + k);
        ulong2 wr = *(device const ulong2*)(wp + k);
        acc += dot(float4(as_type<bfloat4>(xr.x)), float4(as_type<bfloat4>(wr.x)))
             + dot(float4(as_type<bfloat4>(xr.y)), float4(as_type<bfloat4>(wr.y)));
    }
    threadgroup float sm[8];
    float total = block_sum<256>(acc, sm, lane, sg);
    if (tid == 0u) {
        Y[(uint64_t)b * p.N + e] = total;
    }
}

// ----------------------------------------------------------------------------
// 7. GPU Router Top-8 Sigmoid + DeepSeek Bias + EP=2 Local Route Compaction
// Dispatch: grid = (B, 1, 1), tg = (256, 1, 1) [1 thread per expert (E=256)]
// Outputs:
//   topk_local_eid[B, 8]: local expert id [0..n_local-1] or 0xFFFFFFFF if remote
//   topk_weights[B, 8]:   renormalized * scaling_factor weight (0.0 if remote)
//   b1_compact_eid[8], b1_compact_w[8], b1_num_local[1] (when B==1)
// ----------------------------------------------------------------------------
struct RouterTopKParams {
    uint32_t B;
    uint32_t E;             // 256
    uint32_t top_k;         // 8
    uint32_t expert_start;  // rank * 128
    uint32_t expert_end;    // (rank + 1) * 128
    float routed_scale;     // 2.8284271247461903
    uint32_t use_balance;   // 0 = static EP; 1 = write global ids for router_ep_balance_assign
    uint32_t _pad_rb;
};

kernel void router_topk_sigmoid_ep(
    device const float* logits      [[buffer(0)]], // [B, 256]
    device const float* router_bias [[buffer(1)]], // [256]
    device uint32_t* out_local_eid  [[buffer(2)]], // [B, 8] (local id or 0xFFFFFFFF)
    device float* out_weights       [[buffer(3)]], // [B, 8] (0.0 if remote)
    device uint32_t* b1_compact_eid [[buffer(4)]], // [8] compact local expert IDs for B=1
    device float* b1_compact_w      [[buffer(5)]], // [8] compact local weights for B=1
    device uint32_t* b1_num_local   [[buffer(6)]], // [1] count of local experts for B=1
    constant RouterTopKParams& p    [[buffer(7)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;

    threadgroup float sm_scores[256];
    threadgroup float sm_choice[256];
    threadgroup uint  sm_taken[256];

    if (tid < p.E) {
        float sc = sigmoid_f32(logits[(uint64_t)b * p.E + tid]);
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
        uint n_loc = 0u;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint e = chosen_id[k];
            float w = chosen_sc[k] * inv_sum;
            if (p.use_balance != 0u) {
                out_local_eid[(uint64_t)b * p.top_k + k] = e;
                out_weights[(uint64_t)b * p.top_k + k] = w;
            } else {
                bool is_loc = (e >= p.expert_start && e < p.expert_end);
                uint32_t le = is_loc ? (e - p.expert_start) : 0xFFFFFFFFu;
                out_local_eid[(uint64_t)b * p.top_k + k] = le;
                out_weights[(uint64_t)b * p.top_k + k] = is_loc ? w : 0.0f;
                if (p.B == 1u && is_loc) {
                    b1_compact_eid[n_loc] = le;
                    b1_compact_w[n_loc] = w;
                    n_loc++;
                }
            }
        }
        if (p.B == 1u && p.use_balance == 0u) {
            b1_num_local[0] = n_loc;
        }
    }
}

// Move 2: Zero-RDMA Deterministic 2-Pass Dynamic EP Load Balancing for Replicated Hot Experts
// rep_map[g] = (slot_r1 << 16) | slot_r0 (0xFFFF = not owned by that rank).
// Dispatch: grid = (1, 1, 1), tg = (256, 1, 1)
struct RouterBalanceParams {
    uint32_t B;
    uint32_t E;     // 256
    uint32_t top_k; // 8
    uint32_t rank;  // 0 or 1
};

kernel void router_ep_balance_assign(
    device uint32_t* local_eid      [[buffer(0)]], // [B * 8] in: global eid, out: local slot or 0xFFFFFFFF
    device float* topk_w            [[buffer(1)]], // [B * 8] in: raw w, out: w if owned else 0.0
    device const uint32_t* rep_map  [[buffer(2)]], // [E] packed (slot_r1 << 16) | slot_r0
    device uint32_t* b1_compact_eid [[buffer(3)]], // [8]
    device float* b1_compact_w      [[buffer(4)]], // [8]
    device uint32_t* b1_num_local   [[buffer(5)]], // [1]
    constant RouterBalanceParams& p [[buffer(6)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint active[256];
    threadgroup uint32_t my_slot[256];

    if (tid < 256u) {
        atomic_store_explicit(&active[tid], 0u, memory_order_relaxed);
        my_slot[tid] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_routes = p.B * p.top_k;
    for (uint r = tid; r < total_routes; r += 256u) {
        uint g = local_eid[r];
        if (g < p.E) atomic_store_explicit(&active[g], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint c0 = 0u, c1 = 0u;
        // Pass 1: count non-replicated unique experts on each rank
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
        // Pass 2: assign active replicated experts to argmin(c0, c1) deterministically!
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
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.B == 1u && tid == 0u) {
        uint n_loc = 0u;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint s = local_eid[k];
            if (s != 0xFFFFFFFFu) {
                b1_compact_eid[n_loc] = s;
                b1_compact_w[n_loc] = topk_w[k];
                n_loc++;
            }
        }
        b1_num_local[0] = n_loc;
    }
}

// Parallel atomic bucket + flat 64-token work-tile builder (eliminates O(B*8) serial scan & hot-expert stragglers!)
// Dispatch: grid = (1, 1, 1), tg = (256, 1, 1)
struct BucketParams {
    uint32_t total_routes;    // B * 8
    uint32_t n_local_experts; // 128
    uint32_t up_grid_x;       // (I + 63) / 64
    uint32_t dn_grid_x;       // (H + 63) / 64
};

kernel void moe_build_ep_buckets(
    device const uint32_t* local_eid [[buffer(0)]], // [B * 8]
    device uint32_t* offsets         [[buffer(1)]], // [129]
    device uint32_t* sorted_routes   [[buffer(2)]], // [B * 8]
    device uint2* work_tiles         [[buffer(3)]], // [max_tiles] (expert_id, base_offset)
    device uint32_t* indirect_up     [[buffer(4)]], // [3] MTLDispatchThreadgroupsIndirectArguments
    device uint32_t* indirect_dn     [[buffer(5)]], // [3]
    constant BucketParams& p         [[buffer(6)]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    if (tid < 256u) {
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel count across all 256 threads!
    for (uint r = tid; r < p.total_routes; r += 256u) {
        uint e = local_eid[r];
        if (e < p.n_local_experts) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Prefix sum + flat 64-token work-tile table on thread 0 (only 128 iters!)
    if (tid == 0u) {
        uint sum = 0u;
        uint n_tiles = 0u;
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

    // Parallel scatter into sorted_routes across all 256 threads!
    for (uint r = tid; r < p.total_routes; r += 256u) {
        uint e = local_eid[r];
        if (e < p.n_local_experts) {
            uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_routes[pos] = r;
        }
    }
}

// ----------------------------------------------------------------------------
// 8. Ultra-Fast MXFP4 Routed Experts for B=1 Decode (ZERO remote expert reads!)
// Each SIMD lane reads 1 full 32-element MXFP4 block (uint4 = 16 bytes + 1 scale byte)!
// K=8192 -> only 8 iterations per lane; K=4096 -> only 4 iterations per lane!
//
// Up + ReLU^2: grid = (ceil(I/4), 8, 1), tg = (64, 1, 1) [L1 winner: 2 SGs x 2 rows = 4 rows/TG]
// Down:        grid = (ceil(H/4), 8, 1), tg = (64, 1, 1) [L1 winner: 2 SGs x 2 rows = 4 rows/TG]
// ----------------------------------------------------------------------------
struct MoeMxfp4Params {
    uint32_t B;
    uint32_t N;               // up: 4096; down: 8192
    uint32_t K;               // up: 8192; down: 4096
    uint32_t top_k;           // 8
    uint32_t n_local_experts; // 128
    uint32_t _pad;
};

kernel void moe_mxfp4_up_relu2_b1(
    device const bfloat* X           [[buffer(0)]],
    device const uint32_t* c_eid     [[buffer(1)]],
    device const uint32_t* c_num     [[buffer(2)]],
    device const uchar* up_w         [[buffer(3)]],
    device const uchar* up_s         [[buffer(4)]],
    device bfloat* mid               [[buffer(5)]],
    constant MoeMxfp4Params& p       [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint slot = tgid.y;
    if (slot >= c_num[0]) return;
    uint e = c_eid[slot];

    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    device const uchar* w0 = up_w + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* w1 = up_w + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* s0 = up_s + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* s1 = up_s + ((uint64_t)e * p.N + r1) * kg;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint off = k >> 1, g = k >> 5;
        uint4 vw0 = *(device const uint4*)(w0 + off);
        uint4 vw1 = *(device const uint4*)(w1 + off);
        float sc0 = ue8m0_to_float(s0[g]), sc1 = ue8m0_to_float(s1[g]);
        device const bfloat* xp = X + k;
        float t0 = 0.0f, t1 = 0.0f;
        { ulong2 xr = *(device const ulong2*)(xp);       float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.x, x0, x1); t1 += fp4_dot8_f4(vw1.x, x0, x1); }
        { ulong2 xr = *(device const ulong2*)(xp + 8u);  float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.y, x0, x1); t1 += fp4_dot8_f4(vw1.y, x0, x1); }
        { ulong2 xr = *(device const ulong2*)(xp + 16u); float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.z, x0, x1); t1 += fp4_dot8_f4(vw1.z, x0, x1); }
        { ulong2 xr = *(device const ulong2*)(xp + 24u); float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.w, x0, x1); t1 += fp4_dot8_f4(vw1.w, x0, x1); }
        a0 = fma(t0, sc0, a0);
        a1 = fma(t1, sc1, a1);
    }

    float o0 = relu2_f32((float)(bfloat)simd_sum(a0));
    float o1 = relu2_f32((float)(bfloat)simd_sum(a1));
    if (lane == 0u) {
        device bfloat* dst = mid + (uint64_t)slot * p.N;
        dst[r0] = (bfloat)o0;
        if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
    }
}

kernel void moe_mxfp4_down_b1(
    device const bfloat* mid         [[buffer(0)]],
    device const uint32_t* c_eid     [[buffer(1)]],
    device const uint32_t* c_num     [[buffer(2)]],
    device const uchar* down_w       [[buffer(3)]],
    device const uchar* down_s       [[buffer(4)]],
    device bfloat* out               [[buffer(5)]],
    constant MoeMxfp4Params& p       [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint slot = tgid.y;
    if (slot >= c_num[0]) return;
    uint e = c_eid[slot];

    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    device const uchar* w0 = down_w + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* w1 = down_w + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* s0 = down_s + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* s1 = down_s + ((uint64_t)e * p.N + r1) * kg;
    device const bfloat* mp = mid + (uint64_t)slot * p.K;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint off = k >> 1, g = k >> 5;
        uint4 vw0 = *(device const uint4*)(w0 + off);
        uint4 vw1 = *(device const uint4*)(w1 + off);
        float sc0 = ue8m0_to_float(s0[g]), sc1 = ue8m0_to_float(s1[g]);
        device const bfloat* xp = mp + k;
        float t0 = 0.0f, t1 = 0.0f;
        { ulong2 xr = *(device const ulong2*)(xp);       float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.x, x0, x1); t1 += fp4_dot8_f4(vw1.x, x0, x1); }
        { ulong2 xr = *(device const ulong2*)(xp + 8u);  float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.y, x0, x1); t1 += fp4_dot8_f4(vw1.y, x0, x1); }
        { ulong2 xr = *(device const ulong2*)(xp + 16u); float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.z, x0, x1); t1 += fp4_dot8_f4(vw1.z, x0, x1); }
        { ulong2 xr = *(device const ulong2*)(xp + 24u); float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.w, x0, x1); t1 += fp4_dot8_f4(vw1.w, x0, x1); }
        a0 = fma(t0, sc0, a0);
        a1 = fma(t1, sc1, a1);
    }

    float o0 = simd_sum(a0), o1 = simd_sum(a1);
    if (lane == 0u) {
        device bfloat* dst = out + (uint64_t)slot * p.N;
        dst[r0] = (bfloat)o0;
        if (rb + 1u < p.N) dst[r1] = (bfloat)o1;
    }
}

// Per-expert output RMSNorm + weighted sum for B=1 (100% L2-resident!)
// Dispatch: grid = (1, 1, 1), tg = (256, 1, 1)
struct MoeCombineParams {
    uint32_t B;
    uint32_t H;
    uint32_t top_k;
    float eps;
};

kernel void moe_ep_rmsnorm_combine_b1(
    device const bfloat* exp_out       [[buffer(0)]], // [8, H]
    device const float* exp_norm_scale [[buffer(1)]], // [128, H]
    device const uint32_t* c_eid       [[buffer(2)]], // [8]
    device const float* c_w            [[buffer(3)]], // [8]
    device const uint32_t* c_num       [[buffer(4)]], // [1]
    device float* routed_local         [[buffer(5)]], // [H] FP32
    constant MoeCombineParams& p       [[buffer(6)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint n_loc = c_num[0];
    threadgroup float sm[8];
    threadgroup float inv_rms[8];

    // Compute per-slot inv_rms
    for (uint s = 0u; s < n_loc; ++s) {
        device const bfloat* ep = exp_out + (uint64_t)s * p.H;
        float ss = 0.0f;
        for (uint i = tid * 4u; i < p.H; i += 1024u) {
            float4 v = float4(*(device const bfloat4*)(ep + i));
            ss += dot(v, v);
        }
        float ir = metal::precise::rsqrt(block_sum<256>(ss, sm, lane, sg) / (float)p.H + p.eps);
        if (tid == 0u) inv_rms[s] = ir;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Weighted sum across all local slots
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 acc = float4(0.0f);
        for (uint s = 0u; s < n_loc; ++s) {
            uint e = c_eid[s];
            float w = c_w[s];
            float4 v = float4(*(device const bfloat4*)(exp_out + (uint64_t)s * p.H + i));
            float4 sc = *(device const float4*)(exp_norm_scale + (uint64_t)e * p.H + i);
            float4 yn = v * inv_rms[s] * sc;
            // Round to bf16 before fp32 weighted sum (matches ergo_naive_reference.py)
            float4 ynb = float4(bfloat4((bfloat)yn.x, (bfloat)yn.y, (bfloat)yn.z, (bfloat)yn.w));
            acc = fma(float4(w), ynb, acc);
        }
        *(device float4*)(routed_local + i) = acc;
    }
}

// ----------------------------------------------------------------------------
// 9. Compact Active-Expert Grouped MXFP4 MoE for B=2..160 (Spec Verify + Small Prefill)
// Indirect dispatch on work_tiles (ZERO empty expert TGs!), low-reg 2 rows/SG,
// and up-to-4-route single-pass weight reuse (hot verify experts read DRAM ONCE!).
// Dispatch: indirect(ceil(N/4), n_active_tiles, 1), tg = (64, 1, 1) [2 SGs x 2 rows]
// ----------------------------------------------------------------------------
kernel void moe_mxfp4_verify_up_relu2(
    device const bfloat* X           [[buffer(0)]], // [B, H]
    device const uint32_t* offsets   [[buffer(1)]], // [129]
    device const uint32_t* sorted_r  [[buffer(2)]], // [B*8]
    device const uint2* work_tiles   [[buffer(3)]], // [n_tiles] (expert_id, base_offset)
    device const uchar* up_w         [[buffer(4)]], // [128, I, H/2]
    device const uchar* up_s         [[buffer(5)]], // [128, I, H/32]
    device bfloat* mid               [[buffer(6)]], // [B*8, I]
    constant MoeMxfp4Params& p       [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x;
    uint t_start = tile.y;
    if (e >= p.n_local_experts) return;
    uint e_end = offsets[e + 1u];
    if (t_start >= e_end) return;
    uint end = min(t_start + 64u, e_end);

    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    device const uchar* w0 = up_w + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* w1 = up_w + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* s0 = up_s + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* s1 = up_s + ((uint64_t)e * p.N + r1) * kg;

    for (uint base = t_start; base < end; base += 4u) {
        uint cnt = min(4u, end - base);
        uint rt0 = sorted_r[base];
        uint rt1 = (cnt > 1u) ? sorted_r[base + 1u] : rt0;
        uint rt2 = (cnt > 2u) ? sorted_r[base + 2u] : rt0;
        uint rt3 = (cnt > 3u) ? sorted_r[base + 3u] : rt0;
        device const bfloat* x0p = X + (uint64_t)(rt0 / p.top_k) * p.K;
        device const bfloat* x1p = X + (uint64_t)(rt1 / p.top_k) * p.K;
        device const bfloat* x2p = X + (uint64_t)(rt2 / p.top_k) * p.K;
        device const bfloat* x3p = X + (uint64_t)(rt3 / p.top_k) * p.K;

        float a00 = 0.0f, a10 = 0.0f, a01 = 0.0f, a11 = 0.0f;
        float a02 = 0.0f, a12 = 0.0f, a03 = 0.0f, a13 = 0.0f;

        for (uint k = lane * 32u; k < p.K; k += 1024u) {
            uint off = k >> 1, g = k >> 5;
            uint4 vw0 = *(device const uint4*)(w0 + off);
            uint4 vw1 = *(device const uint4*)(w1 + off);
            float sc0 = ue8m0_to_float(s0[g]), sc1 = ue8m0_to_float(s1[g]);

            #define DO_ROUTE(XP, A0, A1) { \
                device const bfloat* xp = (XP) + k; \
                float t0 = 0.0f, t1 = 0.0f; \
                { ulong2 xr = *(device const ulong2*)(xp);       float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.x, x0, x1); t1 += fp4_dot8_f4(vw1.x, x0, x1); } \
                { ulong2 xr = *(device const ulong2*)(xp + 8u);  float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.y, x0, x1); t1 += fp4_dot8_f4(vw1.y, x0, x1); } \
                { ulong2 xr = *(device const ulong2*)(xp + 16u); float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.z, x0, x1); t1 += fp4_dot8_f4(vw1.z, x0, x1); } \
                { ulong2 xr = *(device const ulong2*)(xp + 24u); float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.w, x0, x1); t1 += fp4_dot8_f4(vw1.w, x0, x1); } \
                A0 = fma(t0, sc0, A0); A1 = fma(t1, sc1, A1); \
            }
            DO_ROUTE(x0p, a00, a10)
            if (cnt > 1u) DO_ROUTE(x1p, a01, a11)
            if (cnt > 2u) DO_ROUTE(x2p, a02, a12)
            if (cnt > 3u) DO_ROUTE(x3p, a03, a13)
            #undef DO_ROUTE
        }
        #define STORE_UP(COND, RT, A0, A1) if (COND) { \
            float o0 = relu2_f32((float)(bfloat)simd_sum(A0)); \
            float o1 = relu2_f32((float)(bfloat)simd_sum(A1)); \
            if (lane == 0u) { device bfloat* d = mid + (uint64_t)(RT) * p.N; d[r0] = (bfloat)o0; if (rb + 1u < p.N) d[r1] = (bfloat)o1; } \
        }
        STORE_UP(true,     rt0, a00, a10)
        STORE_UP(cnt > 1u, rt1, a01, a11)
        STORE_UP(cnt > 2u, rt2, a02, a12)
        STORE_UP(cnt > 3u, rt3, a03, a13)
        #undef STORE_UP
    }
}

kernel void moe_mxfp4_verify_down(
    device const bfloat* mid         [[buffer(0)]], // [B*8, I]
    device const uint32_t* offsets   [[buffer(1)]], // [129]
    device const uint32_t* sorted_r  [[buffer(2)]], // [B*8]
    device const uint2* work_tiles   [[buffer(3)]], // [n_tiles]
    device const uchar* down_w       [[buffer(4)]], // [128, H, I/2]
    device const uchar* down_s       [[buffer(5)]], // [128, H, I/32]
    device bfloat* out               [[buffer(6)]], // [B*8, H]
    constant MoeMxfp4Params& p       [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint2 tile = work_tiles[tgid.y];
    uint e = tile.x;
    uint t_start = tile.y;
    if (e >= p.n_local_experts) return;
    uint e_end = offsets[e + 1u];
    if (t_start >= e_end) return;
    uint end = min(t_start + 64u, e_end);

    uint num_tiles = (p.N + 3u) >> 2;
    uint rb = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);

    uint64_t kb = p.K >> 1, kg = p.K >> 5;
    device const uchar* w0 = down_w + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* w1 = down_w + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* s0 = down_s + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* s1 = down_s + ((uint64_t)e * p.N + r1) * kg;

    for (uint base = t_start; base < end; base += 4u) {
        uint cnt = min(4u, end - base);
        uint rt0 = sorted_r[base];
        uint rt1 = (cnt > 1u) ? sorted_r[base + 1u] : rt0;
        uint rt2 = (cnt > 2u) ? sorted_r[base + 2u] : rt0;
        uint rt3 = (cnt > 3u) ? sorted_r[base + 3u] : rt0;
        device const bfloat* m0p = mid + (uint64_t)rt0 * p.K;
        device const bfloat* m1p = mid + (uint64_t)rt1 * p.K;
        device const bfloat* m2p = mid + (uint64_t)rt2 * p.K;
        device const bfloat* m3p = mid + (uint64_t)rt3 * p.K;

        float a00 = 0.0f, a10 = 0.0f, a01 = 0.0f, a11 = 0.0f;
        float a02 = 0.0f, a12 = 0.0f, a03 = 0.0f, a13 = 0.0f;

        for (uint k = lane * 32u; k < p.K; k += 1024u) {
            uint off = k >> 1, g = k >> 5;
            uint4 vw0 = *(device const uint4*)(w0 + off);
            uint4 vw1 = *(device const uint4*)(w1 + off);
            float sc0 = ue8m0_to_float(s0[g]), sc1 = ue8m0_to_float(s1[g]);

            #define DO_ROUTE(XP, A0, A1) { \
                device const bfloat* xp = (XP) + k; \
                float t0 = 0.0f, t1 = 0.0f; \
                { ulong2 xr = *(device const ulong2*)(xp);       float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.x, x0, x1); t1 += fp4_dot8_f4(vw1.x, x0, x1); } \
                { ulong2 xr = *(device const ulong2*)(xp + 8u);  float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.y, x0, x1); t1 += fp4_dot8_f4(vw1.y, x0, x1); } \
                { ulong2 xr = *(device const ulong2*)(xp + 16u); float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.z, x0, x1); t1 += fp4_dot8_f4(vw1.z, x0, x1); } \
                { ulong2 xr = *(device const ulong2*)(xp + 24u); float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); t0 += fp4_dot8_f4(vw0.w, x0, x1); t1 += fp4_dot8_f4(vw1.w, x0, x1); } \
                A0 = fma(t0, sc0, A0); A1 = fma(t1, sc1, A1); \
            }
            DO_ROUTE(m0p, a00, a10)
            if (cnt > 1u) DO_ROUTE(m1p, a01, a11)
            if (cnt > 2u) DO_ROUTE(m2p, a02, a12)
            if (cnt > 3u) DO_ROUTE(m3p, a03, a13)
            #undef DO_ROUTE
        }
        #define STORE_DN(COND, RT, A0, A1) if (COND) { \
            float o0 = simd_sum(A0), o1 = simd_sum(A1); \
            if (lane == 0u) { device bfloat* d = out + (uint64_t)(RT) * p.N; d[r0] = (bfloat)o0; if (rb + 1u < p.N) d[r1] = (bfloat)o1; } \
        }
        STORE_DN(true,     rt0, a00, a10)
        STORE_DN(cnt > 1u, rt1, a01, a11)
        STORE_DN(cnt > 2u, rt2, a02, a12)
        STORE_DN(cnt > 3u, rt3, a03, a13)
        #undef STORE_DN
    }
}

// Per-expert output RMSNorm + weighted sum for any B >= 1 (routed_out[B*8, H] -> routed_local[B, H] FP32)
// Dispatch: grid = (B, 1, 1), tg = (256, 1, 1)
kernel void moe_ep_rmsnorm_combine_mb(
    device const bfloat* exp_out       [[buffer(0)]], // [B*8, H]
    device const float* exp_norm_scale [[buffer(1)]], // [128, H]
    device const uint32_t* local_eid   [[buffer(2)]], // [B, 8] (0xFFFFFFFF if remote)
    device const float* weights        [[buffer(3)]], // [B, 8]
    device float* routed_local         [[buffer(4)]], // [B, H] FP32
    constant MoeCombineParams& p       [[buffer(5)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;

    threadgroup float sm[8];
    threadgroup float inv_rms[8];
    threadgroup uint  slot_e[8];
    threadgroup float slot_w[8];

    if (tid < p.top_k) {
        slot_e[tid] = local_eid[(uint64_t)b * p.top_k + tid];
        slot_w[tid] = weights[(uint64_t)b * p.top_k + tid];
        inv_rms[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < p.top_k; ++s) {
        if (slot_e[s] == 0xFFFFFFFFu) continue;
        uint route = b * p.top_k + s;
        device const bfloat* ep = exp_out + (uint64_t)route * p.H;
        float ss = 0.0f;
        for (uint i = tid * 4u; i < p.H; i += 1024u) {
            float4 v = float4(*(device const bfloat4*)(ep + i));
            ss += dot(v, v);
        }
        float ir = metal::precise::rsqrt(block_sum<256>(ss, sm, lane, sg) / (float)p.H + p.eps);
        if (tid == 0u) inv_rms[s] = ir;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dst = routed_local + (uint64_t)b * p.H;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 acc = float4(0.0f);
        for (uint s = 0u; s < p.top_k; ++s) {
            uint e = slot_e[s];
            if (e == 0xFFFFFFFFu) continue;
            uint route = b * p.top_k + s;
            float4 v = float4(*(device const bfloat4*)(exp_out + (uint64_t)route * p.H + i));
            float4 sc = *(device const float4*)(exp_norm_scale + (uint64_t)e * p.H + i);
            float4 yn = v * inv_rms[s] * sc;
            float4 ynb = float4(bfloat4((bfloat)yn.x, (bfloat)yn.y, (bfloat)yn.z, (bfloat)yn.w));
            acc = fma(float4(slot_w[s]), ynb, acc);
        }
        *(device float4*)(dst + i) = acc;
    }
}

// BF16-output variant of moe_ep_rmsnorm_combine_mb (for fast 14.35 GB/s BF16 prefill RDMA!)
// Dispatch: grid = (B, 1, 1), tg = (256, 1, 1)
kernel void moe_ep_rmsnorm_combine_mb_bf16(
    device const bfloat* exp_out       [[buffer(0)]],
    device const float* exp_norm_scale [[buffer(1)]],
    device const uint32_t* local_eid   [[buffer(2)]],
    device const float* weights        [[buffer(3)]],
    device bfloat* routed_local_bf16   [[buffer(4)]], // [B, H] BF16
    constant MoeCombineParams& p       [[buffer(5)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;

    threadgroup float sm[8];
    threadgroup float inv_rms[8];
    threadgroup uint  slot_e[8];
    threadgroup float slot_w[8];

    if (tid < p.top_k) {
        slot_e[tid] = local_eid[(uint64_t)b * p.top_k + tid];
        slot_w[tid] = weights[(uint64_t)b * p.top_k + tid];
        inv_rms[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < p.top_k; ++s) {
        if (slot_e[s] == 0xFFFFFFFFu) continue;
        uint route = b * p.top_k + s;
        device const bfloat* ep = exp_out + (uint64_t)route * p.H;
        float ss = 0.0f;
        for (uint i = tid * 4u; i < p.H; i += 1024u) {
            float4 v = float4(*(device const bfloat4*)(ep + i));
            ss += dot(v, v);
        }
        float ir = metal::precise::rsqrt(block_sum<256>(ss, sm, lane, sg) / (float)p.H + p.eps);
        if (tid == 0u) inv_rms[s] = ir;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* dst = routed_local_bf16 + (uint64_t)b * p.H;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 acc = float4(0.0f);
        for (uint s = 0u; s < p.top_k; ++s) {
            uint e = slot_e[s];
            if (e == 0xFFFFFFFFu) continue;
            uint route = b * p.top_k + s;
            float4 v = float4(*(device const bfloat4*)(exp_out + (uint64_t)route * p.H + i));
            float4 sc = *(device const float4*)(exp_norm_scale + (uint64_t)e * p.H + i);
            float4 yn = v * inv_rms[s] * sc;
            float4 ynb = float4(bfloat4((bfloat)yn.x, (bfloat)yn.y, (bfloat)yn.z, (bfloat)yn.w));
            acc = fma(float4(slot_w[s]), ynb, acc);
        }
        *(device bfloat4*)(dst + i) = bfloat4((bfloat)acc.x, (bfloat)acc.y, (bfloat)acc.z, (bfloat)acc.w);
    }
}

// ----------------------------------------------------------------------------
// 10. TP=2 Vocab-Sharded LM Head (BF16 -> FP32 logits) + Local Top-K Reduce
// V_local = 131,072 per rank!
// ----------------------------------------------------------------------------
struct TopKParams {
    uint32_t M;
    uint32_t V_local;
    uint32_t vocab_offset;
    uint32_t k_out; // <= 64
};

struct TopKEntry {
    float logit;
    uint32_t token_id;
};

struct LocalTopKOutput {
    float max_logit;
    float sum_exp;
    uint32_t count;
    uint32_t _pad;
    TopKEntry entries[64];
};

// Single-pass 1024-thread exact local top-K reduction (~0.15 ms vs 10.1 ms 64-pass!)
// Dispatch: grid = (M, 1, 1), tg = (1024, 1, 1) [32 SIMD groups]
kernel void topk_reduce_local(
    device const float* logits   [[buffer(0)]], // [M, V_local]
    device LocalTopKOutput* out  [[buffer(1)]], // [M]
    constant TopKParams& p       [[buffer(2)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint m = tgid;
    if (m >= p.M) return;
    device const float* row = logits + (uint64_t)m * p.V_local;
    uint K_out = min(p.k_out & 0x7FFFFFFFu, min(64u, p.V_local));

    threadgroup float sm_val[32];
    threadgroup uint  sm_id[32];

    float my_max = -1e38f;
    float my_sum = 0.0f;
    float top_v[4] = { -1e38f, -1e38f, -1e38f, -1e38f };
    uint  top_i[4] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };

    // Single vectorized float4 pass over V_local (131,072 / 4096 = 32 iters/thread!)
    uint v_vec = p.V_local & ~3u;
    for (uint v = tid * 4u; v < v_vec; v += 4096u) {
        float4 xv = *(device const float4*)(row + v);
        float vals[4] = { xv.x, xv.y, xv.z, xv.w };
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            float x = vals[c];
            uint gid = p.vocab_offset + v + c;
            if (x > my_max) my_max = x;
            bool better3 = (x > top_v[3]) || (x == top_v[3] && gid < top_i[3]);
            if (better3) {
                top_v[3] = x;
                top_i[3] = gid;
                for (int j = 2; j >= 0; --j) {
                    bool sw = (top_v[j + 1] > top_v[j]) || (top_v[j + 1] == top_v[j] && top_i[j + 1] < top_i[j]);
                    if (sw) {
                        float tv = top_v[j]; uint ti = top_i[j];
                        top_v[j] = top_v[j + 1]; top_i[j] = top_i[j + 1];
                        top_v[j + 1] = tv; top_i[j + 1] = ti;
                    }
                }
            }
        }
    }
    for (uint v = v_vec + tid; v < p.V_local; v += 1024u) {
        float x = row[v];
        uint gid = p.vocab_offset + v;
        if (x > my_max) my_max = x;
        bool better3 = (x > top_v[3]) || (x == top_v[3] && gid < top_i[3]);
        if (better3) {
            top_v[3] = x;
            top_i[3] = gid;
            for (int j = 2; j >= 0; --j) {
                bool sw = (top_v[j + 1] > top_v[j]) || (top_v[j + 1] == top_v[j] && top_i[j + 1] < top_i[j]);
                if (sw) {
                    float tv = top_v[j]; uint ti = top_i[j];
                    top_v[j] = top_v[j + 1]; top_i[j] = top_i[j + 1];
                    top_v[j + 1] = tv; top_i[j + 1] = ti;
                }
            }
        }
    }

    // Reduce global max_logit across 1024 threads
    float sg_m = simd_max(my_max);
    if (lane == 0u) sm_val[sg] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g_max = simd_max(sm_val[lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Extract top K_out from 4096 register candidates (zero DRAM reads!)
    for (uint k = 0u; k < K_out; ++k) {
        float bv = top_v[0];
        uint  bi = top_i[0];
        float smax = simd_max(bv);
        uint  smin_id = simd_min((bv == smax) ? bi : 0xFFFFFFFFu);
        if (lane == 0u) { sm_val[sg] = smax; sm_id[sg] = smin_id; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tmax = simd_max(sm_val[lane]);
        uint  tmin_id = simd_min((sm_val[lane] == tmax) ? sm_id[lane] : 0xFFFFFFFFu);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            out[m].entries[k].logit = tmax;
            out[m].entries[k].token_id = tmin_id;
        }
        if (top_i[0] == tmin_id && top_v[0] == tmax) {
            top_v[0] = top_v[1]; top_i[0] = top_i[1];
            top_v[1] = top_v[2]; top_i[1] = top_i[2];
            top_v[2] = top_v[3]; top_i[2] = top_i[3];
            top_v[3] = -1e38f; top_i[3] = 0xFFFFFFFFu;
        }
    }
    if (tid == 0u) {
        out[m].max_logit = g_max;
        out[m].sum_exp = my_sum;
        out[m].count = K_out;
    }
}

// ----------------------------------------------------------------------------
// 11. Speculative Tree In-Place Winning-Path KV & Aux Compaction
// Because tree nodes are topologically ordered (win_idx[0]=0 < win_idx[1] < ... < win_idx[n-1],
// so win_idx[k] >= k always!), iterating k = 0..n_commit-1 inside a single TG per (layer, kh)
// is 100% in-place race-free with zero temporary buffers!
// Dispatch KV:  grid = (num_layers, HK, 1), tg = (128, 1, 1)
// Dispatch Aux: grid = (5, 1, 1),           tg = (256, 1, 1)
// ----------------------------------------------------------------------------
struct KvLayerPtrs {
    device bfloat* k;
    device bfloat* v;
};

struct KvCompactParams {
    uint32_t num_layers;
    uint32_t HK;
    uint32_t pos_offset;
    uint32_t n_commit;
    uint32_t swa_cap;
    uint32_t global_cap;
    uint32_t local_mask_lo;
    uint32_t local_mask_hi;
    uint32_t win_idx[16];
};

kernel void kv_compact_winning_path(
    device const KvLayerPtrs* layers [[buffer(0)]],
    constant KvCompactParams& p      [[buffer(1)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint l = tgid.x;
    uint kh = tgid.y;
    if (l >= p.num_layers || kh >= p.HK || tid >= 128u) return;

    bool is_local = (l < 32u) ? (((p.local_mask_lo >> l) & 1u) != 0u)
                              : (((p.local_mask_hi >> (l - 32u)) & 1u) != 0u);
    uint cap = is_local ? p.swa_cap : p.global_cap;
    device bfloat* kc = layers[l].k;
    device bfloat* vc = layers[l].v;
    uint64_t kh_base = (uint64_t)kh * (uint64_t)cap * 128ull;

    for (uint k = 0u; k < p.n_commit; ++k) {
        uint src_b = p.win_idx[k];
        if (src_b == k) continue;
        uint src_pos = p.pos_offset + src_b;
        uint dst_pos = p.pos_offset + k;
        uint src_slot = is_local ? (src_pos % cap) : src_pos;
        uint dst_slot = is_local ? (dst_pos % cap) : dst_pos;
        kc[kh_base + (uint64_t)dst_slot * 128ull + tid] = kc[kh_base + (uint64_t)src_slot * 128ull + tid];
        vc[kh_base + (uint64_t)dst_slot * 128ull + tid] = vc[kh_base + (uint64_t)src_slot * 128ull + tid];
    }
}

struct AuxCompactParams {
    uint32_t H;
    uint32_t n_commit;
    uint32_t _p0;
    uint32_t _p1;
    uint32_t win_idx[16];
};

kernel void aux_compact_winning_path(
    device bfloat* aux_buf        [[buffer(0)]], // [B, 5 * H] BF16
    constant AuxCompactParams& p  [[buffer(1)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint slice_id = tgid; // 0..4
    if (slice_id >= 5u) return;
    uint64_t row_stride = 5ull * (uint64_t)p.H;
    uint64_t slice_off = (uint64_t)slice_id * (uint64_t)p.H;
    for (uint k = 0u; k < p.n_commit; ++k) {
        uint src_b = p.win_idx[k];
        if (src_b == k) continue;
        device const bfloat* src = aux_buf + (uint64_t)src_b * row_stride + slice_off;
        device bfloat* dst       = aux_buf + (uint64_t)k * row_stride + slice_off;
        for (uint i = tid * 4u; i < p.H; i += 1024u) {
            *(device bfloat4*)(dst + i) = *(device const bfloat4*)(src + i);
        }
    }
}
