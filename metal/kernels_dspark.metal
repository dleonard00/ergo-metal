#include "common.metal"

// ============================================================================
// kernels_dspark.metal — Native Metal 4.1 Kernels for Amazon-FMR/Ergo-dspark
//   5-layer Qwen3 causal sliding-window (32768) drafter + rank-256 VanillaMarkov
//   TP=2: HQ=32, HK=4, D=128, I_loc=8192, V_local=131072, eps=1e-12, theta=1e6
// ============================================================================

struct DsparkEmbedParams {
    uint32_t B;
    uint32_t H;
    uint32_t _p0;
    uint32_t _p1;
};

// Embedding lookup from shared target tok_embeddings (FP32 in Ergo checkpoint!) -> BF16
// Dispatch: grid = (B, 1, 1), tg = (256, 1, 1)
kernel void dspark_embed_bf16(
    device const uint32_t* tok_ids [[buffer(0)]],
    device const float* tok_emb    [[buffer(1)]], // [V, H] FP32
    device bfloat* out             [[buffer(2)]], // [B, H] BF16
    constant DsparkEmbedParams& p  [[buffer(3)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint64_t src_row = (uint64_t)tok_ids[b] * (uint64_t)p.H;
    uint64_t dst_row = (uint64_t)b * (uint64_t)p.H;
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 v = *(device const float4*)(tok_emb + src_row + i);
        *(device bfloat4*)(out + dst_row + i) = bfloat4((bfloat)v.x, (bfloat)v.y, (bfloat)v.z, (bfloat)v.w);
    }
}

struct DsparkRmsParams {
    uint32_t B;
    uint32_t H;
    uint32_t do_res_add; // 0: y = rms(x)*w; 1: h += delta, y = rms(h)*w
    float eps;
};

// Standard BF16 RMSNorm (FP32 variance + BF16 weight) with optional fused residual add
// Dispatch: grid = (B, 1, 1), tg = (256, 1, 1)
kernel void dspark_rms_norm_bf16(
    device bfloat* h_io           [[buffer(0)]], // [B, H] (in-place updated if do_res_add=1)
    device const bfloat* delta    [[buffer(1)]], // [B, H] (unused if do_res_add=0)
    device const bfloat* norm_w   [[buffer(2)]], // [H] BF16
    device bfloat* y_out          [[buffer(3)]], // [B, H] BF16
    constant DsparkRmsParams& p   [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint64_t row = (uint64_t)b * (uint64_t)p.H;
    device bfloat* hp = h_io + row;
    device const bfloat* dp = delta + row;
    device bfloat* yp = y_out + row;

    threadgroup float sm[8];
    float ss = 0.0f;
    if (p.do_res_add != 0u) {
        for (uint i = tid * 4u; i < p.H; i += 1024u) {
            float4 hv = float4(*(device const bfloat4*)(hp + i));
            float4 dv = float4(*(device const bfloat4*)(dp + i));
            float4 s  = hv + dv;
            bfloat4 sb = bfloat4((bfloat)s.x, (bfloat)s.y, (bfloat)s.z, (bfloat)s.w);
            *(device bfloat4*)(hp + i) = sb;
            float4 sf = float4(sb);
            ss += dot(sf, sf);
        }
    } else {
        for (uint i = tid * 4u; i < p.H; i += 1024u) {
            float4 hv = float4(*(device const bfloat4*)(hp + i));
            ss += dot(hv, hv);
        }
    }
    float inv_rms = metal::precise::rsqrt(block_sum<256>(ss, sm, lane, sg) / (float)p.H + p.eps);
    for (uint i = tid * 4u; i < p.H; i += 1024u) {
        float4 hv = float4(*(device const bfloat4*)(hp + i));
        float4 wv = float4(*(device const bfloat4*)(norm_w + i));
        float4 o  = hv * inv_rms * wv;
        *(device bfloat4*)(yp + i) = bfloat4((bfloat)o.x, (bfloat)o.y, (bfloat)o.z, (bfloat)o.w);
    }
}

struct DsparkQkRopeParams {
    uint32_t B;
    uint32_t HQ;         // 32
    uint32_t HK;         // 4
    uint32_t pos_offset; // ctx_len for block, pos0 for ctx KV write
    uint32_t kv_cap;     // 32768 (or max_ctx)
    uint32_t _pad;
    float rope_theta;    // 1e6
    float eps;           // 1e-12
};

// Context KV writer: K per-head FP32 RMSNorm + Qwen3 NeoX half-split RoPE + ring KV write
// Input kv: [B, 2 * HK * 128] BF16 (K heads then V heads)
// Dispatch: grid = (HK, B, 1), tg = (32, 1, 1) [1 SIMD group per KV head; lane handles (2*lane, 2*lane+1) & (+64)]
kernel void dspark_ctx_kv_norm_rope_write(
    device const bfloat* kv_in     [[buffer(0)]], // [B, 2 * HK * 128]
    device const bfloat* k_norm_w  [[buffer(1)]], // [128] BF16
    device bfloat* k_cache         [[buffer(2)]], // [HK, kv_cap, 128]
    device bfloat* v_cache         [[buffer(3)]], // [HK, kv_cap, 128]
    constant DsparkQkRopeParams& p [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x;
    uint b  = tgid.y;
    if (kh >= p.HK || b >= p.B) return;

    uint row_stride = 2u * p.HK * 128u;
    device const bfloat* row = kv_in + (uint64_t)b * (uint64_t)row_stride;
    device const bfloat* ksrc = row + (uint64_t)kh * 128ull;
    device const bfloat* vsrc = row + (uint64_t)(p.HK + kh) * 128ull;

    // NeoX half-split RoPE pairs: (i0, i0+64) and (i1, i1+64)
    uint i0 = lane * 2u;       // 0, 2, ..., 62
    uint i1 = i0 + 1u;         // 1, 3, ..., 63
    float lo0 = (float)ksrc[i0],      lo1 = (float)ksrc[i1];
    float hi0 = (float)ksrc[i0 + 64u], hi1 = (float)ksrc[i1 + 64u];

    float ss = lo0 * lo0 + lo1 * lo1 + hi0 * hi0 + hi1 * hi1;
    float inv_rms = metal::precise::rsqrt(simd_sum(ss) * (1.0f / 128.0f) + p.eps);

    lo0 = (float)(bfloat)(lo0 * inv_rms * (float)k_norm_w[i0]);
    lo1 = (float)(bfloat)(lo1 * inv_rms * (float)k_norm_w[i1]);
    hi0 = (float)(bfloat)(hi0 * inv_rms * (float)k_norm_w[i0 + 64u]);
    hi1 = (float)(bfloat)(hi1 * inv_rms * (float)k_norm_w[i1 + 64u]);

    uint pos = p.pos_offset + b;
    float ang0 = (float)pos / metal::precise::pow(p.rope_theta, (float)(2u * i0) * (1.0f / 128.0f));
    float ang1 = (float)pos / metal::precise::pow(p.rope_theta, (float)(2u * i1) * (1.0f / 128.0f));
    float c0 = metal::precise::cos(ang0), s0 = metal::precise::sin(ang0);
    float c1 = metal::precise::cos(ang1), s1 = metal::precise::sin(ang1);

    uint slot = pos % p.kv_cap;
    uint64_t dst_off = ((uint64_t)kh * (uint64_t)p.kv_cap + (uint64_t)slot) * 128ull;
    device bfloat* kdst = k_cache + dst_off;
    device bfloat* vdst = v_cache + dst_off;

    kdst[i0]       = (bfloat)(lo0 * c0 - hi0 * s0);
    kdst[i0 + 64u] = (bfloat)(lo0 * s0 + hi0 * c0);
    kdst[i1]       = (bfloat)(lo1 * c1 - hi1 * s1);
    kdst[i1 + 64u] = (bfloat)(lo1 * s1 + hi1 * c1);

    vdst[i0]       = vsrc[i0];
    vdst[i0 + 64u] = vsrc[i0 + 64u];
    vdst[i1]       = vsrc[i1];
    vdst[i1 + 64u] = vsrc[i1 + 64u];
}

// Draft block QK-norm + Qwen3 NeoX half-split RoPE + split into Q[B,HQ,128], K_blk[B,HK,128], V_blk[B,HK,128]
// Dispatch: grid = (HQ + HK, B, 1), tg = (32, 1, 1)
kernel void dspark_qk_norm_neox_rope_blk(
    device const bfloat* qkv       [[buffer(0)]], // [B, (HQ + 2*HK) * 128]
    device const bfloat* q_norm_w  [[buffer(1)]], // [128] BF16
    device const bfloat* k_norm_w  [[buffer(2)]], // [128] BF16
    device bfloat* q_out           [[buffer(3)]], // [B, HQ, 128]
    device bfloat* k_blk           [[buffer(4)]], // [B, HK, 128]
    device bfloat* v_blk           [[buffer(5)]], // [B, HK, 128]
    constant DsparkQkRopeParams& p [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h_idx = tgid.x;
    uint b = tgid.y;
    if (b >= p.B || h_idx >= (p.HQ + p.HK)) return;

    uint qkv_stride = (p.HQ + 2u * p.HK) * 128u;
    device const bfloat* row = qkv + (uint64_t)b * (uint64_t)qkv_stride;
    bool is_q = (h_idx < p.HQ);
    device const bfloat* src = is_q
        ? (row + (uint64_t)h_idx * 128ull)
        : (row + (uint64_t)(p.HQ + (h_idx - p.HQ)) * 128ull);
    device const bfloat* nw = is_q ? q_norm_w : k_norm_w;

    uint i0 = lane * 2u;       // 0, 2, ..., 62
    uint i1 = i0 + 1u;         // 1, 3, ..., 63
    float lo0 = (float)src[i0],       lo1 = (float)src[i1];
    float hi0 = (float)src[i0 + 64u], hi1 = (float)src[i1 + 64u];

    float ss = lo0 * lo0 + lo1 * lo1 + hi0 * hi0 + hi1 * hi1;
    float inv_rms = metal::precise::rsqrt(simd_sum(ss) * (1.0f / 128.0f) + p.eps);

    lo0 = (float)(bfloat)(lo0 * inv_rms * (float)nw[i0]);
    lo1 = (float)(bfloat)(lo1 * inv_rms * (float)nw[i1]);
    hi0 = (float)(bfloat)(hi0 * inv_rms * (float)nw[i0 + 64u]);
    hi1 = (float)(bfloat)(hi1 * inv_rms * (float)nw[i1 + 64u]);

    uint pos = p.pos_offset + b;
    float ang0 = (float)pos / metal::precise::pow(p.rope_theta, (float)(2u * i0) * (1.0f / 128.0f));
    float ang1 = (float)pos / metal::precise::pow(p.rope_theta, (float)(2u * i1) * (1.0f / 128.0f));
    float c0 = metal::precise::cos(ang0), s0 = metal::precise::sin(ang0);
    float c1 = metal::precise::cos(ang1), s1 = metal::precise::sin(ang1);

    float rlo0 = lo0 * c0 - hi0 * s0, rhi0 = lo0 * s0 + hi0 * c0;
    float rlo1 = lo1 * c1 - hi1 * s1, rhi1 = lo1 * s1 + hi1 * c1;

    if (is_q) {
        device bfloat* dst = q_out + ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)h_idx) * 128ull;
        dst[i0] = (bfloat)rlo0;       dst[i0 + 64u] = (bfloat)rhi0;
        dst[i1] = (bfloat)rlo1;       dst[i1 + 64u] = (bfloat)rhi1;
    } else {
        uint kh = h_idx - p.HQ;
        uint64_t blk_off = ((uint64_t)b * (uint64_t)p.HK + (uint64_t)kh) * 128ull;
        device bfloat* kdst = k_blk + blk_off;
        kdst[i0] = (bfloat)rlo0;      kdst[i0 + 64u] = (bfloat)rhi0;
        kdst[i1] = (bfloat)rlo1;      kdst[i1 + 64u] = (bfloat)rhi1;

        device const bfloat* vsrc = row + (uint64_t)(p.HQ + p.HK + kh) * 128ull;
        device bfloat* vdst = v_blk + blk_off;
        vdst[i0]       = vsrc[i0];       vdst[i0 + 64u] = vsrc[i0 + 64u];
        vdst[i1]       = vsrc[i1];       vdst[i1 + 64u] = vsrc[i1 + 64u];
    }
}

// Split-K Causal Sliding-Window Draft Attention (D=128)
// Attends to ctx_cache[win_start .. ctx_len-1] + block K/V[0 .. b] (causal!)
// Phase 1: grid = (HQ, B, num_splits), tg = (128, 1, 1)
// Phase 2: reuses flash_decode_d128_reduce!
struct DsparkAttnParams {
    uint32_t B;           // block_size (8)
    uint32_t HQ;          // 32
    uint32_t HK;          // 4
    uint32_t ctx_len;     // number of context tokens in draft KV cache
    uint32_t kv_cap;      // ring capacity (32768)
    uint32_t window_size; // 32768
    uint32_t is_causal;   // 1 = causal within block (Ergo-dspark sliding_attention)
    uint32_t num_splits;
    float scale;          // 1 / sqrt(128)
    uint32_t _pad;
};

kernel void dspark_attn_d128_splitk(
    device const bfloat* Q        [[buffer(0)]], // [B, HQ, 128]
    device const bfloat* k_cache  [[buffer(1)]], // [HK, kv_cap, 128]
    device const bfloat* v_cache  [[buffer(2)]], // [HK, kv_cap, 128]
    device const bfloat* k_blk    [[buffer(3)]], // [B, HK, 128]
    device const bfloat* v_blk    [[buffer(4)]], // [B, HK, 128]
    device float* partial_out     [[buffer(5)]], // [B, HQ, num_splits, 128]
    device float* partial_ml      [[buffer(6)]], // [B, HQ, num_splits, 2]
    constant DsparkAttnParams& p  [[buffer(7)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint b  = tgid.y;
    uint sp = tgid.z;
    if (qh >= p.HQ || b >= p.B || sp >= p.num_splits) return;

    uint q_pos = p.ctx_len + b;
    uint blk_keys = (p.is_causal != 0u) ? (b + 1u) : p.B;
    uint total_end = p.ctx_len + blk_keys;
    uint kv_start = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    if (kv_start > p.ctx_len) kv_start = p.ctx_len;
    uint total_kv = total_end - kv_start;

    uint chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
    uint s_begin = kv_start + sp * chunk;
    uint s_end = min(total_end, s_begin + chunk);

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

    uint64_t kh_base = (uint64_t)kh * (uint64_t)p.kv_cap * 128ull;

    for (uint pos = s_begin + sg; pos < s_end; pos += 4u) {
        float4 kv, vv;
        if (pos < p.ctx_len) {
            uint slot = pos % p.kv_cap;
            uint64_t off = kh_base + (uint64_t)slot * 128ull + lane * 4u;
            kv = float4(*(device const bfloat4*)(k_cache + off));
            vv = float4(*(device const bfloat4*)(v_cache + off));
        } else {
            uint jb = pos - p.ctx_len;
            uint64_t off = ((uint64_t)jb * p.HK + kh) * 128ull + lane * 4u;
            kv = float4(*(device const bfloat4*)(k_blk + off));
            vv = float4(*(device const bfloat4*)(v_blk + off));
        }
        float score = simd_sum(dot(qv, kv)) * p.scale;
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

struct DsparkSwigluParams {
    uint32_t total_elems; // B * I_loc
    uint32_t _p0;
    uint32_t _p1;
    uint32_t _p2;
};

// Fused SwiGLU: out[i] = silu(gate[i]) * up[i]
// Dispatch: grid = (ceil(total_elems / 1024), 1, 1), tg = (256, 1, 1)
kernel void dspark_swiglu_bf16(
    device const bfloat* gate     [[buffer(0)]],
    device const bfloat* up       [[buffer(1)]],
    device bfloat* out            [[buffer(2)]],
    constant DsparkSwigluParams& p [[buffer(3)]],
    uint gid                      [[thread_position_in_grid]]
) {
    uint i = gid * 4u;
    if (i >= p.total_elems) return;
    float4 g = float4(*(device const bfloat4*)(gate + i));
    float4 u = float4(*(device const bfloat4*)(up + i));
    float4 sg = g / (1.0f + metal::precise::exp(-g));
    float4 o = sg * u;
    *(device bfloat4*)(out + i) = bfloat4((bfloat)o.x, (bfloat)o.y, (bfloat)o.z, (bfloat)o.w);
}

// Rank-256 VanillaMarkov Step Bias Add:
//   out_logits[v] = base_logits[v] + dot(markov_w1[prev_tok], markov_w2_shard[v])
// Single-iteration bandwidth-bound GEMV (rank=256 = 32 lanes x 8 BF16s = 1 ulong2 per lane!)
// Dispatch: grid = (ceil(V_local / 8), 1, 1), tg = (64, 1, 1) [2 SGs x 4 rows/SG]
struct DsparkMarkovParams {
    uint32_t V_local;  // 131072
    uint32_t rank;     // 256
    uint32_t prev_tok; // previous drafted token ID (anchor at step 0)
    uint32_t _pad;
};

kernel void dspark_markov_bias_add(
    device const float* base_logits [[buffer(0)]], // [V_local] FP32
    device const bfloat* markov_w1  [[buffer(1)]], // [V_full, 256] BF16
    device const bfloat* markov_w2  [[buffer(2)]], // [V_local, 256] BF16
    device float* out_logits        [[buffer(3)]], // [V_local] FP32
    constant DsparkMarkovParams& p  [[buffer(4)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = tgid * 8u + sg * 4u;
    if (rb >= p.V_local) return;
    uint r0 = rb, r1 = min(rb + 1u, p.V_local - 1u);
    uint r2 = min(rb + 2u, p.V_local - 1u), r3 = min(rb + 3u, p.V_local - 1u);

    // Load 8 BF16 elements of latent = markov_w1[prev_tok] (rank=256 -> exact 32 lanes x 8!)
    device const bfloat* lat = markov_w1 + (uint64_t)p.prev_tok * (uint64_t)p.rank;
    ulong2 lr = *(device const ulong2*)(lat + lane * 8u);
    float4 x0 = float4(as_type<bfloat4>(lr.x));
    float4 x1 = float4(as_type<bfloat4>(lr.y));

    uint64_t k_off = (uint64_t)(lane * 8u);
    ulong2 w0 = *(device const ulong2*)(markov_w2 + (uint64_t)r0 * p.rank + k_off);
    ulong2 w1 = *(device const ulong2*)(markov_w2 + (uint64_t)r1 * p.rank + k_off);
    ulong2 w2 = *(device const ulong2*)(markov_w2 + (uint64_t)r2 * p.rank + k_off);
    ulong2 w3 = *(device const ulong2*)(markov_w2 + (uint64_t)r3 * p.rank + k_off);

    float b0 = simd_sum(dot(float4(as_type<bfloat4>(w0.x)), x0) + dot(float4(as_type<bfloat4>(w0.y)), x1));
    float b1 = simd_sum(dot(float4(as_type<bfloat4>(w1.x)), x0) + dot(float4(as_type<bfloat4>(w1.y)), x1));
    float b2 = simd_sum(dot(float4(as_type<bfloat4>(w2.x)), x0) + dot(float4(as_type<bfloat4>(w2.y)), x1));
    float b3 = simd_sum(dot(float4(as_type<bfloat4>(w3.x)), x0) + dot(float4(as_type<bfloat4>(w3.y)), x1));

    if (lane == 0u) {
        out_logits[r0] = base_logits[r0] + b0;
        if (rb + 1u < p.V_local) out_logits[r1] = base_logits[r1] + b1;
        if (rb + 2u < p.V_local) out_logits[r2] = base_logits[r2] + b2;
        if (rb + 3u < p.V_local) out_logits[r3] = base_logits[r3] + b3;
    }
}

// ----------------------------------------------------------------------------
// Fused Rank-256 VanillaMarkov + Top-4 Local Reduction (ZERO 512 KiB logit DRAM round-trip!)
// Phase 1: grid = (256, 1, 1), tg = (128, 1, 1) [1024 SGs total, 128 rows/SG, 4 rows/iter ILP]
//   Loads markov_w1[prev_tok] ONCE per SG and writes 1024 x 4 TopKEntry partials (32 KiB L2-resident!)
// Phase 2: grid = (1, 1, 1), tg = (256, 1, 1) -> exact global top-4 (32 bytes!)
// ----------------------------------------------------------------------------
struct DsparkMarkovTop4Params {
    uint32_t V_local;      // 131072
    uint32_t rank;         // 256
    uint32_t prev_tok;
    uint32_t vocab_offset; // rank * V_local
};

struct DsparkTopEntry {
    float logit;
    uint32_t token_id;
};

inline bool better_entry(float va, uint32_t ia, float vb, uint32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

inline void insert_top4(thread float (&tv)[4], thread uint32_t (&ti)[4], float v, uint32_t id) {
    if (!better_entry(v, id, tv[3], ti[3])) return;
    if (better_entry(v, id, tv[0], ti[0])) {
        tv[3] = tv[2]; ti[3] = ti[2];
        tv[2] = tv[1]; ti[2] = ti[1];
        tv[1] = tv[0]; ti[1] = ti[0];
        tv[0] = v;     ti[0] = id;
    } else if (better_entry(v, id, tv[1], ti[1])) {
        tv[3] = tv[2]; ti[3] = ti[2];
        tv[2] = tv[1]; ti[2] = ti[1];
        tv[1] = v;     ti[1] = id;
    } else if (better_entry(v, id, tv[2], ti[2])) {
        tv[3] = tv[2]; ti[3] = ti[2];
        tv[2] = v;     ti[2] = id;
    } else {
        tv[3] = v;     ti[3] = id;
    }
}

kernel void dspark_markov_top4_phase1(
    device const float* base_logits   [[buffer(0)]],
    device const bfloat* markov_w1    [[buffer(1)]],
    device const bfloat* markov_w2    [[buffer(2)]],
    device DsparkTopEntry* partials   [[buffer(3)]], // [1024 * 4]
    constant DsparkMarkovTop4Params& p [[buffer(4)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint sg_global = tgid * 4u + sg; // 0..1023
    uint rows_per_sg = (p.V_local + 1023u) >> 10; // 128 for V_local=131072
    uint r_begin = sg_global * rows_per_sg;
    uint r_end = min(p.V_local, r_begin + rows_per_sg);

    // Load latent markov_w1[prev_tok] ONCE for all 128 rows!
    device const bfloat* lat = markov_w1 + (uint64_t)p.prev_tok * (uint64_t)p.rank;
    ulong2 lr = *(device const ulong2*)(lat + lane * 8u);
    float4 x0 = float4(as_type<bfloat4>(lr.x));
    float4 x1 = float4(as_type<bfloat4>(lr.y));
    uint64_t k_off = (uint64_t)(lane * 8u);

    float tv[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
    uint32_t ti[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};

    for (uint rb = r_begin; rb < r_end; rb += 4u) {
        uint r0 = rb, r1 = min(rb + 1u, p.V_local - 1u);
        uint r2 = min(rb + 2u, p.V_local - 1u), r3 = min(rb + 3u, p.V_local - 1u);
        ulong2 w0 = *(device const ulong2*)(markov_w2 + (uint64_t)r0 * p.rank + k_off);
        ulong2 w1 = *(device const ulong2*)(markov_w2 + (uint64_t)r1 * p.rank + k_off);
        ulong2 w2 = *(device const ulong2*)(markov_w2 + (uint64_t)r2 * p.rank + k_off);
        ulong2 w3 = *(device const ulong2*)(markov_w2 + (uint64_t)r3 * p.rank + k_off);

        float b0 = simd_sum(dot(float4(as_type<bfloat4>(w0.x)), x0) + dot(float4(as_type<bfloat4>(w0.y)), x1));
        float b1 = simd_sum(dot(float4(as_type<bfloat4>(w1.x)), x0) + dot(float4(as_type<bfloat4>(w1.y)), x1));
        float b2 = simd_sum(dot(float4(as_type<bfloat4>(w2.x)), x0) + dot(float4(as_type<bfloat4>(w2.y)), x1));
        float b3 = simd_sum(dot(float4(as_type<bfloat4>(w3.x)), x0) + dot(float4(as_type<bfloat4>(w3.y)), x1));

        if (lane == 0u) {
            insert_top4(tv, ti, base_logits[r0] + b0, p.vocab_offset + r0);
            if (rb + 1u < r_end) insert_top4(tv, ti, base_logits[r1] + b1, p.vocab_offset + r1);
            if (rb + 2u < r_end) insert_top4(tv, ti, base_logits[r2] + b2, p.vocab_offset + r2);
            if (rb + 3u < r_end) insert_top4(tv, ti, base_logits[r3] + b3, p.vocab_offset + r3);
        }
    }

    if (lane == 0u) {
        uint base_out = sg_global * 4u;
        for (uint j = 0u; j < 4u; ++j) {
            partials[base_out + j] = {tv[j], ti[j]};
        }
    }
}

kernel void dspark_markov_top4_phase2(
    device const DsparkTopEntry* partials [[buffer(0)]], // [4096]
    device DsparkTopEntry* out_top4       [[buffer(1)]], // [4]
    uint tid                              [[thread_index_in_threadgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    float tv[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
    uint32_t ti[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};

    for (uint i = tid; i < 4096u; i += 256u) {
        DsparkTopEntry e = partials[i];
        insert_top4(tv, ti, e.logit, e.token_id);
    }

    threadgroup float sm_v[8];
    threadgroup uint32_t sm_id[8];
    uint cur = 0u;

    for (uint k = 0u; k < 4u; ++k) {
        float cv = (cur < 4u) ? tv[cur] : -1e38f;
        uint32_t ci = (cur < 4u) ? ti[cur] : 0xFFFFFFFFu;

        // SIMD-level max with exact smallest-id tie-break
        float smax = simd_max(cv);
        uint32_t cand_id = (cv == smax) ? ci : 0xFFFFFFFFu;
        uint32_t win_id = simd_min(cand_id);
        if (lane == 0u) {
            sm_v[sg] = smax;
            sm_id[sg] = win_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gv = sm_v[0];
        uint32_t gi = sm_id[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (better_entry(sm_v[s], sm_id[s], gv, gi)) {
                gv = sm_v[s];
                gi = sm_id[s];
            }
        }
        if (tid == 0u) {
            out_top4[k] = {gv, gi};
        }
        if (cur < 4u && tv[cur] == gv && ti[cur] == gi) {
            cur++;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// Wave 2: Lossless Q4_H16 (FP4 E2M1 + Group-16 FP16 Scale) Drafter Kernels
//   - Cuts Ergo-dspark 5L backbone weight reads 3.20x (3.25 GB -> 1.02 GB, -2.23 GiB RAM!)
//   - Exact float4 accumulation (NEVER half4 dot -> zero MLP overflow!)
//   - 100% lossless via exact target verification!
// ============================================================================
struct Q4GemvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t flags;
};

// Dedicated zero-spill M=8, 1-Row-Per-SG, tg=128 (4 rows/TG) Single-Dequant Q4_H16 GEMV -> BF16
// Unpacks each 8-nibble FP4 word ONCE and dots against all 8 batch rows (8x less FP4 unpack ALU, ~30 regs!).
// Dispatch: grid = (ceil(N/4), 1, 1), tg = (128, 1, 1)
kernel void gemv_q4h16_m8_2r(
    device const bfloat* X   [[buffer(0)]], // [8, K] BF16
    device const uchar* W    [[buffer(1)]], // [N, K/2] packed FP4 E2M1
    device const half* S     [[buffer(2)]], // [N, K/16] FP16 scales
    device bfloat* Y         [[buffer(3)]], // [8, N] BF16
    constant Q4GemvParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (row >= p.N) return;

    uint64_t K64 = (uint64_t)p.K;
    uint64_t N64 = (uint64_t)p.N;
    device const uchar* wA = W + (uint64_t)row * (K64 >> 1);
    device const half*  sA = S + (uint64_t)row * (K64 >> 4);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint4 vw = *(device const uint4*)(wA + (k >> 1));
        half2 hs = *(device const half2*)(sA + (k >> 4));
        float sc0 = (float)hs.x, sc1 = (float)hs.y;
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;

        #define DOT_W8(WU, KOFF, T0, T1, T2, T3, T4, T5, T6, T7) { \
            uchar4 b = as_type<uchar4>(WU); \
            float4 w0 = float4(half4(FP4_PAIR_H[b.x], FP4_PAIR_H[b.y])); \
            float4 w1 = float4(half4(FP4_PAIR_H[b.z], FP4_PAIR_H[b.w])); \
            { ulong2 xr = *(device const ulong2*)(X + 0ull * K64 + k + (KOFF)); T0 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); } \
            { ulong2 xr = *(device const ulong2*)(X + 1ull * K64 + k + (KOFF)); T1 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); } \
            { ulong2 xr = *(device const ulong2*)(X + 2ull * K64 + k + (KOFF)); T2 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); } \
            { ulong2 xr = *(device const ulong2*)(X + 3ull * K64 + k + (KOFF)); T3 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); } \
            { ulong2 xr = *(device const ulong2*)(X + 4ull * K64 + k + (KOFF)); T4 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); } \
            { ulong2 xr = *(device const ulong2*)(X + 5ull * K64 + k + (KOFF)); T5 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); } \
            { ulong2 xr = *(device const ulong2*)(X + 6ull * K64 + k + (KOFF)); T6 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); } \
            { ulong2 xr = *(device const ulong2*)(X + 7ull * K64 + k + (KOFF)); T7 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); } \
        }
        DOT_W8(vw.x, 0u,  t0, t1, t2, t3, t4, t5, t6, t7)
        DOT_W8(vw.y, 8u,  t0, t1, t2, t3, t4, t5, t6, t7)
        a0 = fma(t0, sc0, a0); a1 = fma(t1, sc0, a1); a2 = fma(t2, sc0, a2); a3 = fma(t3, sc0, a3);
        a4 = fma(t4, sc0, a4); a5 = fma(t5, sc0, a5); a6 = fma(t6, sc0, a6); a7 = fma(t7, sc0, a7);

        t0 = t1 = t2 = t3 = t4 = t5 = t6 = t7 = 0.0f;
        DOT_W8(vw.z, 16u, t0, t1, t2, t3, t4, t5, t6, t7)
        DOT_W8(vw.w, 24u, t0, t1, t2, t3, t4, t5, t6, t7)
        a0 = fma(t0, sc1, a0); a1 = fma(t1, sc1, a1); a2 = fma(t2, sc1, a2); a3 = fma(t3, sc1, a3);
        a4 = fma(t4, sc1, a4); a5 = fma(t5, sc1, a5); a6 = fma(t6, sc1, a6); a7 = fma(t7, sc1, a7);
        #undef DOT_W8
    }

    float r0 = simd_sum(a0), r1 = simd_sum(a1), r2 = simd_sum(a2), r3 = simd_sum(a3);
    float r4 = simd_sum(a4), r5 = simd_sum(a5), r6 = simd_sum(a6), r7 = simd_sum(a7);
    if (lane == 0u) {
        Y[0ull * N64 + row] = (bfloat)r0; Y[1ull * N64 + row] = (bfloat)r1;
        Y[2ull * N64 + row] = (bfloat)r2; Y[3ull * N64 + row] = (bfloat)r3;
        Y[4ull * N64 + row] = (bfloat)r4; Y[5ull * N64 + row] = (bfloat)r5;
        Y[6ull * N64 + row] = (bfloat)r6; Y[7ull * N64 + row] = (bfloat)r7;
    }
}

// Dedicated zero-spill M=8, 1-Row-Per-SG, tg=128 Single-Dequant Q4_H16 GEMV -> FP32 (for draft lm_head!)
// Dispatch: grid = (ceil(N/4), 1, 1), tg = (128, 1, 1)
kernel void gemv_q4h16_to_f32_m8_2r(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const half* S     [[buffer(2)]],
    device float* Y          [[buffer(3)]],
    constant Q4GemvParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (row >= p.N) return;

    uint64_t K64 = (uint64_t)p.K;
    uint64_t N64 = (uint64_t)p.N;
    device const uchar* wA = W + (uint64_t)row * (K64 >> 1);
    device const half*  sA = S + (uint64_t)row * (K64 >> 4);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint4 vw = *(device const uint4*)(wA + (k >> 1));
        half2 hs = *(device const half2*)(sA + (k >> 4));
        float sc0 = (float)hs.x, sc1 = (float)hs.y;
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;

        #define DOT_W8(WU, KOFF, T0, T1, T2, T3, T4, T5, T6, T7) { \
            uchar4 b = as_type<uchar4>(WU); \
            float4 w0 = float4(half4(FP4_PAIR_H[b.x], FP4_PAIR_H[b.y])); \
            float4 w1 = float4(half4(FP4_PAIR_H[b.z], FP4_PAIR_H[b.w])); \
            { ulong2 xr = *(device const ulong2*)(X + 0ull * K64 + k + (KOFF)); T0 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); } \
            { ulong2 xr = *(device const ulong2*)(X + 1ull * K64 + k + (KOFF)); T1 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); } \
            { ulong2 xr = *(device const ulong2*)(X + 2ull * K64 + k + (KOFF)); T2 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); } \
            { ulong2 xr = *(device const ulong2*)(X + 3ull * K64 + k + (KOFF)); T3 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); } \
            { ulong2 xr = *(device const ulong2*)(X + 4ull * K64 + k + (KOFF)); T4 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); } \
            { ulong2 xr = *(device const ulong2*)(X + 5ull * K64 + k + (KOFF)); T5 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); } \
            { ulong2 xr = *(device const ulong2*)(X + 6ull * K64 + k + (KOFF)); T6 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); } \
            { ulong2 xr = *(device const ulong2*)(X + 7ull * K64 + k + (KOFF)); T7 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); } \
        }
        DOT_W8(vw.x, 0u,  t0, t1, t2, t3, t4, t5, t6, t7)
        DOT_W8(vw.y, 8u,  t0, t1, t2, t3, t4, t5, t6, t7)
        a0 = fma(t0, sc0, a0); a1 = fma(t1, sc0, a1); a2 = fma(t2, sc0, a2); a3 = fma(t3, sc0, a3);
        a4 = fma(t4, sc0, a4); a5 = fma(t5, sc0, a5); a6 = fma(t6, sc0, a6); a7 = fma(t7, sc0, a7);

        t0 = t1 = t2 = t3 = t4 = t5 = t6 = t7 = 0.0f;
        DOT_W8(vw.z, 16u, t0, t1, t2, t3, t4, t5, t6, t7)
        DOT_W8(vw.w, 24u, t0, t1, t2, t3, t4, t5, t6, t7)
        a0 = fma(t0, sc1, a0); a1 = fma(t1, sc1, a1); a2 = fma(t2, sc1, a2); a3 = fma(t3, sc1, a3);
        a4 = fma(t4, sc1, a4); a5 = fma(t5, sc1, a5); a6 = fma(t6, sc1, a6); a7 = fma(t7, sc1, a7);
        #undef DOT_W8
    }

    float r0 = simd_sum(a0), r1 = simd_sum(a1), r2 = simd_sum(a2), r3 = simd_sum(a3);
    float r4 = simd_sum(a4), r5 = simd_sum(a5), r6 = simd_sum(a6), r7 = simd_sum(a7);
    if (lane == 0u) {
        Y[0ull * N64 + row] = r0; Y[1ull * N64 + row] = r1;
        Y[2ull * N64 + row] = r2; Y[3ull * N64 + row] = r3;
        Y[4ull * N64 + row] = r4; Y[5ull * N64 + row] = r5;
        Y[6ull * N64 + row] = r6; Y[7ull * N64 + row] = r7;
    }
}

// General M=1..8 Q4_H16 GEMV -> BF16 (used when max_new_tokens - 1 < 8)
// Dispatch: grid = (ceil(N/4), 1, 1), tg = (64, 1, 1)
kernel void gemv_q4h16_mb(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const half* S     [[buffer(2)]],
    device bfloat* Y         [[buffer(3)]],
    constant Q4GemvParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row0 = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (row0 >= p.N) return;
    bool has_r1 = (row0 + 1u) < p.N;
    uint row1 = has_r1 ? (row0 + 1u) : row0;
    uint M = min(8u, p.M);

    uint64_t K64 = (uint64_t)p.K;
    uint64_t N64 = (uint64_t)p.N;
    uint64_t kb = K64 >> 1;
    uint64_t kg = K64 >> 4;
    device const uchar* wA = W + (uint64_t)row0 * kb;
    device const uchar* wB = W + (uint64_t)row1 * kb;
    device const half*  sA = S + (uint64_t)row0 * kg;
    device const half*  sB = S + (uint64_t)row1 * kg;

    float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
    float c0=0, c1=0, c2=0, c3=0, c4=0, c5=0, c6=0, c7=0;

    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint off = k >> 1, g = k >> 4;
        uint4 vwA = *(device const uint4*)(wA + off);
        uint4 vwB = *(device const uint4*)(wB + off);
        half2 hsA = *(device const half2*)(sA + g);
        half2 hsB = *(device const half2*)(sB + g);
        float sA0 = (float)hsA.x, sA1 = (float)hsA.y;
        float sB0 = (float)hsB.x, sB1 = (float)hsB.y;
        #define ACC_G(BIDX, AA, CC) if (BIDX < M) { \
            device const bfloat* xp = X + (uint64_t)(BIDX) * K64 + k; \
            float tA0, tB0, tA1, tB1; \
            { ulong2 xr = *(device const ulong2*)(xp);       float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); tA0  = fp4_dot8_f4(vwA.x, x0, x1); tB0  = fp4_dot8_f4(vwB.x, x0, x1); } \
            { ulong2 xr = *(device const ulong2*)(xp + 8u);  float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); tA0 += fp4_dot8_f4(vwA.y, x0, x1); tB0 += fp4_dot8_f4(vwB.y, x0, x1); } \
            { ulong2 xr = *(device const ulong2*)(xp + 16u); float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); tA1  = fp4_dot8_f4(vwA.z, x0, x1); tB1  = fp4_dot8_f4(vwB.z, x0, x1); } \
            { ulong2 xr = *(device const ulong2*)(xp + 24u); float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); tA1 += fp4_dot8_f4(vwA.w, x0, x1); tB1 += fp4_dot8_f4(vwB.w, x0, x1); } \
            AA = fma(tA0, sA0, fma(tA1, sA1, AA)); \
            CC = fma(tB0, sB0, fma(tB1, sB1, CC)); \
        }
        ACC_G(0u, a0, c0) ACC_G(1u, a1, c1) ACC_G(2u, a2, c2) ACC_G(3u, a3, c3)
        if (M > 4u) { ACC_G(4u, a4, c4) ACC_G(5u, a5, c5) ACC_G(6u, a6, c6) ACC_G(7u, a7, c7) }
        #undef ACC_G
    }
    #define ST_G(BIDX, AA, CC) if (BIDX < M) { \
        float r = simd_sum(AA), o = simd_sum(CC); \
        if (lane == 0u) { Y[(uint64_t)(BIDX) * N64 + row0] = (bfloat)r; if (has_r1) Y[(uint64_t)(BIDX) * N64 + row1] = (bfloat)o; } \
    }
    ST_G(0u, a0, c0) ST_G(1u, a1, c1) ST_G(2u, a2, c2) ST_G(3u, a3, c3)
    if (M > 4u) { ST_G(4u, a4, c4) ST_G(5u, a5, c5) ST_G(6u, a6, c6) ST_G(7u, a7, c7) }
    #undef ST_G
}

kernel void gemv_q4h16_to_f32_mb(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const half* S     [[buffer(2)]],
    device float* Y          [[buffer(3)]],
    constant Q4GemvParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row0 = stripe_tile_id(tgid.x, num_tiles) * 4u + sg * 2u;
    if (row0 >= p.N) return;
    bool has_r1 = (row0 + 1u) < p.N;
    uint row1 = has_r1 ? (row0 + 1u) : row0;
    uint M = min(8u, p.M);

    uint64_t K64 = (uint64_t)p.K;
    uint64_t N64 = (uint64_t)p.N;
    uint64_t kb = K64 >> 1;
    uint64_t kg = K64 >> 4;
    device const uchar* wA = W + (uint64_t)row0 * kb;
    device const uchar* wB = W + (uint64_t)row1 * kb;
    device const half*  sA = S + (uint64_t)row0 * kg;
    device const half*  sB = S + (uint64_t)row1 * kg;

    float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
    float c0=0, c1=0, c2=0, c3=0, c4=0, c5=0, c6=0, c7=0;

    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint off = k >> 1, g = k >> 4;
        uint4 vwA = *(device const uint4*)(wA + off);
        uint4 vwB = *(device const uint4*)(wB + off);
        half2 hsA = *(device const half2*)(sA + g);
        half2 hsB = *(device const half2*)(sB + g);
        float sA0 = (float)hsA.x, sA1 = (float)hsA.y;
        float sB0 = (float)hsB.x, sB1 = (float)hsB.y;
        #define ACC_G(BIDX, AA, CC) if (BIDX < M) { \
            device const bfloat* xp = X + (uint64_t)(BIDX) * K64 + k; \
            float tA0, tB0, tA1, tB1; \
            { ulong2 xr = *(device const ulong2*)(xp);       float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); tA0  = fp4_dot8_f4(vwA.x, x0, x1); tB0  = fp4_dot8_f4(vwB.x, x0, x1); } \
            { ulong2 xr = *(device const ulong2*)(xp + 8u);  float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); tA0 += fp4_dot8_f4(vwA.y, x0, x1); tB0 += fp4_dot8_f4(vwB.y, x0, x1); } \
            { ulong2 xr = *(device const ulong2*)(xp + 16u); float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); tA1  = fp4_dot8_f4(vwA.z, x0, x1); tB1  = fp4_dot8_f4(vwB.z, x0, x1); } \
            { ulong2 xr = *(device const ulong2*)(xp + 24u); float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y)); tA1 += fp4_dot8_f4(vwA.w, x0, x1); tB1 += fp4_dot8_f4(vwB.w, x0, x1); } \
            AA = fma(tA0, sA0, fma(tA1, sA1, AA)); \
            CC = fma(tB0, sB0, fma(tB1, sB1, CC)); \
        }
        ACC_G(0u, a0, c0) ACC_G(1u, a1, c1) ACC_G(2u, a2, c2) ACC_G(3u, a3, c3)
        if (M > 4u) { ACC_G(4u, a4, c4) ACC_G(5u, a5, c5) ACC_G(6u, a6, c6) ACC_G(7u, a7, c7) }
        #undef ACC_G
    }
    #define ST_G(BIDX, AA, CC) if (BIDX < M) { \
        float r = simd_sum(AA), o = simd_sum(CC); \
        if (lane == 0u) { Y[(uint64_t)(BIDX) * N64 + row0] = r; if (has_r1) Y[(uint64_t)(BIDX) * N64 + row1] = o; } \
    }
    ST_G(0u, a0, c0) ST_G(1u, a1, c1) ST_G(2u, a2, c2) ST_G(3u, a3, c3)
    if (M > 4u) { ST_G(4u, a4, c4) ST_G(5u, a5, c5) ST_G(6u, a6, c6) ST_G(7u, a7, c7) }
    #undef ST_G
}

// GQA-8 Shared-KV Split-K Draft Attention (8x less KV DRAM reads at long contexts!)
// Dispatch: grid = (HK, B, num_splits), tg = (256, 1, 1) [8 SGs = 1 SG per Q head]
kernel void dspark_attn_d128_gqa8_splitk(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* k_cache  [[buffer(1)]],
    device const bfloat* v_cache  [[buffer(2)]],
    device const bfloat* k_blk    [[buffer(3)]],
    device const bfloat* v_blk    [[buffer(4)]],
    device float* partial_out     [[buffer(5)]],
    device float* partial_ml      [[buffer(6)]],
    constant DsparkAttnParams& p  [[buffer(7)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x;
    uint b  = tgid.y;
    uint sp = tgid.z;
    if (kh >= p.HK || b >= p.B || sp >= p.num_splits) return;
    uint qh = kh * 8u + sg;

    uint q_pos = p.ctx_len + b;
    uint blk_keys = (p.is_causal != 0u) ? (b + 1u) : p.B;
    uint total_end = p.ctx_len + blk_keys;
    uint kv_start = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    if (kv_start > p.ctx_len) kv_start = p.ctx_len;
    uint total_kv = total_end - kv_start;

    uint chunk = (total_kv + p.num_splits - 1u) / p.num_splits;
    uint s_begin = kv_start + sp * chunk;
    uint s_end = min(total_end, s_begin + chunk);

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

    threadgroup bfloat smK[8][128];
    threadgroup bfloat smV[8][128];

    for (uint base = s_begin; base < s_end; base += 8u) {
        uint pos = base + sg;
        if (pos < s_end) {
            if (pos < p.ctx_len) {
                uint slot = pos % p.kv_cap;
                uint64_t off = kh_base + (uint64_t)slot * 128ull + lane * 4u;
                *(threadgroup bfloat4*)(&smK[sg][lane * 4u]) = *(device const bfloat4*)(k_cache + off);
                *(threadgroup bfloat4*)(&smV[sg][lane * 4u]) = *(device const bfloat4*)(v_cache + off);
            } else {
                uint jb = pos - p.ctx_len;
                uint64_t off = ((uint64_t)jb * p.HK + kh) * 128ull + lane * 4u;
                *(threadgroup bfloat4*)(&smK[sg][lane * 4u]) = *(device const bfloat4*)(k_blk + off);
                *(threadgroup bfloat4*)(&smV[sg][lane * 4u]) = *(device const bfloat4*)(v_blk + off);
            }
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

// Fast INT8 (per-row FP16 scale, 256-dim row = 256B + 2B = 2x smaller!) Markov Top-4 Phase 1
// Dispatch: grid = (256, 1, 1), tg = (128, 1, 1)
kernel void dspark_markov_top4_phase1_q8(
    device const float* base_logits    [[buffer(0)]],
    device const bfloat* markov_w1     [[buffer(1)]],
    device const char* markov_w2_q8    [[buffer(2)]], // [V_local, 256] int8
    device const half* markov_w2_sc    [[buffer(3)]], // [V_local] FP16 per-row scale
    device DsparkTopEntry* partials    [[buffer(4)]], // [1024 * 4]
    constant DsparkMarkovTop4Params& p [[buffer(5)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint sg_global = tgid * 4u + sg;
    uint rows_per_sg = (p.V_local + 1023u) >> 10;
    uint r_begin = sg_global * rows_per_sg;
    uint r_end = min(p.V_local, r_begin + rows_per_sg);

    device const bfloat* lat = markov_w1 + (uint64_t)p.prev_tok * (uint64_t)p.rank;
    ulong2 lr = *(device const ulong2*)(lat + lane * 8u);
    float4 x0 = float4(as_type<bfloat4>(lr.x));
    float4 x1 = float4(as_type<bfloat4>(lr.y));
    uint64_t k_off = (uint64_t)(lane * 8u);

    float tv[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
    uint32_t ti[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};

    for (uint rb = r_begin; rb < r_end; rb += 4u) {
        uint r0 = rb, r1 = min(rb + 1u, p.V_local - 1u);
        uint r2 = min(rb + 2u, p.V_local - 1u), r3 = min(rb + 3u, p.V_local - 1u);
        char4 w0l = *(device const char4*)(markov_w2_q8 + (uint64_t)r0 * p.rank + k_off);
        char4 w0h = *(device const char4*)(markov_w2_q8 + (uint64_t)r0 * p.rank + k_off + 4u);
        char4 w1l = *(device const char4*)(markov_w2_q8 + (uint64_t)r1 * p.rank + k_off);
        char4 w1h = *(device const char4*)(markov_w2_q8 + (uint64_t)r1 * p.rank + k_off + 4u);
        char4 w2l = *(device const char4*)(markov_w2_q8 + (uint64_t)r2 * p.rank + k_off);
        char4 w2h = *(device const char4*)(markov_w2_q8 + (uint64_t)r2 * p.rank + k_off + 4u);
        char4 w3l = *(device const char4*)(markov_w2_q8 + (uint64_t)r3 * p.rank + k_off);
        char4 w3h = *(device const char4*)(markov_w2_q8 + (uint64_t)r3 * p.rank + k_off + 4u);

        float b0 = simd_sum(dot(float4(w0l), x0) + dot(float4(w0h), x1)) * (float)markov_w2_sc[r0];
        float b1 = simd_sum(dot(float4(w1l), x0) + dot(float4(w1h), x1)) * (float)markov_w2_sc[r1];
        float b2 = simd_sum(dot(float4(w2l), x0) + dot(float4(w2h), x1)) * (float)markov_w2_sc[r2];
        float b3 = simd_sum(dot(float4(w3l), x0) + dot(float4(w3h), x1)) * (float)markov_w2_sc[r3];

        if (lane == 0u) {
            insert_top4(tv, ti, base_logits[r0] + b0, p.vocab_offset + r0);
            if (rb + 1u < r_end) insert_top4(tv, ti, base_logits[r1] + b1, p.vocab_offset + r1);
            if (rb + 2u < r_end) insert_top4(tv, ti, base_logits[r2] + b2, p.vocab_offset + r2);
            if (rb + 3u < r_end) insert_top4(tv, ti, base_logits[r3] + b3, p.vocab_offset + r3);
        }
    }

    if (lane == 0u) {
        uint base_out = sg_global * 4u;
        for (uint j = 0u; j < 4u; ++j) {
            partials[base_out + j] = {tv[j], ti[j]};
        }
    }
}
