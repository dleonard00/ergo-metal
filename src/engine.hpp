#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "arena.hpp"
#include "metal_bridge.h"
#include "rdma_transport.h"
#include "weights.hpp"

namespace ergo {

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

struct SampleParams {
    float temperature = 0.0f;
    float top_p = 0.99f;
    int top_k = 0;
    uint64_t seed = 42;
};

struct TreeMask {
    uint32_t pos[16];      // Logical sequence position (ctx_len + depth[b]) for RoPE & SWA window
    uint32_t anc_mask[16]; // Bitmask of ancestor tree indices j <= b (always has bit 0 and bit b set)
};

struct EngineStats {
    double load_s = 0.0;
    double last_prefill_ms = 0.0;
    double last_decode_ms = 0.0;
    double last_rdma_ms = 0.0;
    int last_cached_tokens = 0;
    // Per-stage breakdown (populated when profile=true)
    double prof_attn_gpu_ms = 0.0;
    double prof_attn_hw_ms = 0.0;
    double prof_attn_sub_ms = 0.0;
    double prof_attn_enc_ms = 0.0;
    double prof_attn_rdma_ms = 0.0;
    double prof_moe_gpu_ms = 0.0;
    double prof_moe_hw_ms = 0.0;
    double prof_moe_sub_ms = 0.0;
    double prof_moe_enc_ms = 0.0;
    double prof_moe_rdma_ms = 0.0;
    double prof_lmhead_ms = 0.0;
    double prof_topk_ms = 0.0;
};

struct BatchSlots {
    uint32_t slot_ids[16];
    uint32_t slot_pos[16];
};

struct VarlenBatch {
    const uint32_t* row_slot = nullptr; // [B]
    const uint32_t* row_pos  = nullptr; // [B]
    uint32_t tail_idx[16]    = {0};     // row index of last token for each request
    int num_reqs             = 0;
};

struct EngineConfig {
    int max_ctx = 1048576;        // Max context per request (up to 1,048,576 via lazy 16K-paged Global KV pool!)
    int swa_ring_cap = 2048;      // SWA ring capacity (>= 512; auto-raised for chunk+window+margin)
    int chunk_size = 2048;        // Prefill chunk size (4096 in serve -> Move 37 5-Stage Asymmetric Prefill!)
    int moe_prefill_min = 161;    // Crossover from grouped verify -> NAX BM=128 MoE prefill
    int pipe_prefill_min = 99999; // 1-pass + 4-rail RDMA reads 288GB MXFP4 experts ONCE (beats 2-pass!)
    int max_decode_batch = 24;    // Max batch size for verify / Escalating PLD (K up to 23 -> B=24!)
    int num_slots = 1;            // Concurrent KV slots (serve defaults to 16 elastic slots!)
    bool enable_prefix_cache = true;
    bool capture_aux = false;     // Capture target_layer_ids [1,16,31,46,61] for DSpark!
    bool profile = false;         // Per-stage GPU/RDMA millisecond breakdown
    int ep_rep = 0;               // Move 2: hot peer experts replicated per Mac (0=off, 16=+34.9 GiB/Mac)
    std::string hot_experts_path = "configs/hot_experts_ergo.json";
};

class ErgoEngine {
public:
    static constexpr int NUM_AUX_LAYERS = 5;
    static constexpr int AUX_LAYER_IDS[NUM_AUX_LAYERS] = {1, 16, 31, 46, 61};
    static constexpr int MAX_GLOBAL_PAGES_PER_SLOT = 64; // 64 * 16,384 = 1,048,576 tokens max per slot
    static constexpr int MAX_DEC_SPLITS = 128;           // Split-K up to 128 for 256K-1M decode occupancy

    ErgoEngine() = default;
    ~ErgoEngine() { destroy(); }

    bool init(const std::string& metallib_path,
              const std::string& model_dir,
              int rank, int world_size,
              RdmaContext* rdma,
              const EngineConfig& ecfg) {
        ecfg_ = ecfg;
        rank_ = rank;
        world_size_ = world_size;
        rdma_ = rdma;

        ctx_ = mm_init(metallib_path.c_str());
        if (!ctx_) return false;

        // Create compute pipelines
        auto mk = [&](const char* name) -> MMPipeline* {
            MMPipeline* p = mm_pipeline_create(ctx_, name);
            if (!p) fprintf(stderr, "[engine] FATAL: missing Metal kernel '%s'\n", name);
            return p;
        };
        pso_first_touch_        = mk("gpu_first_touch_pages");
        pso_embed_first_norm_   = mk("embed_and_first_norm");
        pso_first_norm_         = mk("first_norm_from_h_res");
        pso_post_res_next_      = mk("post_norm_residual_next_norm");
        pso_moe_fin_res_next_   = mk("moe_finalize_residual_next_norm");
        pso_moe_fin_res_next_bf16_ = mk("moe_finalize_residual_next_norm_bf16");
        pso_qk_rope_kv_         = mk("qk_norm_rope_kv_write");
        pso_flash_dec_sk_       = mk("flash_decode_d128_splitk");
        pso_flash_dec_gqa8_sk_  = mk("flash_decode_d128_gqa8_splitk");
        pso_flash_dec_red_      = mk("flash_decode_d128_reduce");
        pso_gemv_bf16_b1_       = mk("gemv_bf16_b1");
        pso_gemv_bf16_f32_b1_   = mk("gemv_bf16_to_f32_b1");
        pso_gemv_bf16_mb_       = mk("gemv_bf16_mb");
        pso_gemv_bf16_f32_mb_   = mk("gemv_bf16_to_f32_mb");
        pso_gemv_bf16_m8_2r_    = mk("gemv_bf16_m8_2r");
        pso_gemv_bf16_f32_m8_2r_ = mk("gemv_bf16_to_f32_m8_2r");
        pso_router_sk_          = mk("router_gemv_f32_splitk");
        pso_router_topk_        = mk("router_topk_sigmoid_ep");
        pso_router_balance_     = mk("router_ep_balance_assign");
        pso_ep_buckets_         = mk("moe_build_ep_buckets");
        pso_moe_up_b1_          = mk("moe_mxfp4_up_relu2_b1");
        pso_moe_dn_b1_          = mk("moe_mxfp4_down_b1");
        pso_moe_comb_b1_        = mk("moe_ep_rmsnorm_combine_b1");
        pso_moe_ver_up_         = mk("moe_mxfp4_verify_up_relu2");
        pso_moe_ver_dn_         = mk("moe_mxfp4_verify_down");
        pso_moe_comb_mb_        = mk("moe_ep_rmsnorm_combine_mb");
        pso_moe_comb_mb_bf16_   = mk("moe_ep_rmsnorm_combine_mb_bf16");
        pso_topk_local_         = mk("topk_reduce_local");
        pso_gemm_nax_           = mk("gemm_bf16_nax");
        pso_gemm_f32_nax_       = mk("gemm_bf16_to_f32_nax");
        pso_gemm_16x32_         = mk("gemm_bf16_nax_16x32");
        pso_gemm_f32_16x32_     = mk("gemm_bf16_to_f32_nax_16x32");
        pso_gemm_16x64_sk4_     = mk("gemm_bf16_nax_16x64_sk4");
        pso_reduce_sk4_bf16_    = mk("reduce_sk4_f32_to_bf16");
        pso_reduce_sk4_f32_     = mk("reduce_sk4_f32_to_f32");
        pso_gemm_f32_16x64_     = mk("gemm_bf16_to_f32_nax_16x64");
        pso_flash_prefill_      = mk("flash_prefill_gqa_d128_nax");
        pso_moe_prefill_nax_    = mk("moe_prefill_mxfp4_nax");
        pso_kv_compact_         = mk("kv_compact_winning_path");
        pso_aux_compact_        = mk("aux_compact_winning_path");
        pso_ep_buckets_128_     = mk("moe_build_ep_buckets_128_r2");
        pso_moe_up_seg128_      = mk("moe_mxfp4_up_seg128_r2");
        pso_moe_dn_seg128_      = mk("moe_mxfp4_dn_seg128_r2");
        pso_flash_prefill_v4_   = mk("flash_prefill_gqa_d128_v4_r2");
        pso_gemm_swiz_64x128_   = mk("gemm_bf16_nax_swiz_64x128_r2");
        pso_post_res_next_zc_   = mk("post_norm_residual_next_norm_zc_r2");
        pso_moe_fin_bf16_zc_    = mk("moe_finalize_residual_next_norm_bf16_zc_r2");
        pso_moe_fin_f32_zc_     = mk("moe_finalize_residual_next_norm_f32_zc_r2");
        pso_moe_ver_up_r2_      = mk("moe_mxfp4_verify_up_r2");
        pso_moe_ver_dn_r2_      = mk("moe_mxfp4_verify_down_r2");
        pso_gemm_16x32_sk4_     = mk("gemm_bf16_nax_16x32_sk4_r2");
        pso_qk_rope_kv_slots_   = mk("qk_norm_rope_kv_write_slots_r2");
        pso_flash_dec_gqa8_slots_ = mk("flash_decode_d128_gqa8_slots_r2");
        pso_flash_dec_slots_    = mk("flash_decode_d128_slots_r2");
        pso_router_balance_prefill_ = mk("router_ep_balance_prefill_r2");
        pso_gemv_bf16_m4_2r_    = mk("gemv_bf16_m4_2r_r2");
        pso_gemv_bf16_f32_m4_2r_ = mk("gemv_bf16_f32_m4_2r_r2");
        pso_moe_up_seg128_r3_   = mk("moe_mxfp4_up_seg128_r3");
        pso_moe_dn_seg128_r3_   = mk("moe_mxfp4_dn_seg128_r3");
        pso_moe_fin_split_bf16_zc_r3_ = mk("moe_finalize_split_bf16_zc_r3");
        pso_gemv_bf16_b1_r3_    = mk("gemv_bf16_b1_r3");
        pso_gemv_bf16_f32_b1_r3_ = mk("gemv_bf16_to_f32_b1_r3");
        pso_router_topk_bal_b1_r3_ = mk("router_topk_balance_b1_r3");
        pso_router_bal_bkt_r3_  = mk("router_balance_and_buckets_r3");
        pso_flash_dec_gqa8_sk_r3_ = mk("flash_decode_d128_gqa8_splitk_r3");
        pso_qk_rope_kv_slots_r3_ = mk("qk_norm_rope_kv_write_slots_r3");
        pso_flash_dec_gqa8_slots_r3_ = mk("flash_decode_d128_gqa8_slots_r3");
        pso_flash_dec_slots_r3_ = mk("flash_decode_d128_slots_r3");
        pso_qk_rope_kv_varlen_r3_ = mk("qk_norm_rope_kv_write_varlen_r3");
        pso_flash_pf_varlen_gqa8_r3_ = mk("flash_prefill_varlen_gqa8_r3");
        pso_gather_rows_bf16_r3_ = mk("gather_rows_bf16_r3");
        pso_qk_kv_global_paged_r3_ = mk("qk_norm_kv_write_global_paged_r3");
        pso_flash_pf_v4_paged_r3_  = mk("flash_prefill_gqa_d128_v4_paged_r3");
        pso_flash_dec_gqa8_sk_paged_r3_ = mk("flash_decode_d128_gqa8_splitk_paged_r3");
        pso_flash_dec_sk_paged_r3_ = mk("flash_decode_d128_splitk_paged_r3");
        pso_qk_kv_slots_paged_r3_  = mk("qk_norm_kv_write_slots_paged_r3");
        pso_flash_dec_gqa8_slots_paged_r3_ = mk("flash_decode_d128_gqa8_slots_paged_r3");
        pso_flash_dec_slots_paged_r3_ = mk("flash_decode_d128_slots_paged_r3");
        pso_qk_kv_varlen_paged_r3_ = mk("qk_norm_kv_write_varlen_paged_r3");
        pso_flash_pf_varlen_gqa8_paged_r3_ = mk("flash_prefill_varlen_gqa8_paged_r3");
        pso_kv_compact_global_paged_r3_ = mk("kv_compact_global_paged_r3");

        if (!pso_first_touch_ || !pso_embed_first_norm_ || !pso_first_norm_ || !pso_moe_prefill_nax_ || !pso_flash_prefill_ ||
            !pso_kv_compact_ || !pso_aux_compact_ || !pso_router_balance_ ||
            !pso_flash_dec_gqa8_sk_ ||
            !pso_gemv_bf16_m8_2r_ || !pso_gemv_bf16_f32_m8_2r_ ||
            !pso_gemm_16x64_sk4_ || !pso_reduce_sk4_bf16_ || !pso_reduce_sk4_f32_ || !pso_gemm_f32_16x64_ ||
            !pso_ep_buckets_128_ || !pso_moe_up_seg128_ || !pso_moe_dn_seg128_ ||
            !pso_flash_prefill_v4_ || !pso_gemm_swiz_64x128_ ||
            !pso_post_res_next_zc_ || !pso_moe_fin_bf16_zc_ || !pso_moe_fin_f32_zc_ ||
            !pso_moe_ver_up_r2_ || !pso_moe_ver_dn_r2_ ||
            !pso_gemm_16x32_sk4_ || !pso_qk_rope_kv_slots_ || !pso_flash_dec_gqa8_slots_ || !pso_flash_dec_slots_ ||
            !pso_router_balance_prefill_ || !pso_gemv_bf16_m4_2r_ || !pso_gemv_bf16_f32_m4_2r_ ||
            !pso_moe_up_seg128_r3_ || !pso_moe_dn_seg128_r3_ || !pso_moe_fin_split_bf16_zc_r3_ ||
            !pso_gemv_bf16_b1_r3_ || !pso_gemv_bf16_f32_b1_r3_ ||
            !pso_router_topk_bal_b1_r3_ || !pso_router_bal_bkt_r3_ || !pso_flash_dec_gqa8_sk_r3_ ||
            !pso_qk_rope_kv_slots_r3_ || !pso_flash_dec_gqa8_slots_r3_ || !pso_flash_dec_slots_r3_ ||
            !pso_qk_rope_kv_varlen_r3_ || !pso_flash_pf_varlen_gqa8_r3_ || !pso_gather_rows_bf16_r3_ ||
            !pso_qk_kv_global_paged_r3_ || !pso_flash_pf_v4_paged_r3_ ||
            !pso_flash_dec_gqa8_sk_paged_r3_ || !pso_flash_dec_sk_paged_r3_ ||
            !pso_qk_kv_slots_paged_r3_ || !pso_flash_dec_gqa8_slots_paged_r3_ || !pso_flash_dec_slots_paged_r3_ ||
            !pso_qk_kv_varlen_paged_r3_ || !pso_flash_pf_varlen_gqa8_paged_r3_ || !pso_kv_compact_global_paged_r3_) {
            return false;
        }

        // Single-Bank Residency by default on 512 GiB M5 Ultra (eliminates desktop iogpu.dynamic_lwm
        // bank-switch eviction & 1.8s idle-bank timer; matches glm53-8bit-metal at 390 GiB/Mac!).
        // Set ERGO_SPLIT_BANKS=1 to opt back into 3-bank split-queue residency.
        split_banks_ = (std::getenv("ERGO_SPLIT_BANKS") && std::atoi(std::getenv("ERGO_SPLIT_BANKS")) == 1);
        double t0 = now_s();
        weight_arena_ = new MetalArena(ctx_, MetalArena::SLAB_SIZE, 0, /*per_slab_residency=*/false, /*split_banks=*/split_banks_);
        if (!weights_.load_from_dir(model_dir, *weight_arena_, pso_first_touch_, rank_, world_size_,
                                    12, ecfg_.ep_rep, ecfg_.hot_experts_path)) {
            return false;
        }
        build_layer_slab_index();
        stats_.load_s = now_s() - t0;
        fprintf(stderr, "[engine] rank %d/%d: loaded weights (%.2f GiB in %zu slabs, %.2f GiB wired) in %.2f s (%.2f GiB/s)\n",
                rank_, world_size_,
                (double)weight_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                weight_arena_->num_slabs(),
                (double)weight_arena_->total_slab_bytes() / (1024.0 * 1024.0 * 1024.0),
                stats_.load_s,
                ((double)weight_arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0)) / std::max(stats_.load_s, 1e-3));

        ecfg_.num_slots = std::max(1, std::min(16, ecfg_.num_slots));
        if (ecfg_.max_ctx > weights_.cfg.max_position_embeddings) {
            fprintf(stderr, "[engine] rank %d: clamping --ctx %d to model max_position_embeddings=%d\n",
                    rank_, ecfg_.max_ctx, weights_.cfg.max_position_embeddings);
            ecfg_.max_ctx = weights_.cfg.max_position_embeddings;
        }
        if (ecfg_.max_ctx < 64) ecfg_.max_ctx = 64;

        for (int i = 0; i < 8; ++i) at_ring_[i] = mm_argtable_create(ctx_, 16);
        at_idx_ = 0;
        at_ = at_ring_[0];

        // Ensure SWA ring buffer never wraps inside a single 1-pass prefill chunk (+512 window + prefix margin)
        int min_swa = ecfg_.chunk_size + weights_.cfg.local_attention_window + 512;
        if (ecfg_.swa_ring_cap < min_swa) {
            ecfg_.swa_ring_cap = (min_swa + 511) & ~511;
        }
        // Allocate local SWA KV caches + scratchpad in a tight arena (512 MiB slabs -> minimal wired slack!)
        kv_arena_ = new MetalArena(ctx_, 512ull * 1024ull * 1024ull);
        alloc_kv_and_scratch();
        kv_arena_->commit_and_first_touch(pso_first_touch_);
        // Populate local KV pointer table & zero global page table AFTER first_touch!
        {
            uint64_t* ptrs = (uint64_t*)s_kv_ptrs_.cpu_ptr;
            for (int l = 0; l < weights_.cfg.num_hidden_layers; ++l) {
                ptrs[2 * l]     = k_caches_[l].gpu_addr;
                ptrs[2 * l + 1] = v_caches_[l].gpu_addr;
            }
            std::memset(s_global_page_table_.cpu_ptr, 0, s_global_page_table_.size);
        }

        // Pre-allocate warm physical Global KV pages (default: num_slots pages -> 8.00 GiB for serve,
        // 0.50 GiB for bench); remaining pages up to 1,048,576 tokens (32.00 GiB) allocate lazily on demand!
        {
            int warm_pages = std::min(max_pool_pages_, ecfg_.num_slots);
            if (const char* wp = std::getenv("ERGO_WARM_KV_PAGES")) {
                int v = std::atoi(wp);
                if (v >= 0) warm_pages = std::min(max_pool_pages_, v);
            }
            if (num_global_layers_ > 0 && warm_pages > 0) {
                if (!alloc_new_global_pages(warm_pages)) {
                    fprintf(stderr, "[engine] FATAL: failed to allocate %d initial Global KV pages\n", warm_pages);
                    return false;
                }
            }
            fprintf(stderr, "[engine] rank %d/%d: Global KV paged pool: page=%d tok (%.1f MiB/page), warm=%zu/%d pages (%.2f/%.2f GiB), max_ctx=%d\n",
                    rank_, world_size_, global_page_tokens_,
                    (double)global_page_bytes_ / (1024.0 * 1024.0),
                    phys_pages_.size(), max_pool_pages_,
                    (double)(phys_pages_.size() * global_page_bytes_) / (1024.0 * 1024.0 * 1024.0),
                    (double)((size_t)max_pool_pages_ * global_page_bytes_) / (1024.0 * 1024.0 * 1024.0),
                    ecfg_.max_ctx);
        }

        // Zero-copy wrap RDMA send/recv staging buffers as MTLBuffers (when world_size > 1)
        // Slot 0 = 132 MiB (zero-copy prefill + stream Attn), Slot 1 = 72 MiB (stream MoE FP32 pair + 5-stage prefill)
        if (rdma_) {
            buf_rdma_send_  = mm_buf_wrap_nocopy(ctx_, rdma_send_buf_slot(rdma_, 0), rdma_slot_bytes_idx(rdma_, 0));
            buf_rdma_recv_  = mm_buf_wrap_nocopy(ctx_, rdma_recv_buf_slot(rdma_, 0), rdma_slot_bytes_idx(rdma_, 0));
            buf_rdma_send1_ = mm_buf_wrap_nocopy(ctx_, rdma_send_buf_slot(rdma_, 1), rdma_slot_bytes_idx(rdma_, 1));
            buf_rdma_recv1_ = mm_buf_wrap_nocopy(ctx_, rdma_recv_buf_slot(rdma_, 1), rdma_slot_bytes_idx(rdma_, 1));
            mm_residency_commit(ctx_);
        }

        rdma_stream_enabled_ = !(std::getenv("ERGO_RDMA_STREAM") && std::atoi(std::getenv("ERGO_RDMA_STREAM")) == 0);
        pipe_cb_enabled_     = !(std::getenv("ERGO_PIPE_CB") && std::atoi(std::getenv("ERGO_PIPE_CB")) == 0);
        sk4_bn32_enabled_    = !(std::getenv("ERGO_SK4_BN32") && std::atoi(std::getenv("ERGO_SK4_BN32")) == 0);
        prefill_ep_bal_enabled_ = !(std::getenv("ERGO_PREFILL_EP_BAL") && std::atoi(std::getenv("ERGO_PREFILL_EP_BAL")) == 0);
        db_prefill_enabled_  = !(std::getenv("ERGO_DB_PREFILL") && std::atoi(std::getenv("ERGO_DB_PREFILL")) == 0);
        r3_seg128_enabled_   = (std::getenv("ERGO_R3_SEG128") && std::atoi(std::getenv("ERGO_R3_SEG128")) == 1);
        r3_dec_enabled_      = !(std::getenv("ERGO_R3_DEC") && std::atoi(std::getenv("ERGO_R3_DEC")) == 0);
        cached_tokens_slots_.assign((size_t)ecfg_.num_slots, {});
        slot_pages_.assign((size_t)ecfg_.num_slots, {});
        return true;
    }

    void destroy() {
        if (!ctx_) return;
        mm_residency_release(ctx_);
        for (int i = 0; i < 8; ++i) {
            if (at_ring_[i]) { mm_argtable_destroy(at_ring_[i]); at_ring_[i] = nullptr; }
        }
        at_ = nullptr;
        for (auto& pg : phys_pages_) {
            if (pg.buf) { mm_buf_free(ctx_, pg.buf); pg.buf = nullptr; }
        }
        phys_pages_.clear();
        free_page_ids_.clear();
        slot_pages_.clear();
        used_pool_pages_ = 0;
        if (buf_rdma_send_)  { mm_buf_free(ctx_, buf_rdma_send_);  buf_rdma_send_ = nullptr; }
        if (buf_rdma_recv_)  { mm_buf_free(ctx_, buf_rdma_recv_);  buf_rdma_recv_ = nullptr; }
        if (buf_rdma_send1_) { mm_buf_free(ctx_, buf_rdma_send1_); buf_rdma_send1_ = nullptr; }
        if (buf_rdma_recv1_) { mm_buf_free(ctx_, buf_rdma_recv1_); buf_rdma_recv1_ = nullptr; }
        delete kv_arena_; kv_arena_ = nullptr;
        delete weight_arena_; weight_arena_ = nullptr;
        // Destroy pipelines
        MMPipeline** psos[] = {
            &pso_first_touch_, &pso_embed_first_norm_, &pso_first_norm_, &pso_post_res_next_,
            &pso_moe_fin_res_next_, &pso_moe_fin_res_next_bf16_,
            &pso_qk_rope_kv_, &pso_flash_dec_sk_, &pso_flash_dec_gqa8_sk_, &pso_flash_dec_red_,
            &pso_gemv_bf16_b1_, &pso_gemv_bf16_f32_b1_, &pso_gemv_bf16_mb_, &pso_gemv_bf16_f32_mb_,
            &pso_gemv_bf16_m8_2r_, &pso_gemv_bf16_f32_m8_2r_,
            &pso_router_sk_, &pso_router_topk_, &pso_router_balance_, &pso_ep_buckets_,
            &pso_moe_up_b1_, &pso_moe_dn_b1_, &pso_moe_comb_b1_,
            &pso_moe_ver_up_, &pso_moe_ver_dn_, &pso_moe_comb_mb_, &pso_moe_comb_mb_bf16_,
            &pso_topk_local_, &pso_gemm_nax_, &pso_gemm_f32_nax_,
            &pso_gemm_16x32_, &pso_gemm_f32_16x32_,
            &pso_gemm_16x64_sk4_, &pso_reduce_sk4_bf16_, &pso_reduce_sk4_f32_, &pso_gemm_f32_16x64_,
            &pso_flash_prefill_, &pso_moe_prefill_nax_,
            &pso_kv_compact_, &pso_aux_compact_,
            &pso_ep_buckets_128_, &pso_moe_up_seg128_, &pso_moe_dn_seg128_,
            &pso_flash_prefill_v4_, &pso_gemm_swiz_64x128_,
            &pso_post_res_next_zc_, &pso_moe_fin_bf16_zc_, &pso_moe_fin_f32_zc_,
            &pso_moe_ver_up_r2_, &pso_moe_ver_dn_r2_,
            &pso_gemm_16x32_sk4_, &pso_qk_rope_kv_slots_, &pso_flash_dec_gqa8_slots_, &pso_flash_dec_slots_,
            &pso_router_balance_prefill_, &pso_gemv_bf16_m4_2r_, &pso_gemv_bf16_f32_m4_2r_,
            &pso_moe_up_seg128_r3_, &pso_moe_dn_seg128_r3_, &pso_moe_fin_split_bf16_zc_r3_,
            &pso_gemv_bf16_b1_r3_, &pso_gemv_bf16_f32_b1_r3_,
            &pso_router_topk_bal_b1_r3_, &pso_router_bal_bkt_r3_, &pso_flash_dec_gqa8_sk_r3_,
            &pso_qk_rope_kv_slots_r3_, &pso_flash_dec_gqa8_slots_r3_, &pso_flash_dec_slots_r3_,
            &pso_qk_rope_kv_varlen_r3_, &pso_flash_pf_varlen_gqa8_r3_, &pso_gather_rows_bf16_r3_,
            &pso_qk_kv_global_paged_r3_, &pso_flash_pf_v4_paged_r3_,
            &pso_flash_dec_gqa8_sk_paged_r3_, &pso_flash_dec_sk_paged_r3_,
            &pso_qk_kv_slots_paged_r3_, &pso_flash_dec_gqa8_slots_paged_r3_, &pso_flash_dec_slots_paged_r3_,
            &pso_qk_kv_varlen_paged_r3_, &pso_flash_pf_varlen_gqa8_paged_r3_, &pso_kv_compact_global_paged_r3_
        };
        for (auto** p : psos) { if (*p) { mm_pipeline_destroy(*p); *p = nullptr; } }
        mm_destroy(ctx_);
        ctx_ = nullptr;
    }

    const ErgoConfig& cfg() const { return weights_.cfg; }
    const ModelWeights& weights() const { return weights_; }
    const EngineStats& stats() const { return stats_; }
    MMContext* metal_ctx() const { return ctx_; }
    int rank() const { return rank_; }
    int world_size() const { return world_size_; }
    RdmaContext* rdma() const { return rdma_; }
    bool split_banks() const { return split_banks_; }
    int num_slots() const { return ecfg_.num_slots; }
    int global_sub_ctx() const { return global_page_tokens_; }
    int global_page_tokens() const { return global_page_tokens_; }
    int global_pool_tokens() const { return global_pool_tokens_; }
    int max_pool_pages() const { return max_pool_pages_; }
    int allocated_pool_pages() const { return (int)phys_pages_.size(); }
    int used_pool_pages() const { return used_pool_pages_; }
    int free_pool_pages() const { return max_pool_pages_ - used_pool_pages_; }
    int slot_page_count(int slot) const {
        return (slot >= 0 && slot < (int)slot_pages_.size()) ? (int)slot_pages_[slot].size() : 0;
    }
    int pages_for_tokens(int n_tokens) const {
        if (n_tokens <= 0 || global_page_tokens_ <= 0) return 0;
        return (n_tokens + global_page_tokens_ - 1) / global_page_tokens_;
    }

    void release_slot_pages(int slot) {
        if (slot < 0 || slot >= (int)cached_tokens_slots_.size()) return;
        cached_tokens_slots_[slot].clear();
        if (slot < (int)slot_pages_.size() && !slot_pages_[slot].empty()) {
            uint64_t* pt = (uint64_t*)s_global_page_table_.cpu_ptr + (size_t)slot * (size_t)MAX_GLOBAL_PAGES_PER_SLOT;
            for (size_t i = 0; i < slot_pages_[slot].size(); ++i) {
                free_page_ids_.push_back(slot_pages_[slot][i]);
                pt[i] = 0ull;
            }
            used_pool_pages_ -= (int)slot_pages_[slot].size();
            slot_pages_[slot].clear();
        }
    }

    void trim_slot_pages(int slot, int keep_tokens) {
        if (slot < 0 || slot >= (int)slot_pages_.size()) return;
        int keep_p = pages_for_tokens(keep_tokens);
        auto& sp = slot_pages_[slot];
        if ((int)sp.size() <= keep_p) return;
        uint64_t* pt = (uint64_t*)s_global_page_table_.cpu_ptr + (size_t)slot * (size_t)MAX_GLOBAL_PAGES_PER_SLOT;
        while ((int)sp.size() > keep_p) {
            int pid = sp.back();
            sp.pop_back();
            pt[sp.size()] = 0ull;
            free_page_ids_.push_back(pid);
            used_pool_pages_--;
        }
    }

    bool ensure_slot_pages(int slot, int need_tokens) {
        if (num_global_layers_ <= 0 || slot < 0 || slot >= (int)slot_pages_.size()) return true;
        int need_p = pages_for_tokens(need_tokens);
        if (need_p > MAX_GLOBAL_PAGES_PER_SLOT) return false;
        auto& sp = slot_pages_[slot];
        if ((int)sp.size() >= need_p) return true;
        int deficit = need_p - (int)sp.size();
        if (deficit > free_pool_pages()) return false;
        int need_alloc = deficit - (int)free_page_ids_.size();
        if (need_alloc > 0) {
            if (!alloc_new_global_pages(need_alloc)) return false;
            fprintf(stderr, "[engine] rank %d/%d: lazily expanded Global KV pool to %zu/%d pages (%d tok, %.2f GiB)\n",
                    rank_, world_size_, phys_pages_.size(), max_pool_pages_,
                    (int)phys_pages_.size() * global_page_tokens_,
                    (double)(phys_pages_.size() * global_page_bytes_) / (1024.0 * 1024.0 * 1024.0));
        }
        uint64_t* pt = (uint64_t*)s_global_page_table_.cpu_ptr + (size_t)slot * (size_t)MAX_GLOBAL_PAGES_PER_SLOT;
        while ((int)sp.size() < need_p) {
            int pid = free_page_ids_.back();
            free_page_ids_.pop_back();
            size_t lp = sp.size();
            sp.push_back(pid);
            pt[lp] = phys_pages_[pid].gpu_addr;
            used_pool_pages_++;
        }
        return true;
    }

    void reset_cache(int slot = 0) {
        release_slot_pages(slot);
    }

    // Match incoming prompt tokens against a KV cache slot.
    // Guarantees SWA-512 ring integrity: only reuses prefix if cached.size() - match <= swa_ring_cap - window.
    int compute_prefix_match_slot(int slot, const std::vector<uint32_t>& prompt) const {
        if (!ecfg_.enable_prefix_cache || slot < 0 || slot >= (int)cached_tokens_slots_.size()) return 0;
        const auto& ct = cached_tokens_slots_[slot];
        if (ct.empty() || prompt.size() <= 1) return 0;
        size_t max_m = std::min(ct.size(), prompt.size() - 1);
        size_t m = 0;
        while (m < max_m && ct[m] == prompt[m]) ++m;
        if (m == 0) return 0;
        int win = weights_.cfg.local_attention_window;
        if (ct.size() > (size_t)win) {
            size_t tail_after_m = ct.size() - m;
            if (tail_after_m > (size_t)(ecfg_.swa_ring_cap - win)) {
                return 0; // SWA ring buffer slots [m-512 .. m-1] were overwritten; recompute cleanly!
            }
        }
        return (int)m;
    }

    int compute_prefix_match(const std::vector<uint32_t>& prompt) const {
        return compute_prefix_match_slot(0, prompt);
    }

    // Forward a full prompt on `slot` (chunked prefill with automatic prefix cache reuse),
    // leaving logits for the LAST token ready on GPU, and returning the sampled next token!
    uint32_t prefill_slot_and_sample(int slot, const std::vector<uint32_t>& prompt, const SampleParams& sp,
                                     std::mt19937_64* custom_rng = nullptr, int* out_cached = nullptr) {
        int match = compute_prefix_match_slot(slot, prompt);
        if (out_cached) *out_cached = match;
        stats_.last_cached_tokens = match;

        auto& ct = cached_tokens_slots_[slot];
        ct.resize((size_t)match);
        trim_slot_pages(slot, match);
        if (!ensure_slot_pages(slot, (int)prompt.size())) {
            fprintf(stderr, "[engine] FATAL: rank %d out of Global KV pages on slot %d (need %zu tok, free %d pages)\n",
                    rank_, slot, prompt.size(), free_pool_pages());
            std::abort();
        }
        int rem = (int)prompt.size() - match;
        int pos = match;

        double t0 = now_s();
        while (rem > 0) {
            int chunk = std::min(rem, effective_chunk_size(pos));
            bool need_logits = (rem == chunk);
            forward_tokens(prompt.data() + pos, chunk, pos, need_logits ? 1 : 0, nullptr, slot, nullptr, sp.temperature <= 0.0f);
            for (int i = 0; i < chunk; ++i) ct.push_back(prompt[pos + i]);
            pos += chunk;
            rem -= chunk;
        }
        std::mt19937_64* rptr = custom_rng ? custom_rng : &rng_;
        uint32_t next_tok = sample_from_logits_batch(1, &sp, &rptr)[0];
        stats_.last_prefill_ms = (now_s() - t0) * 1000.0;
        return next_tok;
    }

    uint32_t prefill_and_sample(const std::vector<uint32_t>& prompt, const SampleParams& sp, int* out_cached = nullptr) {
        return prefill_slot_and_sample(0, prompt, sp, &rng_, out_cached);
    }

    // Single-token decode step on slot 0 (pos = cached_tokens_[0].size()), returns next token.
    uint32_t decode_step_and_sample(uint32_t token_id, const SampleParams& sp) {
        double t0 = now_s();
        int pos = (int)cached_tokens_slots_[0].size();
        forward_tokens(&token_id, 1, pos, 1, nullptr, 0, nullptr, sp.temperature <= 0.0f);
        cached_tokens_slots_[0].push_back(token_id);
        uint32_t next_tok = sample_from_logits(1, sp)[0];
        stats_.last_decode_ms = (now_s() - t0) * 1000.0;
        return next_tok;
    }

    // Multi-slot continuous batching decode step (B = 1..16 independent slots sharing ONE target forward pass!).
    // 100% bit-exact identical math to single-slot c1 decode (exact c1 == c4 greedy parity!).
    std::vector<uint32_t> decode_batch_slots(const uint32_t* slot_ids, const uint32_t* tok_ids, int B,
                                             const SampleParams* params, std::mt19937_64** rngs) {
        BatchSlots bs{};
        bool all_greedy = true;
        for (int b = 0; b < B; ++b) {
            uint32_t sid = slot_ids[b];
            bs.slot_ids[b] = sid;
            bs.slot_pos[b] = (uint32_t)cached_tokens_slots_[sid].size();
            if (params[b].temperature > 0.0f) all_greedy = false;
        }
        forward_tokens(tok_ids, B, 0, B, nullptr, 0, &bs, all_greedy);
        for (int b = 0; b < B; ++b) {
            cached_tokens_slots_[slot_ids[b]].push_back(tok_ids[b]);
        }
        return sample_from_logits_batch(B, params, rngs);
    }

    // Multi-slot batched prefill (Move 37 PREFILL_BATCH: packs N_req prompts into ONE 64L forward pass!)
    std::vector<uint32_t> prefill_batch_slots(const uint32_t* slot_ids,
                                              const std::vector<std::vector<uint32_t>>& prompts,
                                              const SampleParams* params, std::mt19937_64** rngs,
                                              int* out_cached = nullptr) {
        const int N = (int)prompts.size();
        std::vector<uint32_t> packed_toks;
        std::vector<uint32_t> packed_slots;
        std::vector<uint32_t> packed_pos;
        VarlenBatch vb{};
        vb.num_reqs = N;
        bool all_greedy = true;

        std::vector<int> matches((size_t)N, 0);
        for (int r = 0; r < N; ++r) {
            int sid = (int)slot_ids[r];
            matches[r] = compute_prefix_match_slot(sid, prompts[r]);
            if (out_cached) out_cached[r] = matches[r];
            cached_tokens_slots_[sid].resize((size_t)matches[r]);
            trim_slot_pages(sid, matches[r]);
        }
        for (int r = 0; r < N; ++r) {
            int sid = (int)slot_ids[r];
            if (!ensure_slot_pages(sid, (int)prompts[r].size())) {
                fprintf(stderr, "[engine] FATAL: rank %d out of Global KV pages in prefill_batch_slots (slot %d, len %zu)\n",
                        rank_, sid, prompts[r].size());
                std::abort();
            }
            auto& ct = cached_tokens_slots_[sid];
            int match = matches[r];
            int rem = (int)prompts[r].size() - match;
            for (int k = 0; k < rem; ++k) {
                packed_toks.push_back(prompts[r][match + k]);
                packed_slots.push_back((uint32_t)sid);
                packed_pos.push_back((uint32_t)(match + k));
                ct.push_back(prompts[r][match + k]);
            }
            vb.tail_idx[r] = (uint32_t)(packed_toks.size() - 1);
            if (params[r].temperature > 0.0f) all_greedy = false;
        }
        vb.row_slot = packed_slots.data();
        vb.row_pos  = packed_pos.data();
        forward_tokens(packed_toks.data(), (int)packed_toks.size(), 0, N, nullptr, 0, nullptr, all_greedy, &vb);
        return sample_from_logits_batch(N, params, rngs);
    }

    // Verify batch of B tokens (linear, tree-masked, multi-slot decode, or varlen prefill batch)
    void forward_tokens(const uint32_t* token_ids, int B, int pos_offset, int logits_tail_count,
                        const TreeMask* tree = nullptr, int slot_id = 0,
                        const BatchSlots* batch_slots = nullptr, bool greedy_topk = false,
                        const VarlenBatch* varlen = nullptr) {
        // Ensure paged Global KV entries are allocated & mapped BEFORE any GPU dispatch!
        if (varlen) {
            int max_tok_per_slot[16] = {0};
            for (int b = 0; b < B; ++b) {
                uint32_t s = varlen->row_slot[b];
                int t = (int)varlen->row_pos[b] + 1;
                if (s < 16u && t > max_tok_per_slot[s]) max_tok_per_slot[s] = t;
            }
            for (int s = 0; s < ecfg_.num_slots; ++s) {
                if (max_tok_per_slot[s] > 0 && !ensure_slot_pages(s, max_tok_per_slot[s])) {
                    fprintf(stderr, "[engine] FATAL: rank %d out of Global KV pages (varlen slot %d, need %d)\n",
                            rank_, s, max_tok_per_slot[s]);
                    std::abort();
                }
            }
        } else if (batch_slots) {
            for (int b = 0; b < B; ++b) {
                if (!ensure_slot_pages((int)batch_slots->slot_ids[b], (int)batch_slots->slot_pos[b] + 1)) {
                    fprintf(stderr, "[engine] FATAL: rank %d out of Global KV pages (batch slot %u, need %u)\n",
                            rank_, batch_slots->slot_ids[b], batch_slots->slot_pos[b] + 1u);
                    std::abort();
                }
            }
        } else {
            if (!ensure_slot_pages(slot_id, pos_offset + B)) {
                fprintf(stderr, "[engine] FATAL: rank %d out of Global KV pages (slot %d, need %d)\n",
                        rank_, slot_id, pos_offset + B);
                std::abort();
            }
        }

        const auto& c = weights_.cfg;
        const uint32_t H = (uint32_t)c.hidden_size;
        const uint32_t D = (uint32_t)c.head_dim;
        const uint32_t HQ = (uint32_t)weights_.hq_local;
        const uint32_t HK = (uint32_t)weights_.hk_local;
        const uint32_t E = (uint32_t)c.num_experts;
        const uint32_t Eh = (uint32_t)weights_.e_home;
        const uint32_t El = (uint32_t)weights_.e_local;
        const uint32_t K_top = (uint32_t)c.num_experts_per_tok;
        const uint32_t Im = (uint32_t)c.moe_intermediate_size;
        const uint32_t Is_loc = (uint32_t)(c.shared_intermediate_size / world_size_);
        const uint32_t Id_loc = (uint32_t)(c.first_dense_intermediate_size / world_size_);
        const uint32_t qkv_dim = (HQ + 2u * HK) * D;

        // Upload token IDs (+ varlen slot/pos arrays if batched prefill!)
        std::memcpy(s_tok_ids_.cpu_ptr, token_ids, (size_t)B * sizeof(uint32_t));
        if (varlen) {
            std::memcpy(s_varlen_slot_.cpu_ptr, varlen->row_slot, (size_t)B * sizeof(uint32_t));
            std::memcpy(s_varlen_pos_.cpu_ptr, varlen->row_pos, (size_t)B * sizeof(uint32_t));
        }
        stats_.prof_attn_gpu_ms = stats_.prof_attn_hw_ms = stats_.prof_attn_sub_ms = stats_.prof_attn_enc_ms = stats_.prof_attn_rdma_ms = 0.0;
        stats_.prof_moe_gpu_ms = stats_.prof_moe_hw_ms = stats_.prof_moe_sub_ms = stats_.prof_moe_enc_ms = stats_.prof_moe_rdma_ms = 0.0;
        stats_.prof_lmhead_ms = stats_.prof_topk_ms = 0.0;
        double t_mark = ecfg_.profile ? now_s() : 0.0;

        // 1. TP=2 Vocab-Sharded FP32 Embedding Gather (100% bit-exact FP32, -4.0 GiB/Mac!)
        gather_embeddings_f32(token_ids, B, (float*)s_h_res_.cpu_ptr);

        const bool use_nax_dense = (B > 32);
        const bool use_small_nax_dense = (B >= 7 && B <= 32);
        const bool use_nax_moe = (B >= ecfg_.moe_prefill_min);

        auto aux_slot_for = [&](int lid) -> int {
            if (!ecfg_.capture_aux) return -1;
            for (int ai = 0; ai < NUM_AUX_LAYERS; ++ai) {
                if (AUX_LAYER_IDS[ai] == lid) return ai;
            }
            return -1;
        };

        auto encode_attn_core = [&](int lid, uint64_t wo_dst_gpu) {
            const auto& lw = weights_.layers[lid];
            const bool is_local = c.is_local_layer(lid);
            const uint32_t kv_cap = is_local ? (uint32_t)ecfg_.swa_ring_cap : (uint32_t)global_page_tokens_;
            const uint32_t g_idx = is_local ? 0u : (uint32_t)global_layer_idx_[lid];
            const uint64_t k_slot_gpu = is_local
                ? (k_caches_[lid].gpu_addr + (uint64_t)slot_id * (uint64_t)HK * (uint64_t)kv_cap * (uint64_t)D * 2ull)
                : 0ull;
            const uint64_t v_slot_gpu = is_local
                ? (v_caches_[lid].gpu_addr + (uint64_t)slot_id * (uint64_t)HK * (uint64_t)kv_cap * (uint64_t)D * 2ull)
                : 0ull;
            const uint64_t slot_pt_gpu = s_global_page_table_.gpu_addr +
                (uint64_t)slot_id * (uint64_t)MAX_GLOBAL_PAGES_PER_SLOT * sizeof(uint64_t);

            encode_bf16_matmul(s_x_bf16_.gpu_addr, lw.wqkv.gpu_addr, s_qkv_.gpu_addr,
                               B, (int)qkv_dim, (int)H, false, use_nax_dense, use_small_nax_dense);
            mm_enc_barrier(ctx_);

            float attn_scale = (1.0f / std::sqrt((float)D)) * (is_local ? 1.0f : c.global_attention_scale);

            if (varlen) {
                if (is_local) {
                    struct {
                        uint32_t B, HQ, HK, kv_cap, sub_ctx, window_size, is_local;
                        float scale, rope_theta, eps;
                        uint32_t pad0, pad1;
                    } pv{(uint32_t)B, HQ, HK, kv_cap, (uint32_t)global_page_tokens_,
                         (uint32_t)c.local_attention_window, 1u,
                         attn_scale, c.rope_theta, c.rms_norm_eps, 0u, 0u};
                    dispatch_1d(pso_qk_rope_kv_varlen_r3_,
                                {s_qkv_.gpu_addr, lw.q_norm.gpu_addr, lw.k_norm.gpu_addr,
                                 s_q_.gpu_addr, k_caches_[lid].gpu_addr, v_caches_[lid].gpu_addr,
                                 s_varlen_slot_.gpu_addr, s_varlen_pos_.gpu_addr},
                                &pv, sizeof(pv), HQ + HK, (uint32_t)B, 1, 32, 1, 1);
                    mm_enc_barrier(ctx_);
                    dispatch_1d(pso_flash_pf_varlen_gqa8_r3_,
                                {s_q_.gpu_addr, k_caches_[lid].gpu_addr, v_caches_[lid].gpu_addr,
                                 s_attn_out_.gpu_addr, s_varlen_slot_.gpu_addr, s_varlen_pos_.gpu_addr},
                                &pv, sizeof(pv), HK, (uint32_t)B, 1, 256, 1, 1);
                } else {
                    struct {
                        uint32_t B, HQ, HK, page_tokens, page_shift, max_pages_per_slot, global_layer_idx;
                        float scale, eps;
                        uint32_t pad0, pad1, pad2;
                    } pv{(uint32_t)B, HQ, HK, (uint32_t)global_page_tokens_, (uint32_t)global_page_shift_,
                         (uint32_t)MAX_GLOBAL_PAGES_PER_SLOT, g_idx, attn_scale, c.rms_norm_eps, 0u, 0u, 0u};
                    dispatch_1d(pso_qk_kv_varlen_paged_r3_,
                                {s_qkv_.gpu_addr, lw.q_norm.gpu_addr, lw.k_norm.gpu_addr,
                                 s_q_.gpu_addr, s_global_page_table_.gpu_addr,
                                 s_varlen_slot_.gpu_addr, s_varlen_pos_.gpu_addr},
                                &pv, sizeof(pv), HQ + HK, (uint32_t)B, 1, 32, 1, 1);
                    mm_enc_barrier(ctx_);
                    dispatch_1d(pso_flash_pf_varlen_gqa8_paged_r3_,
                                {s_q_.gpu_addr, s_global_page_table_.gpu_addr,
                                 s_attn_out_.gpu_addr, s_varlen_slot_.gpu_addr, s_varlen_pos_.gpu_addr},
                                &pv, sizeof(pv), HK, (uint32_t)B, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx_);
            } else if (batch_slots) {
                // Multi-slot continuous batching decode path (bit-exact identical to single-slot c1!)
                uint32_t max_kv = 1u;
                for (int i = 0; i < B; ++i) {
                    uint32_t kv_len = batch_slots->slot_pos[i] + 1u;
                    uint32_t eff = is_local ? std::min(kv_len, (uint32_t)c.local_attention_window) : kv_len;
                    if (eff > max_kv) max_kv = eff;
                }
                uint32_t max_sp = (max_kv > 131072u) ? (uint32_t)MAX_DEC_SPLITS : ((max_kv > 4096u) ? 64u : 32u);
                uint32_t num_splits = std::max(1u, std::min(max_sp, (max_kv + 63u) / 64u));

                if (is_local) {
                    struct {
                        uint32_t B, HQ, HK, kv_cap, sub_ctx, window_size, is_local, num_splits;
                        float scale, rope_theta, eps;
                        uint32_t pad;
                        uint32_t slot_ids[16];
                        uint32_t slot_pos[16];
                    } ps{};
                    ps.B = (uint32_t)B; ps.HQ = HQ; ps.HK = HK;
                    ps.kv_cap = kv_cap; ps.sub_ctx = (uint32_t)global_page_tokens_;
                    ps.window_size = (uint32_t)c.local_attention_window;
                    ps.is_local = 1u; ps.num_splits = num_splits;
                    ps.scale = attn_scale; ps.rope_theta = c.rope_theta; ps.eps = c.rms_norm_eps;
                    for (int i = 0; i < B && i < 16; ++i) {
                        ps.slot_ids[i] = batch_slots->slot_ids[i];
                        ps.slot_pos[i] = batch_slots->slot_pos[i];
                    }
                    dispatch_1d(pso_qk_rope_kv_slots_r3_,
                                {s_qkv_.gpu_addr, lw.q_norm.gpu_addr, lw.k_norm.gpu_addr,
                                 s_q_.gpu_addr, k_caches_[lid].gpu_addr, v_caches_[lid].gpu_addr},
                                &ps, sizeof(ps), HQ + HK, (uint32_t)B, 1, 32, 1, 1);
                    mm_enc_barrier(ctx_);

                    if (HQ == HK * 8u) {
                        dispatch_1d(pso_flash_dec_gqa8_slots_r3_,
                                    {s_q_.gpu_addr, k_caches_[lid].gpu_addr, v_caches_[lid].gpu_addr,
                                     s_part_out_.gpu_addr, s_part_ml_.gpu_addr},
                                    &ps, sizeof(ps), HK, (uint32_t)B, num_splits, 256, 1, 1);
                    } else {
                        dispatch_1d(pso_flash_dec_slots_r3_,
                                    {s_q_.gpu_addr, k_caches_[lid].gpu_addr, v_caches_[lid].gpu_addr,
                                     s_part_out_.gpu_addr, s_part_ml_.gpu_addr},
                                    &ps, sizeof(ps), HQ, (uint32_t)B, num_splits, 128, 1, 1);
                    }
                } else {
                    struct {
                        uint32_t B, HQ, HK, page_tokens, page_shift, max_pages_per_slot, global_layer_idx, num_splits;
                        float scale, eps;
                        uint32_t pad0, pad1;
                        uint32_t slot_ids[16];
                        uint32_t slot_pos[16];
                    } ps{};
                    ps.B = (uint32_t)B; ps.HQ = HQ; ps.HK = HK;
                    ps.page_tokens = (uint32_t)global_page_tokens_;
                    ps.page_shift = (uint32_t)global_page_shift_;
                    ps.max_pages_per_slot = (uint32_t)MAX_GLOBAL_PAGES_PER_SLOT;
                    ps.global_layer_idx = g_idx;
                    ps.num_splits = num_splits;
                    ps.scale = attn_scale; ps.eps = c.rms_norm_eps;
                    for (int i = 0; i < B && i < 16; ++i) {
                        ps.slot_ids[i] = batch_slots->slot_ids[i];
                        ps.slot_pos[i] = batch_slots->slot_pos[i];
                    }
                    dispatch_1d(pso_qk_kv_slots_paged_r3_,
                                {s_qkv_.gpu_addr, lw.q_norm.gpu_addr, lw.k_norm.gpu_addr,
                                 s_q_.gpu_addr, s_global_page_table_.gpu_addr},
                                &ps, sizeof(ps), HQ + HK, (uint32_t)B, 1, 32, 1, 1);
                    mm_enc_barrier(ctx_);

                    if (HQ == HK * 8u) {
                        dispatch_1d(pso_flash_dec_gqa8_slots_paged_r3_,
                                    {s_q_.gpu_addr, s_global_page_table_.gpu_addr,
                                     s_part_out_.gpu_addr, s_part_ml_.gpu_addr},
                                    &ps, sizeof(ps), HK, (uint32_t)B, num_splits, 256, 1, 1);
                    } else {
                        dispatch_1d(pso_flash_dec_slots_paged_r3_,
                                    {s_q_.gpu_addr, s_global_page_table_.gpu_addr,
                                     s_part_out_.gpu_addr, s_part_ml_.gpu_addr},
                                    &ps, sizeof(ps), HQ, (uint32_t)B, num_splits, 128, 1, 1);
                    }
                }
                mm_enc_barrier(ctx_);
                struct {
                    uint32_t B, HQ, HK, pos_offset, kv_cap, window_size, is_local, num_splits;
                    float scale; uint32_t pad;
                } pred{(uint32_t)B, HQ, HK, 0u, kv_cap, (uint32_t)c.local_attention_window,
                       is_local ? 1u : 0u, num_splits, attn_scale, 0u};
                dispatch_1d(pso_flash_dec_red_,
                            {s_part_out_.gpu_addr, s_part_ml_.gpu_addr, s_attn_out_.gpu_addr},
                            &pred, sizeof(pred), HQ, (uint32_t)B, 1, 32, 1, 1);
                mm_enc_barrier(ctx_);
            } else if (is_local) {
                uint32_t p_min_c = ((uint32_t)(pos_offset + 1) > (uint32_t)c.local_attention_window)
                                       ? ((uint32_t)(pos_offset + 1) - (uint32_t)c.local_attention_window)
                                       : 0u;
                uint32_t p_max_c = (uint32_t)(pos_offset + B);
                bool use_fp_v4 = (!tree && B >= 16) && ((p_min_c / kv_cap) == ((p_max_c - 1u) / kv_cap));
                {
                    struct {
                        uint32_t B, HQ, HK, pos_offset, kv_cap, is_local;
                        float rope_theta, eps;
                        uint32_t is_tree, q_hm_layout;
                        uint32_t tree_pos[16];
                    } p{};
                    p.B = (uint32_t)B; p.HQ = HQ; p.HK = HK;
                    p.pos_offset = (uint32_t)pos_offset; p.kv_cap = kv_cap;
                    p.is_local = 1u;
                    p.rope_theta = c.rope_theta; p.eps = c.rms_norm_eps;
                    p.q_hm_layout = use_fp_v4 ? 1u : 0u;
                    if (tree) {
                        p.is_tree = 1u;
                        for (int i = 0; i < B && i < 16; ++i) p.tree_pos[i] = tree->pos[i];
                    }
                    dispatch_1d(pso_qk_rope_kv_,
                                {s_qkv_.gpu_addr, lw.q_norm.gpu_addr, lw.k_norm.gpu_addr,
                                 s_q_.gpu_addr, k_slot_gpu, v_slot_gpu},
                                &p, sizeof(p), HQ + HK, (uint32_t)B, 1, 32, 1, 1);
                    mm_enc_barrier(ctx_);
                }

                if (!tree && B >= 16) {
                    struct {
                        uint32_t B, HQ, HK, pos_offset, kv_cap, window_size, is_local;
                        float scale;
                    } p{(uint32_t)B, HQ, HK, (uint32_t)pos_offset, kv_cap,
                        (uint32_t)c.local_attention_window, 1u, attn_scale};
                    if (use_fp_v4) {
                        dispatch_1d(pso_flash_prefill_v4_,
                                    {s_q_.gpu_addr, k_slot_gpu, v_slot_gpu, s_attn_out_.gpu_addr},
                                    &p, sizeof(p), HQ, ((uint32_t)B + 63u) / 64u, 1, 256, 1, 1);
                    } else {
                        dispatch_1d(pso_flash_prefill_,
                                    {s_q_.gpu_addr, k_slot_gpu, v_slot_gpu, s_attn_out_.gpu_addr},
                                    &p, sizeof(p), ((uint32_t)B + 31u) / 32u, HQ, 1, 128, 1, 1);
                    }
                    mm_enc_barrier(ctx_);
                } else {
                    uint32_t kv_len = (uint32_t)(pos_offset + B);
                    uint32_t eff_kv = std::min(kv_len, (uint32_t)c.local_attention_window + (uint32_t)B);
                    uint32_t max_sp = (eff_kv > 4096u) ? 64u : 32u;
                    uint32_t num_splits = std::max(1u, std::min(max_sp, (eff_kv + 63u) / 64u));
                    struct {
                        uint32_t B, HQ, HK, pos_offset, kv_cap, window_size, is_local, num_splits;
                        float scale; uint32_t pad;
                        uint32_t is_tree, pad2;
                        uint32_t tree_pos[16];
                        uint32_t tree_anc_mask[16];
                    } p{};
                    p.B = (uint32_t)B; p.HQ = HQ; p.HK = HK;
                    p.pos_offset = (uint32_t)pos_offset; p.kv_cap = kv_cap;
                    p.window_size = (uint32_t)c.local_attention_window;
                    p.is_local = 1u;
                    p.num_splits = num_splits; p.scale = attn_scale;
                    if (tree) {
                        p.is_tree = 1u;
                        for (int i = 0; i < B && i < 16; ++i) {
                            p.tree_pos[i] = tree->pos[i];
                            p.tree_anc_mask[i] = tree->anc_mask[i];
                        }
                    }
                    if (HQ == HK * 8u) {
                        dispatch_1d(pso_flash_dec_gqa8_sk_,
                                    {s_q_.gpu_addr, k_slot_gpu, v_slot_gpu,
                                     s_part_out_.gpu_addr, s_part_ml_.gpu_addr},
                                    &p, sizeof(p), HK, (uint32_t)B, num_splits, 256, 1, 1);
                    } else {
                        dispatch_1d(pso_flash_dec_sk_,
                                    {s_q_.gpu_addr, k_slot_gpu, v_slot_gpu,
                                     s_part_out_.gpu_addr, s_part_ml_.gpu_addr},
                                    &p, sizeof(p), HQ, (uint32_t)B, num_splits, 128, 1, 1);
                    }
                    mm_enc_barrier(ctx_);
                    dispatch_1d(pso_flash_dec_red_,
                                {s_part_out_.gpu_addr, s_part_ml_.gpu_addr, s_attn_out_.gpu_addr},
                                &p, sizeof(p), HQ, (uint32_t)B, 1, 32, 1, 1);
                    mm_enc_barrier(ctx_);
                }
            } else {
                // Global NoPE layer over Lazy 16K-Paged Global KV Pool (up to 1,048,576 tokens!)
                const bool use_fp_v4 = (!tree && B >= 16);
                {
                    struct {
                        uint32_t B, HQ, HK, pos_offset, page_tokens, page_shift, global_layer_idx;
                        float eps;
                        uint32_t is_tree, q_hm_layout;
                    } p{(uint32_t)B, HQ, HK, (uint32_t)pos_offset,
                        (uint32_t)global_page_tokens_, (uint32_t)global_page_shift_, g_idx,
                        c.rms_norm_eps, tree ? 1u : 0u, use_fp_v4 ? 1u : 0u};
                    dispatch_1d(pso_qk_kv_global_paged_r3_,
                                {s_qkv_.gpu_addr, lw.q_norm.gpu_addr, lw.k_norm.gpu_addr,
                                 s_q_.gpu_addr, slot_pt_gpu},
                                &p, sizeof(p), HQ + HK, (uint32_t)B, 1, 32, 1, 1);
                    mm_enc_barrier(ctx_);
                }

                if (use_fp_v4) {
                    struct {
                        uint32_t B, HQ, HK, pos_offset, page_tokens, page_shift, global_layer_idx;
                        float scale;
                    } p{(uint32_t)B, HQ, HK, (uint32_t)pos_offset,
                        (uint32_t)global_page_tokens_, (uint32_t)global_page_shift_, g_idx, attn_scale};
                    dispatch_1d(pso_flash_pf_v4_paged_r3_,
                                {s_q_.gpu_addr, slot_pt_gpu, s_attn_out_.gpu_addr},
                                &p, sizeof(p), HQ, ((uint32_t)B + 63u) / 64u, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                } else {
                    uint32_t eff_kv = (uint32_t)(pos_offset + B);
                    uint32_t max_sp = (eff_kv > 131072u) ? (uint32_t)MAX_DEC_SPLITS : ((eff_kv > 4096u) ? 64u : 32u);
                    uint32_t num_splits = std::max(1u, std::min(max_sp, (eff_kv + 63u) / 64u));
                    struct {
                        uint32_t B, HQ, HK, pos_offset, page_tokens, page_shift, global_layer_idx, num_splits;
                        float scale;
                        uint32_t is_tree;
                        uint32_t tree_pos[16];
                        uint32_t tree_anc_mask[16];
                    } p{};
                    p.B = (uint32_t)B; p.HQ = HQ; p.HK = HK;
                    p.pos_offset = (uint32_t)pos_offset;
                    p.page_tokens = (uint32_t)global_page_tokens_;
                    p.page_shift = (uint32_t)global_page_shift_;
                    p.global_layer_idx = g_idx;
                    p.num_splits = num_splits;
                    p.scale = attn_scale;
                    if (tree) {
                        p.is_tree = 1u;
                        for (int i = 0; i < B && i < 16; ++i) {
                            p.tree_pos[i] = tree->pos[i];
                            p.tree_anc_mask[i] = tree->anc_mask[i];
                        }
                    }
                    if (HQ == HK * 8u) {
                        dispatch_1d(pso_flash_dec_gqa8_sk_paged_r3_,
                                    {s_q_.gpu_addr, slot_pt_gpu,
                                     s_part_out_.gpu_addr, s_part_ml_.gpu_addr},
                                    &p, sizeof(p), HK, (uint32_t)B, num_splits, 256, 1, 1);
                    } else {
                        dispatch_1d(pso_flash_dec_sk_paged_r3_,
                                    {s_q_.gpu_addr, slot_pt_gpu,
                                     s_part_out_.gpu_addr, s_part_ml_.gpu_addr},
                                    &p, sizeof(p), HQ, (uint32_t)B, num_splits, 128, 1, 1);
                    }
                    mm_enc_barrier(ctx_);
                    struct {
                        uint32_t B, HQ, HK, pos_offset, kv_cap, window_size, is_local, num_splits;
                        float scale; uint32_t pad;
                    } pred{(uint32_t)B, HQ, HK, (uint32_t)pos_offset, (uint32_t)global_page_tokens_, 0u,
                           0u, num_splits, attn_scale, 0u};
                    dispatch_1d(pso_flash_dec_red_,
                                {s_part_out_.gpu_addr, s_part_ml_.gpu_addr, s_attn_out_.gpu_addr},
                                &pred, sizeof(pred), HQ, (uint32_t)B, 1, 32, 1, 1);
                    mm_enc_barrier(ctx_);
                }
            }

            encode_bf16_matmul(s_attn_out_.gpu_addr, lw.wo.gpu_addr, wo_dst_gpu,
                               B, (int)H, (int)(HQ * D), false, use_nax_dense, use_small_nax_dense);
        };

        auto encode_moe_core = [&](int lid, uint64_t routed_dst_gpu, uint64_t shared_dst_gpu, bool use_bf16_moe_rdma) {
            const auto& lw = weights_.layers[lid];
            const bool use_bal_dec = (weights_.ep_rep > 0 && world_size_ > 1 && B <= 64);
            const bool use_bal_pre = (weights_.ep_rep > 0 && world_size_ > 1 && B > 64 && prefill_ep_bal_enabled_);
            const bool use_bal = use_bal_dec || use_bal_pre;
            const uint32_t El_eff = use_bal ? El : Eh;
            const bool overlap_shared = (r3_dec_enabled_ && B <= 64 && !use_nax_moe);

            // Stage 1: Router GEMV (+ Shared Up concurrently when B<=64 to reuse s_x_bf16_ in SLC!)
            if (B <= 16) {
                struct { uint32_t M, N, K, flags; } p{(uint32_t)B, E, H, 0};
                dispatch_1d(pso_router_sk_,
                            {s_x_bf16_.gpu_addr, lw.gate_kernel.gpu_addr, s_router_logits_.gpu_addr},
                            &p, sizeof(p), E, (uint32_t)B, 1, 256, 1, 1);
            } else {
                encode_bf16_to_f32_matmul(s_x_bf16_.gpu_addr, lw.gate_kernel.gpu_addr, s_router_logits_.gpu_addr,
                                          B, (int)E, (int)H, use_nax_dense, use_small_nax_dense);
            }
            if (overlap_shared) {
                encode_bf16_matmul(s_x_bf16_.gpu_addr, lw.shared_up.gpu_addr, s_sh_mid_.gpu_addr,
                                   B, (int)Is_loc, (int)H, /*relu2=*/true, use_nax_dense, use_small_nax_dense);
            }
            mm_enc_barrier(ctx_);

            // Stage 2: Router Top-K (+ Shared Down concurrently when B<=64 to hide 1-TG router stalls!)
            bool fused_bal_bkt_done = false;
            if (overlap_shared && B == 1 && use_bal_dec) {
                struct { uint32_t E, top_k, rank; float routed_scale; } p{E, K_top, (uint32_t)rank_, c.moe_routed_scaling_factor};
                dispatch_1d(pso_router_topk_bal_b1_r3_,
                            {s_router_logits_.gpu_addr, lw.router_bias.gpu_addr, lw.rep_map.gpu_addr,
                             s_local_eid_.gpu_addr, s_topk_w_.gpu_addr,
                             s_b1_eid_.gpu_addr, s_b1_w_.gpu_addr, s_b1_num_.gpu_addr},
                            &p, sizeof(p), 1, 1, 1, 256, 1, 1);
                if (use_bf16_moe_rdma) {
                    encode_bf16_matmul(s_sh_mid_.gpu_addr, lw.shared_down.gpu_addr, shared_dst_gpu,
                                       B, (int)H, (int)Is_loc, false, use_nax_dense, use_small_nax_dense);
                } else {
                    encode_bf16_to_f32_matmul(s_sh_mid_.gpu_addr, lw.shared_down.gpu_addr, shared_dst_gpu,
                                              B, (int)H, (int)Is_loc, use_nax_dense, use_small_nax_dense);
                }
                mm_enc_barrier(ctx_);
            } else {
                struct {
                    uint32_t B, E, top_k, expert_start, expert_end;
                    float routed_scale;
                    uint32_t use_balance, _pad_rb;
                } p{(uint32_t)B, E, K_top, (uint32_t)(rank_ * (int)Eh), (uint32_t)((rank_ + 1) * (int)Eh),
                    c.moe_routed_scaling_factor, use_bal ? 1u : 0u, 0u};
                dispatch_1d(pso_router_topk_,
                            {s_router_logits_.gpu_addr, lw.router_bias.gpu_addr,
                             s_local_eid_.gpu_addr, s_topk_w_.gpu_addr,
                             s_b1_eid_.gpu_addr, s_b1_w_.gpu_addr, s_b1_num_.gpu_addr},
                            &p, sizeof(p), (uint32_t)B, 1, 1, 256, 1, 1);
                if (overlap_shared) {
                    if (use_bf16_moe_rdma) {
                        encode_bf16_matmul(s_sh_mid_.gpu_addr, lw.shared_down.gpu_addr, shared_dst_gpu,
                                           B, (int)H, (int)Is_loc, false, use_nax_dense, use_small_nax_dense);
                    } else {
                        encode_bf16_to_f32_matmul(s_sh_mid_.gpu_addr, lw.shared_down.gpu_addr, shared_dst_gpu,
                                                  B, (int)H, (int)Is_loc, use_nax_dense, use_small_nax_dense);
                    }
                }
                mm_enc_barrier(ctx_);
                if (use_bal_dec) {
                    if (overlap_shared && B > 1) {
                        uint32_t up_gx = (Im + 3u) / 4u;
                        uint32_t dn_gx = (H + 3u) / 4u;
                        struct { uint32_t B, E, top_k, rank, n_local, up_gx, dn_gx, pad; } pbb{
                            (uint32_t)B, E, K_top, (uint32_t)rank_, El_eff, up_gx, dn_gx, 0u};
                        dispatch_1d(pso_router_bal_bkt_r3_,
                                    {s_local_eid_.gpu_addr, s_topk_w_.gpu_addr, lw.rep_map.gpu_addr,
                                     s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr, s_ep_work_tiles_.gpu_addr,
                                     s_indirect_up_.gpu_addr, s_indirect_dn_.gpu_addr},
                                    &pbb, sizeof(pbb), 1, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);
                        fused_bal_bkt_done = true;
                    } else {
                        struct { uint32_t B, E, top_k, rank; } pb{(uint32_t)B, E, K_top, (uint32_t)rank_};
                        dispatch_1d(pso_router_balance_,
                                    {s_local_eid_.gpu_addr, s_topk_w_.gpu_addr, lw.rep_map.gpu_addr,
                                     s_b1_eid_.gpu_addr, s_b1_w_.gpu_addr, s_b1_num_.gpu_addr},
                                    &pb, sizeof(pb), 1, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);
                    }
                } else if (use_bal_pre) {
                    struct { uint32_t B, E, top_k, rank; } pb{(uint32_t)B, E, K_top, (uint32_t)rank_};
                    dispatch_1d(pso_router_balance_prefill_,
                                {s_local_eid_.gpu_addr, s_topk_w_.gpu_addr, lw.rep_map.gpu_addr},
                                &pb, sizeof(pb), 1, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }
            }

            if (B == 1) {
                struct { uint32_t B, N, K, top_k, n_local, pad; } p_up{1u, Im, H, K_top, El_eff, 0u};
                dispatch_1d(pso_moe_up_b1_,
                            {s_x_bf16_.gpu_addr, s_b1_eid_.gpu_addr, s_b1_num_.gpu_addr,
                             lw.up_proj.gpu_addr, lw.up_proj_scale.gpu_addr, s_moe_mid_.gpu_addr},
                            &p_up, sizeof(p_up), (Im + 3u) / 4u, K_top, 1, 64, 1, 1);
                mm_enc_barrier(ctx_);

                struct { uint32_t B, N, K, top_k, n_local, pad; } p_dn{1u, H, Im, K_top, El_eff, 0u};
                dispatch_1d(pso_moe_dn_b1_,
                            {s_moe_mid_.gpu_addr, s_b1_eid_.gpu_addr, s_b1_num_.gpu_addr,
                             lw.down_proj.gpu_addr, lw.down_proj_scale.gpu_addr, s_moe_out_.gpu_addr},
                            &p_dn, sizeof(p_dn), (H + 3u) / 4u, K_top, 1, 64, 1, 1);
                mm_enc_barrier(ctx_);

                struct { uint32_t B, H, top_k; float eps; } p_cb{1u, H, K_top, c.rms_norm_eps};
                dispatch_1d(pso_moe_comb_b1_,
                            {s_moe_out_.gpu_addr, lw.expert_output_norm_scale.gpu_addr,
                             s_b1_eid_.gpu_addr, s_b1_w_.gpu_addr, s_b1_num_.gpu_addr, routed_dst_gpu},
                            &p_cb, sizeof(p_cb), 1, 1, 1, 256, 1, 1);
            } else {
                const bool use_seg128 = use_nax_moe && ((H & 127u) == 0u) && ((Im & 127u) == 0u);
                if (!fused_bal_bkt_done) {
                    uint32_t up_gx = use_nax_moe ? ((Im + 63u) / 64u) : ((Im + 3u) / 4u);
                    uint32_t dn_gx = use_nax_moe ? ((H + 63u) / 64u) : ((H + 3u) / 4u);
                    struct { uint32_t total_routes, n_local, up_gx, dn_gx; } pb{
                        (uint32_t)B * K_top, El_eff, up_gx, dn_gx};
                    dispatch_1d(use_seg128 ? pso_ep_buckets_128_ : pso_ep_buckets_,
                                {s_local_eid_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                                 s_ep_work_tiles_.gpu_addr, s_indirect_up_.gpu_addr, s_indirect_dn_.gpu_addr},
                                &pb, sizeof(pb), 1, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }

                if (use_seg128) {
                    struct { uint32_t B, N, K, top_k, n_local, flags; } p_up{(uint32_t)B, Im, H, K_top, El_eff, 1u};
                    dispatch_indirect(r3_seg128_enabled_ ? pso_moe_up_seg128_r3_ : pso_moe_up_seg128_,
                                      {s_x_bf16_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                                       s_ep_work_tiles_.gpu_addr, lw.up_proj.gpu_addr, lw.up_proj_scale.gpu_addr,
                                       s_moe_mid_.gpu_addr},
                                      &p_up, sizeof(p_up), s_indirect_up_.gpu_addr, 256, 1, 1);
                    mm_enc_barrier(ctx_);

                    struct { uint32_t B, N, K, top_k, n_local, flags; } p_dn{(uint32_t)B, H, Im, K_top, El_eff, 0u};
                    dispatch_indirect(r3_seg128_enabled_ ? pso_moe_dn_seg128_r3_ : pso_moe_dn_seg128_,
                                      {s_moe_mid_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                                       s_ep_work_tiles_.gpu_addr, lw.down_proj.gpu_addr, lw.down_proj_scale.gpu_addr,
                                       s_moe_out_.gpu_addr},
                                      &p_dn, sizeof(p_dn), s_indirect_dn_.gpu_addr, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                } else if (use_nax_moe) {
                    struct { uint32_t B, N, K, top_k, n_local, flags; } p_up{(uint32_t)B, Im, H, K_top, El_eff, 1u};
                    dispatch_indirect(pso_moe_prefill_nax_,
                                      {s_x_bf16_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                                       s_ep_work_tiles_.gpu_addr, lw.up_proj.gpu_addr, lw.up_proj_scale.gpu_addr,
                                       s_moe_mid_.gpu_addr},
                                      &p_up, sizeof(p_up), s_indirect_up_.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(ctx_);

                    struct { uint32_t B, N, K, top_k, n_local, flags; } p_dn{(uint32_t)B, H, Im, K_top, El_eff, 0u};
                    dispatch_indirect(pso_moe_prefill_nax_,
                                      {s_moe_mid_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                                       s_ep_work_tiles_.gpu_addr, lw.down_proj.gpu_addr, lw.down_proj_scale.gpu_addr,
                                       s_moe_out_.gpu_addr},
                                      &p_dn, sizeof(p_dn), s_indirect_dn_.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                } else {
                    struct { uint32_t B, N, K, top_k, n_local, pad; } p_up{(uint32_t)B, Im, H, K_top, El_eff, 1u};
                    dispatch_indirect(pso_moe_ver_up_r2_,
                                      {s_x_bf16_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                                       s_ep_work_tiles_.gpu_addr, lw.up_proj.gpu_addr, lw.up_proj_scale.gpu_addr,
                                       s_moe_mid_.gpu_addr},
                                      &p_up, sizeof(p_up), s_indirect_up_.gpu_addr, 64, 1, 1);
                    mm_enc_barrier(ctx_);

                    struct { uint32_t B, N, K, top_k, n_local, pad; } p_dn{(uint32_t)B, H, Im, K_top, El_eff, 0u};
                    dispatch_indirect(pso_moe_ver_dn_r2_,
                                      {s_moe_mid_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                                       s_ep_work_tiles_.gpu_addr, lw.down_proj.gpu_addr, lw.down_proj_scale.gpu_addr,
                                       s_moe_out_.gpu_addr},
                                      &p_dn, sizeof(p_dn), s_indirect_dn_.gpu_addr, 64, 1, 1);
                    mm_enc_barrier(ctx_);
                }

                struct { uint32_t B, H, top_k; float eps; } p_cb{(uint32_t)B, H, K_top, c.rms_norm_eps};
                dispatch_1d(use_bf16_moe_rdma ? pso_moe_comb_mb_bf16_ : pso_moe_comb_mb_,
                            {s_moe_out_.gpu_addr, lw.expert_output_norm_scale.gpu_addr,
                             s_local_eid_.gpu_addr, s_topk_w_.gpu_addr, routed_dst_gpu},
                            &p_cb, sizeof(p_cb), (uint32_t)B, 1, 1, 256, 1, 1);
            }

            if (!overlap_shared) {
                encode_bf16_matmul(s_x_bf16_.gpu_addr, lw.shared_up.gpu_addr, s_sh_mid_.gpu_addr,
                                   B, (int)Is_loc, (int)H, /*relu2=*/true, use_nax_dense, use_small_nax_dense);
                mm_enc_barrier(ctx_);
                if (use_bf16_moe_rdma) {
                    encode_bf16_matmul(s_sh_mid_.gpu_addr, lw.shared_down.gpu_addr, shared_dst_gpu,
                                       B, (int)H, (int)Is_loc, false, use_nax_dense, use_small_nax_dense);
                } else {
                    encode_bf16_to_f32_matmul(s_sh_mid_.gpu_addr, lw.shared_down.gpu_addr, shared_dst_gpu,
                                              B, (int)H, (int)Is_loc, use_nax_dense, use_small_nax_dense);
                }
            }
        };

        auto record_moe_probe = [&](int lid) {
            if (!moe_probe_on_) return;
            const uint32_t* eids = (const uint32_t*)s_local_eid_.cpu_ptr;
            uint64_t m_lo = 0, m_hi = 0;
            int n_routes = B * (int)K_top;
            for (int r = 0; r < n_routes; ++r) {
                uint32_t le = eids[r];
                if (le < 64u) m_lo |= (1ull << le);
                else if (le < 128u) m_hi |= (1ull << (le - 64u));
            }
            moe_probe_samples_.push_back({(uint32_t)lid, (uint32_t)B, m_lo, m_hi});
        };

        auto encode_lmhead_topk = [&]() {
            if (logits_tail_count <= 0) return;
            mm_cmd_use_buf(ctx_, weights_.lm_head.buf);
            int M = logits_tail_count;
            uint64_t x_tail_gpu;
            if (varlen) {
                struct { uint32_t N_req, H; uint32_t tail_idx[16]; } pg{};
                pg.N_req = (uint32_t)varlen->num_reqs;
                pg.H = H;
                for (int r = 0; r < varlen->num_reqs && r < 16; ++r) pg.tail_idx[r] = varlen->tail_idx[r];
                dispatch_1d(pso_gather_rows_bf16_r3_,
                            {s_x_bf16_.gpu_addr, s_branch_bf16_.gpu_addr},
                            &pg, sizeof(pg), pg.N_req, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
                x_tail_gpu = s_branch_bf16_.gpu_addr;
                M = varlen->num_reqs;
            } else {
                int start_row = B - logits_tail_count;
                x_tail_gpu = s_x_bf16_.gpu_addr + (uint64_t)start_row * H * 2ull;
            }
            int Vl = weights_.v_local;
            encode_bf16_to_f32_matmul(x_tail_gpu, weights_.lm_head.gpu_addr, s_logits_local_.gpu_addr,
                                      M, Vl, (int)H, (M > 16), (M >= 9 && M <= 16));
            mm_enc_barrier(ctx_);
            struct { uint32_t M, V_local, vocab_offset, k_out; } p{
                (uint32_t)M, (uint32_t)Vl, (uint32_t)(rank_ * Vl), greedy_topk ? 1u : 64u};
            dispatch_1d(pso_topk_local_,
                        {s_logits_local_.gpu_addr, s_topk_local_.gpu_addr},
                        &p, sizeof(p), (uint32_t)M, 1, 1, 1024, 1, 1);
        };

        // =====================================================================
        // FAST PATH A (Wave 3): Dual-Size Zero-Barrier Ping-Pong Streamed RDMA
        // + 1-Ahead GPU-Side MTLSharedEvent Pipelining for Decode/Verify (B < 64)
        // Collapses 126 per-layer barriers -> 1 barrier & hides Metal commit!
        // =====================================================================
        const bool use_stream_decode =
            (world_size_ > 1 && B < 64 && !split_banks_ && rdma_stream_enabled_ &&
             c.num_hidden_layers > 1 && !c.is_moe_layer(0) && c.is_moe_layer(1) &&
             (size_t)B * H * 8u <= rdma_stream_max_bytes(rdma_));

        if (use_stream_decode) {
            const uint64_t send0_gpu = mm_buf_gpu_addr(buf_rdma_send_);
            const uint64_t recv0_gpu = mm_buf_gpu_addr(buf_rdma_recv_);
            const uint64_t send1_gpu = mm_buf_gpu_addr(buf_rdma_send1_);
            const uint64_t recv1_gpu = mm_buf_gpu_addr(buf_rdma_recv1_);
            const size_t attn_bytes  = (size_t)B * H * 2u;
            const size_t moe_bytes   = (size_t)B * H * 8u;

            // --- Layer 0 (Dense FFN): zero-copy Attn + reduced Dense into s_branch_bf16_ ---
            mm_cmd_set_bank(ctx_, 0);
            begin_cmd();
            use_layer_slabs(0);
            mm_enc_begin(ctx_);
            {
                struct { uint32_t B, H; float eps; uint32_t pad; } p{(uint32_t)B, H, c.rms_norm_eps, 0};
                dispatch_1d(pso_first_norm_,
                            {s_h_res_.gpu_addr, weights_.layers[0].attention_norm.gpu_addr, s_x_bf16_.gpu_addr},
                            &p, sizeof(p), (uint32_t)B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            encode_attn_core(0, send0_gpu);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            if (ecfg_.profile) { double tn = now_s(); stats_.prof_attn_gpu_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

            if (rdma_zc_exchange(rdma_, attn_bytes) != 0) {
                fprintf(stderr, "[engine] FATAL: rank %d L0 attn RDMA failed\n", rank_);
                std::abort();
            }
            if (ecfg_.profile) { double tn = now_s(); stats_.prof_attn_rdma_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

            begin_cmd();
            use_layer_slabs(0);
            mm_enc_begin(ctx_);
            {
                const auto& lw0 = weights_.layers[0];
                struct { uint32_t B, H; float eps; uint32_t save_aux; } p{(uint32_t)B, H, c.rms_norm_eps, 0u};
                dispatch_1d(pso_post_res_next_zc_,
                            {send0_gpu, recv0_gpu, s_h_res_.gpu_addr,
                             lw0.post_attention_norm.gpu_addr,
                             lw0.post_attn_branch_coeff.gpu_addr, lw0.post_attn_res_coeff.gpu_addr,
                             lw0.ffn_norm.gpu_addr, s_x_bf16_.gpu_addr, s_aux_buf_.gpu_addr},
                            &p, sizeof(p), (uint32_t)B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
                encode_bf16_matmul(s_x_bf16_.gpu_addr, lw0.dense_up.gpu_addr, s_dense_mid_.gpu_addr,
                                   B, (int)Id_loc, (int)H, /*relu2=*/true, use_nax_dense, use_small_nax_dense);
                mm_enc_barrier(ctx_);
                encode_bf16_matmul(s_dense_mid_.gpu_addr, lw0.dense_down.gpu_addr, send0_gpu,
                                   B, (int)H, (int)Id_loc, false, use_nax_dense, use_small_nax_dense);
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            if (ecfg_.profile) { double tn = now_s(); stats_.prof_moe_gpu_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

            // Reduce L0 Dense FFN into s_branch_bf16_ so Slot 0 & Slot 1 are 100% free for the stream!
            if (rdma_allreduce_sum_bf16(rdma_, (const uint16_t*)rdma_send_buf_slot(rdma_, 0),
                                        (uint16_t*)s_branch_bf16_.cpu_ptr, (size_t)B * H) != 0) {
                fprintf(stderr, "[engine] FATAL: rank %d L0 dense RDMA failed\n", rank_);
                std::abort();
            }

            // ONE single barrier arms Slot 0 (Attn BF16) + Slot 1 (MoE FP32) for all 63 MoE layers!
            if (rdma_stream_begin_dual(rdma_, attn_bytes, moe_bytes) != 0) {
                fprintf(stderr, "[engine] FATAL: rank %d rdma_stream_begin_dual failed\n", rank_);
                std::abort();
            }
            if (ecfg_.profile) { double tn = now_s(); stats_.prof_moe_rdma_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

            auto encode_l0_post_ffn = [&]() {
                const auto& lw0 = weights_.layers[0];
                int aslot = aux_slot_for(0);
                struct { uint32_t B, H; float eps; uint32_t save_aux; } p{
                    (uint32_t)B, H, c.rms_norm_eps, (aslot >= 0) ? (uint32_t)(aslot + 1) : 0u};
                dispatch_1d(pso_post_res_next_,
                            {s_branch_bf16_.gpu_addr, s_h_res_.gpu_addr,
                             lw0.post_ffn_norm.gpu_addr,
                             lw0.post_ffn_branch_coeff.gpu_addr, lw0.post_ffn_res_coeff.gpu_addr,
                             weights_.layers[1].attention_norm.gpu_addr, s_x_bf16_.gpu_addr, s_aux_buf_.gpu_addr},
                            &p, sizeof(p), (uint32_t)B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            };

            auto encode_post_attn_zc = [&](int lid) {
                const auto& lw = weights_.layers[lid];
                struct { uint32_t B, H; float eps; uint32_t save_aux; } p{(uint32_t)B, H, c.rms_norm_eps, 0u};
                dispatch_1d(pso_post_res_next_zc_,
                            {send0_gpu, recv0_gpu, s_h_res_.gpu_addr,
                             lw.post_attention_norm.gpu_addr,
                             lw.post_attn_branch_coeff.gpu_addr, lw.post_attn_res_coeff.gpu_addr,
                             lw.ffn_norm.gpu_addr, s_x_bf16_.gpu_addr, s_aux_buf_.gpu_addr},
                            &p, sizeof(p), (uint32_t)B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            };

            auto encode_moe_fin_f32_zc = [&](int lid) {
                const auto& lw = weights_.layers[lid];
                uint64_t next_norm_gpu = (lid + 1 < c.num_hidden_layers)
                                             ? weights_.layers[lid + 1].attention_norm.gpu_addr
                                             : weights_.norm_weight.gpu_addr;
                int aslot = aux_slot_for(lid);
                struct { uint32_t B, H; float eps; uint32_t save_aux; } p{
                    (uint32_t)B, H, c.rms_norm_eps, (aslot >= 0) ? (uint32_t)(aslot + 1) : 0u};
                dispatch_1d(pso_moe_fin_f32_zc_,
                            {send1_gpu, recv1_gpu, lw.shared_output_norm_scale.gpu_addr,
                             s_h_res_.gpu_addr, lw.post_ffn_norm.gpu_addr,
                             lw.post_ffn_branch_coeff.gpu_addr, lw.post_ffn_res_coeff.gpu_addr,
                             next_norm_gpu, s_x_bf16_.gpu_addr, s_aux_buf_.gpu_addr},
                            &p, sizeof(p), (uint32_t)B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            };

            const int last_lid = c.num_hidden_layers - 1;
            const uint64_t moe_sh_gpu = send1_gpu + (uint64_t)B * H * 4ull;

            if (pipe_cb_enabled_) {
                // --- 1-Ahead GPU-Side MTLSharedEvent Pipelined Stream (L1..L63 + LMHead) ---
                // Submit L1 Attn immediately (no wait_cpu), then pre-encode & submit L1 MoE 1-ahead!
                uint64_t g_attn = mm_alloc_gpu_ticket(ctx_);
                begin_cmd();
                mm_enc_begin(ctx_);
                encode_l0_post_ffn();
                encode_attn_core(1, send0_gpu);
                mm_enc_end(ctx_);
                mm_cmd_submit_pipelined(ctx_, 0, g_attn);

                uint64_t c_attn = mm_alloc_cpu_ticket(ctx_);
                uint64_t g_moe  = mm_alloc_gpu_ticket(ctx_);
                begin_cmd();
                mm_enc_begin(ctx_);
                encode_post_attn_zc(1);
                encode_moe_core(1, send1_gpu, moe_sh_gpu, /*use_bf16_moe_rdma=*/false);
                mm_enc_end(ctx_);
                mm_cmd_submit_pipelined(ctx_, c_attn, g_moe);

                for (int lid = 1; lid <= last_lid; ++lid) {
                    // (a) Wait for L(lid) Attn GPU -> (b) Slot-0 RDMA -> (c) Wake L(lid) MoE GPU!
                    if (mm_wait_gpu_event(ctx_, g_attn) != 0) std::abort();
                    if (ecfg_.profile) { double tn = now_s(); stats_.prof_attn_gpu_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

                    if (rdma_stream_exchange_only(rdma_, 0) != 0) {
                        fprintf(stderr, "[engine] FATAL: rank %d stream attn RDMA failed at L%d\n", rank_, lid);
                        std::abort();
                    }
                    if (ecfg_.profile) { double tn = now_s(); stats_.prof_attn_rdma_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

                    mm_signal_cpu_event(ctx_, c_attn);

                    // (d) While L(lid) MoE executes on GPU: pre-encode & submit L(lid+1) Attn (or Final LM Head) 1-ahead!
                    uint64_t c_moe = mm_alloc_cpu_ticket(ctx_);
                    uint64_t g_next = mm_alloc_gpu_ticket(ctx_);
                    begin_cmd();
                    mm_enc_begin(ctx_);
                    encode_moe_fin_f32_zc(lid);
                    if (lid < last_lid) {
                        encode_attn_core(lid + 1, send0_gpu);
                    } else {
                        encode_lmhead_topk();
                    }
                    mm_enc_end(ctx_);
                    mm_cmd_submit_pipelined(ctx_, c_moe, g_next);

                    // (e) Hide Slot-0 RECV repost behind L(lid) MoE GPU compute (omit on final layer!)
                    if (lid < last_lid) {
                        if (rdma_stream_repost_recv(rdma_, 0) != 0) {
                            fprintf(stderr, "[engine] FATAL: rank %d stream repost slot0 failed at L%d\n", rank_, lid);
                            std::abort();
                        }
                    }

                    // (f) Wait for L(lid) MoE GPU -> (g) Slot-1 RDMA -> (h) Wake L(lid+1) Attn (or LM Head)!
                    if (mm_wait_gpu_event(ctx_, g_moe) != 0) std::abort();
                    if (ecfg_.profile) { double tn = now_s(); stats_.prof_moe_gpu_ms += (tn - t_mark) * 1000.0; t_mark = tn; }
                    record_moe_probe(lid);

                    if (rdma_stream_exchange_only(rdma_, 1) != 0) {
                        fprintf(stderr, "[engine] FATAL: rank %d stream moe RDMA failed at L%d\n", rank_, lid);
                        std::abort();
                    }
                    if (ecfg_.profile) { double tn = now_s(); stats_.prof_moe_rdma_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

                    mm_signal_cpu_event(ctx_, c_moe);

                    if (lid < last_lid) {
                        // (i) While L(lid+1) Attn runs on GPU: pre-encode L(lid+1) MoE + hide Slot-1 RECV repost!
                        g_attn = g_next;
                        c_attn = mm_alloc_cpu_ticket(ctx_);
                        g_moe  = mm_alloc_gpu_ticket(ctx_);
                        begin_cmd();
                        mm_enc_begin(ctx_);
                        encode_post_attn_zc(lid + 1);
                        encode_moe_core(lid + 1, send1_gpu, moe_sh_gpu, /*use_bf16_moe_rdma=*/false);
                        mm_enc_end(ctx_);
                        mm_cmd_submit_pipelined(ctx_, c_attn, g_moe);

                        if (rdma_stream_repost_recv(rdma_, 1) != 0) {
                            fprintf(stderr, "[engine] FATAL: rank %d stream repost slot1 failed at L%d\n", rank_, lid);
                            std::abort();
                        }
                    } else {
                        if (mm_wait_gpu_event(ctx_, g_next) != 0) std::abort();
                        if (ecfg_.profile && logits_tail_count > 0) {
                            stats_.prof_lmhead_ms += (now_s() - t_mark) * 1000.0;
                        }
                    }
                }
                return;
            } else {
                // Non-pipelined synchronous Dual-Size Stream fallback (ERGO_PIPE_CB=0)
                for (int lid = 1; lid <= last_lid; ++lid) {
                    begin_cmd();
                    mm_enc_begin(ctx_);
                    if (lid == 1) encode_l0_post_ffn();
                    else encode_moe_fin_f32_zc(lid - 1);
                    encode_attn_core(lid, send0_gpu);
                    mm_enc_end(ctx_);
                    MMCommitTiming tm{};
                    mm_cmd_submit_and_wait(ctx_, ecfg_.profile ? &tm : nullptr);
                    if (ecfg_.profile) {
                        double tn = now_s();
                        stats_.prof_attn_gpu_ms += (tn - t_mark) * 1000.0;
                        if (tm.gpu_end_ns > tm.gpu_start_ns) stats_.prof_attn_hw_ms += (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
                        t_mark = tn;
                    }
                    if (rdma_stream_exchange_only(rdma_, 0) != 0) std::abort();
                    if (lid < last_lid && rdma_stream_repost_recv(rdma_, 0) != 0) std::abort();
                    if (ecfg_.profile) { double tn = now_s(); stats_.prof_attn_rdma_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

                    begin_cmd();
                    mm_enc_begin(ctx_);
                    encode_post_attn_zc(lid);
                    encode_moe_core(lid, send1_gpu, moe_sh_gpu, /*use_bf16_moe_rdma=*/false);
                    mm_enc_end(ctx_);
                    MMCommitTiming tm2{};
                    mm_cmd_submit_and_wait(ctx_, ecfg_.profile ? &tm2 : nullptr);
                    if (ecfg_.profile) {
                        double tn = now_s();
                        stats_.prof_moe_gpu_ms += (tn - t_mark) * 1000.0;
                        if (tm2.gpu_end_ns > tm2.gpu_start_ns) stats_.prof_moe_hw_ms += (double)(tm2.gpu_end_ns - tm2.gpu_start_ns) * 1e-6;
                        t_mark = tn;
                    }
                    record_moe_probe(lid);
                    if (rdma_stream_exchange_only(rdma_, 1) != 0) std::abort();
                    if (lid < last_lid && rdma_stream_repost_recv(rdma_, 1) != 0) std::abort();
                    if (ecfg_.profile) { double tn = now_s(); stats_.prof_moe_rdma_ms += (tn - t_mark) * 1000.0; t_mark = tn; }
                }
                begin_cmd();
                mm_enc_begin(ctx_);
                encode_moe_fin_f32_zc(last_lid);
                encode_lmhead_topk();
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                if (ecfg_.profile && logits_tail_count > 0) {
                    stats_.prof_lmhead_ms += (now_s() - t_mark) * 1000.0;
                }
                return;
            }
        }

        // =====================================================================
        // FAST PATH C (Move 37 R3): Asymmetric 5-Stage Overlapping Zero-Copy Prefill
        // Splits ONLY Attention + Shared FFN into H0/H1 (compute-bound, ~0% DRAM penalty)
        // while keeping Routed MXFP4 MoE at FULL B (1x MXFP4 weight reads!), hiding
        // 5 out of 6 32 MiB RDMA exchanges (83.3% of all prefill RDMA!) behind GPU!
        // =====================================================================
        const bool use_asym_prefill =
            (world_size_ > 1 && !tree && !batch_slots && !varlen && !split_banks_ && db_prefill_enabled_ &&
             B >= 1024 && c.num_hidden_layers > 1 && !c.is_moe_layer(0) && c.is_moe_layer(1) &&
             (size_t)B * H * 2u <= rdma_slot_bytes_idx(rdma_, 1) &&
             (size_t)B * H * 2u <= rdma_slot_bytes_idx(rdma_, 0));

        if (use_asym_prefill) {
            // 3/8 + 5/8 split: for B=4096 -> B1=1536 (exact 24 MiB = 2x12 MiB waves!), B2=2560 (40 MiB, 12 MiB aligned!)
            const int B1 = ((B * 3 / 8) & ~63) >= 256 ? ((B * 3 / 8) & ~63) : (((B / 2) & ~63) >= 64 ? ((B / 2) & ~63) : (B / 2));
            const int B2 = B - B1;
            const size_t bytes_h0 = (size_t)B1 * H * 2u;
            const size_t bytes_h1 = (size_t)B2 * H * 2u;
            const uint64_t send0_gpu = mm_buf_gpu_addr(buf_rdma_send_);
            const uint64_t recv0_gpu = mm_buf_gpu_addr(buf_rdma_recv_);
            const uint64_t send1_gpu = mm_buf_gpu_addr(buf_rdma_send1_);
            const uint64_t recv1_gpu = mm_buf_gpu_addr(buf_rdma_recv1_);

            auto encode_attn_sub = [&](int lid, int row_off, int Bm, uint64_t wo_dst_gpu) {
                const auto& lw = weights_.layers[lid];
                const bool is_local = c.is_local_layer(lid);
                const uint32_t kv_cap = is_local ? (uint32_t)ecfg_.swa_ring_cap : (uint32_t)global_page_tokens_;
                const uint32_t g_idx = is_local ? 0u : (uint32_t)global_layer_idx_[lid];
                const uint64_t k_slot_gpu = is_local
                    ? (k_caches_[lid].gpu_addr + (uint64_t)slot_id * (uint64_t)HK * (uint64_t)kv_cap * (uint64_t)D * 2ull)
                    : 0ull;
                const uint64_t v_slot_gpu = is_local
                    ? (v_caches_[lid].gpu_addr + (uint64_t)slot_id * (uint64_t)HK * (uint64_t)kv_cap * (uint64_t)D * 2ull)
                    : 0ull;
                const uint64_t slot_pt_gpu = s_global_page_table_.gpu_addr +
                    (uint64_t)slot_id * (uint64_t)MAX_GLOBAL_PAGES_PER_SLOT * sizeof(uint64_t);
                const uint64_t x_sub_gpu = s_x_bf16_.gpu_addr + (uint64_t)row_off * H * 2ull;
                const int pos_m = pos_offset + row_off;

                encode_bf16_matmul(x_sub_gpu, lw.wqkv.gpu_addr, s_qkv_.gpu_addr,
                                   Bm, (int)qkv_dim, (int)H, false, true, false);
                mm_enc_barrier(ctx_);

                float attn_scale = (1.0f / std::sqrt((float)D)) * (is_local ? 1.0f : c.global_attention_scale);
                if (is_local) {
                    uint32_t p_min_c = ((uint32_t)(pos_m + 1) > (uint32_t)c.local_attention_window)
                                           ? ((uint32_t)(pos_m + 1) - (uint32_t)c.local_attention_window)
                                           : 0u;
                    uint32_t p_max_c = (uint32_t)(pos_m + Bm);
                    bool use_fp_v4 = ((p_min_c / kv_cap) == ((p_max_c - 1u) / kv_cap));
                    {
                        struct {
                            uint32_t B, HQ, HK, pos_offset, kv_cap, is_local;
                            float rope_theta, eps;
                            uint32_t is_tree, q_hm_layout;
                            uint32_t tree_pos[16];
                        } p{};
                        p.B = (uint32_t)Bm; p.HQ = HQ; p.HK = HK;
                        p.pos_offset = (uint32_t)pos_m; p.kv_cap = kv_cap;
                        p.is_local = 1u;
                        p.rope_theta = c.rope_theta; p.eps = c.rms_norm_eps;
                        p.q_hm_layout = use_fp_v4 ? 1u : 0u;
                        dispatch_1d(pso_qk_rope_kv_,
                                    {s_qkv_.gpu_addr, lw.q_norm.gpu_addr, lw.k_norm.gpu_addr,
                                     s_q_.gpu_addr, k_slot_gpu, v_slot_gpu},
                                    &p, sizeof(p), HQ + HK, (uint32_t)Bm, 1, 32, 1, 1);
                        mm_enc_barrier(ctx_);
                    }
                    {
                        struct {
                            uint32_t B, HQ, HK, pos_offset, kv_cap, window_size, is_local;
                            float scale;
                        } p{(uint32_t)Bm, HQ, HK, (uint32_t)pos_m, kv_cap,
                            (uint32_t)c.local_attention_window, 1u, attn_scale};
                        if (use_fp_v4) {
                            dispatch_1d(pso_flash_prefill_v4_,
                                        {s_q_.gpu_addr, k_slot_gpu, v_slot_gpu, s_attn_out_.gpu_addr},
                                        &p, sizeof(p), HQ, ((uint32_t)Bm + 63u) / 64u, 1, 256, 1, 1);
                        } else {
                            dispatch_1d(pso_flash_prefill_,
                                        {s_q_.gpu_addr, k_slot_gpu, v_slot_gpu, s_attn_out_.gpu_addr},
                                        &p, sizeof(p), ((uint32_t)Bm + 31u) / 32u, HQ, 1, 128, 1, 1);
                        }
                        mm_enc_barrier(ctx_);
                    }
                } else {
                    {
                        struct {
                            uint32_t B, HQ, HK, pos_offset, page_tokens, page_shift, global_layer_idx;
                            float eps;
                            uint32_t is_tree, q_hm_layout;
                        } p{(uint32_t)Bm, HQ, HK, (uint32_t)pos_m,
                            (uint32_t)global_page_tokens_, (uint32_t)global_page_shift_, g_idx,
                            c.rms_norm_eps, 0u, 1u};
                        dispatch_1d(pso_qk_kv_global_paged_r3_,
                                    {s_qkv_.gpu_addr, lw.q_norm.gpu_addr, lw.k_norm.gpu_addr,
                                     s_q_.gpu_addr, slot_pt_gpu},
                                    &p, sizeof(p), HQ + HK, (uint32_t)Bm, 1, 32, 1, 1);
                        mm_enc_barrier(ctx_);
                    }
                    {
                        struct {
                            uint32_t B, HQ, HK, pos_offset, page_tokens, page_shift, global_layer_idx;
                            float scale;
                        } p{(uint32_t)Bm, HQ, HK, (uint32_t)pos_m,
                            (uint32_t)global_page_tokens_, (uint32_t)global_page_shift_, g_idx, attn_scale};
                        dispatch_1d(pso_flash_pf_v4_paged_r3_,
                                    {s_q_.gpu_addr, slot_pt_gpu, s_attn_out_.gpu_addr},
                                    &p, sizeof(p), HQ, ((uint32_t)Bm + 63u) / 64u, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);
                    }
                }
                encode_bf16_matmul(s_attn_out_.gpu_addr, lw.wo.gpu_addr, wo_dst_gpu,
                                   Bm, (int)H, (int)(HQ * D), false, true, false);
            };

            auto encode_shared_sub = [&](int lid, int row_off, int Bm, uint64_t sh_dst_gpu) {
                const auto& lw = weights_.layers[lid];
                const uint64_t x_sub_gpu = s_x_bf16_.gpu_addr + (uint64_t)row_off * H * 2ull;
                encode_bf16_matmul(x_sub_gpu, lw.shared_up.gpu_addr, s_sh_mid_.gpu_addr,
                                   Bm, (int)Is_loc, (int)H, /*relu2=*/true, true, false);
                mm_enc_barrier(ctx_);
                encode_bf16_matmul(s_sh_mid_.gpu_addr, lw.shared_down.gpu_addr, sh_dst_gpu,
                                   Bm, (int)H, (int)Is_loc, false, true, false);
            };

            auto encode_routed_full = [&](int lid, uint64_t rt_dst_gpu) {
                const auto& lw = weights_.layers[lid];
                const bool use_bal_pre = (weights_.ep_rep > 0 && world_size_ > 1 && prefill_ep_bal_enabled_);
                const uint32_t El_eff = use_bal_pre ? El : Eh;
                encode_bf16_to_f32_matmul(s_x_bf16_.gpu_addr, lw.gate_kernel.gpu_addr, s_router_logits_.gpu_addr,
                                          B, (int)E, (int)H, true, false);
                mm_enc_barrier(ctx_);
                {
                    struct {
                        uint32_t B, E, top_k, expert_start, expert_end;
                        float routed_scale;
                        uint32_t use_balance, _pad_rb;
                    } p{(uint32_t)B, E, K_top, (uint32_t)(rank_ * (int)Eh), (uint32_t)((rank_ + 1) * (int)Eh),
                        c.moe_routed_scaling_factor, use_bal_pre ? 1u : 0u, 0u};
                    dispatch_1d(pso_router_topk_,
                                {s_router_logits_.gpu_addr, lw.router_bias.gpu_addr,
                                 s_local_eid_.gpu_addr, s_topk_w_.gpu_addr,
                                 s_b1_eid_.gpu_addr, s_b1_w_.gpu_addr, s_b1_num_.gpu_addr},
                                &p, sizeof(p), (uint32_t)B, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                    if (use_bal_pre) {
                        struct { uint32_t B, E, top_k, rank; } pb{(uint32_t)B, E, K_top, (uint32_t)rank_};
                        dispatch_1d(pso_router_balance_prefill_,
                                    {s_local_eid_.gpu_addr, s_topk_w_.gpu_addr, lw.rep_map.gpu_addr},
                                    &pb, sizeof(pb), 1, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);
                    }
                }
                const bool use_seg128 = ((H & 127u) == 0u) && ((Im & 127u) == 0u);
                {
                    uint32_t up_gx = (Im + 63u) / 64u;
                    uint32_t dn_gx = (H + 63u) / 64u;
                    struct { uint32_t total_routes, n_local, up_gx, dn_gx; } pb{
                        (uint32_t)B * K_top, El_eff, up_gx, dn_gx};
                    dispatch_1d(use_seg128 ? pso_ep_buckets_128_ : pso_ep_buckets_,
                                {s_local_eid_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                                 s_ep_work_tiles_.gpu_addr, s_indirect_up_.gpu_addr, s_indirect_dn_.gpu_addr},
                                &pb, sizeof(pb), 1, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                if (use_seg128) {
                    struct { uint32_t B, N, K, top_k, n_local, flags; } p_up{(uint32_t)B, Im, H, K_top, El_eff, 1u};
                    dispatch_indirect(r3_seg128_enabled_ ? pso_moe_up_seg128_r3_ : pso_moe_up_seg128_,
                                      {s_x_bf16_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                                       s_ep_work_tiles_.gpu_addr, lw.up_proj.gpu_addr, lw.up_proj_scale.gpu_addr,
                                       s_moe_mid_.gpu_addr},
                                      &p_up, sizeof(p_up), s_indirect_up_.gpu_addr, 256, 1, 1);
                    mm_enc_barrier(ctx_);

                    struct { uint32_t B, N, K, top_k, n_local, flags; } p_dn{(uint32_t)B, H, Im, K_top, El_eff, 0u};
                    dispatch_indirect(r3_seg128_enabled_ ? pso_moe_dn_seg128_r3_ : pso_moe_dn_seg128_,
                                      {s_moe_mid_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                                       s_ep_work_tiles_.gpu_addr, lw.down_proj.gpu_addr, lw.down_proj_scale.gpu_addr,
                                       s_moe_out_.gpu_addr},
                                      &p_dn, sizeof(p_dn), s_indirect_dn_.gpu_addr, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                } else {
                    struct { uint32_t B, N, K, top_k, n_local, flags; } p_up{(uint32_t)B, Im, H, K_top, El_eff, 1u};
                    dispatch_indirect(pso_moe_prefill_nax_,
                                      {s_x_bf16_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                                       s_ep_work_tiles_.gpu_addr, lw.up_proj.gpu_addr, lw.up_proj_scale.gpu_addr,
                                       s_moe_mid_.gpu_addr},
                                      &p_up, sizeof(p_up), s_indirect_up_.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(ctx_);

                    struct { uint32_t B, N, K, top_k, n_local, flags; } p_dn{(uint32_t)B, H, Im, K_top, El_eff, 0u};
                    dispatch_indirect(pso_moe_prefill_nax_,
                                      {s_moe_mid_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                                       s_ep_work_tiles_.gpu_addr, lw.down_proj.gpu_addr, lw.down_proj_scale.gpu_addr,
                                       s_moe_out_.gpu_addr},
                                      &p_dn, sizeof(p_dn), s_indirect_dn_.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                {
                    struct { uint32_t B, H, top_k; float eps; } p_cb{(uint32_t)B, H, K_top, c.rms_norm_eps};
                    dispatch_1d(pso_moe_comb_mb_bf16_,
                                {s_moe_out_.gpu_addr, lw.expert_output_norm_scale.gpu_addr,
                                 s_local_eid_.gpu_addr, s_topk_w_.gpu_addr, rt_dst_gpu},
                                &p_cb, sizeof(p_cb), (uint32_t)B, 1, 1, 256, 1, 1);
                }
            };

            auto encode_moe_fin_split = [&](int prev_lid, int row_off, int Bm) {
                const auto& plw = weights_.layers[prev_lid];
                uint64_t next_norm_gpu = (prev_lid + 1 < c.num_hidden_layers)
                                             ? weights_.layers[prev_lid + 1].attention_norm.gpu_addr
                                             : weights_.norm_weight.gpu_addr;
                int aslot = aux_slot_for(prev_lid);
                uint64_t boff = (uint64_t)row_off * H * 2ull;
                uint64_t aux_gpu = (aslot >= 0) ? (s_aux_buf_.gpu_addr + (uint64_t)row_off * 5ull * H * 2ull) : s_aux_buf_.gpu_addr;
                struct { uint32_t B, H; float eps; uint32_t save_aux; } p{
                    (uint32_t)Bm, H, c.rms_norm_eps, (aslot >= 0) ? (uint32_t)(aslot + 1) : 0u};
                dispatch_1d(pso_moe_fin_split_bf16_zc_r3_,
                            {send1_gpu + boff, recv1_gpu + boff, send0_gpu + boff, recv0_gpu + boff,
                             plw.shared_output_norm_scale.gpu_addr,
                             s_h_res_.gpu_addr + (uint64_t)row_off * H * 4ull,
                             plw.post_ffn_norm.gpu_addr,
                             plw.post_ffn_branch_coeff.gpu_addr, plw.post_ffn_res_coeff.gpu_addr,
                             next_norm_gpu,
                             s_x_bf16_.gpu_addr + boff, aux_gpu},
                            &p, sizeof(p), (uint32_t)Bm, 1, 1, 256, 1, 1);
            };

            auto encode_post_attn_sub = [&](int lid, int row_off, int Bm, uint64_t br_a, uint64_t br_b) {
                const auto& lw = weights_.layers[lid];
                struct { uint32_t B, H; float eps; uint32_t save_aux; } p{(uint32_t)Bm, H, c.rms_norm_eps, 0u};
                dispatch_1d(pso_post_res_next_zc_,
                            {br_a, br_b, s_h_res_.gpu_addr + (uint64_t)row_off * H * 4ull,
                             lw.post_attention_norm.gpu_addr,
                             lw.post_attn_branch_coeff.gpu_addr, lw.post_attn_res_coeff.gpu_addr,
                             lw.ffn_norm.gpu_addr,
                             s_x_bf16_.gpu_addr + (uint64_t)row_off * H * 2ull, s_aux_buf_.gpu_addr},
                            &p, sizeof(p), (uint32_t)Bm, 1, 1, 256, 1, 1);
            };

            // --- Layer 0 (Dense FFN): clean synchronous start -> produces s_x_bf16_[0..B] for L1 ---
            mm_cmd_set_bank(ctx_, 0);
            begin_cmd();
            mm_enc_begin(ctx_);
            {
                struct { uint32_t B, H; float eps; uint32_t pad; } p{(uint32_t)B, H, c.rms_norm_eps, 0};
                dispatch_1d(pso_first_norm_,
                            {s_h_res_.gpu_addr, weights_.layers[0].attention_norm.gpu_addr, s_x_bf16_.gpu_addr},
                            &p, sizeof(p), (uint32_t)B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            encode_attn_core(0, send0_gpu);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            if (ecfg_.profile) { double tn = now_s(); stats_.prof_attn_gpu_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

            if (rdma_zc_exchange_slot_off(rdma_, 0, 0, (size_t)B * H * 2u) != 0) std::abort();
            if (ecfg_.profile) { double tn = now_s(); stats_.prof_attn_rdma_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

            begin_cmd();
            mm_enc_begin(ctx_);
            {
                const auto& lw0 = weights_.layers[0];
                encode_post_attn_sub(0, 0, B, send0_gpu, recv0_gpu);
                mm_enc_barrier(ctx_);
                encode_bf16_matmul(s_x_bf16_.gpu_addr, lw0.dense_up.gpu_addr, s_dense_mid_.gpu_addr,
                                   B, (int)Id_loc, (int)H, /*relu2=*/true, true, false);
                mm_enc_barrier(ctx_);
                encode_bf16_matmul(s_dense_mid_.gpu_addr, lw0.dense_down.gpu_addr, send0_gpu,
                                   B, (int)H, (int)Id_loc, false, true, false);
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            if (ecfg_.profile) { double tn = now_s(); stats_.prof_moe_gpu_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

            if (rdma_zc_exchange_slot_off(rdma_, 0, 0, (size_t)B * H * 2u) != 0) std::abort();
            if (ecfg_.profile) { double tn = now_s(); stats_.prof_moe_rdma_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

            begin_cmd();
            mm_enc_begin(ctx_);
            {
                const auto& lw0 = weights_.layers[0];
                int aslot = aux_slot_for(0);
                struct { uint32_t B, H; float eps; uint32_t save_aux; } p{
                    (uint32_t)B, H, c.rms_norm_eps, (aslot >= 0) ? (uint32_t)(aslot + 1) : 0u};
                dispatch_1d(pso_post_res_next_zc_,
                            {send0_gpu, recv0_gpu, s_h_res_.gpu_addr,
                             lw0.post_ffn_norm.gpu_addr,
                             lw0.post_ffn_branch_coeff.gpu_addr, lw0.post_ffn_res_coeff.gpu_addr,
                             weights_.layers[1].attention_norm.gpu_addr, s_x_bf16_.gpu_addr, s_aux_buf_.gpu_addr},
                            &p, sizeof(p), (uint32_t)B, 1, 1, 256, 1, 1);
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            if (ecfg_.profile) { double tn = now_s(); stats_.prof_moe_gpu_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

            // --- Layers 1..63 (63 MoE layers): 5-Stage Asymmetric Overlapped Zero-Copy Pipeline ---
            // NOTE: Metal 4 MTL4CommandQueue does NOT implicitly serialize independent CBs!
            // Chain waitForEvent(g_prev) across Stage 1 -> 2 -> 3 -> 4 -> 5 so shared scratchpads
            // (s_qkv_, s_attn_out_, s_sh_mid_, s_x_bf16_) and causal KV are 100% hazard-free!
            const int last_lid = c.num_hidden_layers - 1;
            for (int lid = 1; lid <= last_lid; ++lid) {
                // Stage 1: [MoEFin(lid-1, H0)] + Attn(lid, H0) -> send0[0..bytes_h0)
                // CPU overlap: RDMA Routed_H1(lid-1) on send1[bytes_h0..bytes_h0+bytes_h1)
                uint64_t g_attn0 = mm_alloc_gpu_ticket(ctx_);
                begin_cmd();
                mm_enc_begin(ctx_);
                if (lid > 1) {
                    encode_moe_fin_split(lid - 1, 0, B1);
                    mm_enc_barrier(ctx_);
                }
                encode_attn_sub(lid, 0, B1, send0_gpu);
                mm_enc_end(ctx_);
                mm_cmd_submit_pipelined_ex(ctx_, 0, 0, g_attn0);

                if (lid > 1) {
                    if (rdma_zc_exchange_slot_off(rdma_, 1, bytes_h0, bytes_h1) != 0) std::abort();
                }

                // Stage 2: [MoEFin(lid-1, H1)] + Attn(lid, H1) -> send1[0..bytes_h1)
                // Waits on g_attn0 (causal KV + s_qkv_ reuse); CPU overlaps Attn_H0(lid) RDMA!
                uint64_t g_attn1 = mm_alloc_gpu_ticket(ctx_);
                begin_cmd();
                mm_enc_begin(ctx_);
                if (lid > 1) {
                    encode_moe_fin_split(lid - 1, B1, B2);
                    mm_enc_barrier(ctx_);
                }
                encode_attn_sub(lid, B1, B2, send1_gpu);
                mm_enc_end(ctx_);
                mm_cmd_submit_pipelined_ex(ctx_, g_attn0, 0, g_attn1);

                if (mm_wait_gpu_event(ctx_, g_attn0) != 0) std::abort();
                if (ecfg_.profile) { double tn = now_s(); stats_.prof_attn_gpu_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

                if (rdma_zc_exchange_slot_off(rdma_, 0, 0, bytes_h0) != 0) std::abort();

                // Stage 3: PostAttn(lid, H0) + Shared_FFN(lid, H0) -> send0[0..bytes_h0)
                // Waits on g_attn1 (so Stage 2 finishes reading send0[bytes_h0..] before Stage 4, and clean GPU order)
                uint64_t g_sh0 = mm_alloc_gpu_ticket(ctx_);
                begin_cmd();
                mm_enc_begin(ctx_);
                encode_post_attn_sub(lid, 0, B1, send0_gpu, recv0_gpu);
                mm_enc_barrier(ctx_);
                encode_shared_sub(lid, 0, B1, send0_gpu);
                mm_enc_end(ctx_);
                mm_cmd_submit_pipelined_ex(ctx_, g_attn1, 0, g_sh0);

                if (mm_wait_gpu_event(ctx_, g_attn1) != 0) std::abort();
                if (ecfg_.profile) { double tn = now_s(); stats_.prof_attn_gpu_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

                if (rdma_zc_exchange_slot_off(rdma_, 1, 0, bytes_h1) != 0) std::abort();

                // Stage 4: PostAttn(lid, H1) + Shared_FFN(lid, H1) -> send0[bytes_h0..bytes_h0+bytes_h1)
                // Waits on g_sh0 (s_sh_mid_ reuse!)
                uint64_t g_sh1 = mm_alloc_gpu_ticket(ctx_);
                begin_cmd();
                mm_enc_begin(ctx_);
                encode_post_attn_sub(lid, B1, B2, send1_gpu, recv1_gpu);
                mm_enc_barrier(ctx_);
                encode_shared_sub(lid, B1, B2, send0_gpu + bytes_h0);
                mm_enc_end(ctx_);
                mm_cmd_submit_pipelined_ex(ctx_, g_sh0, 0, g_sh1);

                // Stage 5: Full-Batch Routed MXFP4 MoE(lid, 0..B) -> send1[0..B*H*2) (1x weight reads!)
                // Waits on g_sh1 (s_x_bf16_[B1..B] ready + Pool A free!)
                uint64_t g_routed = mm_alloc_gpu_ticket(ctx_);
                begin_cmd();
                mm_enc_begin(ctx_);
                encode_routed_full(lid, send1_gpu);
                mm_enc_end(ctx_);
                mm_cmd_submit_pipelined_ex(ctx_, g_sh1, 0, g_routed);

                // CPU overlaps Shared_H0 behind Stage 4, then Shared_H1 behind Stage 5!
                if (mm_wait_gpu_event(ctx_, g_sh0) != 0) std::abort();
                if (rdma_zc_exchange_slot_off(rdma_, 0, 0, bytes_h0) != 0) std::abort();

                if (mm_wait_gpu_event(ctx_, g_sh1) != 0) std::abort();
                if (rdma_zc_exchange_slot_off(rdma_, 0, bytes_h0, bytes_h1) != 0) std::abort();

                if (mm_wait_gpu_event(ctx_, g_routed) != 0) std::abort();
                if (ecfg_.profile) { double tn = now_s(); stats_.prof_moe_gpu_ms += (tn - t_mark) * 1000.0; t_mark = tn; }
                record_moe_probe(lid);

                // ONLY exposed 32 MiB RDMA per layer (16.7% of 192 MiB total!)
                if (rdma_zc_exchange_slot_off(rdma_, 1, 0, bytes_h0) != 0) std::abort();
                if (ecfg_.profile) { double tn = now_s(); stats_.prof_moe_rdma_ms += (tn - t_mark) * 1000.0; t_mark = tn; }
            }

            // Epilogue: MoEFin(last, H0) || RDMA Routed_H1(last), then MoEFin(last, H1) + LM Head + TopK
            uint64_t g_ep0 = mm_alloc_gpu_ticket(ctx_);
            begin_cmd();
            mm_enc_begin(ctx_);
            encode_moe_fin_split(last_lid, 0, B1);
            mm_enc_end(ctx_);
            mm_cmd_submit_pipelined_ex(ctx_, 0, 0, g_ep0);

            if (rdma_zc_exchange_slot_off(rdma_, 1, bytes_h0, bytes_h1) != 0) std::abort();
            if (ecfg_.profile) { double tn = now_s(); stats_.prof_moe_rdma_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

            uint64_t g_ep1 = mm_alloc_gpu_ticket(ctx_);
            begin_cmd();
            mm_enc_begin(ctx_);
            encode_moe_fin_split(last_lid, B1, B2);
            mm_enc_barrier(ctx_);
            encode_lmhead_topk();
            mm_enc_end(ctx_);
            mm_cmd_submit_pipelined_ex(ctx_, g_ep0, 0, g_ep1);

            if (mm_wait_gpu_event(ctx_, g_ep1) != 0) std::abort();
            if (ecfg_.profile && logits_tail_count > 0) {
                stats_.prof_lmhead_ms += (now_s() - t_mark) * 1000.0;
            }
            return;
        }

        // =====================================================================
        // FAST PATH B (Wave 3): Zero-Copy 64.35 GB/s GPU-Fused Prefill RDMA
        // + Fallback for world_size == 1 or split_banks_
        // =====================================================================
        mm_cmd_set_bank(ctx_, 0);
        begin_cmd();
        use_layer_slabs(0);
        mm_enc_begin(ctx_);
        {
            struct { uint32_t B, H; float eps; uint32_t pad; } p{(uint32_t)B, H, c.rms_norm_eps, 0};
            dispatch_1d(pso_first_norm_,
                        {s_h_res_.gpu_addr, weights_.layers[0].attention_norm.gpu_addr, s_x_bf16_.gpu_addr},
                        &p, sizeof(p), (uint32_t)B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        for (int lid = 0; lid < c.num_hidden_layers; ++lid) {
            use_layer_slabs(lid);
            const auto& lw = weights_.layers[lid];

            // --- ATTENTION SUBLAYER ---
            const bool attn_zc = (world_size_ > 1 && (size_t)B * H * 2u <= rdma_slot_bytes(rdma_));
            uint64_t wo_dst_gpu = attn_zc ? mm_buf_gpu_addr(buf_rdma_send_) : s_branch_bf16_.gpu_addr;
            encode_attn_core(lid, wo_dst_gpu);

            uint64_t attn_reduced_gpu = wo_dst_gpu;
            bool attn_fused_zc = false;
            if (world_size_ > 1) {
                mm_enc_end(ctx_);
                double t_enc_done = ecfg_.profile ? now_s() : 0.0;
                MMCommitTiming tm{};
                mm_cmd_submit_and_wait(ctx_, ecfg_.profile ? &tm : nullptr);
                if (ecfg_.profile) {
                    double tn = now_s();
                    stats_.prof_attn_gpu_ms += (tn - t_mark) * 1000.0;
                    stats_.prof_attn_enc_ms += (t_enc_done - t_mark) * 1000.0;
                    stats_.prof_attn_sub_ms += (double)tm.submit_ns * 1e-6;
                    if (tm.gpu_end_ns > tm.gpu_start_ns) stats_.prof_attn_hw_ms += (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
                    t_mark = tn;
                }

                int rrc = 0;
                if (attn_zc) {
                    // 64.35 GB/s Zero-Copy 12 MiB-wave RDMA exchange (ZERO CPU memcpy, ZERO CPU NEON add!)
                    rrc = rdma_zc_exchange(rdma_, (size_t)B * H * 2u);
                    attn_fused_zc = true;
                } else {
                    rrc = rdma_allreduce_sum_bf16(rdma_, (const uint16_t*)s_branch_bf16_.cpu_ptr,
                                                  (uint16_t*)s_branch_bf16_.cpu_ptr, (size_t)B * H);
                    attn_reduced_gpu = s_branch_bf16_.gpu_addr;
                }
                if (rrc != 0) {
                    fprintf(stderr, "[engine] FATAL: rank %d attn RDMA failed at layer %d B=%d\n", rank_, lid, B);
                    std::abort();
                }
                if (ecfg_.profile) { double tn = now_s(); stats_.prof_attn_rdma_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

                begin_cmd();
                use_layer_slabs(lid);
                mm_enc_begin(ctx_);
            } else {
                mm_enc_barrier(ctx_);
            }

            // Fused post_attention_norm + gated_residual + ffn_norm -> s_x_bf16_
            {
                struct { uint32_t B, H; float eps; uint32_t save_aux; } p{(uint32_t)B, H, c.rms_norm_eps, 0u};
                if (attn_fused_zc) {
                    dispatch_1d(pso_post_res_next_zc_,
                                {mm_buf_gpu_addr(buf_rdma_send_), mm_buf_gpu_addr(buf_rdma_recv_),
                                 s_h_res_.gpu_addr, lw.post_attention_norm.gpu_addr,
                                 lw.post_attn_branch_coeff.gpu_addr, lw.post_attn_res_coeff.gpu_addr,
                                 lw.ffn_norm.gpu_addr, s_x_bf16_.gpu_addr, s_aux_buf_.gpu_addr},
                                &p, sizeof(p), (uint32_t)B, 1, 1, 256, 1, 1);
                } else {
                    dispatch_1d(pso_post_res_next_,
                                {attn_reduced_gpu, s_h_res_.gpu_addr,
                                 lw.post_attention_norm.gpu_addr,
                                 lw.post_attn_branch_coeff.gpu_addr, lw.post_attn_res_coeff.gpu_addr,
                                 lw.ffn_norm.gpu_addr, s_x_bf16_.gpu_addr, s_aux_buf_.gpu_addr},
                                &p, sizeof(p), (uint32_t)B, 1, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx_);
            }

            // --- FFN SUBLAYER ---
            uint64_t next_norm_gpu = (lid + 1 < c.num_hidden_layers)
                                         ? weights_.layers[lid + 1].attention_norm.gpu_addr
                                         : weights_.norm_weight.gpu_addr;
            int aux_slot = aux_slot_for(lid);
            uint64_t aux_dst_gpu = s_aux_buf_.gpu_addr;

            if (!c.is_moe_layer(lid)) {
                encode_bf16_matmul(s_x_bf16_.gpu_addr, lw.dense_up.gpu_addr, s_dense_mid_.gpu_addr,
                                   B, (int)Id_loc, (int)H, /*relu2=*/true, use_nax_dense, use_small_nax_dense);
                mm_enc_barrier(ctx_);

                const bool dn_zc = (world_size_ > 1 && (size_t)B * H * 2u <= rdma_slot_bytes(rdma_));
                uint64_t dn_dst_gpu = dn_zc ? mm_buf_gpu_addr(buf_rdma_send_) : s_branch_bf16_.gpu_addr;
                encode_bf16_matmul(s_dense_mid_.gpu_addr, lw.dense_down.gpu_addr, dn_dst_gpu,
                                   B, (int)H, (int)Id_loc, false, use_nax_dense, use_small_nax_dense);

                uint64_t ffn_reduced_gpu = dn_dst_gpu;
                bool ffn_fused_zc = false;
                if (world_size_ > 1) {
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);
                    if (dn_zc) {
                        if (rdma_zc_exchange(rdma_, (size_t)B * H * 2u) != 0) std::abort();
                        ffn_fused_zc = true;
                    } else {
                        if (rdma_allreduce_sum_bf16(rdma_, (const uint16_t*)s_branch_bf16_.cpu_ptr,
                                                    (uint16_t*)s_branch_bf16_.cpu_ptr, (size_t)B * H) != 0) std::abort();
                        ffn_reduced_gpu = s_branch_bf16_.gpu_addr;
                    }
                    begin_cmd();
                    use_layer_slabs(lid);
                    mm_enc_begin(ctx_);
                } else {
                    mm_enc_barrier(ctx_);
                }

                struct { uint32_t B, H; float eps; uint32_t save_aux; } p{
                    (uint32_t)B, H, c.rms_norm_eps, (aux_slot >= 0) ? (uint32_t)(aux_slot + 1) : 0u};
                if (ffn_fused_zc) {
                    dispatch_1d(pso_post_res_next_zc_,
                                {mm_buf_gpu_addr(buf_rdma_send_), mm_buf_gpu_addr(buf_rdma_recv_),
                                 s_h_res_.gpu_addr, lw.post_ffn_norm.gpu_addr,
                                 lw.post_ffn_branch_coeff.gpu_addr, lw.post_ffn_res_coeff.gpu_addr,
                                 next_norm_gpu, s_x_bf16_.gpu_addr, aux_dst_gpu},
                                &p, sizeof(p), (uint32_t)B, 1, 1, 256, 1, 1);
                } else {
                    dispatch_1d(pso_post_res_next_,
                                {ffn_reduced_gpu, s_h_res_.gpu_addr,
                                 lw.post_ffn_norm.gpu_addr,
                                 lw.post_ffn_branch_coeff.gpu_addr, lw.post_ffn_res_coeff.gpu_addr,
                                 next_norm_gpu, s_x_bf16_.gpu_addr, aux_dst_gpu},
                                &p, sizeof(p), (uint32_t)B, 1, 1, 256, 1, 1);
                }
                mm_enc_barrier(ctx_);
            } else {
                const bool use_bf16_moe_rdma = (B >= 64);
                size_t elem_bytes = use_bf16_moe_rdma ? 2u : 4u;
                size_t pair_bytes = (size_t)B * H * elem_bytes * 2u;
                bool use_zc_rdma = (world_size_ > 1 && pair_bytes <= rdma_slot_bytes(rdma_));
                uint64_t routed_dst_gpu = use_zc_rdma ? mm_buf_gpu_addr(buf_rdma_send_) : s_moe_pair_f32_.gpu_addr;
                uint64_t shared_dst_gpu = routed_dst_gpu + (uint64_t)B * H * elem_bytes;

                encode_moe_core(lid, routed_dst_gpu, shared_dst_gpu, use_bf16_moe_rdma);

                uint64_t routed_tot_gpu = routed_dst_gpu;
                uint64_t shared_tot_gpu = shared_dst_gpu;
                bool moe_fused_zc = false;
                if (world_size_ > 1) {
                    mm_enc_end(ctx_);
                    double t_enc_done = ecfg_.profile ? now_s() : 0.0;
                    MMCommitTiming tm{};
                    mm_cmd_submit_and_wait(ctx_, ecfg_.profile ? &tm : nullptr);
                    if (ecfg_.profile) {
                        double tn = now_s();
                        stats_.prof_moe_gpu_ms += (tn - t_mark) * 1000.0;
                        stats_.prof_moe_enc_ms += (t_enc_done - t_mark) * 1000.0;
                        stats_.prof_moe_sub_ms += (double)tm.submit_ns * 1e-6;
                        if (tm.gpu_end_ns > tm.gpu_start_ns) stats_.prof_moe_hw_ms += (double)(tm.gpu_end_ns - tm.gpu_start_ns) * 1e-6;
                        t_mark = tn;
                    }
                    record_moe_probe(lid);

                    int rrc = 0;
                    if (use_zc_rdma) {
                        // 64.35 GB/s Zero-Copy 12 MiB-wave RDMA exchange + GPU-fused sum inside finalize!
                        rrc = rdma_zc_exchange(rdma_, pair_bytes);
                        moe_fused_zc = true;
                    } else {
                        size_t pair_elems = (size_t)B * H * 2u;
                        if (use_bf16_moe_rdma) {
                            rrc = rdma_allreduce_sum_bf16(rdma_, (const uint16_t*)s_moe_pair_f32_.cpu_ptr,
                                                          (uint16_t*)s_moe_pair_f32_.cpu_ptr, pair_elems);
                            routed_tot_gpu = s_moe_pair_f32_.gpu_addr;
                            shared_tot_gpu = routed_tot_gpu + (uint64_t)B * H * 2ull;
                        } else {
                            rrc = rdma_allreduce_sum_f32(rdma_, (const float*)s_moe_pair_f32_.cpu_ptr,
                                                         (float*)s_moe_pair_f32_.cpu_ptr, pair_elems);
                            routed_tot_gpu = s_moe_pair_f32_.gpu_addr;
                            shared_tot_gpu = routed_tot_gpu + (uint64_t)B * H * 4ull;
                        }
                    }
                    if (rrc != 0) {
                        fprintf(stderr, "[engine] FATAL: rank %d moe RDMA failed at layer %d B=%d\n", rank_, lid, B);
                        std::abort();
                    }
                    if (ecfg_.profile) { double tn = now_s(); stats_.prof_moe_rdma_ms += (tn - t_mark) * 1000.0; t_mark = tn; }

                    mm_cmd_set_bank(ctx_, (split_banks_ && lid + 1 >= split_layer_) ? 1 : 0);
                    begin_cmd();
                    use_layer_slabs(lid);
                    if (lid + 1 == c.num_hidden_layers) mm_cmd_use_buf(ctx_, weights_.lm_head.buf);
                    mm_enc_begin(ctx_);
                } else {
                    mm_enc_barrier(ctx_);
                }

                {
                    struct { uint32_t B, H; float eps; uint32_t save_aux; } p{
                        (uint32_t)B, H, c.rms_norm_eps, (aux_slot >= 0) ? (uint32_t)(aux_slot + 1) : 0u};
                    if (moe_fused_zc) {
                        dispatch_1d(use_bf16_moe_rdma ? pso_moe_fin_bf16_zc_ : pso_moe_fin_f32_zc_,
                                    {mm_buf_gpu_addr(buf_rdma_send_), mm_buf_gpu_addr(buf_rdma_recv_),
                                     lw.shared_output_norm_scale.gpu_addr,
                                     s_h_res_.gpu_addr, lw.post_ffn_norm.gpu_addr,
                                     lw.post_ffn_branch_coeff.gpu_addr, lw.post_ffn_res_coeff.gpu_addr,
                                     next_norm_gpu, s_x_bf16_.gpu_addr, aux_dst_gpu},
                                    &p, sizeof(p), (uint32_t)B, 1, 1, 256, 1, 1);
                    } else {
                        dispatch_1d(use_bf16_moe_rdma ? pso_moe_fin_res_next_bf16_ : pso_moe_fin_res_next_,
                                    {routed_tot_gpu, shared_tot_gpu, lw.shared_output_norm_scale.gpu_addr,
                                     s_h_res_.gpu_addr, lw.post_ffn_norm.gpu_addr,
                                     lw.post_ffn_branch_coeff.gpu_addr, lw.post_ffn_res_coeff.gpu_addr,
                                     next_norm_gpu, s_x_bf16_.gpu_addr, aux_dst_gpu},
                                    &p, sizeof(p), (uint32_t)B, 1, 1, 256, 1, 1);
                    }
                    mm_enc_barrier(ctx_);
                }
            }
        }

        // 7. TP=2 Vocab-Sharded LM Head on the last `logits_tail_count` rows (or varlen tail rows!)
        if (logits_tail_count > 0) {
            mm_cmd_use_buf(ctx_, weights_.lm_head.buf);
            int M = logits_tail_count;
            uint64_t x_tail_gpu;
            if (varlen) {
                struct { uint32_t N_req, H; uint32_t tail_idx[16]; } pg{};
                pg.N_req = (uint32_t)varlen->num_reqs;
                pg.H = H;
                for (int r = 0; r < varlen->num_reqs && r < 16; ++r) pg.tail_idx[r] = varlen->tail_idx[r];
                dispatch_1d(pso_gather_rows_bf16_r3_,
                            {s_x_bf16_.gpu_addr, s_branch_bf16_.gpu_addr},
                            &pg, sizeof(pg), pg.N_req, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
                x_tail_gpu = s_branch_bf16_.gpu_addr;
                M = varlen->num_reqs;
            } else {
                int start_row = B - logits_tail_count;
                x_tail_gpu = s_x_bf16_.gpu_addr + (uint64_t)start_row * H * 2ull;
            }
            int Vl = weights_.v_local;
            encode_bf16_to_f32_matmul(x_tail_gpu, weights_.lm_head.gpu_addr, s_logits_local_.gpu_addr,
                                      M, Vl, (int)H, (M > 16), (M >= 9 && M <= 16));
            if (ecfg_.profile) {
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                double tn = now_s(); stats_.prof_lmhead_ms += (tn - t_mark) * 1000.0; t_mark = tn;
                begin_cmd();
                mm_enc_begin(ctx_);
            } else {
                mm_enc_barrier(ctx_);
            }

            struct { uint32_t M, V_local, vocab_offset, k_out; } p{
                (uint32_t)M, (uint32_t)Vl, (uint32_t)(rank_ * Vl), greedy_topk ? 1u : 64u};
            dispatch_1d(pso_topk_local_,
                        {s_logits_local_.gpu_addr, s_topk_local_.gpu_addr},
                        &p, sizeof(p), (uint32_t)M, 1, 1, 1024, 1, 1);
        }

        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        if (ecfg_.profile && logits_tail_count > 0) {
            stats_.prof_topk_ms += (now_s() - t_mark) * 1000.0;
        }
    }

    // Exact global TP=2 batched sampling from s_topk_local_ (per-row SampleParams & RNG!)
    std::vector<uint32_t> sample_from_logits_batch(int M, const SampleParams* params, std::mt19937_64** rngs) {
        std::vector<LocalTopKOutput> loc(M);
        std::memcpy(loc.data(), s_topk_local_.cpu_ptr, (size_t)M * sizeof(LocalTopKOutput));

        std::vector<LocalTopKOutput> peer(M);
        if (world_size_ > 1) {
            rdma_exchange(rdma_, loc.data(), peer.data(), (size_t)M * sizeof(LocalTopKOutput));
        }

        std::vector<uint32_t> out(M, 0);
        if (rank_ == 0 || world_size_ == 1) {
            for (int m = 0; m < M; ++m) {
                const SampleParams& sp = params[m];
                std::vector<TopKEntry> cands;
                cands.reserve(128);
                for (uint32_t i = 0; i < loc[m].count; ++i) cands.push_back(loc[m].entries[i]);
                if (world_size_ > 1) {
                    for (uint32_t i = 0; i < peer[m].count; ++i) cands.push_back(peer[m].entries[i]);
                }
                std::sort(cands.begin(), cands.end(), [](const TopKEntry& a, const TopKEntry& b) {
                    return (a.logit != b.logit) ? (a.logit > b.logit) : (a.token_id < b.token_id);
                });

                if (sp.temperature <= 0.0f) {
                    out[m] = cands[0].token_id;
                } else {
                    float gmax = cands[0].logit;
                    double inv_t = 1.0 / (double)sp.temperature;
                    double total_p = 0.0;
                    std::vector<double> probs(cands.size());
                    for (size_t i = 0; i < cands.size(); ++i) {
                        probs[i] = std::exp(((double)cands[i].logit - (double)gmax) * inv_t);
                        total_p += probs[i];
                    }
                    int limit = (sp.top_k > 0 && sp.top_k < (int)cands.size()) ? sp.top_k : (int)cands.size();
                    double sum_kept = 0.0;
                    int kept = 0;
                    for (int i = 0; i < limit; ++i) {
                        sum_kept += probs[i] / total_p;
                        kept = i + 1;
                        if (sp.top_p < 1.0f && sum_kept >= (double)sp.top_p) break;
                    }
                    double norm = 0.0;
                    for (int i = 0; i < kept; ++i) norm += probs[i];
                    std::uniform_real_distribution<double> dist(0.0, norm);
                    std::mt19937_64& rgen = (rngs && rngs[m]) ? *rngs[m] : rng_;
                    double r = dist(rgen);
                    double acc = 0.0;
                    uint32_t picked = cands[0].token_id;
                    for (int i = 0; i < kept; ++i) {
                        acc += probs[i];
                        if (r <= acc) { picked = cands[i].token_id; break; }
                    }
                    out[m] = picked;
                }
            }
        }
        if (world_size_ > 1) {
            rdma_broadcast(rdma_, out.data(), (size_t)M * sizeof(uint32_t), 0);
        }
        return out;
    }

    // Exact global TP=2 sampling from s_topk_local_ (single SampleParams for all M rows)
    std::vector<uint32_t> sample_from_logits(int M, const SampleParams& sp) {
        std::vector<SampleParams> pv((size_t)M, sp);
        std::vector<std::mt19937_64*> rv((size_t)M, &rng_);
        return sample_from_logits_batch(M, pv.data(), rv.data());
    }

    // Compact winning speculative tree path KV slots [pos_offset + win_idx[k]] -> [pos_offset + k]
    // across all layers + compact s_aux_buf_ rows in a single GPU submit (no-op if already contiguous!).
    void compact_tree_kv_and_aux(int pos_offset, const uint32_t* win_idx, int n_commit) {
        if (n_commit <= 1) return;
        bool need = false;
        for (int k = 0; k < n_commit; ++k) {
            if (win_idx[k] != (uint32_t)k) { need = true; break; }
        }
        if (!need) return;

        const auto& c = weights_.cfg;
        uint32_t mask_lo = 0, mask_hi = 0;
        for (int l = 0; l < c.num_hidden_layers; ++l) {
            if (c.is_local_layer(l)) {
                if (l < 32) mask_lo |= (1u << l);
                else mask_hi |= (1u << (l - 32));
            }
        }
        mm_cmd_set_bank(ctx_, split_banks_ ? 2 : 0);
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        {
            struct {
                uint32_t num_layers, HK, pos_offset, n_commit, swa_cap, global_cap, local_mask_lo, local_mask_hi;
                uint32_t win_idx[16];
            } pk{};
            pk.num_layers = (uint32_t)c.num_hidden_layers;
            pk.HK = (uint32_t)weights_.hk_local;
            pk.pos_offset = (uint32_t)pos_offset;
            pk.n_commit = (uint32_t)n_commit;
            pk.swa_cap = (uint32_t)ecfg_.swa_ring_cap;
            pk.global_cap = (uint32_t)global_pool_tokens_;
            pk.local_mask_lo = mask_lo;
            pk.local_mask_hi = mask_hi;
            for (int k = 0; k < n_commit && k < 16; ++k) pk.win_idx[k] = win_idx[k];
            dispatch_1d(pso_kv_compact_, {s_kv_ptrs_.gpu_addr}, &pk, sizeof(pk),
                        (uint32_t)c.num_hidden_layers, (uint32_t)weights_.hk_local, 1, 128, 1, 1);
        }
        if (num_global_layers_ > 0) {
            struct {
                uint32_t num_global_layers, HK, pos_offset, n_commit, page_tokens, page_shift, pad0, pad1;
                uint32_t win_idx[16];
            } pg{};
            pg.num_global_layers = (uint32_t)num_global_layers_;
            pg.HK = (uint32_t)weights_.hk_local;
            pg.pos_offset = (uint32_t)pos_offset;
            pg.n_commit = (uint32_t)n_commit;
            pg.page_tokens = (uint32_t)global_page_tokens_;
            pg.page_shift = (uint32_t)global_page_shift_;
            for (int k = 0; k < n_commit && k < 16; ++k) pg.win_idx[k] = win_idx[k];
            dispatch_1d(pso_kv_compact_global_paged_r3_, {s_global_page_table_.gpu_addr}, &pg, sizeof(pg),
                        (uint32_t)num_global_layers_, (uint32_t)weights_.hk_local, 1, 128, 1, 1);
        }
        if (ecfg_.capture_aux) {
            struct {
                uint32_t H, n_commit, p0, p1;
                uint32_t win_idx[16];
            } pa{};
            pa.H = (uint32_t)c.hidden_size;
            pa.n_commit = (uint32_t)n_commit;
            for (int k = 0; k < n_commit && k < 16; ++k) pa.win_idx[k] = win_idx[k];
            dispatch_1d(pso_aux_compact_, {s_aux_buf_.gpu_addr}, &pa, sizeof(pa),
                        (uint32_t)NUM_AUX_LAYERS, 1, 1, 256, 1, 1);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    // Read local logits [M, V_local] (for unit tests & KLD verification)
    const float* local_logits_ptr() const { return (const float*)s_logits_local_.cpu_ptr; }
    const LocalTopKOutput* topk_local_ptr() const { return (const LocalTopKOutput*)s_topk_local_.cpu_ptr; }
    uint64_t aux_concat_gpu() const { return s_aux_buf_.gpu_addr; }
    const std::vector<uint32_t>& cached_tokens(int slot = 0) const { return cached_tokens_slots_[slot]; }
    void truncate_prefix(int match, int slot = 0) {
        cached_tokens_slots_[slot].resize((size_t)match);
        trim_slot_pages(slot, match);
    }
    void append_cached_tokens(const uint32_t* toks, int n, int slot = 0) {
        auto& ct = cached_tokens_slots_[slot];
        for (int i = 0; i < n; ++i) ct.push_back(toks[i]);
    }
    void set_last_prefill_stats(double ms, int cached) {
        stats_.last_prefill_ms = ms;
        stats_.last_cached_tokens = cached;
    }
    int chunk_size() const { return ecfg_.chunk_size; }
    // Context-aware chunk size: keeps every bank burst strictly < 1.8s IOGPU idle-bank timer up to 64K!
    int effective_chunk_size(int pos) const {
        int c = ecfg_.chunk_size;
        if (!split_banks_) return c;
        if (pos >= 32768 && c > 1536) return 1536;
        if (pos >= 16384 && c > 2048) return 2048;
        return c;
    }
    int max_ctx() const { return ecfg_.max_ctx; }
    void seed_rng(uint64_t s) { rng_.seed(s); }
    void set_profile(bool v) { ecfg_.profile = v; }

    struct MoeProbeSample {
        uint32_t lid;
        uint32_t B;
        uint64_t mask_lo;
        uint64_t mask_hi;
    };
    void set_moe_probe(bool v) { moe_probe_on_ = v; moe_probe_samples_.clear(); }
    const std::vector<MoeProbeSample>& moe_probe_samples() const { return moe_probe_samples_; }

    // Unit-test helper: run one MoE layer's router (+ optional Move 2 balance) + MXFP4 experts + combine,
    // returning routed_local[B, H] FP32 and active unique local expert count (no RDMA required!).
    int run_moe_layer_local(int lid, int B, const uint16_t* x_bf16, std::vector<float>& routed_out) {
        const auto& c = weights_.cfg;
        const auto& lw = weights_.layers[lid];
        const uint32_t H = (uint32_t)c.hidden_size;
        const uint32_t E = (uint32_t)c.num_experts;
        const uint32_t Eh = (uint32_t)weights_.e_home;
        const uint32_t El = (uint32_t)weights_.e_local;
        const uint32_t K_top = (uint32_t)c.num_experts_per_tok;
        const uint32_t Im = (uint32_t)c.moe_intermediate_size;
        const bool use_bal = (weights_.ep_rep > 0 && world_size_ > 1 && B <= 64);
        const uint32_t El_eff = use_bal ? El : Eh;

        std::memcpy(s_x_bf16_.cpu_ptr, x_bf16, (size_t)B * H * 2);
        mm_cmd_set_bank(ctx_, (split_banks_ && lid >= split_layer_) ? 1 : 0);
        mm_cmd_begin(ctx_);
        use_layer_slabs(lid);
        mm_enc_begin(ctx_);

        struct { uint32_t M, N, K, flags; } pr{(uint32_t)B, E, H, 0};
        dispatch_1d(pso_router_sk_, {s_x_bf16_.gpu_addr, lw.gate_kernel.gpu_addr, s_router_logits_.gpu_addr},
                    &pr, sizeof(pr), E, (uint32_t)B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        struct { uint32_t B, E, top_k, expert_start, expert_end; float routed_scale; uint32_t use_balance, _pad; } pt{
            (uint32_t)B, E, K_top, (uint32_t)(rank_ * (int)Eh), (uint32_t)((rank_ + 1) * (int)Eh),
            c.moe_routed_scaling_factor, use_bal ? 1u : 0u, 0u};
        dispatch_1d(pso_router_topk_,
                    {s_router_logits_.gpu_addr, lw.router_bias.gpu_addr, s_local_eid_.gpu_addr, s_topk_w_.gpu_addr,
                     s_b1_eid_.gpu_addr, s_b1_w_.gpu_addr, s_b1_num_.gpu_addr},
                    &pt, sizeof(pt), (uint32_t)B, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        if (use_bal) {
            struct { uint32_t B, E, top_k, rank; } pbal{(uint32_t)B, E, K_top, (uint32_t)rank_};
            dispatch_1d(pso_router_balance_,
                        {s_local_eid_.gpu_addr, s_topk_w_.gpu_addr, lw.rep_map.gpu_addr,
                         s_b1_eid_.gpu_addr, s_b1_w_.gpu_addr, s_b1_num_.gpu_addr},
                        &pbal, sizeof(pbal), 1, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        if (B == 1) {
            struct { uint32_t B, N, K, top_k, n_local, pad; } p_up{1u, Im, H, K_top, El_eff, 0u};
            dispatch_1d(pso_moe_up_b1_,
                        {s_x_bf16_.gpu_addr, s_b1_eid_.gpu_addr, s_b1_num_.gpu_addr,
                         lw.up_proj.gpu_addr, lw.up_proj_scale.gpu_addr, s_moe_mid_.gpu_addr},
                        &p_up, sizeof(p_up), (Im + 3u) / 4u, K_top, 1, 64, 1, 1);
            mm_enc_barrier(ctx_);
            struct { uint32_t B, N, K, top_k, n_local, pad; } p_dn{1u, H, Im, K_top, El_eff, 0u};
            dispatch_1d(pso_moe_dn_b1_,
                        {s_moe_mid_.gpu_addr, s_b1_eid_.gpu_addr, s_b1_num_.gpu_addr,
                         lw.down_proj.gpu_addr, lw.down_proj_scale.gpu_addr, s_moe_out_.gpu_addr},
                        &p_dn, sizeof(p_dn), (H + 3u) / 4u, K_top, 1, 64, 1, 1);
            mm_enc_barrier(ctx_);
            struct { uint32_t B, H, top_k; float eps; } p_cb{1u, H, K_top, c.rms_norm_eps};
            dispatch_1d(pso_moe_comb_b1_,
                        {s_moe_out_.gpu_addr, lw.expert_output_norm_scale.gpu_addr,
                         s_b1_eid_.gpu_addr, s_b1_w_.gpu_addr, s_b1_num_.gpu_addr, s_moe_pair_f32_.gpu_addr},
                        &p_cb, sizeof(p_cb), 1, 1, 1, 256, 1, 1);
        } else {
            struct { uint32_t total_routes, n_local, up_gx, dn_gx; } pb{
                (uint32_t)B * K_top, El_eff, (Im + 3u) / 4u, (H + 3u) / 4u};
            dispatch_1d(pso_ep_buckets_,
                        {s_local_eid_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                         s_ep_work_tiles_.gpu_addr, s_indirect_up_.gpu_addr, s_indirect_dn_.gpu_addr},
                        &pb, sizeof(pb), 1, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
            struct { uint32_t B, N, K, top_k, n_local, pad; } p_up{(uint32_t)B, Im, H, K_top, El_eff, 0u};
            dispatch_indirect(pso_moe_ver_up_,
                              {s_x_bf16_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                               s_ep_work_tiles_.gpu_addr, lw.up_proj.gpu_addr, lw.up_proj_scale.gpu_addr, s_moe_mid_.gpu_addr},
                              &p_up, sizeof(p_up), s_indirect_up_.gpu_addr, 64, 1, 1);
            mm_enc_barrier(ctx_);
            struct { uint32_t B, N, K, top_k, n_local, pad; } p_dn{(uint32_t)B, H, Im, K_top, El_eff, 0u};
            dispatch_indirect(pso_moe_ver_dn_,
                              {s_moe_mid_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                               s_ep_work_tiles_.gpu_addr, lw.down_proj.gpu_addr, lw.down_proj_scale.gpu_addr, s_moe_out_.gpu_addr},
                              &p_dn, sizeof(p_dn), s_indirect_dn_.gpu_addr, 64, 1, 1);
            mm_enc_barrier(ctx_);
            struct { uint32_t B, H, top_k; float eps; } p_cb{(uint32_t)B, H, K_top, c.rms_norm_eps};
            dispatch_1d(pso_moe_comb_mb_,
                        {s_moe_out_.gpu_addr, lw.expert_output_norm_scale.gpu_addr,
                         s_local_eid_.gpu_addr, s_topk_w_.gpu_addr, s_moe_pair_f32_.gpu_addr},
                        &p_cb, sizeof(p_cb), (uint32_t)B, 1, 1, 256, 1, 1);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        routed_out.resize((size_t)B * H);
        std::memcpy(routed_out.data(), s_moe_pair_f32_.cpu_ptr, (size_t)B * H * sizeof(float));
        std::vector<uint8_t> seen(El_eff, 0);
        const uint32_t* eids = (const uint32_t*)s_local_eid_.cpu_ptr;
        int uniq = 0;
        for (int r = 0; r < B * (int)K_top; ++r) {
            if (eids[r] < El_eff && !seen[eids[r]]) { seen[eids[r]] = 1; uniq++; }
        }
        return uniq;
    }

    // Public GPU helpers shared with DSparkDrafter (zero duplicated pipelines/buffers)
    MMPipeline* pso_first_touch() const { return pso_first_touch_; }
    MMPipeline* pso_flash_dec_red() const { return pso_flash_dec_red_; }
    MMPipeline* pso_topk_local() const { return pso_topk_local_; }
    MMBuffer* buf_rdma_send() const { return buf_rdma_send_; }
    MMBuffer* buf_rdma_recv() const { return buf_rdma_recv_; }
    MMBuffer* buf_rdma_send1() const { return buf_rdma_send1_; }
    MMBuffer* buf_rdma_recv1() const { return buf_rdma_recv1_; }
    void begin_cmd_pub() { begin_cmd(); }
    uint64_t s_part_out_gpu() const { return s_part_out_.gpu_addr; }
    uint64_t s_part_ml_gpu() const { return s_part_ml_.gpu_addr; }
    uint64_t s_topk_local_gpu() const { return s_topk_local_.gpu_addr; }
    void dispatch_1d_pub(MMPipeline* pso, std::initializer_list<uint64_t> bufs,
                         const void* params, size_t psize,
                         uint32_t gx, uint32_t gy, uint32_t gz,
                         uint32_t tx, uint32_t ty, uint32_t tz) {
        dispatch_1d(pso, bufs, params, psize, gx, gy, gz, tx, ty, tz);
    }
    void encode_bf16_matmul_pub(uint64_t A, uint64_t B_w, uint64_t C,
                                int M, int N, int K, bool relu2,
                                bool use_nax, bool use_small_nax) {
        encode_bf16_matmul(A, B_w, C, M, N, K, relu2, use_nax, use_small_nax);
    }
    void encode_bf16_to_f32_matmul_pub(uint64_t A, uint64_t B_w, uint64_t C,
                                       int M, int N, int K,
                                       bool use_nax, bool use_small_nax) {
        encode_bf16_to_f32_matmul(A, B_w, C, M, N, K, use_nax, use_small_nax);
    }

    // Move 37A: Non-blocking Bank-0 Resident Rank-1 GPU Keepalive + Layer-0 SLC Pre-Warm!
    // Prevents SSH Background-session AGX GPU DVFS downclock on Rank 1 during Rank 0 local drafting,
    // and sweeps down to Layer 0 so Layer 0 wqkv lands HOT in M5 Ultra SLC right before target verify!
    void warm_gpu_async(int n_warm) {
        if (n_warm <= 0 || split_banks_) return;
        int lim = std::min(n_warm, weights_.cfg.num_hidden_layers);
        const uint32_t H = (uint32_t)weights_.cfg.hidden_size;
        const uint32_t qkv_dim = (uint32_t)((weights_.hq_local + 2 * weights_.hk_local) * weights_.cfg.head_dim);
        mm_cmd_set_bank(ctx_, 0);
        begin_cmd();
        mm_enc_begin(ctx_);
        for (int l = lim - 1; l >= 0; --l) {
            encode_bf16_matmul(s_x_bf16_.gpu_addr, weights_.layers[l].wqkv.gpu_addr, s_qkv_.gpu_addr,
                               8, (int)qkv_dim, (int)H, false, false, false);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_pipelined(ctx_, 0, 0);
    }

    // 100% bit-exact TP=2 vocab-sharded FP32 embedding gather (-4.0 GiB/Mac wired RAM!)
    void gather_embeddings_f32(const uint32_t* token_ids, int B, float* dst_f32) {
        const size_t H = (size_t)weights_.cfg.hidden_size;
        const uint32_t v0 = (uint32_t)(rank_ * weights_.v_local);
        const uint32_t v1 = v0 + (uint32_t)weights_.v_local;
        const float* emb = (const float*)weights_.tok_embeddings.cpu_ptr;
        for (int b = 0; b < B; ++b) {
            uint32_t tid = token_ids[b];
            float* out_row = dst_f32 + (size_t)b * H;
            if (tid >= v0 && tid < v1) {
                std::memcpy(out_row, emb + (size_t)(tid - v0) * H, H * sizeof(float));
            } else {
                std::memset(out_row, 0, H * sizeof(float));
            }
        }
        if (world_size_ > 1) {
            if (rdma_allreduce_sum_f32(rdma_, dst_f32, dst_f32, (size_t)B * H) != 0) {
                fprintf(stderr, "[engine] FATAL: rank %d embed RDMA failed (B=%d)\n", rank_, B);
                std::abort();
            }
        }
    }

private:
    inline void begin_cmd() {
        mm_cmd_begin(ctx_);
        at_idx_ = (at_idx_ + 1) & 7;
        at_ = at_ring_[at_idx_];
    }

    static double now_s() {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
    }

    void dispatch_1d(MMPipeline* pso, std::initializer_list<uint64_t> bufs,
                     const void* params, size_t psize,
                     uint32_t gx, uint32_t gy, uint32_t gz,
                     uint32_t tx, uint32_t ty, uint32_t tz) {
        mm_enc_set_pipeline(ctx_, pso);
        uint32_t idx = 0;
        for (uint64_t addr : bufs) {
            mm_argtable_set_addr(at_, idx++, addr);
        }
        if (params && psize > 0) {
            uint64_t p_addr = mm_push_constants(ctx_, params, psize);
            mm_argtable_set_addr(at_, idx++, p_addr);
        }
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, gx, gy, gz, tx, ty, tz);
    }

    void dispatch_indirect(MMPipeline* pso, std::initializer_list<uint64_t> bufs,
                           const void* params, size_t psize,
                           uint64_t indirect_gpu_addr,
                           uint32_t tx, uint32_t ty, uint32_t tz) {
        mm_enc_set_pipeline(ctx_, pso);
        uint32_t idx = 0;
        for (uint64_t addr : bufs) {
            mm_argtable_set_addr(at_, idx++, addr);
        }
        if (params && psize > 0) {
            uint64_t p_addr = mm_push_constants(ctx_, params, psize);
            mm_argtable_set_addr(at_, idx++, p_addr);
        }
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg_indirect(ctx_, indirect_gpu_addr, tx, ty, tz);
    }

    void encode_bf16_matmul(uint64_t A, uint64_t B_w, uint64_t C,
                            int M, int N, int K, bool relu2,
                            bool use_nax, bool use_small_nax) {
        uint32_t flags = relu2 ? 1u : 0u;
        if (M == 1) {
            struct { uint32_t M, N, K, flags; } p{1u, (uint32_t)N, (uint32_t)K, flags};
            dispatch_1d(pso_gemv_bf16_b1_, {A, B_w, C}, &p, sizeof(p),
                        ((uint32_t)N + 7u) / 8u, 1, 1, 64, 1, 1);
        } else if (M == 4) {
            struct { uint32_t M, N, K, flags; } p{4u, (uint32_t)N, (uint32_t)K, flags};
            dispatch_1d(pso_gemv_bf16_m4_2r_, {A, B_w, C}, &p, sizeof(p),
                        ((uint32_t)N + 3u) / 4u, 1, 1, 64, 1, 1);
        } else if (M == 8) {
            struct { uint32_t M, N, K, flags; } p{8u, (uint32_t)N, (uint32_t)K, flags};
            dispatch_1d(pso_gemv_bf16_m8_2r_, {A, B_w, C}, &p, sizeof(p),
                        ((uint32_t)N + 3u) / 4u, 1, 1, 64, 1, 1);
        } else if (use_nax) {
            if (M >= 64 && N >= 128 && (K & 31) == 0) {
                struct { int32_t M, N, K; uint32_t flags; } p{M, N, K, 1u | (relu2 ? 2u : 0u)};
                dispatch_1d(pso_gemm_swiz_64x128_, {A, B_w, C}, &p, sizeof(p),
                            ((uint32_t)M + 63u) / 64u, ((uint32_t)N + 127u) / 128u, 1, 128, 1, 1);
            } else {
                struct { int32_t M, N, K; uint32_t flags; } p{M, N, K, flags};
                dispatch_1d(pso_gemm_nax_, {A, B_w, C}, &p, sizeof(p),
                            ((uint32_t)N + 63u) / 64u, ((uint32_t)M + 63u) / 64u, 1, 128, 1, 1);
            }
        } else if (use_small_nax) {
            struct { int32_t M, N, K; uint32_t flags; } p{M, N, K, flags};
            if (M <= 32 && N <= 16384 && K >= 128 && (K & 3) == 0) {
                if (sk4_bn32_enabled_) {
                    dispatch_1d(pso_gemm_16x32_sk4_, {A, B_w, s_sk4_part_.gpu_addr}, &p, sizeof(p),
                                ((uint32_t)N + 31u) / 32u, ((uint32_t)M + 15u) / 16u, 4, 64, 1, 1);
                } else {
                    dispatch_1d(pso_gemm_16x64_sk4_, {A, B_w, s_sk4_part_.gpu_addr}, &p, sizeof(p),
                                ((uint32_t)N + 63u) / 64u, ((uint32_t)M + 15u) / 16u, 4, 128, 1, 1);
                }
                mm_enc_barrier(ctx_);
                uint32_t tot = (uint32_t)M * (uint32_t)N;
                dispatch_1d(pso_reduce_sk4_bf16_, {s_sk4_part_.gpu_addr, C}, &p, sizeof(p),
                            (tot + 1023u) / 1024u, 1, 1, 256, 1, 1);
            } else {
                dispatch_1d(pso_gemm_16x32_, {A, B_w, C}, &p, sizeof(p),
                            ((uint32_t)N + 31u) / 32u, ((uint32_t)M + 15u) / 16u, 1, 64, 1, 1);
            }
        } else {
            struct { uint32_t M, N, K, flags; } p{(uint32_t)M, (uint32_t)N, (uint32_t)K, flags};
            dispatch_1d(pso_gemv_bf16_mb_, {A, B_w, C}, &p, sizeof(p),
                        ((uint32_t)N + 3u) / 4u, ((uint32_t)M + 15u) / 16u, 1, 128, 1, 1);
        }
    }

    void encode_bf16_to_f32_matmul(uint64_t A, uint64_t B_w, uint64_t C,
                                   int M, int N, int K,
                                   bool use_nax, bool use_small_nax) {
        if (M == 1) {
            struct { uint32_t M, N, K, flags; } p{1u, (uint32_t)N, (uint32_t)K, 0u};
            dispatch_1d(pso_gemv_bf16_f32_b1_, {A, B_w, C}, &p, sizeof(p),
                        ((uint32_t)N + 7u) / 8u, 1, 1, 64, 1, 1);
        } else if (M == 4) {
            struct { uint32_t M, N, K, flags; } p{4u, (uint32_t)N, (uint32_t)K, 0u};
            dispatch_1d(pso_gemv_bf16_f32_m4_2r_, {A, B_w, C}, &p, sizeof(p),
                        ((uint32_t)N + 3u) / 4u, 1, 1, 64, 1, 1);
        } else if (M == 8) {
            struct { uint32_t M, N, K, flags; } p{8u, (uint32_t)N, (uint32_t)K, 0u};
            dispatch_1d(pso_gemv_bf16_f32_m8_2r_, {A, B_w, C}, &p, sizeof(p),
                        ((uint32_t)N + 3u) / 4u, 1, 1, 64, 1, 1);
        } else if (use_nax) {
            if (M >= 64 && N >= 128 && (K & 31) == 0) {
                struct { int32_t M, N, K; uint32_t flags; } p{M, N, K, 0u};
                dispatch_1d(pso_gemm_swiz_64x128_, {A, B_w, C}, &p, sizeof(p),
                            ((uint32_t)M + 63u) / 64u, ((uint32_t)N + 127u) / 128u, 1, 128, 1, 1);
            } else {
                struct { int32_t M, N, K; uint32_t flags; } p{M, N, K, 0u};
                dispatch_1d(pso_gemm_f32_nax_, {A, B_w, C}, &p, sizeof(p),
                            ((uint32_t)N + 63u) / 64u, ((uint32_t)M + 63u) / 64u, 1, 128, 1, 1);
            }
        } else if (use_small_nax) {
            struct { int32_t M, N, K; uint32_t flags; } p{M, N, K, 0u};
            if (M <= 32 && N <= 16384 && K >= 128 && (K & 3) == 0) {
                if (sk4_bn32_enabled_) {
                    dispatch_1d(pso_gemm_16x32_sk4_, {A, B_w, s_sk4_part_.gpu_addr}, &p, sizeof(p),
                                ((uint32_t)N + 31u) / 32u, ((uint32_t)M + 15u) / 16u, 4, 64, 1, 1);
                } else {
                    dispatch_1d(pso_gemm_16x64_sk4_, {A, B_w, s_sk4_part_.gpu_addr}, &p, sizeof(p),
                                ((uint32_t)N + 63u) / 64u, ((uint32_t)M + 15u) / 16u, 4, 128, 1, 1);
                }
                mm_enc_barrier(ctx_);
                uint32_t tot = (uint32_t)M * (uint32_t)N;
                dispatch_1d(pso_reduce_sk4_f32_, {s_sk4_part_.gpu_addr, C}, &p, sizeof(p),
                            (tot + 1023u) / 1024u, 1, 1, 256, 1, 1);
            } else {
                dispatch_1d(pso_gemm_f32_16x64_, {A, B_w, C}, &p, sizeof(p),
                            ((uint32_t)N + 63u) / 64u, ((uint32_t)M + 15u) / 16u, 1, 128, 1, 1);
            }
        } else {
            struct { uint32_t M, N, K, flags; } p{(uint32_t)M, (uint32_t)N, (uint32_t)K, 0u};
            dispatch_1d(pso_gemv_bf16_f32_mb_, {A, B_w, C}, &p, sizeof(p),
                        ((uint32_t)N + 3u) / 4u, ((uint32_t)M + 15u) / 16u, 1, 128, 1, 1);
        }
    }

    // ------------------------------------------------------------------------
    // Cross-Layer Causal Double-Buffered Prefill (Lever 3b)
    // Splits chunk B into 2 causal micro-batches mb0=[0..B0), mb1=[B0..B) and
    // overlaps 100% of Attn + MoE BF16 RDMA AllReduces behind opposite-mb GPU
    // compute via mm_cmd_submit_async + mm_cmd_wait_ticket!
    // Zero extra scratch memory; 100% causal KV exactness!
    // ------------------------------------------------------------------------
    void forward_prefill_pipelined(const uint32_t* token_ids, int B, int pos_offset, int logits_tail_count) {
        const auto& c = weights_.cfg;
        const uint32_t H = (uint32_t)c.hidden_size;
        const uint32_t D = (uint32_t)c.head_dim;
        const uint32_t HQ = (uint32_t)weights_.hq_local;
        const uint32_t HK = (uint32_t)weights_.hk_local;
        const uint32_t E = (uint32_t)c.num_experts;
        const uint32_t Eh = (uint32_t)weights_.e_home;
        const uint32_t El = (uint32_t)weights_.e_local;
        const uint32_t K_top = (uint32_t)c.num_experts_per_tok;
        const uint32_t Im = (uint32_t)c.moe_intermediate_size;
        const uint32_t Is_loc = (uint32_t)(c.shared_intermediate_size / world_size_);
        const uint32_t Id_loc = (uint32_t)(c.first_dense_intermediate_size / world_size_);
        const uint32_t qkv_dim = (HQ + 2u * HK) * D;

        std::memcpy(s_tok_ids_.cpu_ptr, token_ids, (size_t)B * sizeof(uint32_t));
        gather_embeddings_f32(token_ids, B, (float*)s_h_res_.cpu_ptr);
        stats_.prof_attn_gpu_ms = stats_.prof_attn_hw_ms = stats_.prof_attn_sub_ms = stats_.prof_attn_enc_ms = stats_.prof_attn_rdma_ms = 0.0;
        stats_.prof_moe_gpu_ms = stats_.prof_moe_hw_ms = stats_.prof_moe_sub_ms = stats_.prof_moe_enc_ms = stats_.prof_moe_rdma_ms = 0.0;
        stats_.prof_lmhead_ms = stats_.prof_topk_ms = 0.0;

        int mb_len[2];
        mb_len[0] = (B / 2) & ~15;
        if (mb_len[0] < 64) mb_len[0] = B / 2;
        mb_len[1] = B - mb_len[0];
        int mb_off[2] = {0, mb_len[0]};

        // Per-micro-batch disjoint GPU/CPU slices inside existing scratchpad
        uint64_t tok_gpu[2], h_res_gpu[2], x_gpu[2], attn_b_gpu[2], moe_rt_gpu[2], moe_sh_gpu[2];
        uint16_t* attn_b_cpu[2];
        uint16_t* moe_pair_cpu[2];
        for (int m = 0; m < 2; ++m) {
            uint64_t off = (uint64_t)mb_off[m];
            tok_gpu[m]      = s_tok_ids_.gpu_addr      + off * 4ull;
            h_res_gpu[m]    = s_h_res_.gpu_addr        + off * H * 4ull;
            x_gpu[m]        = s_x_bf16_.gpu_addr       + off * H * 2ull;
            attn_b_gpu[m]   = s_branch_bf16_.gpu_addr  + off * H * 2ull;
            attn_b_cpu[m]   = (uint16_t*)s_branch_bf16_.cpu_ptr + off * H;
            // BF16 stacked pair: [routed (Bm*H bf16), shared (Bm*H bf16)] = Bm*H*4 bytes
            moe_rt_gpu[m]   = s_moe_pair_f32_.gpu_addr + off * H * 4ull;
            moe_sh_gpu[m]   = moe_rt_gpu[m]            + (uint64_t)mb_len[m] * H * 2ull;
            moe_pair_cpu[m] = (uint16_t*)((uint8_t*)s_moe_pair_f32_.cpu_ptr + off * H * 4ull);
        }

        auto aux_slot_for = [&](int lid) -> int {
            if (!ecfg_.capture_aux) return -1;
            for (int ai = 0; ai < NUM_AUX_LAYERS; ++ai) {
                if (AUX_LAYER_IDS[ai] == lid) return ai;
            }
            return -1;
        };
        auto aux_gpu_for = [&](int slot, int m) -> uint64_t {
            if (slot < 0) return s_aux_buf_.gpu_addr;
            return s_aux_buf_.gpu_addr + (uint64_t)mb_off[m] * 5ull * H * 2ull;
        };

        auto encode_attn = [&](int lid, int m) {
            const auto& lw = weights_.layers[lid];
            const bool is_local = c.is_local_layer(lid);
            const uint32_t kv_cap = is_local ? (uint32_t)ecfg_.swa_ring_cap : (uint32_t)ecfg_.max_ctx;
            const int Bm = mb_len[m];
            const int pos_m = pos_offset + mb_off[m];

            encode_bf16_matmul(x_gpu[m], lw.wqkv.gpu_addr, s_qkv_.gpu_addr,
                               Bm, (int)qkv_dim, (int)H, false, true, false);
            mm_enc_barrier(ctx_);
            {
                struct {
                    uint32_t B, HQ, HK, pos_offset, kv_cap, is_local;
                    float rope_theta, eps;
                    uint32_t is_tree, pad_t;
                    uint32_t tree_pos[16];
                } p{};
                p.B = (uint32_t)Bm; p.HQ = HQ; p.HK = HK;
                p.pos_offset = (uint32_t)pos_m; p.kv_cap = kv_cap;
                p.is_local = is_local ? 1u : 0u;
                p.rope_theta = c.rope_theta; p.eps = c.rms_norm_eps;
                dispatch_1d(pso_qk_rope_kv_,
                            {s_qkv_.gpu_addr, lw.q_norm.gpu_addr, lw.k_norm.gpu_addr,
                             s_q_.gpu_addr, k_caches_[lid].gpu_addr, v_caches_[lid].gpu_addr},
                            &p, sizeof(p), HQ + HK, (uint32_t)Bm, 1, 32, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                float attn_scale = (1.0f / std::sqrt((float)D)) * (is_local ? 1.0f : c.global_attention_scale);
                struct { uint32_t B, HQ, HK, pos_offset, kv_cap, window_size, is_local; float scale; } p{
                    (uint32_t)Bm, HQ, HK, (uint32_t)pos_m, kv_cap,
                    (uint32_t)c.local_attention_window, is_local ? 1u : 0u, attn_scale};
                dispatch_1d(pso_flash_prefill_,
                            {s_q_.gpu_addr, k_caches_[lid].gpu_addr, v_caches_[lid].gpu_addr, s_attn_out_.gpu_addr},
                            &p, sizeof(p), ((uint32_t)Bm + 31u) / 32u, HQ, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            encode_bf16_matmul(s_attn_out_.gpu_addr, lw.wo.gpu_addr, attn_b_gpu[m],
                               Bm, (int)H, (int)(HQ * D), false, true, false);
        };

        auto encode_post_attn = [&](int lid, int m) {
            const auto& lw = weights_.layers[lid];
            struct { uint32_t B, H; float eps; uint32_t save_aux; } p{(uint32_t)mb_len[m], H, c.rms_norm_eps, 0u};
            dispatch_1d(pso_post_res_next_,
                        {attn_b_gpu[m], h_res_gpu[m], lw.post_attention_norm.gpu_addr,
                         lw.post_attn_branch_coeff.gpu_addr, lw.post_attn_res_coeff.gpu_addr,
                         lw.ffn_norm.gpu_addr, x_gpu[m], s_aux_buf_.gpu_addr},
                        &p, sizeof(p), (uint32_t)mb_len[m], 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        };

        auto encode_ffn = [&](int lid, int m) {
            const auto& lw = weights_.layers[lid];
            const int Bm = mb_len[m];
            if (!c.is_moe_layer(lid)) {
                encode_bf16_matmul(x_gpu[m], lw.dense_up.gpu_addr, s_dense_mid_.gpu_addr,
                                   Bm, (int)Id_loc, (int)H, true, true, false);
                mm_enc_barrier(ctx_);
                encode_bf16_matmul(s_dense_mid_.gpu_addr, lw.dense_down.gpu_addr, attn_b_gpu[m],
                                   Bm, (int)H, (int)Id_loc, false, true, false);
            } else {
                const bool use_nax_m = (Bm >= ecfg_.moe_prefill_min);
                encode_bf16_to_f32_matmul(x_gpu[m], lw.gate_kernel.gpu_addr, s_router_logits_.gpu_addr,
                                          Bm, (int)E, (int)H, true, false);
                mm_enc_barrier(ctx_);
                {
                    struct { uint32_t B, E, top_k, expert_start, expert_end; float routed_scale; uint32_t use_balance, _pad_rb; } p{
                        (uint32_t)Bm, E, K_top, (uint32_t)(rank_ * (int)Eh), (uint32_t)((rank_ + 1) * (int)Eh),
                        c.moe_routed_scaling_factor, 0u, 0u};
                    dispatch_1d(pso_router_topk_,
                                {s_router_logits_.gpu_addr, lw.router_bias.gpu_addr,
                                 s_local_eid_.gpu_addr, s_topk_w_.gpu_addr,
                                 s_b1_eid_.gpu_addr, s_b1_w_.gpu_addr, s_b1_num_.gpu_addr},
                                &p, sizeof(p), (uint32_t)Bm, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                {
                    uint32_t up_gx = use_nax_m ? ((Im + 63u) / 64u) : ((Im + 3u) / 4u);
                    uint32_t dn_gx = use_nax_m ? ((H + 63u) / 64u) : ((H + 3u) / 4u);
                    struct { uint32_t total_routes, n_local, up_gx, dn_gx; } pb{
                        (uint32_t)Bm * K_top, Eh, up_gx, dn_gx};
                    dispatch_1d(pso_ep_buckets_,
                                {s_local_eid_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                                 s_ep_work_tiles_.gpu_addr, s_indirect_up_.gpu_addr, s_indirect_dn_.gpu_addr},
                                &pb, sizeof(pb), 1, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                if (use_nax_m) {
                    struct { uint32_t B, N, K, top_k, n_local, flags; } p_up{(uint32_t)Bm, Im, H, K_top, Eh, 1u};
                    dispatch_indirect(pso_moe_prefill_nax_,
                                      {x_gpu[m], s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                                       s_ep_work_tiles_.gpu_addr, lw.up_proj.gpu_addr, lw.up_proj_scale.gpu_addr,
                                       s_moe_mid_.gpu_addr},
                                      &p_up, sizeof(p_up), s_indirect_up_.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                    struct { uint32_t B, N, K, top_k, n_local, flags; } p_dn{(uint32_t)Bm, H, Im, K_top, Eh, 0u};
                    dispatch_indirect(pso_moe_prefill_nax_,
                                      {s_moe_mid_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                                       s_ep_work_tiles_.gpu_addr, lw.down_proj.gpu_addr, lw.down_proj_scale.gpu_addr,
                                       s_moe_out_.gpu_addr},
                                      &p_dn, sizeof(p_dn), s_indirect_dn_.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                } else {
                    struct { uint32_t B, N, K, top_k, n_local, pad; } p_up{(uint32_t)Bm, Im, H, K_top, Eh, 0u};
                    dispatch_indirect(pso_moe_ver_up_,
                                      {x_gpu[m], s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                                       s_ep_work_tiles_.gpu_addr, lw.up_proj.gpu_addr, lw.up_proj_scale.gpu_addr,
                                       s_moe_mid_.gpu_addr},
                                      &p_up, sizeof(p_up), s_indirect_up_.gpu_addr, 64, 1, 1);
                    mm_enc_barrier(ctx_);
                    struct { uint32_t B, N, K, top_k, n_local, pad; } p_dn{(uint32_t)Bm, H, Im, K_top, Eh, 0u};
                    dispatch_indirect(pso_moe_ver_dn_,
                                      {s_moe_mid_.gpu_addr, s_ep_offsets_.gpu_addr, s_ep_sorted_.gpu_addr,
                                       s_ep_work_tiles_.gpu_addr, lw.down_proj.gpu_addr, lw.down_proj_scale.gpu_addr,
                                       s_moe_out_.gpu_addr},
                                      &p_dn, sizeof(p_dn), s_indirect_dn_.gpu_addr, 64, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                {
                    struct { uint32_t B, H, top_k; float eps; } p_cb{(uint32_t)Bm, H, K_top, c.rms_norm_eps};
                    dispatch_1d(pso_moe_comb_mb_bf16_,
                                {s_moe_out_.gpu_addr, lw.expert_output_norm_scale.gpu_addr,
                                 s_local_eid_.gpu_addr, s_topk_w_.gpu_addr, moe_rt_gpu[m]},
                                &p_cb, sizeof(p_cb), (uint32_t)Bm, 1, 1, 256, 1, 1);
                }
                encode_bf16_matmul(x_gpu[m], lw.shared_up.gpu_addr, s_sh_mid_.gpu_addr,
                                   Bm, (int)Is_loc, (int)H, true, true, false);
                mm_enc_barrier(ctx_);
                encode_bf16_matmul(s_sh_mid_.gpu_addr, lw.shared_down.gpu_addr, moe_sh_gpu[m],
                                   Bm, (int)H, (int)Is_loc, false, true, false);
            }
        };

        auto encode_post_ffn = [&](int prev_lid, int m) {
            const auto& plw = weights_.layers[prev_lid];
            uint64_t next_norm_gpu = (prev_lid + 1 < c.num_hidden_layers)
                                         ? weights_.layers[prev_lid + 1].attention_norm.gpu_addr
                                         : weights_.norm_weight.gpu_addr;
            int aslot = aux_slot_for(prev_lid);
            struct { uint32_t B, H; float eps; uint32_t save_aux; } p{
                (uint32_t)mb_len[m], H, c.rms_norm_eps, (aslot >= 0) ? (uint32_t)(aslot + 1) : 0u};
            if (!c.is_moe_layer(prev_lid)) {
                dispatch_1d(pso_post_res_next_,
                            {attn_b_gpu[m], h_res_gpu[m], plw.post_ffn_norm.gpu_addr,
                             plw.post_ffn_branch_coeff.gpu_addr, plw.post_ffn_res_coeff.gpu_addr,
                             next_norm_gpu, x_gpu[m], aux_gpu_for(aslot, m)},
                            &p, sizeof(p), (uint32_t)mb_len[m], 1, 1, 256, 1, 1);
            } else {
                dispatch_1d(pso_moe_fin_res_next_bf16_,
                            {moe_rt_gpu[m], moe_sh_gpu[m], plw.shared_output_norm_scale.gpu_addr,
                             h_res_gpu[m], plw.post_ffn_norm.gpu_addr,
                             plw.post_ffn_branch_coeff.gpu_addr, plw.post_ffn_res_coeff.gpu_addr,
                             next_norm_gpu, x_gpu[m], aux_gpu_for(aslot, m)},
                            &p, sizeof(p), (uint32_t)mb_len[m], 1, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx_);
        };

        auto do_rdma_bf16 = [&](uint16_t* ptr, size_t elems, double& prof_acc, const char* tag, int lid) {
            if (world_size_ <= 1) return;
            double tr0 = ecfg_.profile ? now_s() : 0.0;
            if (rdma_allreduce_sum_bf16(rdma_, ptr, ptr, elems) != 0) {
                fprintf(stderr, "[engine] FATAL: rank %d pipelined %s RDMA failed at layer %d\n", rank_, tag, lid);
                std::abort();
            }
            if (ecfg_.profile) {
                prof_acc += (now_s() - tr0) * 1000.0;
            }
        };

        auto wait_gpu = [&](uint64_t tk, double& prof_wait) {
            if (tk == 0) return;
            double tw0 = ecfg_.profile ? now_s() : 0.0;
            if (mm_cmd_wait_ticket(ctx_, tk) != 0) std::abort();
            if (ecfg_.profile) {
                prof_wait += (now_s() - tw0) * 1000.0;
            }
        };

        uint64_t tk = 0;
        for (int lid = 0; lid < c.num_hidden_layers; ++lid) {
            // Seg A: [Embed or PostFFN(l-1)] + Attn(mb0, l)  ||  Overlap: RDMA[FFN(mb1, l-1)]
            wait_gpu(tk, stats_.prof_moe_gpu_ms);
            mm_cmd_set_bank(ctx_, (split_banks_ && lid >= split_layer_) ? 1 : 0);
            mm_cmd_begin(ctx_);
            if (lid == 0) mm_cmd_use_buf(ctx_, weights_.tok_embeddings.buf);
            else use_layer_slabs(lid - 1);
            use_layer_slabs(lid);
            mm_enc_begin(ctx_);
            if (lid == 0) {
                struct { uint32_t B, H; float eps; uint32_t pad; } pe{(uint32_t)mb_len[0], H, c.rms_norm_eps, 0};
                dispatch_1d(pso_first_norm_,
                            {h_res_gpu[0], weights_.layers[0].attention_norm.gpu_addr, x_gpu[0]},
                            &pe, sizeof(pe), (uint32_t)mb_len[0], 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            } else {
                encode_post_ffn(lid - 1, 0);
            }
            encode_attn(lid, 0);
            mm_enc_end(ctx_);
            tk = mm_cmd_submit_async(ctx_);
            if (lid > 0) {
                if (!c.is_moe_layer(lid - 1))
                    do_rdma_bf16(attn_b_cpu[1], (size_t)mb_len[1] * H, stats_.prof_moe_rdma_ms, "dense1", lid - 1);
                else
                    do_rdma_bf16(moe_pair_cpu[1], (size_t)mb_len[1] * H * 2u, stats_.prof_moe_rdma_ms, "moe1", lid - 1);
            }

            // Seg B: [Embed or PostFFN(l-1)] + Attn(mb1, l)  ||  Overlap: RDMA[Attn(mb0, l)]
            wait_gpu(tk, stats_.prof_attn_gpu_ms);
            mm_cmd_begin(ctx_);
            if (lid == 0) mm_cmd_use_buf(ctx_, weights_.tok_embeddings.buf);
            else use_layer_slabs(lid - 1);
            use_layer_slabs(lid);
            mm_enc_begin(ctx_);
            if (lid == 0) {
                struct { uint32_t B, H; float eps; uint32_t pad; } pe{(uint32_t)mb_len[1], H, c.rms_norm_eps, 0};
                dispatch_1d(pso_first_norm_,
                            {h_res_gpu[1], weights_.layers[0].attention_norm.gpu_addr, x_gpu[1]},
                            &pe, sizeof(pe), (uint32_t)mb_len[1], 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            } else {
                encode_post_ffn(lid - 1, 1);
            }
            encode_attn(lid, 1);
            mm_enc_end(ctx_);
            tk = mm_cmd_submit_async(ctx_);
            do_rdma_bf16(attn_b_cpu[0], (size_t)mb_len[0] * H, stats_.prof_attn_rdma_ms, "attn0", lid);

            // Seg C: PostAttn(mb0, l) + FFN(mb0, l)  ||  Overlap: RDMA[Attn(mb1, l)]
            wait_gpu(tk, stats_.prof_attn_gpu_ms);
            mm_cmd_begin(ctx_);
            use_layer_slabs(lid);
            mm_enc_begin(ctx_);
            encode_post_attn(lid, 0);
            encode_ffn(lid, 0);
            mm_enc_end(ctx_);
            tk = mm_cmd_submit_async(ctx_);
            do_rdma_bf16(attn_b_cpu[1], (size_t)mb_len[1] * H, stats_.prof_attn_rdma_ms, "attn1", lid);

            // Seg D: PostAttn(mb1, l) + FFN(mb1, l)  ||  Overlap: RDMA[FFN(mb0, l)]
            wait_gpu(tk, stats_.prof_moe_gpu_ms);
            mm_cmd_begin(ctx_);
            use_layer_slabs(lid);
            mm_enc_begin(ctx_);
            encode_post_attn(lid, 1);
            encode_ffn(lid, 1);
            mm_enc_end(ctx_);
            tk = mm_cmd_submit_async(ctx_);
            if (!c.is_moe_layer(lid))
                do_rdma_bf16(attn_b_cpu[0], (size_t)mb_len[0] * H, stats_.prof_moe_rdma_ms, "dense0", lid);
            else
                do_rdma_bf16(moe_pair_cpu[0], (size_t)mb_len[0] * H * 2u, stats_.prof_moe_rdma_ms, "moe0", lid);
        }

        // Epilogue 1: PostFFN(mb0, last)  ||  Overlap: RDMA[FFN(mb1, last)]
        int last_lid = c.num_hidden_layers - 1;
        wait_gpu(tk, stats_.prof_moe_gpu_ms);
        mm_cmd_begin(ctx_);
        use_layer_slabs(last_lid);
        mm_enc_begin(ctx_);
        encode_post_ffn(last_lid, 0);
        mm_enc_end(ctx_);
        tk = mm_cmd_submit_async(ctx_);
        if (!c.is_moe_layer(last_lid))
            do_rdma_bf16(attn_b_cpu[1], (size_t)mb_len[1] * H, stats_.prof_moe_rdma_ms, "dense1", last_lid);
        else
            do_rdma_bf16(moe_pair_cpu[1], (size_t)mb_len[1] * H * 2u, stats_.prof_moe_rdma_ms, "moe1", last_lid);
        wait_gpu(tk, stats_.prof_moe_gpu_ms);

        // Epilogue 2: PostFFN(mb1, last) + LM Head + TopK
        double t_lm = ecfg_.profile ? now_s() : 0.0;
        mm_cmd_begin(ctx_);
        use_layer_slabs(last_lid);
        if (logits_tail_count > 0) mm_cmd_use_buf(ctx_, weights_.lm_head.buf);
        mm_enc_begin(ctx_);
        encode_post_ffn(last_lid, 1);
        if (logits_tail_count > 0) {
            int start_row = B - logits_tail_count;
            uint64_t x_tail_gpu = s_x_bf16_.gpu_addr + (uint64_t)start_row * H * 2ull;
            int M = logits_tail_count;
            int Vl = weights_.v_local;
            encode_bf16_to_f32_matmul(x_tail_gpu, weights_.lm_head.gpu_addr, s_logits_local_.gpu_addr,
                                      M, Vl, (int)H, (M >= 16), (M >= 9 && M < 16));
            mm_enc_barrier(ctx_);
            struct { uint32_t M, V_local, vocab_offset, k_out; } p{
                (uint32_t)M, (uint32_t)Vl, (uint32_t)(rank_ * Vl), 64u};
            dispatch_1d(pso_topk_local_,
                        {s_logits_local_.gpu_addr, s_topk_local_.gpu_addr},
                        &p, sizeof(p), (uint32_t)M, 1, 1, 1024, 1, 1);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        if (ecfg_.profile && logits_tail_count > 0) {
            stats_.prof_lmhead_ms = (now_s() - t_lm) * 1000.0;
        }
    }

    void build_layer_slab_index() {
        int L = weights_.cfg.num_hidden_layers;
        layer_slabs_.assign((size_t)L, {});
        for (int lid = 0; lid < L; ++lid) {
            auto& v = layer_slabs_[lid];
            auto add = [&](MMBuffer* b) {
                if (!b) return;
                if (std::find(v.begin(), v.end(), b) == v.end()) v.push_back(b);
            };
            const auto& lw = weights_.layers[lid];
            add(lw.attention_norm.buf);
            add(lw.post_attention_norm.buf);
            add(lw.post_attn_branch_coeff.buf);
            add(lw.post_attn_res_coeff.buf);
            add(lw.ffn_norm.buf);
            add(lw.post_ffn_norm.buf);
            add(lw.post_ffn_branch_coeff.buf);
            add(lw.post_ffn_res_coeff.buf);
            add(lw.q_norm.buf);
            add(lw.k_norm.buf);
            add(lw.wqkv.buf);
            add(lw.wo.buf);
            add(lw.dense_up.buf);
            add(lw.dense_down.buf);
            add(lw.gate_kernel.buf);
            add(lw.router_bias.buf);
            add(lw.rep_map.buf);
            add(lw.up_proj.buf);
            add(lw.up_proj_scale.buf);
            add(lw.down_proj.buf);
            add(lw.down_proj_scale.buf);
            add(lw.expert_output_norm_scale.buf);
            add(lw.shared_up.buf);
            add(lw.shared_down.buf);
            add(lw.shared_output_norm_scale.buf);
            // PostFFN also reads next layer's attention_norm (or final norm_weight)
            if (lid + 1 < L) add(weights_.layers[lid + 1].attention_norm.buf);
            else add(weights_.norm_weight.buf);
        }

        // Bank 0 (tok_emb + L0..split-1) and Bank 1 (Lsplit-1 PostFFN + Lsplit..L-1 + norm + lm_head)
        // are already strictly isolated at slab allocation time (ZERO shared slabs between bank 0 & bank 1!).
        // Only attach lm_head to bank 2 for DSpark (tok_embeddings is CPU-gathered via TP=2 RDMA -> -8 GiB off Bank 2!)
        split_layer_ = (split_banks_ && L >= 8) ? (L / 2) : L;
        if (split_banks_) {
            mm_buf_attach_bank(ctx_, weights_.lm_head.buf, 2);
        }
        mm_residency_commit(ctx_);
    }

    inline void use_layer_slabs(int lid) {
        for (MMBuffer* b : layer_slabs_[lid]) {
            mm_cmd_use_buf(ctx_, b);
        }
    }

    bool alloc_new_global_pages(int count) {
        if (count <= 0 || num_global_layers_ <= 0) return true;
        if ((int)phys_pages_.size() + count > max_pool_pages_) return false;
        std::vector<MMBuffer*> new_bufs;
        new_bufs.reserve((size_t)count);
        for (int i = 0; i < count; ++i) {
            MMBuffer* b = mm_buf_alloc(ctx_, global_page_bytes_);
            if (!b) {
                fprintf(stderr, "[engine] FATAL: mm_buf_alloc(%.1f MiB) failed for Global KV page %zu/%d\n",
                        (double)global_page_bytes_ / (1024.0 * 1024.0), phys_pages_.size(), max_pool_pages_);
                for (MMBuffer* nb : new_bufs) mm_buf_free(ctx_, nb);
                return false;
            }
            new_bufs.push_back(b);
        }
        mm_residency_commit(ctx_);

        // UltraFusion dual-die GPU first-touch on every newly allocated 512 MiB Global KV page!
        if (pso_first_touch_) {
            MMArgTable* ft_at = mm_argtable_create(ctx_, 4);
            struct FirstTouchParams {
                uint64_t num_u64;
                uint32_t num_pages;
                uint32_t num_tgs;
            };
            uint64_t num_u64 = global_page_bytes_ / 8ull;
            uint32_t num_vm_pages = (uint32_t)((global_page_bytes_ + 16383ull) / 16384ull);
            uint32_t num_tgs = (num_vm_pages + 255u) / 256u;
            FirstTouchParams ftp{num_u64, num_vm_pages, num_tgs};
            mm_cmd_set_bank(ctx_, 0);
            for (MMBuffer* b : new_bufs) {
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
                mm_enc_set_pipeline(ctx_, pso_first_touch_);
                uint64_t p_addr = mm_push_constants(ctx_, &ftp, sizeof(ftp));
                mm_argtable_set_addr(ft_at, 0, mm_buf_gpu_addr(b));
                mm_argtable_set_addr(ft_at, 1, p_addr);
                mm_enc_set_argtable(ctx_, ft_at);
                mm_enc_dispatch_tg(ctx_, num_tgs, 1, 1, 256, 1, 1);
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
            }
            mm_argtable_destroy(ft_at);
        }

        int base_id = (int)phys_pages_.size();
        for (int i = 0; i < count; ++i) {
            phys_pages_.push_back(PhysKvPage{new_bufs[i], mm_buf_gpu_addr(new_bufs[i])});
        }
        for (int i = count - 1; i >= 0; --i) {
            free_page_ids_.push_back(base_id + i);
        }
        return true;
    }

    void alloc_kv_and_scratch() {
        const auto& c = weights_.cfg;
        size_t Bmax = (size_t)ecfg_.chunk_size;
        size_t Bgpu = Bmax;
        size_t H = (size_t)c.hidden_size;
        size_t D = (size_t)c.head_dim;
        size_t HQ = (size_t)weights_.hq_local;
        size_t HK = (size_t)weights_.hk_local;
        size_t E = (size_t)c.num_experts;
        size_t El = (size_t)weights_.e_local;
        size_t K_top = (size_t)c.num_experts_per_tok;
        size_t Im = (size_t)c.moe_intermediate_size;
        size_t Is_loc = (size_t)(c.shared_intermediate_size / world_size_);
        size_t Id_loc = (size_t)(c.first_dense_intermediate_size / world_size_);

        size_t n_slots = (size_t)std::max(1, std::min(16, ecfg_.num_slots));

        // Build global layer index map + configure Lazy 16K-Paged Global KV Pool!
        global_layer_idx_.assign((size_t)c.num_hidden_layers, -1);
        num_global_layers_ = 0;
        for (int lid = 0; lid < c.num_hidden_layers; ++lid) {
            if (!c.is_local_layer(lid)) {
                global_layer_idx_[lid] = num_global_layers_++;
            }
        }
        int ptok = 64, psh = 6;
        if (ecfg_.max_ctx >= 16384) {
            ptok = 16384; psh = 14;
        } else {
            while (ptok * MAX_GLOBAL_PAGES_PER_SLOT < ecfg_.max_ctx && ptok < 16384) {
                ptok <<= 1; psh += 1;
            }
        }
        global_page_tokens_ = ptok;
        global_page_shift_  = psh;
        global_sub_ctx_     = ptok;
        int max_ctx_pages = (ecfg_.max_ctx + ptok - 1) / ptok;
        if (max_ctx_pages > MAX_GLOBAL_PAGES_PER_SLOT) {
            max_ctx_pages = MAX_GLOBAL_PAGES_PER_SLOT;
            ecfg_.max_ctx = max_ctx_pages * ptok;
        }
        max_pool_pages_ = std::max(max_ctx_pages, (int)n_slots);
        if (const char* mp = std::getenv("ERGO_MAX_KV_PAGES")) {
            int v = std::atoi(mp);
            if (v >= 1) max_pool_pages_ = std::min(128, std::max(max_ctx_pages, v));
        }
        global_pool_tokens_ = max_pool_pages_ * ptok;
        global_page_bytes_  = (size_t)num_global_layers_ * 2ull * HK * (size_t)ptok * D * 2ull;

        // Allocate fixed local SWA-512 ring KV caches ONLY (global layers use lazy 512 MiB paged buffers!)
        k_caches_.assign((size_t)c.num_hidden_layers, Slice{});
        v_caches_.assign((size_t)c.num_hidden_layers, Slice{});
        for (int lid = 0; lid < c.num_hidden_layers; ++lid) {
            if (c.is_local_layer(lid)) {
                size_t kv_bytes = n_slots * HK * (size_t)ecfg_.swa_ring_cap * D * 2;
                k_caches_[lid] = kv_arena_->alloc(kv_bytes);
                v_caches_[lid] = kv_arena_->alloc(kv_bytes);
            }
        }
        s_global_page_table_ = kv_arena_->alloc(16ull * (size_t)MAX_GLOBAL_PAGES_PER_SLOT * sizeof(uint64_t));

        // Persistent per-token scratch (full Bmax) + Zero-RSS Pool A/B Aliasing for disjoint Attn/FFN lifetimes!
        auto sub_slice = [](const Slice& base, size_t off, size_t sz) -> Slice {
            return Slice{
                base.buf, base.offset + off, sz,
                static_cast<uint8_t*>(base.cpu_ptr) + off,
                base.gpu_addr + off
            };
        };
        auto al4k = [](size_t n) -> size_t { return (n + 4095ull) & ~4095ull; };

        s_tok_ids_       = kv_arena_->alloc(Bmax * sizeof(uint32_t));
        s_h_res_         = kv_arena_->alloc(Bmax * H * 4);
        s_x_bf16_        = kv_arena_->alloc(Bmax * H * 2);
        s_branch_bf16_   = kv_arena_->alloc(Bmax * H * 2);

        // Pool A: aliases [s_qkv_, s_q_, s_attn_out_] (Attention) with s_moe_out_ (MoE)!
        size_t qkv_sz  = al4k(Bgpu * (HQ + 2 * HK) * D * 2);
        size_t q_sz    = al4k(Bgpu * HQ * D * 2);
        size_t attn_sz = al4k(Bgpu * HQ * D * 2);
        size_t mout_sz = al4k(Bgpu * K_top * H * 2);
        Slice pool_a     = kv_arena_->alloc(std::max(mout_sz, qkv_sz + q_sz + attn_sz));
        s_qkv_           = sub_slice(pool_a, 0, qkv_sz);
        s_q_             = sub_slice(pool_a, qkv_sz, q_sz);
        s_attn_out_      = sub_slice(pool_a, qkv_sz + q_sz, attn_sz);
        s_moe_out_       = sub_slice(pool_a, 0, mout_sz);

        // Pool B: aliases s_dense_mid_ (L0 Dense) with s_moe_mid_ (MoE L1..63)!
        size_t dmid_sz = al4k(Bgpu * Id_loc * 2);
        size_t mmid_sz = al4k(Bgpu * K_top * Im * 2);
        Slice pool_b     = kv_arena_->alloc(std::max(mmid_sz, dmid_sz));
        s_dense_mid_     = sub_slice(pool_b, 0, dmid_sz);
        s_moe_mid_       = sub_slice(pool_b, 0, mmid_sz);

        s_sh_mid_        = kv_arena_->alloc(Bgpu * Is_loc * 2);
        s_router_logits_ = kv_arena_->alloc(Bgpu * E * 4);
        s_local_eid_     = kv_arena_->alloc(Bgpu * K_top * 4);
        s_topk_w_        = kv_arena_->alloc(Bgpu * K_top * 4);
        s_b1_eid_        = kv_arena_->alloc(K_top * 4);
        s_b1_w_          = kv_arena_->alloc(K_top * 4);
        s_b1_num_        = kv_arena_->alloc(16);
        s_ep_offsets_    = kv_arena_->alloc((El * 2 + 4) * 4);
        s_ep_sorted_     = kv_arena_->alloc(Bgpu * K_top * 4);
        size_t max_tiles = El + (Bgpu * K_top + 63) / 64 + 16;
        s_ep_work_tiles_ = kv_arena_->alloc(max_tiles * 8);
        s_indirect_up_   = kv_arena_->alloc(16);
        s_indirect_dn_   = kv_arena_->alloc(16);
        size_t moe_pair_rows = (world_size_ > 1 && ecfg_.pipe_prefill_min > ecfg_.chunk_size &&
                                Bmax * H * 4u <= RDMA_SLOT_BYTES)
                                   ? std::max((size_t)ecfg_.max_decode_batch, (size_t)64)
                                   : Bmax;
        s_moe_pair_f32_  = kv_arena_->alloc(moe_pair_rows * H * 4 * 2);
        s_part_out_      = kv_arena_->alloc((size_t)ecfg_.max_decode_batch * HQ * (size_t)MAX_DEC_SPLITS * D * 4);
        s_part_ml_       = kv_arena_->alloc((size_t)ecfg_.max_decode_batch * HQ * (size_t)MAX_DEC_SPLITS * 2 * 4);
        // Logits buffer: up to max_decode_batch rows (or Bmax for KLD if <= chunk_size)
        size_t max_logits_rows = std::max((size_t)ecfg_.max_decode_batch, (size_t)64);
        s_logits_local_  = kv_arena_->alloc(max_logits_rows * (size_t)weights_.v_local * 4);
        s_topk_local_    = kv_arena_->alloc(max_logits_rows * sizeof(LocalTopKOutput));
        s_aux_buf_       = kv_arena_->alloc((ecfg_.capture_aux ? (size_t)NUM_AUX_LAYERS : 1ull) * Bmax * H * 2);
        s_kv_ptrs_       = kv_arena_->alloc((size_t)c.num_hidden_layers * 2ull * sizeof(uint64_t));
        s_sk4_part_      = kv_arena_->alloc(4ull * 32ull * 16384ull * 4ull); // 8 MiB split-K=4 NAX partial buffer (M<=32)
        s_varlen_slot_   = kv_arena_->alloc(Bmax * sizeof(uint32_t));
        s_varlen_pos_    = kv_arena_->alloc(Bmax * sizeof(uint32_t));
    }

    struct PhysKvPage {
        MMBuffer* buf = nullptr;
        uint64_t gpu_addr = 0;
    };

    EngineConfig ecfg_;
    int rank_ = 0;
    int world_size_ = 1;
    RdmaContext* rdma_ = nullptr;
    MMContext* ctx_ = nullptr;
    MMArgTable* at_ = nullptr;
    MMArgTable* at_ring_[8] = {nullptr};
    int at_idx_ = 0;
    MMBuffer* buf_rdma_send_ = nullptr;
    MMBuffer* buf_rdma_recv_ = nullptr;
    MMBuffer* buf_rdma_send1_ = nullptr;
    MMBuffer* buf_rdma_recv1_ = nullptr;
    bool rdma_stream_enabled_ = true;
    bool pipe_cb_enabled_ = true;
    bool sk4_bn32_enabled_ = false;
    bool prefill_ep_bal_enabled_ = true;
    bool db_prefill_enabled_ = true;
    bool r3_seg128_enabled_ = false;
    bool r3_dec_enabled_ = true;
    int global_sub_ctx_ = 16384;
    int global_pool_tokens_ = 1048576;
    int global_page_tokens_ = 16384;
    int global_page_shift_ = 14;
    int num_global_layers_ = 0;
    int max_pool_pages_ = 64;
    int used_pool_pages_ = 0;
    size_t global_page_bytes_ = 0;
    std::vector<int> global_layer_idx_;
    std::vector<PhysKvPage> phys_pages_;
    std::vector<int> free_page_ids_;
    std::vector<std::vector<int>> slot_pages_;

    MetalArena* weight_arena_ = nullptr;
    MetalArena* kv_arena_ = nullptr;
    ModelWeights weights_;
    std::vector<std::vector<MMBuffer*>> layer_slabs_;
    bool split_banks_ = false;
    int split_layer_ = 32;
    EngineStats stats_;
    std::vector<std::vector<uint32_t>> cached_tokens_slots_;
    std::mt19937_64 rng_{42};
    bool moe_probe_on_ = false;
    std::vector<MoeProbeSample> moe_probe_samples_;

    std::vector<Slice> k_caches_, v_caches_;
    Slice s_global_page_table_;
    Slice s_tok_ids_, s_h_res_, s_x_bf16_, s_qkv_, s_q_, s_attn_out_, s_branch_bf16_;
    Slice s_dense_mid_, s_sh_mid_, s_router_logits_, s_local_eid_, s_topk_w_;
    Slice s_b1_eid_, s_b1_w_, s_b1_num_, s_ep_offsets_, s_ep_sorted_, s_ep_work_tiles_, s_indirect_up_, s_indirect_dn_;
    Slice s_moe_mid_, s_moe_out_, s_moe_pair_f32_, s_part_out_, s_part_ml_;
    Slice s_logits_local_, s_topk_local_, s_aux_buf_, s_kv_ptrs_, s_sk4_part_;
    Slice s_varlen_slot_, s_varlen_pos_;

    MMPipeline* pso_first_touch_ = nullptr;
    MMPipeline* pso_embed_first_norm_ = nullptr;
    MMPipeline* pso_first_norm_ = nullptr;
    MMPipeline* pso_post_res_next_ = nullptr;
    MMPipeline* pso_moe_fin_res_next_ = nullptr;
    MMPipeline* pso_moe_fin_res_next_bf16_ = nullptr;
    MMPipeline* pso_qk_rope_kv_ = nullptr;
    MMPipeline* pso_flash_dec_sk_ = nullptr;
    MMPipeline* pso_flash_dec_gqa8_sk_ = nullptr;
    MMPipeline* pso_flash_dec_red_ = nullptr;
    MMPipeline* pso_gemv_bf16_b1_ = nullptr;
    MMPipeline* pso_gemv_bf16_f32_b1_ = nullptr;
    MMPipeline* pso_gemv_bf16_mb_ = nullptr;
    MMPipeline* pso_gemv_bf16_f32_mb_ = nullptr;
    MMPipeline* pso_gemv_bf16_m8_2r_ = nullptr;
    MMPipeline* pso_gemv_bf16_f32_m8_2r_ = nullptr;
    MMPipeline* pso_router_sk_ = nullptr;
    MMPipeline* pso_router_topk_ = nullptr;
    MMPipeline* pso_router_balance_ = nullptr;
    MMPipeline* pso_ep_buckets_ = nullptr;
    MMPipeline* pso_moe_up_b1_ = nullptr;
    MMPipeline* pso_moe_dn_b1_ = nullptr;
    MMPipeline* pso_moe_comb_b1_ = nullptr;
    MMPipeline* pso_moe_ver_up_ = nullptr;
    MMPipeline* pso_moe_ver_dn_ = nullptr;
    MMPipeline* pso_moe_comb_mb_ = nullptr;
    MMPipeline* pso_moe_comb_mb_bf16_ = nullptr;
    MMPipeline* pso_topk_local_ = nullptr;
    MMPipeline* pso_gemm_nax_ = nullptr;
    MMPipeline* pso_gemm_f32_nax_ = nullptr;
    MMPipeline* pso_gemm_16x32_ = nullptr;
    MMPipeline* pso_gemm_f32_16x32_ = nullptr;
    MMPipeline* pso_gemm_16x64_sk4_ = nullptr;
    MMPipeline* pso_reduce_sk4_bf16_ = nullptr;
    MMPipeline* pso_reduce_sk4_f32_ = nullptr;
    MMPipeline* pso_gemm_f32_16x64_ = nullptr;
    MMPipeline* pso_flash_prefill_ = nullptr;
    MMPipeline* pso_moe_prefill_nax_ = nullptr;
    MMPipeline* pso_kv_compact_ = nullptr;
    MMPipeline* pso_aux_compact_ = nullptr;
    MMPipeline* pso_ep_buckets_128_ = nullptr;
    MMPipeline* pso_moe_up_seg128_ = nullptr;
    MMPipeline* pso_moe_dn_seg128_ = nullptr;
    MMPipeline* pso_flash_prefill_v4_ = nullptr;
    MMPipeline* pso_gemm_swiz_64x128_ = nullptr;
    MMPipeline* pso_post_res_next_zc_ = nullptr;
    MMPipeline* pso_moe_fin_bf16_zc_ = nullptr;
    MMPipeline* pso_moe_fin_f32_zc_ = nullptr;
    MMPipeline* pso_moe_ver_up_r2_ = nullptr;
    MMPipeline* pso_moe_ver_dn_r2_ = nullptr;
    MMPipeline* pso_gemm_16x32_sk4_ = nullptr;
    MMPipeline* pso_qk_rope_kv_slots_ = nullptr;
    MMPipeline* pso_flash_dec_gqa8_slots_ = nullptr;
    MMPipeline* pso_flash_dec_slots_ = nullptr;
    MMPipeline* pso_router_balance_prefill_ = nullptr;
    MMPipeline* pso_gemv_bf16_m4_2r_ = nullptr;
    MMPipeline* pso_gemv_bf16_f32_m4_2r_ = nullptr;
    MMPipeline* pso_moe_up_seg128_r3_ = nullptr;
    MMPipeline* pso_moe_dn_seg128_r3_ = nullptr;
    MMPipeline* pso_moe_fin_split_bf16_zc_r3_ = nullptr;
    MMPipeline* pso_gemv_bf16_b1_r3_ = nullptr;
    MMPipeline* pso_gemv_bf16_f32_b1_r3_ = nullptr;
    MMPipeline* pso_router_topk_bal_b1_r3_ = nullptr;
    MMPipeline* pso_router_bal_bkt_r3_ = nullptr;
    MMPipeline* pso_flash_dec_gqa8_sk_r3_ = nullptr;
    MMPipeline* pso_qk_rope_kv_slots_r3_ = nullptr;
    MMPipeline* pso_flash_dec_gqa8_slots_r3_ = nullptr;
    MMPipeline* pso_flash_dec_slots_r3_ = nullptr;
    MMPipeline* pso_qk_rope_kv_varlen_r3_ = nullptr;
    MMPipeline* pso_flash_pf_varlen_gqa8_r3_ = nullptr;
    MMPipeline* pso_gather_rows_bf16_r3_ = nullptr;
    MMPipeline* pso_qk_kv_global_paged_r3_ = nullptr;
    MMPipeline* pso_flash_pf_v4_paged_r3_ = nullptr;
    MMPipeline* pso_flash_dec_gqa8_sk_paged_r3_ = nullptr;
    MMPipeline* pso_flash_dec_sk_paged_r3_ = nullptr;
    MMPipeline* pso_qk_kv_slots_paged_r3_ = nullptr;
    MMPipeline* pso_flash_dec_gqa8_slots_paged_r3_ = nullptr;
    MMPipeline* pso_flash_dec_slots_paged_r3_ = nullptr;
    MMPipeline* pso_qk_kv_varlen_paged_r3_ = nullptr;
    MMPipeline* pso_flash_pf_varlen_gqa8_paged_r3_ = nullptr;
    MMPipeline* pso_kv_compact_global_paged_r3_ = nullptr;
};

} // namespace ergo
