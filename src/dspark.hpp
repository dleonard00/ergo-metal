#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include "arena.hpp"
#include "engine.hpp"
#include "metal_bridge.h"
#include "rdma_transport.h"
#include "safetensors.hpp"

namespace ergo {

struct DSparkStats {
    uint64_t cycles = 0;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
    uint64_t emitted = 0;
    uint64_t tree_branch_wins = 0;
    uint64_t tree_nodes_total = 0;
    double draft_ms = 0.0;
    double inject_ms = 0.0;
    double verify_ms = 0.0;

    void reset() { *this = {}; }
    double mean_accept_len() const { return cycles ? (double)emitted / (double)cycles : 1.0; }
    double accept_rate() const { return proposed ? 100.0 * (double)accepted / (double)proposed : 0.0; }
};

struct DSparkLayerWeights {
    Slice input_norm;  // [8192] BF16
    Slice post_norm;   // [8192] BF16
    Slice q_norm;      // [128] BF16
    Slice k_norm;      // [128] BF16
    Slice wqkv;        // [HQ*128 + 2*HK*128, 8192] BF16 (when !draft_q4)
    Slice wkv_bf16;    // [2*HK*128, 8192] BF16 (always kept for fast NAX inject_context!)
    Slice wo;          // [8192, HQ*128] BF16
    Slice w_gate;      // [I_loc, 8192] BF16
    Slice w_up;        // [I_loc, 8192] BF16
    Slice w_down;      // [8192, I_loc] BF16
    // Wave 2: Q4_H16 (FP4 E2M1 + group-16 FP16 scale) lossless drafter weights (3.2x smaller!)
    Slice wqkv_q, wqkv_s;
    Slice wo_q, wo_s;
    Slice w_gate_q, w_gate_s;
    Slice w_up_q, w_up_s;
    Slice w_down_q, w_down_s;
};

class DSparkDrafter {
public:
    static constexpr int NUM_LAYERS = 5;
    static constexpr int BLOCK_SIZE = 8;
    static constexpr uint32_t MASK_TOKEN_ID = 4;
    static constexpr int H = 8192;
    static constexpr int D = 128;
    static constexpr int HQ_FULL = 64;
    static constexpr int HK_FULL = 8;
    static constexpr int INTERMEDIATE_FULL = 16384;
    static constexpr int MARKOV_RANK = 256;
    static constexpr int WINDOW_SIZE = 32768;
    static constexpr int KV_CAP = 32768;
    static constexpr float RMS_EPS = 1e-12f;
    static constexpr float ROPE_THETA = 1000000.0f;

    DSparkDrafter() = default;
    ~DSparkDrafter() { destroy(); }

    bool init(ErgoEngine& target, const std::string& draft_dir, int spec_k = 7, float conf_thresh = 0.0f,
              bool draft_q4 = true, bool draft_lm_q4 = false, bool draft_markov_q8 = true) {
        target_ = &target;
        ctx_ = target.metal_ctx();
        rank_ = target.rank();
        world_size_ = target.world_size();
        rdma_ = target.rdma();
        v_full_ = target.cfg().vocab_size;
        spec_k_ = std::max(1, std::min(BLOCK_SIZE, spec_k));
        conf_thresh_ = conf_thresh;
        draft_q4_ = draft_q4;
        draft_lm_q4_ = draft_lm_q4;
        draft_markov_q8_ = draft_markov_q8;

        // Move 37A (opt-in via ERGO_LOCAL_DRAFT=1): Rank-0 Local Ergo-dspark + Rank-1 GPU keepalive.
        // Default (false): Move 37D TP=2 Zero-Barrier Ping-Pong Streamed + 1-Ahead Pipelined Ergo-dspark
        // (uses full 1,638 GB/s dual-Mac memory bandwidth with 1 barrier for all 10 AllReduces!)
        local_rank0_ = (world_size_ == 2 && draft_q4_ && draft_lm_q4_ &&
                        (std::getenv("ERGO_LOCAL_DRAFT") && std::atoi(std::getenv("ERGO_LOCAL_DRAFT")) == 1));
        draft_stream_enabled_ = !(std::getenv("ERGO_DRAFT_STREAM") && std::atoi(std::getenv("ERGO_DRAFT_STREAM")) == 0);
        warm_layers_ = 12;
        if (const char* wl = std::getenv("ERGO_WARM_LAYERS")) {
            warm_layers_ = std::max(0, std::min(32, std::atoi(wl)));
        }
        pld_enabled_ = !(std::getenv("ERGO_PLD") && std::atoi(std::getenv("ERGO_PLD")) == 0);

        draft_ws_   = local_rank0_ ? 1 : world_size_;
        draft_rank_ = local_rank0_ ? 0 : rank_;
        hq_loc_ = HQ_FULL / draft_ws_;
        hk_loc_ = HK_FULL / draft_ws_;
        i_loc_  = INTERMEDIATE_FULL / draft_ws_;
        v_loc_  = local_rank0_ ? v_full_ : target.weights().v_local;
        anchor_emb_bf16_.resize((size_t)H, 0);
        mask_emb_bf16_.resize((size_t)H, 0);

        auto mk = [&](const char* name) -> MMPipeline* {
            MMPipeline* p = mm_pipeline_create(ctx_, name);
            if (!p) fprintf(stderr, "[dspark] FATAL: missing Metal kernel '%s'\n", name);
            return p;
        };
        pso_embed_       = mk("dspark_embed_bf16");
        pso_rms_         = mk("dspark_rms_norm_bf16");
        pso_rms_zc_      = mk("dspark_rms_norm_zc_r2");
        pso_ctx_kv_      = mk("dspark_ctx_kv_norm_rope_write");
        pso_blk_qk_rope_ = mk("dspark_qk_norm_neox_rope_blk");
        pso_attn_sk_     = mk("dspark_attn_d128_splitk");
        pso_attn_gqa8_sk_ = mk("dspark_attn_d128_gqa8_splitk");
        pso_swiglu_      = mk("dspark_swiglu_bf16");
        pso_markov_add_  = mk("dspark_markov_bias_add");
        pso_markov_t4p1_ = mk("dspark_markov_top4_phase1");
        pso_markov_t4p1_q8_ = mk("dspark_markov_top4_phase1_q8");
        pso_markov_t4p2_ = mk("dspark_markov_top4_phase2");
        pso_markov_t64p2_ = mk("dspark_markov_top64_phase2_r2");
        pso_q4_m8_2r_    = mk("gemv_q4h16_m8_2r");
        pso_q4_f32_m8_2r_ = mk("gemv_q4h16_to_f32_m8_2r");
        pso_q4_mb_       = mk("gemv_q4h16_mb");
        pso_q4_f32_mb_   = mk("gemv_q4h16_to_f32_mb");
        if (!pso_embed_ || !pso_rms_ || !pso_rms_zc_ || !pso_ctx_kv_ || !pso_blk_qk_rope_ ||
            !pso_attn_sk_ || !pso_attn_gqa8_sk_ || !pso_swiglu_ || !pso_markov_add_ ||
            !pso_markov_t4p1_ || !pso_markov_t4p1_q8_ || !pso_markov_t4p2_ || !pso_markov_t64p2_ ||
            !pso_q4_m8_2r_ || !pso_q4_f32_m8_2r_ || !pso_q4_mb_ || !pso_q4_f32_mb_) {
            return false;
        }

        auto quantize_bf16_to_q4h16 = [](const uint16_t* src, size_t rows, size_t cols,
                                         uint8_t* dst_q, __fp16* dst_s) {
            auto worker = [&](size_t r0, size_t r1) {
                for (size_t r = r0; r < r1; ++r) {
                    const uint16_t* row = src + r * cols;
                    uint8_t* qrow = dst_q + r * (cols / 2);
                    __fp16*  srow = dst_s + r * (cols / 16);
                    for (size_t g = 0; g < cols / 16; ++g) {
                        float vals[16];
                        float amax = 0.0f;
                        for (size_t i = 0; i < 16; ++i) {
                            float v = bf16_to_f32(row[g * 16 + i]);
                            vals[i] = v;
                            float a = std::fabs(v);
                            if (a > amax) amax = a;
                        }
                        float sc = amax / 6.0f;
                        __fp16 sc_h = (__fp16)sc;
                        float sc_f = (float)sc_h;
                        float inv = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;
                        srow[g] = sc_h;
                        auto enc = [](float x) -> uint8_t {
                            uint8_t sign = (x < 0.0f) ? 8u : 0u;
                            float a = std::fabs(x);
                            uint8_t mag = (a < 0.25f) ? 0u :
                                          (a < 0.75f) ? 1u :
                                          (a < 1.25f) ? 2u :
                                          (a < 1.75f) ? 3u :
                                          (a < 2.50f) ? 4u :
                                          (a < 3.50f) ? 5u :
                                          (a < 5.00f) ? 6u : 7u;
                            return (uint8_t)(sign | mag);
                        };
                        for (size_t i = 0; i < 8; ++i) {
                            uint8_t lo = enc(vals[2 * i] * inv);
                            uint8_t hi = enc(vals[2 * i + 1] * inv);
                            qrow[g * 8 + i] = (uint8_t)(lo | (hi << 4));
                        }
                    }
                }
            };
            const size_t nt = 8;
            std::vector<std::thread> ths;
            size_t chunk = (rows + nt - 1) / nt;
            for (size_t t = 0; t < nt; ++t) {
                size_t r0 = t * chunk;
                size_t r1 = std::min(rows, r0 + chunk);
                if (r0 < r1) ths.emplace_back(worker, r0, r1);
            }
            for (auto& th : ths) th.join();
        };

        double t0 = now_s();

        // Move 37A Rank 1 fast path: stream quantized Q4_H16 lm_head shard once to Rank 0 (~15 ms),
        // allocate ZERO draft weights/KV/scratch on Rank 1 (-2.38 GiB RAM on Rank 1)!
        if (local_rank0_ && rank_ == 1) {
            size_t tv_loc = (size_t)target_->weights().v_local;
            std::vector<uint8_t> tmp_q(tv_loc * ((size_t)H / 2));
            std::vector<__fp16>  tmp_s(tv_loc * ((size_t)H / 16));
            quantize_bf16_to_q4h16((const uint16_t*)target_->weights().lm_head.cpu_ptr,
                                   tv_loc, (size_t)H, tmp_q.data(), tmp_s.data());
            if (rdma_broadcast(rdma_, tmp_q.data(), tmp_q.size(), 1) != 0 ||
                rdma_broadcast(rdma_, tmp_s.data(), tmp_s.size() * sizeof(__fp16), 1) != 0) {
                fprintf(stderr, "[dspark] FATAL: rank 1 failed to stream Q4 lm_head to rank 0\n");
                return false;
            }
            double dt = now_s() - t0;
            fprintf(stderr, "[dspark] rank 1/2: Move 37A local-rank0 mode (0.00 GiB draft RAM, warm_layers=%d, pld=%d) in %.2f s\n",
                    warm_layers_, pld_enabled_ ? 1 : 0, dt);
            return true;
        }

        std::string st_path = draft_dir + "/model.safetensors";
        SafetensorsIndex sf;
        if (!sf.parse_shard_header(st_path)) {
            fprintf(stderr, "[dspark] FATAL: cannot parse %s\n", st_path.c_str());
            return false;
        }
        int fd = ::open(st_path.c_str(), O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "[dspark] FATAL: cannot open %s\n", st_path.c_str());
            return false;
        }
        SafetensorsIndex::configure_direct_io(fd);
        SafetensorsIndex::AlignedBounce bounce(4u * 1024u * 1024u);

        auto find_t = [&](const std::string& name) -> const TensorInfo* {
            auto it = sf.tensors.find(name);
            return (it != sf.tensors.end()) ? &it->second : nullptr;
        };
        auto read_range = [&](const TensorInfo& ti, uint64_t rel_off, size_t nbytes, void* dst) -> bool {
            return SafetensorsIndex::pread_exact(fd, dst, nbytes, ti.file_offset + rel_off, bounce);
        };

        // Exact-sized slab so we never waste wired GPU RAM in IOGPU ResidencySet
        size_t est_slab = local_rank0_ ? 4800ull : (draft_q4_ ? (draft_lm_q4_ ? 2400ull : 1750ull) : 3600ull);
        arena_ = new MetalArena(ctx_, est_slab * 1024ull * 1024ull);

        auto alloc_and_quant_q4 = [&](const uint16_t* src, size_t rows, size_t cols, Slice& out_q, Slice& out_s) {
            out_q = arena_->alloc(rows * (cols / 2));
            out_s = arena_->alloc(rows * (cols / 16) * sizeof(__fp16));
            quantize_bf16_to_q4h16(src, rows, cols, (uint8_t*)out_q.cpu_ptr, (__fp16*)out_s.cpu_ptr);
        };

        auto load_full = [&](const std::string& name, size_t bytes) -> Slice {
            Slice s = arena_->alloc(bytes);
            const auto* ti = find_t(name);
            if (!ti || ti->nbytes != bytes) {
                fprintf(stderr, "[dspark] FATAL: tensor '%s' mismatch (got %llu, exp %zu)\n",
                        name.c_str(), ti ? (unsigned long long)ti->nbytes : 0ull, bytes);
                return {};
            }
            if (!read_range(*ti, 0, bytes, s.cpu_ptr)) return {};
            return s;
        };

        auto load_row_shard = [&](const std::string& name, size_t total_rows, size_t row_bytes) -> Slice {
            size_t loc_rows = total_rows / (size_t)draft_ws_;
            size_t bytes = loc_rows * row_bytes;
            Slice s = arena_->alloc(bytes);
            const auto* ti = find_t(name);
            if (!ti) { fprintf(stderr, "[dspark] FATAL: missing '%s'\n", name.c_str()); return {}; }
            if (!read_range(*ti, (uint64_t)draft_rank_ * bytes, bytes, s.cpu_ptr)) return {};
            return s;
        };

        auto load_col_shard = [&](const std::string& name, size_t rows, size_t full_cols, size_t elem_bytes) -> Slice {
            size_t loc_cols = full_cols / (size_t)draft_ws_;
            Slice s = arena_->alloc(rows * loc_cols * elem_bytes);
            const auto* ti = find_t(name);
            if (!ti) { fprintf(stderr, "[dspark] FATAL: missing '%s'\n", name.c_str()); return {}; }
            std::vector<uint8_t> tmp(rows * full_cols * elem_bytes);
            if (!read_range(*ti, 0, tmp.size(), tmp.data())) return {};
            size_t full_rb = full_cols * elem_bytes;
            size_t loc_rb = loc_cols * elem_bytes;
            size_t col_off = (size_t)draft_rank_ * loc_rb;
            uint8_t* dst = (uint8_t*)s.cpu_ptr;
            for (size_t r = 0; r < rows; ++r) {
                std::memcpy(dst + r * loc_rb, tmp.data() + r * full_rb + col_off, loc_rb);
            }
            return s;
        };

        // Projector & final norm
        w_fc_          = load_row_shard("fc.weight", H, (size_t)(5 * H) * 2);
        w_hidden_norm_ = load_full("hidden_norm.weight", H * 2);
        w_final_norm_  = load_full("norm.weight", H * 2);

        // 5 Qwen3 layers
        layers_.resize(NUM_LAYERS);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            std::string pfx = "layers." + std::to_string(l) + ".";
            auto& lw = layers_[l];
            lw.input_norm = load_full(pfx + "input_layernorm.weight", H * 2);
            lw.post_norm  = load_full(pfx + "post_attention_layernorm.weight", H * 2);
            lw.q_norm     = load_full(pfx + "self_attn.q_norm.weight", D * 2);
            lw.k_norm     = load_full(pfx + "self_attn.k_norm.weight", D * 2);

            // Pack [Q_shard, K_shard, V_shard] into contiguous wqkv
            size_t q_rows = (size_t)(hq_loc_ * D);
            size_t kv_rows = (size_t)(hk_loc_ * D);
            size_t rb = (size_t)H * 2;
            const auto* tq = find_t(pfx + "self_attn.q_proj.weight");
            const auto* tk = find_t(pfx + "self_attn.k_proj.weight");
            const auto* tv = find_t(pfx + "self_attn.v_proj.weight");
            if (!tq || !tk || !tv) { ::close(fd); return false; }

            if (!draft_q4_) {
                lw.wqkv = arena_->alloc((q_rows + 2 * kv_rows) * rb);
                uint8_t* qkv_dst = (uint8_t*)lw.wqkv.cpu_ptr;
                if (!read_range(*tq, (uint64_t)draft_rank_ * q_rows * rb, q_rows * rb, qkv_dst)) { ::close(fd); return false; }
                if (!read_range(*tk, (uint64_t)draft_rank_ * kv_rows * rb, kv_rows * rb, qkv_dst + q_rows * rb)) { ::close(fd); return false; }
                if (!read_range(*tv, (uint64_t)draft_rank_ * kv_rows * rb, kv_rows * rb, qkv_dst + (q_rows + kv_rows) * rb)) { ::close(fd); return false; }
                lw.wo     = load_col_shard(pfx + "self_attn.o_proj.weight", H, HQ_FULL * D, 2);
                lw.w_gate = load_row_shard(pfx + "mlp.gate_proj.weight", INTERMEDIATE_FULL, H * 2);
                lw.w_up   = load_row_shard(pfx + "mlp.up_proj.weight", INTERMEDIATE_FULL, H * 2);
                lw.w_down = load_col_shard(pfx + "mlp.down_proj.weight", H, INTERMEDIATE_FULL, 2);
            } else {
                // Keep tiny BF16 w_kv for fast NAX prefill inject_context; quantize full 5L backbone to Q4_H16!
                std::vector<uint16_t> qkv_tmp((q_rows + 2 * kv_rows) * (size_t)H);
                uint8_t* qkv_dst = (uint8_t*)qkv_tmp.data();
                if (!read_range(*tq, (uint64_t)draft_rank_ * q_rows * rb, q_rows * rb, qkv_dst)) { ::close(fd); return false; }
                if (!read_range(*tk, (uint64_t)draft_rank_ * kv_rows * rb, kv_rows * rb, qkv_dst + q_rows * rb)) { ::close(fd); return false; }
                if (!read_range(*tv, (uint64_t)draft_rank_ * kv_rows * rb, kv_rows * rb, qkv_dst + (q_rows + kv_rows) * rb)) { ::close(fd); return false; }
                lw.wkv_bf16 = arena_->alloc(2 * kv_rows * rb);
                std::memcpy(lw.wkv_bf16.cpu_ptr, qkv_dst + q_rows * rb, 2 * kv_rows * rb);
                alloc_and_quant_q4(qkv_tmp.data(), q_rows + 2 * kv_rows, (size_t)H, lw.wqkv_q, lw.wqkv_s);

                auto load_and_quant_col = [&](const std::string& name, size_t rows, size_t full_cols, Slice& oq, Slice& os) -> bool {
                    const auto* ti = find_t(name);
                    if (!ti) return false;
                    size_t loc_cols = full_cols / (size_t)draft_ws_;
                    std::vector<uint16_t> full_b(rows * full_cols);
                    if (!read_range(*ti, 0, full_b.size() * 2, full_b.data())) return false;
                    if (draft_ws_ == 1) {
                        alloc_and_quant_q4(full_b.data(), rows, full_cols, oq, os);
                        return true;
                    }
                    std::vector<uint16_t> loc_b(rows * loc_cols);
                    size_t c0 = (size_t)draft_rank_ * loc_cols;
                    for (size_t r = 0; r < rows; ++r) {
                        std::memcpy(loc_b.data() + r * loc_cols, full_b.data() + r * full_cols + c0, loc_cols * 2);
                    }
                    alloc_and_quant_q4(loc_b.data(), rows, loc_cols, oq, os);
                    return true;
                };
                auto load_and_quant_row = [&](const std::string& name, size_t total_rows, size_t cols, Slice& oq, Slice& os) -> bool {
                    const auto* ti = find_t(name);
                    if (!ti) return false;
                    size_t loc_rows = total_rows / (size_t)draft_ws_;
                    std::vector<uint16_t> loc_b(loc_rows * cols);
                    if (!read_range(*ti, (uint64_t)draft_rank_ * loc_rows * cols * 2, loc_b.size() * 2, loc_b.data())) return false;
                    alloc_and_quant_q4(loc_b.data(), loc_rows, cols, oq, os);
                    return true;
                };
                if (!load_and_quant_col(pfx + "self_attn.o_proj.weight", H, HQ_FULL * D, lw.wo_q, lw.wo_s) ||
                    !load_and_quant_row(pfx + "mlp.gate_proj.weight", INTERMEDIATE_FULL, H, lw.w_gate_q, lw.w_gate_s) ||
                    !load_and_quant_row(pfx + "mlp.up_proj.weight", INTERMEDIATE_FULL, H, lw.w_up_q, lw.w_up_s) ||
                    !load_and_quant_col(pfx + "mlp.down_proj.weight", H, INTERMEDIATE_FULL, lw.w_down_q, lw.w_down_s)) {
                    ::close(fd); return false;
                }
            }
        }

        // Markov head
        w_markov_w1_ = load_full("markov_head.markov_w1.weight", (size_t)v_full_ * MARKOV_RANK * 2);
        w_markov_w2_ = load_row_shard("markov_head.markov_w2.weight", (size_t)v_full_, (size_t)MARKOV_RANK * 2);
        if (draft_markov_q8_ && w_markov_w2_.cpu_ptr) {
            w_markov_w2_q8_ = arena_->alloc((size_t)v_loc_ * (size_t)MARKOV_RANK);
            w_markov_w2_sc_ = arena_->alloc((size_t)v_loc_ * sizeof(__fp16));
            const uint16_t* src = (const uint16_t*)w_markov_w2_.cpu_ptr;
            int8_t* dst_q = (int8_t*)w_markov_w2_q8_.cpu_ptr;
            __fp16* dst_s = (__fp16*)w_markov_w2_sc_.cpu_ptr;
            auto q8w = [&](size_t r0, size_t r1) {
                for (size_t r = r0; r < r1; ++r) {
                    const uint16_t* row = src + r * MARKOV_RANK;
                    float amax = 0.0f;
                    for (int c = 0; c < MARKOV_RANK; ++c) {
                        float a = std::fabs(bf16_to_f32(row[c]));
                        if (a > amax) amax = a;
                    }
                    __fp16 sc_h = (__fp16)(amax / 127.0f);
                    float sc_f = (float)sc_h;
                    float inv = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;
                    dst_s[r] = sc_h;
                    int8_t* qr = dst_q + r * MARKOV_RANK;
                    for (int c = 0; c < MARKOV_RANK; ++c) {
                        float qv = std::round(bf16_to_f32(row[c]) * inv);
                        if (qv > 127.0f) qv = 127.0f;
                        else if (qv < -127.0f) qv = -127.0f;
                        qr[c] = (int8_t)qv;
                    }
                }
            };
            std::vector<std::thread> ths;
            size_t ch = ((size_t)v_loc_ + 7) / 8;
            for (size_t t = 0; t < 8; ++t) {
                size_t r0 = t * ch, r1 = std::min((size_t)v_loc_, r0 + ch);
                if (r0 < r1) ths.emplace_back(q8w, r0, r1);
            }
            for (auto& th : ths) th.join();
        }
        // Optional draft-only Q4_H16 copy of target lm_head (target keeps exact BF16 lm_head!)
        if (draft_lm_q4_ && target_->weights().lm_head.cpu_ptr) {
            if (local_rank0_) {
                size_t tv_loc = (size_t)target_->weights().v_local;
                size_t q_half = tv_loc * ((size_t)H / 2);
                size_t s_half = tv_loc * ((size_t)H / 16) * sizeof(__fp16);
                w_lm_q_ = arena_->alloc(q_half * 2);
                w_lm_s_ = arena_->alloc(s_half * 2);
                quantize_bf16_to_q4h16((const uint16_t*)target_->weights().lm_head.cpu_ptr,
                                       tv_loc, (size_t)H, (uint8_t*)w_lm_q_.cpu_ptr, (__fp16*)w_lm_s_.cpu_ptr);
                if (rdma_broadcast(rdma_, (uint8_t*)w_lm_q_.cpu_ptr + q_half, q_half, 1) != 0 ||
                    rdma_broadcast(rdma_, (uint8_t*)w_lm_s_.cpu_ptr + s_half, s_half, 1) != 0) {
                    fprintf(stderr, "[dspark] FATAL: rank 0 failed to recv Q4 lm_head shard from rank 1\n");
                    ::close(fd);
                    return false;
                }
            } else {
                alloc_and_quant_q4((const uint16_t*)target_->weights().lm_head.cpu_ptr,
                                   (size_t)v_loc_, (size_t)H, w_lm_q_, w_lm_s_);
            }
        }
        // Pre-cache MASK_TOKEN_ID (4) BF16 embedding row on Rank 0 for zero-RDMA local drafting
        if (local_rank0_ && target_->weights().tok_embeddings.cpu_ptr) {
            const float* emb = (const float*)target_->weights().tok_embeddings.cpu_ptr + (size_t)MASK_TOKEN_ID * (size_t)H;
            f32_to_bf16_rne(emb, mask_emb_bf16_.data(), (size_t)H);
        }

        // Confidence head (loaded on CPU in FP32 for <5 us early-exit scoring!)
        if (const auto* tcw = find_t("confidence_head.proj.weight")) {
            std::vector<uint16_t> raw(H + MARKOV_RANK);
            if (read_range(*tcw, 0, raw.size() * 2, raw.data())) {
                conf_w_.resize(raw.size());
                for (size_t i = 0; i < raw.size(); ++i) conf_w_[i] = bf16_to_f32(raw[i]);
                has_conf_head_ = true;
            }
        }
        if (const auto* tcb = find_t("confidence_head.proj.bias")) {
            uint16_t b16 = 0;
            if (read_range(*tcb, 0, 2, &b16)) conf_b_ = bf16_to_f32(b16);
        }
        ::close(fd);

        // Draft KV caches (5 layers x HK_loc x KV_CAP x 128 BF16)
        k_caches_.resize(NUM_LAYERS);
        v_caches_.resize(NUM_LAYERS);
        for (int l = 0; l < NUM_LAYERS; ++l) {
            size_t kv_bytes = (size_t)hk_loc_ * (size_t)KV_CAP * (size_t)D * 2;
            k_caches_[l] = arena_->alloc(kv_bytes);
            v_caches_[l] = arena_->alloc(kv_bytes);
        }

        // Draft scratchpad (supports ctx inject chunks up to 1024 + block B=8)
        size_t max_ctx_chunk = 1024;
        s_ctx_fc_loc_   = arena_->alloc(max_ctx_chunk * (size_t)(H / draft_ws_) * 2);
        s_ctx_hidden_   = arena_->alloc(max_ctx_chunk * (size_t)H * 2);
        s_ctx_kv_       = arena_->alloc(max_ctx_chunk * (size_t)(2 * hk_loc_ * D) * 2);
        s_blk_toks_     = arena_->alloc(BLOCK_SIZE * 4);
        s_blk_h_        = arena_->alloc(BLOCK_SIZE * (size_t)H * 2);
        s_blk_x_        = arena_->alloc(BLOCK_SIZE * (size_t)H * 2);
        s_blk_qkv_      = arena_->alloc(BLOCK_SIZE * (size_t)(hq_loc_ + 2 * hk_loc_) * D * 2);
        s_blk_q_        = arena_->alloc(BLOCK_SIZE * (size_t)hq_loc_ * D * 2);
        s_blk_k_        = arena_->alloc(BLOCK_SIZE * (size_t)hk_loc_ * D * 2);
        s_blk_v_        = arena_->alloc(BLOCK_SIZE * (size_t)hk_loc_ * D * 2);
        s_blk_attn_     = arena_->alloc(BLOCK_SIZE * (size_t)hq_loc_ * D * 2);
        s_blk_delta_    = arena_->alloc(BLOCK_SIZE * (size_t)H * 2);
        s_blk_gate_     = arena_->alloc(BLOCK_SIZE * (size_t)i_loc_ * 2);
        s_blk_up_       = arena_->alloc(BLOCK_SIZE * (size_t)i_loc_ * 2);
        s_blk_mid_      = arena_->alloc(BLOCK_SIZE * (size_t)i_loc_ * 2);
        s_base_logits_  = arena_->alloc(BLOCK_SIZE * (size_t)v_loc_ * 4);
        s_step_logits_  = arena_->alloc((size_t)v_loc_ * 4);
        s_top4_part_    = arena_->alloc(4096u * sizeof(TopKEntry));
        s_top4_out_     = arena_->alloc(16u * sizeof(TopKEntry));

        // Commit residency set (DO NOT call first_touch after loading weights—first_touch writes 0s!)
        mm_residency_commit(ctx_);

        double dt = now_s() - t0;
        fprintf(stderr, "[dspark] rank %d/%d: loaded Ergo-dspark (%.2f GiB, K=%d, conf=%.2f, q4=%d, lm_q4=%d, mkv_q8=%d, local_r0=%d, pld=%d) in %.2f s\n",
                rank_, world_size_,
                (double)arena_->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0),
                spec_k_, conf_thresh_, draft_q4_ ? 1 : 0, draft_lm_q4_ ? 1 : 0, draft_markov_q8_ ? 1 : 0,
                local_rank0_ ? 1 : 0, pld_enabled_ ? 1 : 0, dt);
        return true;
    }

    void destroy() {
        if (arena_) { delete arena_; arena_ = nullptr; }
        MMPipeline** psos[] = {
            &pso_embed_, &pso_rms_, &pso_rms_zc_, &pso_ctx_kv_, &pso_blk_qk_rope_,
            &pso_attn_sk_, &pso_attn_gqa8_sk_, &pso_swiglu_, &pso_markov_add_,
            &pso_markov_t4p1_, &pso_markov_t4p1_q8_, &pso_markov_t4p2_, &pso_markov_t64p2_,
            &pso_q4_m8_2r_, &pso_q4_f32_m8_2r_, &pso_q4_mb_, &pso_q4_f32_mb_
        };
        for (auto** p : psos) { if (*p) { mm_pipeline_destroy(*p); *p = nullptr; } }
    }

    void reset_cache() {
        cached_ctx_len_ = 0;
        cached_tokens_.clear();
        pld_streak_ = 0;
        pld_cooldown_ = 0;
    }

    // Match draft KV prefix against prompt (keeps target & draft KV 100% in sync!)
    int compute_prefix_match(const std::vector<uint32_t>& prompt) const {
        if (cached_tokens_.empty() || prompt.size() <= 1) return 0;
        size_t max_m = std::min(cached_tokens_.size(), prompt.size() - 1);
        size_t m = 0;
        while (m < max_m && cached_tokens_[m] == prompt[m]) ++m;
        if (m == 0) return 0;
        // Draft sliding window is 32768 (ring cap 32768).
        // Target's own compute_prefix_match guarantees 100% exact SWA-512 + Global KV integrity;
        // for >32K multi-turn follow-ups with a small tail (<= 512), >98.4% of the draft ring is
        // still intact and every draft token is losslessly verified by the exact target!
        if (cached_tokens_.size() > (size_t)KV_CAP) {
            if ((cached_tokens_.size() - m) > 512u) return 0;
        }
        return (int)m;
    }

    void truncate_prefix(int match) {
        cached_tokens_.resize((size_t)match);
        cached_ctx_len_ = match;
    }

    // Prefill prompt with both target (capturing 5-layer aux hiddens!) AND draft context KV!
    uint32_t prefill_and_sample(const std::vector<uint32_t>& prompt, const SampleParams& sp, int* out_cached = nullptr) {
        int t_match = target_->compute_prefix_match(prompt);
        int d_match = compute_prefix_match(prompt);
        int match = std::min(t_match, d_match);
        if (out_cached) *out_cached = match;

        target_->truncate_prefix(match);
        truncate_prefix(match);
        if (!target_->ensure_slot_pages(0, (int)prompt.size())) {
            fprintf(stderr, "[dspark] FATAL: rank %d out of Global KV pages for prompt len %zu\n",
                    rank_, prompt.size());
            std::abort();
        }

        int rem = (int)prompt.size() - match;
        int pos = match;
        const int draft_inject_start = std::max(0, (int)prompt.size() - KV_CAP);

        double t0 = now_s();
        while (rem > 0) {
            int chunk = std::min(rem, target_->effective_chunk_size(pos));
            bool need_logits = (rem == chunk);
            target_->forward_tokens(prompt.data() + pos, chunk, pos, need_logits ? 1 : 0, nullptr, 0, nullptr, sp.temperature <= 0.0f);
            // Only inject target aux hiddens that survive inside DSpark's 32,768-token sliding ring!
            // 100% bit-exact draft KV state, skipping 97% of wasted injections on 512K-1M prompts!
            if (pos + chunk > draft_inject_start) {
                inject_context(target_->aux_concat_gpu(), chunk, pos);
            }
            target_->append_cached_tokens(prompt.data() + pos, chunk);
            for (int i = 0; i < chunk; ++i) cached_tokens_.push_back(prompt[pos + i]);
            cached_ctx_len_ += chunk;
            pos += chunk;
            rem -= chunk;
        }
        uint32_t next_tok = target_->sample_from_logits(1, sp)[0];
        target_->set_last_prefill_stats((now_s() - t0) * 1000.0, match);
        return next_tok;
    }

    // Inject N target context hiddens [N, 5*8192] BF16 at positions [pos_offset .. pos_offset + N - 1]
    void inject_context(uint64_t aux_concat_gpu, int N, int pos_offset) {
        if (N <= 0 || (local_rank0_ && rank_ != 0)) return;
        double t0 = now_s();
        const int h_loc = H / draft_ws_;
        const int kv_dim = 2 * hk_loc_ * D;
        int done = 0;
        while (done < N) {
            int B = std::min(1024, N - done);
            uint64_t src_gpu = aux_concat_gpu + (uint64_t)done * (uint64_t)(5 * H) * 2ull;
            bool use_nax = (B >= 16);
            bool use_small = (B >= 7 && B < 16);

            // 1. fc_shard: [B, 40960] -> [B, H/draft_ws_] BF16
            uint64_t fc_dst_gpu = (draft_ws_ > 1 && (size_t)B * (size_t)h_loc * 2 <= rdma_slot_bytes(rdma_))
                                      ? mm_buf_gpu_addr(target_->buf_rdma_send())
                                      : s_ctx_fc_loc_.gpu_addr;
            mm_cmd_set_bank(ctx_, target_->split_banks() ? 2 : 0);
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            target_->encode_bf16_matmul_pub(src_gpu, w_fc_.gpu_addr, fc_dst_gpu,
                                            B, h_loc, 5 * H, false, use_nax, use_small);
            if (draft_ws_ > 1) {
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                const uint16_t* fc_in = (fc_dst_gpu == s_ctx_fc_loc_.gpu_addr)
                                            ? (const uint16_t*)s_ctx_fc_loc_.cpu_ptr
                                            : (const uint16_t*)rdma_send_buf(rdma_);
                if (rdma_allgather_interleave_bf16(rdma_, fc_in, (uint16_t*)s_ctx_hidden_.cpu_ptr,
                                                   (size_t)B, (size_t)h_loc) != 0) {
                    fprintf(stderr, "[dspark] FATAL: fc allgather failed\n");
                    std::abort();
                }
                mm_cmd_begin(ctx_);
                mm_enc_begin(ctx_);
            } else {
                mm_enc_barrier(ctx_);
            }

            uint64_t fc_full_gpu = (draft_ws_ > 1) ? s_ctx_hidden_.gpu_addr : fc_dst_gpu;

            // 2. hidden_norm: [B, 8192] -> [B, 8192] BF16 in-place into s_ctx_hidden_
            {
                struct { uint32_t B, H, do_add; float eps; } p{(uint32_t)B, (uint32_t)H, 0u, RMS_EPS};
                target_->dispatch_1d_pub(pso_rms_,
                                         {fc_full_gpu, fc_full_gpu, w_hidden_norm_.gpu_addr, s_ctx_hidden_.gpu_addr},
                                         &p, sizeof(p), (uint32_t)B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            // 3. For each of the 5 draft layers: kv_proj -> k_norm + NeoX RoPE + write draft KV cache
            for (int l = 0; l < NUM_LAYERS; ++l) {
                uint64_t w_kv_gpu = draft_q4_
                    ? layers_[l].wkv_bf16.gpu_addr
                    : (layers_[l].wqkv.gpu_addr + (uint64_t)(hq_loc_ * D) * (uint64_t)H * 2ull);
                target_->encode_bf16_matmul_pub(s_ctx_hidden_.gpu_addr, w_kv_gpu, s_ctx_kv_.gpu_addr,
                                                B, kv_dim, H, false, use_nax, use_small);
                mm_enc_barrier(ctx_);

                struct { uint32_t B, HQ, HK, pos_off, kv_cap, pad; float theta, eps; } pk{
                    (uint32_t)B, (uint32_t)hq_loc_, (uint32_t)hk_loc_,
                    (uint32_t)(pos_offset + done), (uint32_t)KV_CAP, 0u, ROPE_THETA, RMS_EPS};
                target_->dispatch_1d_pub(pso_ctx_kv_,
                                         {s_ctx_kv_.gpu_addr, layers_[l].k_norm.gpu_addr,
                                          k_caches_[l].gpu_addr, v_caches_[l].gpu_addr},
                                         &pk, sizeof(pk), (uint32_t)hk_loc_, (uint32_t)B, 1, 32, 1, 1);
                if (l + 1 < NUM_LAYERS) mm_enc_barrier(ctx_);
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            done += B;
        }
        stats_.inject_ms += (now_s() - t0) * 1000.0;
    }

    // Run ONE lossless speculative cycle starting from `anchor_tok` at position `ctx_len = cached_ctx_len_`.
    // Returns all accepted tokens + 1 bonus token (1 .. K+1 tokens), updating both target & draft caches!
    std::vector<uint32_t> spec_step(uint32_t anchor_tok, const SampleParams& sp, int max_new_tokens) {
        if (spec_tree_budget_ > 2 && max_new_tokens > 1 &&
            cached_ctx_len_ + std::min(16, spec_tree_budget_) <= target_->max_ctx()) {
            return spec_step_tree(anchor_tok, sp, max_new_tokens);
        }
        int ctx_rem = target_->max_ctx() - cached_ctx_len_ - 1;
        int K_ctx_cap = spec_k_;
        // Roofline-optimal K cap at ultra-long global contexts (>=256K) where KV bandwidth dominates verify:
        if (cached_ctx_len_ >= 786432)      K_ctx_cap = std::min(K_ctx_cap, 2);
        else if (cached_ctx_len_ >= 524288) K_ctx_cap = std::min(K_ctx_cap, 3);
        else if (cached_ctx_len_ >= 262144) K_ctx_cap = std::min(K_ctx_cap, 4);
        int K = std::min(K_ctx_cap, std::min(std::max(0, max_new_tokens - 1), std::max(0, ctx_rem)));
        if (max_new_tokens <= 1 || K <= 0) {
            // Only 1 token left to generate (or at max_ctx boundary) — single target decode step is exact & optimal
            uint32_t tok = target_->decode_step_and_sample(anchor_tok, sp);
            inject_context(target_->aux_concat_gpu(), 1, cached_ctx_len_);
            cached_tokens_.push_back(anchor_tok);
            cached_ctx_len_ += 1;
            stats_.cycles++;
            stats_.emitted++;
            return {tok};
        }

        // --- 1. DRAFT K TOKENS (Move 37A Local-Rank0 + Rank-1 GPU Keepalive + Move 37B 6-Gram PLD!) ---
        double td0 = now_s();
        std::vector<uint32_t> draft_toks;
        std::vector<std::unordered_map<uint32_t, double>> draft_probs; // populated only when T > 0
        int K_eff = 0;
        bool used_pld = false;
        int pld_max = (cached_ctx_len_ >= 262144) ? 8 : 23;
        int K_pld_cap = std::min(pld_max, std::min(std::max(1, max_new_tokens - 1),
                                                   std::max(1, ctx_rem)));

        if (local_rank0_ && world_size_ > 1) {
            prepare_anchor_and_warm(anchor_tok);
            struct { uint32_t k_eff; uint32_t used_pld; uint32_t toks[24]; } dmsg{};
            if (rank_ == 0) {
                if (sp.temperature <= 0.0f && pld_enabled_ && try_prompt_lookup(anchor_tok, K_pld_cap, draft_toks)) {
                    used_pld = true;
                } else {
                    draft_block(anchor_tok, cached_ctx_len_, K, sp, draft_toks, draft_probs);
                }
                dmsg.k_eff = (uint32_t)draft_toks.size();
                dmsg.used_pld = used_pld ? 1u : 0u;
                for (uint32_t i = 0; i < dmsg.k_eff && i < 24u; ++i) dmsg.toks[i] = draft_toks[i];
            }
            rdma_broadcast(rdma_, &dmsg, sizeof(dmsg), 0);
            K_eff = (int)dmsg.k_eff;
            used_pld = (dmsg.used_pld != 0u);
            if (rank_ != 0) {
                draft_toks.assign(dmsg.toks, dmsg.toks + K_eff);
            }
        } else {
            if (sp.temperature <= 0.0f && pld_enabled_ && try_prompt_lookup(anchor_tok, K_pld_cap, draft_toks)) {
                K_eff = (int)draft_toks.size();
                used_pld = true;
            } else {
                draft_block(anchor_tok, cached_ctx_len_, K, sp, draft_toks, draft_probs);
                K_eff = (int)draft_toks.size();
            }
        }
        stats_.draft_ms += (now_s() - td0) * 1000.0;

        // --- 2. VERIFY [anchor, d_0, ..., d_{K_eff-1}] IN ONE TARGET FORWARD (B = 1 + K_eff) ---
        double tv0 = now_s();
        int B_ver = 1 + K_eff;
        std::vector<uint32_t> ver_ids(B_ver);
        ver_ids[0] = anchor_tok;
        for (int i = 0; i < K_eff; ++i) ver_ids[i + 1] = draft_toks[i];

        target_->forward_tokens(ver_ids.data(), B_ver, cached_ctx_len_, B_ver, nullptr, 0, nullptr, sp.temperature <= 0.0f);

        // Fetch target local top-64 outputs and merge across TP=2
        std::vector<LocalTopKOutput> loc(B_ver), peer(B_ver);
        std::memcpy(loc.data(), target_->topk_local_ptr(), (size_t)B_ver * sizeof(LocalTopKOutput));
        if (world_size_ > 1) {
            rdma_exchange(rdma_, loc.data(), peer.data(), (size_t)B_ver * sizeof(LocalTopKOutput));
        }
        stats_.verify_ms += (now_s() - tv0) * 1000.0;

        // --- 3. EXACT LOSSLESS ACCEPTANCE + BONUS TOKEN (Rank 0 decides & broadcasts) ---
        int n_acc = 0;
        uint32_t bonus_tok = 0;
        if (rank_ == 0) {
            if (sp.temperature <= 0.0f) {
                // Greedy: 100% bitwise identical to --spec off!
                for (int i = 0; i < K_eff; ++i) {
                    uint32_t t_arg = merged_argmax(loc[i], peer[i]);
                    if (t_arg == draft_toks[i]) {
                        n_acc++;
                    } else {
                        bonus_tok = t_arg;
                        break;
                    }
                }
                if (n_acc == K_eff) {
                    bonus_tok = merged_argmax(loc[K_eff], peer[K_eff]);
                }
            } else {
                // Exact Leviathan / Chen lossless rejection sampling!
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                bool rejected = false;
                for (int i = 0; i < K_eff; ++i) {
                    auto p_dist = merged_prob_dist(loc[i], peer[i], sp);
                    const auto& q_dist = draft_probs[i];
                    uint32_t d = draft_toks[i];
                    double p_d = p_dist.count(d) ? p_dist[d] : 0.0;
                    double q_d = q_dist.count(d) ? q_dist.at(d) : 0.0;
                    double alpha = (q_d > 0.0) ? std::min(1.0, p_d / q_d) : 0.0;
                    if (u01(rng_) < alpha) {
                        n_acc++;
                    } else {
                        // Sample from normalized max(0, p - q)
                        std::vector<std::pair<uint32_t, double>> res;
                        double rsum = 0.0;
                        for (const auto& kv : p_dist) {
                            double qv = q_dist.count(kv.first) ? q_dist.at(kv.first) : 0.0;
                            double diff = kv.second - qv;
                            if (diff > 0.0) { res.push_back({kv.first, diff}); rsum += diff; }
                        }
                        if (rsum > 0.0) {
                            double r = u01(rng_) * rsum, acc = 0.0;
                            bonus_tok = res.back().first;
                            for (const auto& kv : res) { acc += kv.second; if (r <= acc) { bonus_tok = kv.first; break; } }
                        } else {
                            bonus_tok = sample_from_map(p_dist);
                        }
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    auto p_last = merged_prob_dist(loc[K_eff], peer[K_eff], sp);
                    bonus_tok = sample_from_map(p_last);
                }
            }
        }
        if (world_size_ > 1) {
            uint32_t msg[2] = {(uint32_t)n_acc, bonus_tok};
            rdma_broadcast(rdma_, msg, sizeof(msg), 0);
            n_acc = (int)msg[0];
            bonus_tok = msg[1];
        }

        // --- 4. COMMIT ACCEPTED TOKENS TO TARGET + INJECT TARGET AUX HIDDENS TO DRAFT KV ---
        update_pld_state(used_pld, n_acc, K_eff);
        int n_commit = n_acc + 1; // [anchor, d_0 .. d_{n_acc-1}]
        target_->append_cached_tokens(ver_ids.data(), n_commit);
        inject_context(target_->aux_concat_gpu(), n_commit, cached_ctx_len_);
        for (int i = 0; i < n_commit; ++i) cached_tokens_.push_back(ver_ids[i]);
        cached_ctx_len_ += n_commit;

        stats_.cycles++;
        stats_.proposed += (uint64_t)K_eff;
        stats_.accepted += (uint64_t)n_acc;
        stats_.emitted += (uint64_t)n_commit;

        std::vector<uint32_t> emitted;
        emitted.reserve((size_t)n_commit);
        for (int i = 0; i < n_acc; ++i) emitted.push_back(draft_toks[i]);
        emitted.push_back(bonus_tok);
        return emitted;
    }

    const DSparkStats& stats() const { return stats_; }
    void reset_stats() { stats_.reset(); }
    int spec_k() const { return spec_k_; }
    float conf_thresh() const { return conf_thresh_; }
    int spec_tree_budget() const { return spec_tree_budget_; }
    float tree_branch_thresh() const { return tree_branch_thresh_; }
    void set_spec_k(int k) { spec_k_ = std::max(1, std::min(BLOCK_SIZE, k)); }
    void set_conf_thresh(float c) { conf_thresh_ = c; }
    void set_spec_tree(int budget, float thresh = 0.06f) {
        spec_tree_budget_ = std::max(0, std::min(16, budget));
        tree_branch_thresh_ = thresh;
    }
    void seed_rng(uint64_t s) { rng_.seed(s ^ 0x2D2A9C317E44B1F3ULL); }

    // Move 37: Zero-Backbone-Cost VanillaMarkov Speculative Tree Step (100% lossless greedy + stochastic!)
    // Runs Ergo-dspark 5L backbone + lm_head ONCE (B=K), builds a confidence-pruned branching tree
    // using ultra-cheap Markov side branches (0 ms for rank-2/3 leaves, ~0.18 ms for depth-2/3 continuations),
    // verifies all B_tree <= 16 nodes in ONE tree-masked target forward pass, and compacts KV in-place!
    std::vector<uint32_t> spec_step_tree(uint32_t anchor_tok, const SampleParams& sp, int max_new_tokens) {
        int K = std::min(spec_k_, std::max(1, max_new_tokens - 1));
        int B_max = std::min(16, std::min(spec_tree_budget_, target_->max_ctx() - cached_ctx_len_));
        // At long contexts (>= 4096), attention is KV-cache bandwidth bound O(B * ctx), so keep linear verify!
        if (B_max <= 2 || cached_ctx_len_ >= 4096) {
            int saved = spec_tree_budget_;
            spec_tree_budget_ = 0;
            auto res = spec_step(anchor_tok, sp, max_new_tokens);
            spec_tree_budget_ = saved;
            return res;
        }

        double td0 = now_s();

        // Tree storage (topological order: node 0 = anchor, nodes 1..K_spine = main spine, K_spine+1.. = branches)
        // Sized to 24 so Escalating 12->8->6-Gram PLD can verify up to K=23 tokens in ONE linear pass!
        uint32_t node_tok[24];
        int32_t node_parent[24];
        uint32_t node_depth[24];
        std::vector<std::unordered_map<uint32_t, double>> node_q; // populated only for T > 0 on rank 0
        if (sp.temperature > 0.0f) node_q.resize(24);

        int B_tree = 1;
        node_tok[0] = anchor_tok;
        node_parent[0] = -1;
        node_depth[0] = 0;
        int K_spine = 0;
        bool is_linear_pld = false;
        int B_pld_max = std::min(24, std::min(std::max(2, max_new_tokens), target_->max_ctx() - cached_ctx_len_));

        if (local_rank0_ && world_size_ > 1) {
            prepare_anchor_and_warm(anchor_tok);
        }

        if (!local_rank0_ || rank_ == 0) {
            // Move 37B R3: Escalating 12->8->6-Gram Prompt-Lookup Hybrid (K=7->15->23, 0.00 ms draft, 100% lossless!)
            std::vector<uint32_t> pld_toks;
            if (sp.temperature <= 0.0f && pld_enabled_ && B_pld_max >= 3 &&
                try_prompt_lookup(anchor_tok, B_pld_max - 1, pld_toks)) {
                is_linear_pld = true;
                for (size_t i = 0; i < pld_toks.size() && B_tree < B_pld_max; ++i) {
                    int nid = B_tree++;
                    node_tok[nid] = pld_toks[i];
                    node_parent[nid] = nid - 1;
                    node_depth[nid] = (uint32_t)nid;
                    K_spine++;
                }
            } else {
                // 1. Run 5-layer draft backbone + lm_head ONCE for [anchor, MASK, ..., MASK] (B = K)
                draft_backbone_and_lmhead(anchor_tok, cached_ctx_len_, K, nullptr);

                // 2. Phase 1: Build main spine using VanillaMarkov + confidence_head early stopping
                TopKEntry spine_top4[BLOCK_SIZE][4];
                std::vector<std::unordered_map<uint32_t, double>> spine_q;
                if (sp.temperature > 0.0f) spine_q.resize(BLOCK_SIZE);
                float p_reach[BLOCK_SIZE];
                uint32_t prev_tok = anchor_tok;
                float cum_conf = 1.0f;

                for (int step = 0; step < K && B_tree < B_max; ++step) {
                    p_reach[step] = cum_conf;
                    uint32_t picked = 0;
                    uint32_t stop_early = 0;
                    float step_c = 1.0f;

                    if (sp.temperature <= 0.0f) {
                        eval_markov_top4(step, prev_tok, spine_top4[step]);
                        picked = spine_top4[step][0].token_id;
                        if (has_conf_head_) {
                            if (draft_rank_ == 0) {
                                step_c = eval_step_confidence(step, prev_tok);
                                float next_cum = cum_conf * step_c;
                                if (conf_thresh_ > 0.0f && step >= 1 && (step_c < conf_thresh_ || next_cum < conf_thresh_ * 0.4f)) {
                                    stop_early = 1u;
                                }
                            }
                            if (draft_ws_ > 1) {
                                struct { uint32_t stop; float c; } bc{stop_early, step_c};
                                rdma_broadcast(rdma_, &bc, sizeof(bc), 0);
                                stop_early = bc.stop;
                                step_c = bc.c;
                            }
                            cum_conf *= step_c;
                        }
                    } else {
                        auto q_dist = eval_markov_full_dist(step, prev_tok, sp);
                        if (draft_rank_ == 0) {
                            picked = sample_from_map(q_dist);
                            if (has_conf_head_) {
                                step_c = eval_step_confidence(step, prev_tok);
                                float next_cum = cum_conf * step_c;
                                if (conf_thresh_ > 0.0f && step >= 1 && (step_c < conf_thresh_ || next_cum < conf_thresh_ * 0.4f)) {
                                    stop_early = 1u;
                                }
                            }
                        }
                        if (draft_ws_ > 1) {
                            struct { uint32_t picked, stop; float c; } bc{picked, stop_early, step_c};
                            rdma_broadcast(rdma_, &bc, sizeof(bc), 0);
                            picked = bc.picked;
                            stop_early = bc.stop;
                            step_c = bc.c;
                        }
                        if (has_conf_head_) cum_conf *= step_c;
                        if (!stop_early && draft_rank_ == 0) spine_q[step] = std::move(q_dist);
                    }

                    if (stop_early) break;

                    int nid = B_tree++;
                    node_tok[nid] = picked;
                    node_parent[nid] = step;
                    node_depth[nid] = (uint32_t)(step + 1);
                    if (sp.temperature > 0.0f && draft_rank_ == 0) node_q[nid] = spine_q[step];
                    K_spine++;
                    prev_tok = picked;
                }

                // 3. Phase 2: Attach Zero-Backbone-Cost VanillaMarkov side branches up to B_max!
                if (sp.temperature <= 0.0f) {
                    struct BranchCand { float score; int step; int rank_idx; };
                    std::vector<BranchCand> cands;
                    cands.reserve((size_t)K_spine * 2);
                    for (int s = 0; s < K_spine; ++s) {
                        float l0 = spine_top4[s][0].logit;
                        float e0 = 1.0f;
                        float e1 = std::exp(std::max(-30.0f, spine_top4[s][1].logit - l0));
                        float e2 = std::exp(std::max(-30.0f, spine_top4[s][2].logit - l0));
                        float e3 = std::exp(std::max(-30.0f, spine_top4[s][3].logit - l0));
                        float inv = 1.0f / (e0 + e1 + e2 + e3);
                        float sc2 = p_reach[s] * (e1 * inv);
                        float sc3 = p_reach[s] * (e2 * inv);
                        if (sc2 >= tree_branch_thresh_ && spine_top4[s][1].token_id != spine_top4[s][0].token_id) {
                            cands.push_back({sc2, s, 1});
                        }
                        if (sc3 >= tree_branch_thresh_ * 1.25f &&
                            spine_top4[s][2].token_id != spine_top4[s][0].token_id &&
                            spine_top4[s][2].token_id != spine_top4[s][1].token_id) {
                            cands.push_back({sc3, s, 2});
                        }
                    }
                    std::sort(cands.begin(), cands.end(), [](const BranchCand& a, const BranchCand& b) {
                        if (std::fabs(a.score - b.score) > 1e-6f) return a.score > b.score;
                        if (a.step != b.step) return a.step < b.step;
                        return a.rank_idx < b.rank_idx;
                    });

                    for (const auto& bc : cands) {
                        if (B_tree >= B_max) break;
                        int s = bc.step;
                        uint32_t alt_tok = spine_top4[s][bc.rank_idx].token_id;
                        int u = B_tree++;
                        node_tok[u] = alt_tok;
                        node_parent[u] = s;
                        node_depth[u] = (uint32_t)(s + 1);

                        if (bc.rank_idx == 1 && s + 1 < K && B_tree < B_max &&
                            s + 1 < max_new_tokens - 1 && bc.score >= tree_branch_thresh_ * 1.05f) {
                            TopKEntry c4[4];
                            eval_markov_top4(s + 1, alt_tok, c4);
                            int v = B_tree++;
                            node_tok[v] = c4[0].token_id;
                            node_parent[v] = u;
                            node_depth[v] = (uint32_t)(s + 2);

                            float cl0 = c4[0].logit;
                            float ce1 = std::exp(std::max(-30.0f, c4[1].logit - cl0));
                            float ce2 = std::exp(std::max(-30.0f, c4[2].logit - cl0));
                            float ce3 = std::exp(std::max(-30.0f, c4[3].logit - cl0));
                            float p_c0 = 1.0f / (1.0f + ce1 + ce2 + ce3);
                            if (bc.score * p_c0 >= tree_branch_thresh_ * 1.35f &&
                                s + 2 < K && B_tree < B_max && s + 2 < max_new_tokens - 1) {
                                TopKEntry c4_2[4];
                                eval_markov_top4(s + 2, c4[0].token_id, c4_2);
                                int w = B_tree++;
                                node_tok[w] = c4_2[0].token_id;
                                node_parent[w] = v;
                                node_depth[w] = (uint32_t)(s + 3);
                            }
                        }
                    }
                } else {
                    struct StochCand { float score; int step; uint32_t alt_tok; std::unordered_map<uint32_t, double> q_rem; };
                    std::vector<StochCand> scands;
                    if (draft_rank_ == 0) {
                        for (int s = 0; s < K_spine; ++s) {
                            uint32_t d1 = node_tok[s + 1];
                            const auto& qs = spine_q[s];
                            double p1 = qs.count(d1) ? qs.at(d1) : 0.0;
                            double rem = 1.0 - p1;
                            float sc = p_reach[s] * (float)rem;
                            if (rem >= 0.08 && sc >= tree_branch_thresh_) {
                                std::unordered_map<uint32_t, double> q2;
                                q2.reserve(qs.size() * 2);
                                for (const auto& kv : qs) {
                                    if (kv.first != d1) q2[kv.first] = kv.second / rem;
                                }
                                if (!q2.empty()) {
                                    uint32_t d2 = sample_from_map(q2);
                                    scands.push_back({sc, s, d2, std::move(q2)});
                                }
                            }
                        }
                        std::sort(scands.begin(), scands.end(), [](const StochCand& a, const StochCand& b) {
                            return a.score > b.score;
                        });
                    }

                    if (draft_rank_ == 0) {
                        for (auto& sc : scands) {
                            if (B_tree >= B_max) break;
                            int u = B_tree++;
                            node_tok[u] = sc.alt_tok;
                            node_parent[u] = sc.step;
                            node_depth[u] = (uint32_t)(sc.step + 1);
                            node_q[u] = std::move(sc.q_rem);

                            if (sc.step + 1 < K && B_tree < B_max && sc.step + 1 < max_new_tokens - 1 &&
                                sc.score >= tree_branch_thresh_ * 1.2f) {
                                uint32_t job[3] = {1u, (uint32_t)(sc.step + 1), sc.alt_tok};
                                if (draft_ws_ > 1) rdma_broadcast(rdma_, job, sizeof(job), 0);
                                auto q_cont = eval_markov_full_dist(sc.step + 1, sc.alt_tok, sp);
                                uint32_t d_next = sample_from_map(q_cont);
                                int v = B_tree++;
                                node_tok[v] = d_next;
                                node_parent[v] = u;
                                node_depth[v] = (uint32_t)(sc.step + 2);
                                node_q[v] = std::move(q_cont);
                            }
                        }
                        uint32_t done_job[3] = {0u, 0u, 0u};
                        if (draft_ws_ > 1) rdma_broadcast(rdma_, done_job, sizeof(done_job), 0);
                    } else {
                        while (true) {
                            uint32_t job[3] = {0u, 0u, 0u};
                            rdma_broadcast(rdma_, job, sizeof(job), 0);
                            if (job[0] == 0u) break;
                            (void)eval_markov_full_dist((int)job[1], job[2], sp);
                        }
                    }

                    if (draft_ws_ > 1) {
                        struct { int32_t B_tree; uint32_t tok[16]; int32_t par[16]; } tmsg{};
                        tmsg.B_tree = B_tree;
                        for (int i = 0; i < B_tree; ++i) { tmsg.tok[i] = node_tok[i]; tmsg.par[i] = node_parent[i]; }
                        rdma_broadcast(rdma_, &tmsg, sizeof(tmsg), 0);
                        B_tree = tmsg.B_tree;
                        for (int i = 0; i < B_tree; ++i) {
                            node_tok[i] = tmsg.tok[i];
                            node_parent[i] = tmsg.par[i];
                            node_depth[i] = (node_parent[i] < 0) ? 0u : (node_depth[node_parent[i]] + 1u);
                        }
                    }
                }
            }
        }

        // Move 37A: ONE single broadcast syncs Rank 0's local tree/PLD draft to Rank 1!
        if (local_rank0_ && world_size_ > 1) {
            struct { int32_t B_tree; uint32_t is_lin; uint32_t tok[24]; int32_t par[24]; } tmsg{};
            if (rank_ == 0) {
                tmsg.B_tree = B_tree;
                tmsg.is_lin = is_linear_pld ? 1u : 0u;
                for (int i = 0; i < B_tree; ++i) { tmsg.tok[i] = node_tok[i]; tmsg.par[i] = node_parent[i]; }
            }
            rdma_broadcast(rdma_, &tmsg, sizeof(tmsg), 0);
            B_tree = tmsg.B_tree;
            is_linear_pld = (tmsg.is_lin != 0u);
            for (int i = 0; i < B_tree; ++i) {
                node_tok[i] = tmsg.tok[i];
                node_parent[i] = tmsg.par[i];
                node_depth[i] = (node_parent[i] < 0) ? 0u : (node_depth[node_parent[i]] + 1u);
            }
        }
        stats_.draft_ms += (now_s() - td0) * 1000.0;

        // 4. Build TreeMask (only for non-linear tree, B_tree <= 16) & verify ALL B_tree nodes in ONE target forward pass!
        TreeMask tm{};
        if (!is_linear_pld) {
            for (int i = 0; i < B_tree; ++i) {
                tm.pos[i] = (uint32_t)cached_ctx_len_ + node_depth[i];
                tm.anc_mask[i] = (node_parent[i] < 0) ? 1u : (tm.anc_mask[node_parent[i]] | (1u << i));
            }
        }

        double tv0 = now_s();
        target_->forward_tokens(node_tok, B_tree, cached_ctx_len_, B_tree, is_linear_pld ? nullptr : &tm, 0, nullptr, sp.temperature <= 0.0f);
        std::vector<LocalTopKOutput> loc(B_tree), peer(B_tree);
        std::memcpy(loc.data(), target_->topk_local_ptr(), (size_t)B_tree * sizeof(LocalTopKOutput));
        if (world_size_ > 1) {
            rdma_exchange(rdma_, loc.data(), peer.data(), (size_t)B_tree * sizeof(LocalTopKOutput));
        }
        stats_.verify_ms += (now_s() - tv0) * 1000.0;

        // 5. Exact Lossless Tree Verification Walk on Rank 0!
        std::vector<uint32_t> win_idx;
        std::vector<uint32_t> emitted;
        bool branch_won = false;

        if (rank_ == 0) {
            std::vector<int> children[24];
            for (int i = 1; i < B_tree; ++i) {
                children[node_parent[i]].push_back(i);
            }
            int cur = 0;
            win_idx.push_back(0u);

            if (sp.temperature <= 0.0f) {
                while (true) {
                    uint32_t t_arg = merged_argmax(loc[cur], peer[cur]);
                    int matched = -1;
                    for (int ch : children[cur]) {
                        if (node_tok[ch] == t_arg) { matched = ch; break; }
                    }
                    emitted.push_back(t_arg);
                    if (matched >= 0 && (int)emitted.size() < max_new_tokens) {
                        if (matched > K_spine) branch_won = true;
                        win_idx.push_back((uint32_t)matched);
                        cur = matched;
                    } else {
                        break;
                    }
                }
            } else {
                // Exact SpecInfer / Sequoia sequential residual tree rejection sampling!
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                while (true) {
                    auto p_cur = merged_prob_dist(loc[cur], peer[cur], sp);
                    int matched = -1;
                    for (int ch : children[cur]) {
                        const auto& q_c = node_q[ch];
                        uint32_t d = node_tok[ch];
                        double p_d = p_cur.count(d) ? p_cur[d] : 0.0;
                        double q_d = q_c.count(d) ? q_c.at(d) : 0.0;
                        double alpha = (q_d > 0.0) ? std::min(1.0, p_d / q_d) : 0.0;
                        if (u01(rng_) < alpha) {
                            matched = ch;
                            break;
                        }
                        std::unordered_map<uint32_t, double> p_next;
                        p_next.reserve(p_cur.size() * 2);
                        double rsum = 0.0;
                        for (const auto& kv : p_cur) {
                            double qv = q_c.count(kv.first) ? q_c.at(kv.first) : 0.0;
                            double diff = kv.second - qv;
                            if (diff > 0.0) { p_next[kv.first] = diff; rsum += diff; }
                        }
                        if (rsum > 1e-15) {
                            for (auto& kv : p_next) kv.second /= rsum;
                            p_cur = std::move(p_next);
                        }
                    }
                    if (matched >= 0) {
                        uint32_t tok = node_tok[matched];
                        emitted.push_back(tok);
                        if ((int)emitted.size() < max_new_tokens) {
                            if (matched > K_spine) branch_won = true;
                            win_idx.push_back((uint32_t)matched);
                            cur = matched;
                        } else {
                            break;
                        }
                    } else {
                        emitted.push_back(sample_from_map(p_cur));
                        break;
                    }
                }
            }
        }

        // Broadcast winning path (n_commit, win_idx[0..23], last_emitted_tok) to Rank 1
        struct { uint32_t n_commit, last_tok, branch_won; uint32_t win_idx[24]; } wmsg{};
        if (rank_ == 0) {
            wmsg.n_commit = (uint32_t)win_idx.size();
            wmsg.last_tok = emitted.back();
            wmsg.branch_won = branch_won ? 1u : 0u;
            for (uint32_t i = 0; i < wmsg.n_commit; ++i) wmsg.win_idx[i] = win_idx[i];
        }
        if (world_size_ > 1) {
            rdma_broadcast(rdma_, &wmsg, sizeof(wmsg), 0);
        }
        int n_commit = (int)wmsg.n_commit;
        if (rank_ != 0) {
            win_idx.assign(wmsg.win_idx, wmsg.win_idx + n_commit);
            emitted.clear();
            for (int i = 1; i < n_commit; ++i) emitted.push_back(node_tok[win_idx[i]]);
            emitted.push_back(wmsg.last_tok);
            branch_won = (wmsg.branch_won != 0u);
        }

        update_pld_state(is_linear_pld, n_commit - 1, B_tree - 1);

        // 6. Compact target KV cache & s_aux_buf_ (0.00 ms no-op if winning path stayed on main spine!)
        target_->compact_tree_kv_and_aux(cached_ctx_len_, win_idx.data(), n_commit);
        std::vector<uint32_t> commit_toks((size_t)n_commit);
        for (int i = 0; i < n_commit; ++i) commit_toks[i] = node_tok[win_idx[i]];
        target_->append_cached_tokens(commit_toks.data(), n_commit);
        inject_context(target_->aux_concat_gpu(), n_commit, cached_ctx_len_);
        for (int i = 0; i < n_commit; ++i) cached_tokens_.push_back(commit_toks[i]);
        cached_ctx_len_ += n_commit;

        stats_.cycles++;
        stats_.proposed += (uint64_t)(B_tree - 1);
        stats_.accepted += (uint64_t)(n_commit - 1);
        stats_.emitted += (uint64_t)n_commit;
        stats_.tree_nodes_total += (uint64_t)B_tree;
        if (branch_won) stats_.tree_branch_wins++;

        return emitted;
    }

    struct DraftStageProfile {
        double l5_ms = 0.0;
        double lmhead_ms = 0.0;
        double markov_ms = 0.0;
    };
    struct OracleStep {
        uint32_t cands[4];
        float logits[4];
        float conf;
    };

    // Fused Markov + Top-4 evaluation on already-computed s_base_logits_[step] (0 RDMA in local-rank0 mode!)
    void eval_markov_top4(int step, uint32_t prev_tok, TopKEntry out_top4[4]) {
        uint64_t base_row_gpu = s_base_logits_.gpu_addr + (uint64_t)step * (uint64_t)v_loc_ * 4ull;
        mm_cmd_set_bank(ctx_, target_->split_banks() ? 2 : 0);
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        {
            struct { uint32_t V_loc, rank, prev_tok, vocab_off; } pm{
                (uint32_t)v_loc_, (uint32_t)MARKOV_RANK, prev_tok, (uint32_t)(draft_rank_ * v_loc_)};
            if (draft_markov_q8_ && w_markov_w2_q8_.gpu_addr) {
                target_->dispatch_1d_pub(pso_markov_t4p1_q8_,
                                         {base_row_gpu, w_markov_w1_.gpu_addr, w_markov_w2_q8_.gpu_addr,
                                          w_markov_w2_sc_.gpu_addr, s_top4_part_.gpu_addr},
                                         &pm, sizeof(pm), 256, 1, 1, 128, 1, 1);
            } else {
                target_->dispatch_1d_pub(pso_markov_t4p1_,
                                         {base_row_gpu, w_markov_w1_.gpu_addr, w_markov_w2_.gpu_addr, s_top4_part_.gpu_addr},
                                         &pm, sizeof(pm), 256, 1, 1, 128, 1, 1);
            }
            mm_enc_barrier(ctx_);
        }
        {
            target_->dispatch_1d_pub(pso_markov_t4p2_,
                                     {s_top4_part_.gpu_addr, s_top4_out_.gpu_addr},
                                     nullptr, 0, 1, 1, 1, 256, 1, 1);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        TopKEntry loc4[4], peer4[4];
        std::memcpy(loc4, s_top4_out_.cpu_ptr, 4 * sizeof(TopKEntry));
        if (draft_ws_ > 1) {
            rdma_exchange(rdma_, loc4, peer4, 4 * sizeof(TopKEntry));
            TopKEntry merged[8];
            for (int i = 0; i < 4; ++i) { merged[i] = loc4[i]; merged[4 + i] = peer4[i]; }
            std::sort(merged, merged + 8, [](const TopKEntry& a, const TopKEntry& b) {
                return (a.logit != b.logit) ? (a.logit > b.logit) : (a.token_id < b.token_id);
            });
            for (int i = 0; i < 4; ++i) out_top4[i] = merged[i];
        } else {
            for (int i = 0; i < 4; ++i) out_top4[i] = loc4[i];
        }
    }

    // Single Markov branch top-1 evaluation on already-computed s_base_logits_[step]
    uint32_t eval_markov_branch_top1(int step, uint32_t prev_tok) {
        TopKEntry top4[4];
        eval_markov_top4(step, prev_tok, top4);
        return top4[0].token_id;
    }

    // Stage 0 read-only oracle step (greedy T=0, full K without early exit, collects top-4 + conf + depth-2 cont)
    std::vector<uint32_t> spec_step_probe(uint32_t anchor_tok, int max_new_tokens,
                                          std::vector<OracleStep>& out_oracle,
                                          int& out_n_acc, uint32_t& out_bonus,
                                          uint32_t& out_target0, uint32_t& out_cont_tok,
                                          bool& out_has_cont, DraftStageProfile& prof) {
        out_oracle.clear();
        out_n_acc = 0;
        out_bonus = 0;
        out_target0 = 0;
        out_cont_tok = 0;
        out_has_cont = false;

        int K = std::min(spec_k_, std::max(1, max_new_tokens - 1));
        if (max_new_tokens <= 1) {
            SampleParams sp{0.0f, 0.99f, 0, 42};
            uint32_t tok = target_->decode_step_and_sample(anchor_tok, sp);
            inject_context(target_->aux_concat_gpu(), 1, cached_ctx_len_);
            cached_tokens_.push_back(anchor_tok);
            cached_ctx_len_ += 1;
            out_target0 = tok;
            out_bonus = tok;
            return {tok};
        }

        double td0 = now_s();
        std::vector<uint32_t> draft_toks;
        std::vector<std::unordered_map<uint32_t, double>> dummy_probs;
        SampleParams sp{0.0f, 0.99f, 0, 42};
        float saved_conf = conf_thresh_;
        conf_thresh_ = 0.0f; // probe full K
        draft_block(anchor_tok, cached_ctx_len_, K, sp, draft_toks, dummy_probs, &out_oracle, &prof);
        conf_thresh_ = saved_conf;
        int K_eff = (int)draft_toks.size();
        stats_.draft_ms += (now_s() - td0) * 1000.0;

        double tv0 = now_s();
        int B_ver = 1 + K_eff;
        std::vector<uint32_t> ver_ids(B_ver);
        ver_ids[0] = anchor_tok;
        for (int i = 0; i < K_eff; ++i) ver_ids[i + 1] = draft_toks[i];
        target_->forward_tokens(ver_ids.data(), B_ver, cached_ctx_len_, B_ver, nullptr, 0, nullptr, sp.temperature <= 0.0f);

        std::vector<LocalTopKOutput> loc(B_ver), peer(B_ver);
        std::memcpy(loc.data(), target_->topk_local_ptr(), (size_t)B_ver * sizeof(LocalTopKOutput));
        if (world_size_ > 1) {
            rdma_exchange(rdma_, loc.data(), peer.data(), (size_t)B_ver * sizeof(LocalTopKOutput));
        }
        stats_.verify_ms += (now_s() - tv0) * 1000.0;

        int n_acc = 0;
        uint32_t bonus_tok = 0;
        uint32_t target0 = 0;
        if (rank_ == 0) {
            target0 = merged_argmax(loc[0], peer[0]);
            for (int i = 0; i < K_eff; ++i) {
                uint32_t t_arg = merged_argmax(loc[i], peer[i]);
                if (t_arg == draft_toks[i]) {
                    n_acc++;
                } else {
                    bonus_tok = t_arg;
                    break;
                }
            }
            if (n_acc == K_eff) {
                bonus_tok = merged_argmax(loc[K_eff], peer[K_eff]);
            }
        }
        uint32_t do_cont = 0;
        if (rank_ == 0 && n_acc < K_eff && n_acc + 1 < K_eff &&
            (int)out_oracle.size() > n_acc && bonus_tok == out_oracle[n_acc].cands[1]) {
            do_cont = 1u;
        }
        if (world_size_ > 1) {
            uint32_t msg[4] = {(uint32_t)n_acc, bonus_tok, target0, do_cont};
            rdma_broadcast(rdma_, msg, sizeof(msg), 0);
            n_acc = (int)msg[0];
            bonus_tok = msg[1];
            target0 = msg[2];
            do_cont = msg[3];
        }
        if (do_cont) {
            out_cont_tok = eval_markov_branch_top1(n_acc + 1, bonus_tok);
            out_has_cont = true;
        }

        out_n_acc = n_acc;
        out_bonus = bonus_tok;
        out_target0 = target0;

        int n_commit = n_acc + 1;
        target_->append_cached_tokens(ver_ids.data(), n_commit);
        inject_context(target_->aux_concat_gpu(), n_commit, cached_ctx_len_);
        for (int i = 0; i < n_commit; ++i) cached_tokens_.push_back(ver_ids[i]);
        cached_ctx_len_ += n_commit;

        stats_.cycles++;
        stats_.proposed += (uint64_t)K_eff;
        stats_.accepted += (uint64_t)n_acc;
        stats_.emitted += (uint64_t)n_commit;

        std::vector<uint32_t> emitted;
        emitted.reserve((size_t)n_commit);
        for (int i = 0; i < n_acc; ++i) emitted.push_back(draft_toks[i]);
        emitted.push_back(bonus_tok);
        return emitted;
    }

private:
    static double now_s() {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
    }

    static inline float bf16_to_f32(uint16_t b) {
        uint32_t u = ((uint32_t)b) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }

    uint32_t merged_argmax(const LocalTopKOutput& loc, const LocalTopKOutput& peer) const {
        TopKEntry best = loc.entries[0];
        if (world_size_ > 1) {
            const TopKEntry& pb = peer.entries[0];
            if (pb.logit > best.logit || (pb.logit == best.logit && pb.token_id < best.token_id)) {
                best = pb;
            }
        }
        return best.token_id;
    }

    static inline void f32_to_bf16_rne(const float* src, uint16_t* dst, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t u;
            std::memcpy(&u, &src[i], 4);
            uint32_t lsb = (u >> 16) & 1u;
            dst[i] = (uint16_t)((u + 0x7FFFu + lsb) >> 16);
        }
    }

    // Move 37A: Sync single anchor embedding (only if anchor >= v_local) & launch non-blocking Rank-1 GPU keepalive!
    void prepare_anchor_and_warm(uint32_t anchor_tok) {
        const uint32_t vl = (uint32_t)target_->weights().v_local;
        if (anchor_tok < vl) {
            if (rank_ == 0) {
                const float* emb = (const float*)target_->weights().tok_embeddings.cpu_ptr + (size_t)anchor_tok * (size_t)H;
                f32_to_bf16_rne(emb, anchor_emb_bf16_.data(), (size_t)H);
            }
        } else {
            if (rank_ == 1) {
                const float* emb = (const float*)target_->weights().tok_embeddings.cpu_ptr + (size_t)(anchor_tok - vl) * (size_t)H;
                f32_to_bf16_rne(emb, anchor_emb_bf16_.data(), (size_t)H);
            }
            rdma_broadcast(rdma_, anchor_emb_bf16_.data(), (size_t)H * 2u, 1);
        }
        if (rank_ == 1) {
            target_->warm_gpu_async(warm_layers_);
        }
    }

    // Move 37B R3: Escalating Longest-Suffix-Match 12->8->6-Gram Prompt-Lookup Hybrid
    // (<10 us CPU scan, 0.00 ms draft on match, escalates K = 7 -> 15 -> 23 on verbatim streaks!)
    bool try_prompt_lookup(uint32_t anchor_tok, int max_K, std::vector<uint32_t>& out) const {
        const size_t n = cached_tokens_.size();
        if (n < 8u || max_K < 2) return false;
        const size_t win = 32768u;
        const size_t start_i = n - 2u;

        auto find_ng = [&](size_t NG, int cap_k) -> bool {
            if (n < NG + 2u) return false;
            const size_t min_i = (n > win) ? (n - win) : (NG - 1u);
            for (size_t i = start_i; i >= min_i; --i) {
                if (cached_tokens_[i] == anchor_tok) {
                    bool ok = true;
                    for (size_t g = 1u; g < NG; ++g) {
                        if (cached_tokens_[i - g] != cached_tokens_[n - g]) { ok = false; break; }
                    }
                    if (ok) {
                        size_t avail = std::min((size_t)std::min(max_K, cap_k), n - (i + 1u));
                        if (avail >= 2u) {
                            out.resize(avail);
                            for (size_t k = 0; k < avail; ++k) out[k] = cached_tokens_[i + 1u + k];
                            return true;
                        }
                    }
                }
                if (i == min_i) break;
            }
            return false;
        };

        if (find_ng(12u, 23)) return true;
        if (find_ng(8u, (pld_streak_ >= 1) ? 23 : 15)) return true;
        if (pld_cooldown_ <= 0) {
            int cap6 = (pld_streak_ >= 2) ? 23 : ((pld_streak_ >= 1) ? 15 : 7);
            if (find_ng(6u, cap6)) return true;
        }
        return false;
    }

    void update_pld_state(bool used_pld, int n_acc, int k_prop) {
        if (used_pld) {
            if (n_acc >= 4 || (k_prop > 0 && n_acc == k_prop)) {
                pld_streak_ = std::min(pld_streak_ + 1, 8);
                pld_cooldown_ = 0;
            } else if (n_acc < 2) {
                pld_streak_ = 0;
                pld_cooldown_ = 16;
            } else {
                pld_streak_ = 0;
            }
        } else {
            if (pld_cooldown_ > 0) pld_cooldown_--;
            pld_streak_ = 0;
        }
    }

    std::unordered_map<uint32_t, double> merged_prob_dist(const LocalTopKOutput& loc,
                                                          const LocalTopKOutput& peer,
                                                          const SampleParams& sp,
                                                          bool merge_peer = true) const {
        std::vector<TopKEntry> cands;
        cands.reserve(128);
        for (uint32_t i = 0; i < loc.count; ++i) cands.push_back(loc.entries[i]);
        if (merge_peer && world_size_ > 1) {
            for (uint32_t i = 0; i < peer.count; ++i) cands.push_back(peer.entries[i]);
        }
        std::sort(cands.begin(), cands.end(), [](const TopKEntry& a, const TopKEntry& b) {
            return (a.logit != b.logit) ? (a.logit > b.logit) : (a.token_id < b.token_id);
        });
        float gmax = cands[0].logit;
        double inv_t = 1.0 / (double)sp.temperature;
        std::vector<double> probs(cands.size());
        double total_p = 0.0;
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
        std::unordered_map<uint32_t, double> dist;
        dist.reserve((size_t)kept * 2);
        for (int i = 0; i < kept; ++i) {
            dist[cands[i].token_id] = probs[i] / norm;
        }
        return dist;
    }

    uint32_t sample_from_map(const std::unordered_map<uint32_t, double>& dist) {
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        double r = u01(rng_), acc = 0.0;
        uint32_t last = 0;
        for (const auto& kv : dist) {
            last = kv.first;
            acc += kv.second;
            if (r <= acc) return kv.first;
        }
        return last;
    }

    // Score step confidence on CPU (<5 us) using confidence_head.proj(concat(h_final[step], markov_w1[prev_tok]))
    float eval_step_confidence(int step, uint32_t prev_tok) const {
        if (!has_conf_head_) return 1.0f;
        const uint16_t* h_row = (const uint16_t*)s_blk_x_.cpu_ptr + (size_t)step * H;
        const uint16_t* m_row = (const uint16_t*)w_markov_w1_.cpu_ptr + (size_t)prev_tok * MARKOV_RANK;
        float acc = conf_b_;
        for (int i = 0; i < H; ++i) acc += bf16_to_f32(h_row[i]) * conf_w_[i];
        for (int i = 0; i < MARKOV_RANK; ++i) acc += bf16_to_f32(m_row[i]) * conf_w_[H + i];
        return 1.0f / (1.0f + std::exp(-acc));
    }

    std::unordered_map<uint32_t, double> eval_markov_full_dist(int step, uint32_t prev_tok, const SampleParams& sp) {
        uint64_t base_row_gpu = s_base_logits_.gpu_addr + (uint64_t)step * (uint64_t)v_loc_ * 4ull;
        mm_cmd_set_bank(ctx_, target_->split_banks() ? 2 : 0);
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (draft_markov_q8_ && w_markov_w2_q8_.gpu_addr && pso_markov_t64p2_) {
            struct { uint32_t V_loc, rank, prev_tok, vocab_off; } pm{
                (uint32_t)v_loc_, (uint32_t)MARKOV_RANK, prev_tok, (uint32_t)(draft_rank_ * v_loc_)};
            target_->dispatch_1d_pub(pso_markov_t4p1_q8_,
                                     {base_row_gpu, w_markov_w1_.gpu_addr, w_markov_w2_q8_.gpu_addr,
                                      w_markov_w2_sc_.gpu_addr, s_top4_part_.gpu_addr},
                                     &pm, sizeof(pm), 256, 1, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
            target_->dispatch_1d_pub(pso_markov_t64p2_,
                                     {s_top4_part_.gpu_addr, target_->s_topk_local_gpu()},
                                     nullptr, 0, 1, 1, 1, 1024, 1, 1);
        } else {
            {
                struct { uint32_t V_loc, rank, prev_tok, pad; } pm{
                    (uint32_t)v_loc_, (uint32_t)MARKOV_RANK, prev_tok, 0u};
                target_->dispatch_1d_pub(pso_markov_add_,
                                         {base_row_gpu, w_markov_w1_.gpu_addr, w_markov_w2_.gpu_addr, s_step_logits_.gpu_addr},
                                         &pm, sizeof(pm), ((uint32_t)v_loc_ + 7u) / 8u, 1, 1, 64, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                struct { uint32_t M, V_local, vocab_offset, k_out; } pt{
                    1u, (uint32_t)v_loc_, (uint32_t)(draft_rank_ * v_loc_), 64u};
                target_->dispatch_1d_pub(target_->pso_topk_local(),
                                         {s_step_logits_.gpu_addr, target_->s_topk_local_gpu()},
                                         &pt, sizeof(pt), 1, 1, 1, 1024, 1, 1);
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        LocalTopKOutput loc{}, peer{};
        std::memcpy(&loc, target_->topk_local_ptr(), sizeof(LocalTopKOutput));
        if (draft_ws_ > 1) {
            rdma_exchange(rdma_, &loc, &peer, sizeof(LocalTopKOutput));
        }
        return merged_prob_dist(loc, peer, sp, /*merge_peer=*/(draft_ws_ > 1));
    }

    void draft_backbone_and_lmhead(uint32_t anchor_tok, int ctx_len, int K, DraftStageProfile* dprof) {
        if (local_rank0_ && rank_ != 0) return;
        double t_stage = dprof ? now_s() : 0.0;
        // 1. Build draft block input IDs [anchor_tok, MASK, ..., MASK] (B = K <= 8; causal so prefix of 8 is identical!)
        const int B = K;
        uint32_t* tids = (uint32_t*)s_blk_toks_.cpu_ptr;
        tids[0] = anchor_tok;
        for (int i = 1; i < B; ++i) tids[i] = MASK_TOKEN_ID;

        const bool use_small = (B >= 7 && B < 16);
        const int qkv_dim = (hq_loc_ + 2 * hk_loc_) * D;
        const uint64_t rdma_send_gpu = (draft_ws_ > 1) ? mm_buf_gpu_addr(target_->buf_rdma_send()) : s_blk_delta_.gpu_addr;
        const uint64_t rdma_recv_gpu = (draft_ws_ > 1) ? mm_buf_gpu_addr(target_->buf_rdma_recv()) : s_blk_delta_.gpu_addr;

        // Embed [B] -> s_blk_h_ [B, H] BF16 (ZERO RDMA in local-rank0 mode!)
        if (local_rank0_) {
            uint16_t* dst = (uint16_t*)s_blk_h_.cpu_ptr;
            std::memcpy(dst, anchor_emb_bf16_.data(), (size_t)H * 2u);
            for (int b = 1; b < B; ++b) {
                std::memcpy(dst + (size_t)b * (size_t)H, mask_emb_bf16_.data(), (size_t)H * 2u);
            }
        } else {
            std::vector<float> emb_f32((size_t)B * (size_t)H);
            target_->gather_embeddings_f32(tids, B, emb_f32.data());
            f32_to_bf16_rne(emb_f32.data(), (uint16_t*)s_blk_h_.cpu_ptr, (size_t)B * (size_t)H);
        }

        auto encode_q4_bf16 = [&](uint64_t A, const Slice& wq, const Slice& ws, uint64_t C, int M, int N, int K_in) {
            struct { uint32_t M, N, K, flags; } p{(uint32_t)M, (uint32_t)N, (uint32_t)K_in, 0u};
            MMPipeline* pso = (M == 8) ? pso_q4_m8_2r_ : pso_q4_mb_;
            uint32_t tg = (M == 8) ? 128u : 64u;
            target_->dispatch_1d_pub(pso, {A, wq.gpu_addr, ws.gpu_addr, C}, &p, sizeof(p),
                                     ((uint32_t)N + 3u) / 4u, 1, 1, tg, 1, 1);
        };

        auto encode_draft_attn = [&](int l, uint64_t o_dst_gpu) {
            const auto& lw = layers_[l];
            if (draft_q4_) {
                encode_q4_bf16(s_blk_x_.gpu_addr, lw.wqkv_q, lw.wqkv_s, s_blk_qkv_.gpu_addr, B, qkv_dim, H);
            } else {
                target_->encode_bf16_matmul_pub(s_blk_x_.gpu_addr, lw.wqkv.gpu_addr, s_blk_qkv_.gpu_addr,
                                                B, qkv_dim, H, false, false, use_small);
            }
            mm_enc_barrier(ctx_);
            {
                struct { uint32_t B, HQ, HK, pos_off, kv_cap, pad; float theta, eps; } pq{
                    (uint32_t)B, (uint32_t)hq_loc_, (uint32_t)hk_loc_,
                    (uint32_t)ctx_len, (uint32_t)KV_CAP, 0u, ROPE_THETA, RMS_EPS};
                target_->dispatch_1d_pub(pso_blk_qk_rope_,
                                         {s_blk_qkv_.gpu_addr, lw.q_norm.gpu_addr, lw.k_norm.gpu_addr,
                                          s_blk_q_.gpu_addr, s_blk_k_.gpu_addr, s_blk_v_.gpu_addr},
                                         &pq, sizeof(pq), (uint32_t)(hq_loc_ + hk_loc_), (uint32_t)B, 1, 32, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                uint32_t eff_kv = std::min((uint32_t)(ctx_len + B), (uint32_t)WINDOW_SIZE);
                uint32_t max_sp = (eff_kv > 4096u) ? 64u : 32u;
                uint32_t num_splits = std::max(1u, std::min(max_sp, (eff_kv + 63u) / 64u));
                float scale = 1.0f / std::sqrt((float)D);
                struct { uint32_t B, HQ, HK, ctx_len, kv_cap, win, is_causal, num_splits; float scale; uint32_t pad; } pa{
                    (uint32_t)B, (uint32_t)hq_loc_, (uint32_t)hk_loc_, (uint32_t)ctx_len,
                    (uint32_t)KV_CAP, (uint32_t)WINDOW_SIZE, 1u, num_splits, scale, 0u};
                if (hq_loc_ == hk_loc_ * 8) {
                    target_->dispatch_1d_pub(pso_attn_gqa8_sk_,
                                             {s_blk_q_.gpu_addr, k_caches_[l].gpu_addr, v_caches_[l].gpu_addr,
                                              s_blk_k_.gpu_addr, s_blk_v_.gpu_addr,
                                              target_->s_part_out_gpu(), target_->s_part_ml_gpu()},
                                             &pa, sizeof(pa), (uint32_t)hk_loc_, (uint32_t)B, num_splits, 256, 1, 1);
                } else {
                    target_->dispatch_1d_pub(pso_attn_sk_,
                                             {s_blk_q_.gpu_addr, k_caches_[l].gpu_addr, v_caches_[l].gpu_addr,
                                              s_blk_k_.gpu_addr, s_blk_v_.gpu_addr,
                                              target_->s_part_out_gpu(), target_->s_part_ml_gpu()},
                                             &pa, sizeof(pa), (uint32_t)hq_loc_, (uint32_t)B, num_splits, 128, 1, 1);
                }
                mm_enc_barrier(ctx_);
                target_->dispatch_1d_pub(target_->pso_flash_dec_red(),
                                         {target_->s_part_out_gpu(), target_->s_part_ml_gpu(), s_blk_attn_.gpu_addr},
                                         &pa, sizeof(pa), (uint32_t)hq_loc_, (uint32_t)B, 1, 32, 1, 1);
                mm_enc_barrier(ctx_);
            }
            if (draft_q4_) {
                encode_q4_bf16(s_blk_attn_.gpu_addr, lw.wo_q, lw.wo_s, o_dst_gpu, B, H, hq_loc_ * D);
            } else {
                target_->encode_bf16_matmul_pub(s_blk_attn_.gpu_addr, lw.wo.gpu_addr, o_dst_gpu,
                                                B, H, hq_loc_ * D, false, false, use_small);
            }
        };

        auto encode_draft_mlp = [&](int l, uint64_t d_dst_gpu) {
            const auto& lw = layers_[l];
            if (draft_q4_) {
                encode_q4_bf16(s_blk_x_.gpu_addr, lw.w_gate_q, lw.w_gate_s, s_blk_gate_.gpu_addr, B, i_loc_, H);
                encode_q4_bf16(s_blk_x_.gpu_addr, lw.w_up_q, lw.w_up_s, s_blk_up_.gpu_addr, B, i_loc_, H);
            } else {
                target_->encode_bf16_matmul_pub(s_blk_x_.gpu_addr, lw.w_gate.gpu_addr, s_blk_gate_.gpu_addr,
                                                B, i_loc_, H, false, false, use_small);
                if (use_small && B != 8) mm_enc_barrier(ctx_);
                target_->encode_bf16_matmul_pub(s_blk_x_.gpu_addr, lw.w_up.gpu_addr, s_blk_up_.gpu_addr,
                                                B, i_loc_, H, false, false, use_small);
            }
            mm_enc_barrier(ctx_);
            {
                uint32_t tot = (uint32_t)(B * i_loc_);
                struct { uint32_t total, p0, p1, p2; } ps{tot, 0, 0, 0};
                target_->dispatch_1d_pub(pso_swiglu_,
                                         {s_blk_gate_.gpu_addr, s_blk_up_.gpu_addr, s_blk_mid_.gpu_addr},
                                         &ps, sizeof(ps), (tot + 1023u) / 1024u, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            if (draft_q4_) {
                encode_q4_bf16(s_blk_mid_.gpu_addr, lw.w_down_q, lw.w_down_s, d_dst_gpu, B, H, i_loc_);
            } else {
                target_->encode_bf16_matmul_pub(s_blk_mid_.gpu_addr, lw.w_down.gpu_addr, d_dst_gpu,
                                                B, H, i_loc_, false, false, use_small);
            }
        };

        auto encode_draft_lmhead = [&]() {
            if (draft_lm_q4_ && w_lm_q_.gpu_addr) {
                struct { uint32_t M, N, K, flags; } pl{(uint32_t)B, (uint32_t)v_loc_, (uint32_t)H, 0u};
                MMPipeline* pso = (B == 8) ? pso_q4_f32_m8_2r_ : pso_q4_f32_mb_;
                uint32_t tg = (B == 8) ? 128u : 64u;
                target_->dispatch_1d_pub(pso, {s_blk_x_.gpu_addr, w_lm_q_.gpu_addr, w_lm_s_.gpu_addr, s_base_logits_.gpu_addr},
                                         &pl, sizeof(pl), ((uint32_t)v_loc_ + 3u) / 4u, 1, 1, tg, 1, 1);
            } else {
                target_->encode_bf16_to_f32_matmul_pub(s_blk_x_.gpu_addr, target_->weights().lm_head.gpu_addr,
                                                       s_base_logits_.gpu_addr, B, v_loc_, H, false, (B >= 9 && B < 16));
            }
        };

        // Move 37D Fast Path: TP=2 Dual-Slot Zero-Barrier Ping-Pong Streamed + 1-Ahead Pipelined DSpark!
        // Collapses 10 RDMA barriers -> 1 barrier, eliminates 10 CPU NEON adds & 10 Metal commit stalls,
        // while keeping full 1,638 GB/s dual-Mac memory bandwidth across all 5 layers + Q4 lm_head!
        const size_t step_bytes = (size_t)B * (size_t)H * 2u;
        if (draft_ws_ > 1 && draft_stream_enabled_ && !target_->split_banks() && !dprof &&
            step_bytes <= rdma_stream_max_bytes(rdma_)) {
            const uint64_t send0 = mm_buf_gpu_addr(target_->buf_rdma_send());
            const uint64_t recv0 = mm_buf_gpu_addr(target_->buf_rdma_recv());
            const uint64_t send1 = mm_buf_gpu_addr(target_->buf_rdma_send1());
            const uint64_t recv1 = mm_buf_gpu_addr(target_->buf_rdma_recv1());

            if (rdma_stream_begin_dual(rdma_, step_bytes, step_bytes) != 0) {
                fprintf(stderr, "[dspark] FATAL: rdma_stream_begin_dual failed\n");
                std::abort();
            }

            mm_cmd_set_bank(ctx_, 0);
            // Submit L0 Attn immediately, then pre-encode L0 MLP 1-ahead!
            uint64_t g_attn = mm_alloc_gpu_ticket(ctx_);
            target_->begin_cmd_pub();
            mm_enc_begin(ctx_);
            {
                struct { uint32_t B, H, do_add; float eps; } pr{(uint32_t)B, (uint32_t)H, 0u, RMS_EPS};
                target_->dispatch_1d_pub(pso_rms_,
                                         {s_blk_h_.gpu_addr, s_blk_h_.gpu_addr, layers_[0].input_norm.gpu_addr, s_blk_x_.gpu_addr},
                                         &pr, sizeof(pr), (uint32_t)B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            encode_draft_attn(0, send0);
            mm_enc_end(ctx_);
            mm_cmd_submit_pipelined(ctx_, 0, g_attn);

            uint64_t c_attn = mm_alloc_cpu_ticket(ctx_);
            uint64_t g_mlp  = mm_alloc_gpu_ticket(ctx_);
            target_->begin_cmd_pub();
            mm_enc_begin(ctx_);
            {
                struct { uint32_t B, H, pad; float eps; } pr{(uint32_t)B, (uint32_t)H, 0u, RMS_EPS};
                target_->dispatch_1d_pub(pso_rms_zc_,
                                         {s_blk_h_.gpu_addr, send0, recv0, layers_[0].post_norm.gpu_addr, s_blk_x_.gpu_addr},
                                         &pr, sizeof(pr), (uint32_t)B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            encode_draft_mlp(0, send1);
            mm_enc_end(ctx_);
            mm_cmd_submit_pipelined(ctx_, c_attn, g_mlp);

            for (int l = 0; l < NUM_LAYERS; ++l) {
                if (mm_wait_gpu_event(ctx_, g_attn) != 0) std::abort();
                if (rdma_stream_exchange_only(rdma_, 0) != 0) {
                    fprintf(stderr, "[dspark] FATAL: stream attn RDMA failed at L%d\n", l);
                    std::abort();
                }
                mm_signal_cpu_event(ctx_, c_attn);

                uint64_t c_mlp  = mm_alloc_cpu_ticket(ctx_);
                uint64_t g_next = mm_alloc_gpu_ticket(ctx_);
                uint64_t next_nw = (l + 1 < NUM_LAYERS) ? layers_[l + 1].input_norm.gpu_addr : w_final_norm_.gpu_addr;
                target_->begin_cmd_pub();
                if (l + 1 == NUM_LAYERS && !draft_lm_q4_) mm_cmd_use_buf(ctx_, target_->weights().lm_head.buf);
                mm_enc_begin(ctx_);
                {
                    struct { uint32_t B, H, pad; float eps; } pr{(uint32_t)B, (uint32_t)H, 0u, RMS_EPS};
                    target_->dispatch_1d_pub(pso_rms_zc_,
                                             {s_blk_h_.gpu_addr, send1, recv1, next_nw, s_blk_x_.gpu_addr},
                                             &pr, sizeof(pr), (uint32_t)B, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                if (l + 1 < NUM_LAYERS) {
                    encode_draft_attn(l + 1, send0);
                } else {
                    encode_draft_lmhead();
                }
                mm_enc_end(ctx_);
                mm_cmd_submit_pipelined(ctx_, c_mlp, g_next);

                if (l + 1 < NUM_LAYERS) {
                    if (rdma_stream_repost_recv(rdma_, 0) != 0) std::abort();
                }

                if (mm_wait_gpu_event(ctx_, g_mlp) != 0) std::abort();
                if (rdma_stream_exchange_only(rdma_, 1) != 0) {
                    fprintf(stderr, "[dspark] FATAL: stream mlp RDMA failed at L%d\n", l);
                    std::abort();
                }
                mm_signal_cpu_event(ctx_, c_mlp);

                if (l + 1 < NUM_LAYERS) {
                    g_attn = g_next;
                    c_attn = mm_alloc_cpu_ticket(ctx_);
                    g_mlp  = mm_alloc_gpu_ticket(ctx_);
                    target_->begin_cmd_pub();
                    mm_enc_begin(ctx_);
                    {
                        struct { uint32_t B, H, pad; float eps; } pr{(uint32_t)B, (uint32_t)H, 0u, RMS_EPS};
                        target_->dispatch_1d_pub(pso_rms_zc_,
                                                 {s_blk_h_.gpu_addr, send0, recv0, layers_[l + 1].post_norm.gpu_addr, s_blk_x_.gpu_addr},
                                                 &pr, sizeof(pr), (uint32_t)B, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx_);
                    }
                    encode_draft_mlp(l + 1, send1);
                    mm_enc_end(ctx_);
                    mm_cmd_submit_pipelined(ctx_, c_attn, g_mlp);

                    if (rdma_stream_repost_recv(rdma_, 1) != 0) std::abort();
                } else {
                    if (mm_wait_gpu_event(ctx_, g_next) != 0) std::abort();
                }
            }
            return;
        }

        // Layer 0 input_layernorm -> s_blk_x_ (single-rank / local-rank0 / fallback)
        mm_cmd_set_bank(ctx_, target_->split_banks() ? 2 : 0);
        target_->begin_cmd_pub();
        if (!draft_lm_q4_) mm_cmd_use_buf(ctx_, target_->weights().lm_head.buf);
        mm_enc_begin(ctx_);
        {
            struct { uint32_t B, H, do_add; float eps; } pr{(uint32_t)B, (uint32_t)H, 0u, RMS_EPS};
            target_->dispatch_1d_pub(pso_rms_,
                                     {s_blk_h_.gpu_addr, s_blk_h_.gpu_addr, layers_[0].input_norm.gpu_addr, s_blk_x_.gpu_addr},
                                     &pr, sizeof(pr), (uint32_t)B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        for (int l = 0; l < NUM_LAYERS; ++l) {
            const auto& lw = layers_[l];
            encode_draft_attn(l, rdma_send_gpu);
            uint64_t o_red_gpu = rdma_send_gpu;
            if (draft_ws_ > 1) {
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                if (rdma_allreduce_sum_bf16(rdma_, (const uint16_t*)rdma_send_buf(rdma_),
                                            (uint16_t*)rdma_recv_buf(rdma_), (size_t)B * H) != 0) {
                    fprintf(stderr, "[dspark] FATAL: attn RDMA failed at layer %d\n", l);
                    std::abort();
                }
                o_red_gpu = rdma_recv_gpu;
                target_->begin_cmd_pub();
                if (l + 1 == NUM_LAYERS && !draft_lm_q4_) mm_cmd_use_buf(ctx_, target_->weights().lm_head.buf);
                mm_enc_begin(ctx_);
            } else {
                mm_enc_barrier(ctx_);
            }

            {
                struct { uint32_t B, H, do_add; float eps; } pr{(uint32_t)B, (uint32_t)H, 1u, RMS_EPS};
                target_->dispatch_1d_pub(pso_rms_,
                                         {s_blk_h_.gpu_addr, o_red_gpu, lw.post_norm.gpu_addr, s_blk_x_.gpu_addr},
                                         &pr, sizeof(pr), (uint32_t)B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            encode_draft_mlp(l, rdma_send_gpu);
            uint64_t d_red_gpu = rdma_send_gpu;
            if (draft_ws_ > 1) {
                mm_enc_end(ctx_);
                mm_cmd_submit_and_wait(ctx_, nullptr);
                if (rdma_allreduce_sum_bf16(rdma_, (const uint16_t*)rdma_send_buf(rdma_),
                                            (uint16_t*)rdma_recv_buf(rdma_), (size_t)B * H) != 0) {
                    fprintf(stderr, "[dspark] FATAL: mlp RDMA failed at layer %d\n", l);
                    std::abort();
                }
                d_red_gpu = rdma_recv_gpu;
                target_->begin_cmd_pub();
                if (l + 1 == NUM_LAYERS) mm_cmd_use_buf(ctx_, target_->weights().lm_head.buf);
                mm_enc_begin(ctx_);
            } else {
                mm_enc_barrier(ctx_);
            }

            uint64_t next_nw = (l + 1 < NUM_LAYERS) ? layers_[l + 1].input_norm.gpu_addr : w_final_norm_.gpu_addr;
            {
                struct { uint32_t B, H, do_add; float eps; } pr{(uint32_t)B, (uint32_t)H, 1u, RMS_EPS};
                target_->dispatch_1d_pub(pso_rms_,
                                         {s_blk_h_.gpu_addr, d_red_gpu, next_nw, s_blk_x_.gpu_addr},
                                         &pr, sizeof(pr), (uint32_t)B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
        }

        if (dprof) {
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            double tn = now_s();
            dprof->l5_ms += (tn - t_stage) * 1000.0;
            t_stage = tn;
            target_->begin_cmd_pub();
            mm_cmd_use_buf(ctx_, target_->weights().lm_head.buf);
            mm_enc_begin(ctx_);
        }
        encode_draft_lmhead();
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        if (dprof) {
            double tn = now_s();
            dprof->lmhead_ms += (tn - t_stage) * 1000.0;
            t_stage = tn;
        }
    }

    void draft_block(uint32_t anchor_tok, int ctx_len, int K, const SampleParams& sp,
                     std::vector<uint32_t>& out_drafts,
                     std::vector<std::unordered_map<uint32_t, double>>& out_probs,
                     std::vector<OracleStep>* out_oracle = nullptr,
                     DraftStageProfile* dprof = nullptr) {
        draft_backbone_and_lmhead(anchor_tok, ctx_len, K, dprof);
        double t_stage = dprof ? now_s() : 0.0;

        // 4. Sequential Rank-256 VanillaMarkov refinement + optional confidence-head early exit!
        out_drafts.clear();
        out_probs.clear();
        if (out_oracle) out_oracle->clear();
        out_drafts.reserve((size_t)K);
        if (sp.temperature > 0.0f) out_probs.reserve((size_t)K);

        uint32_t prev_tok = anchor_tok;
        float cum_conf = 1.0f;
        for (int step = 0; step < K; ++step) {
            uint32_t picked = 0;
            uint32_t stop_early = 0;

            if (sp.temperature <= 0.0f) {
                // Fast fused Markov + Top-4 path (0 DRAM logit round-trip, 32-byte RDMA exchange!)
                TopKEntry top4[4];
                eval_markov_top4(step, prev_tok, top4);
                picked = top4[0].token_id;

                if (out_oracle && rank_ == 0) {
                    OracleStep os{};
                    for (int j = 0; j < 4; ++j) {
                        os.cands[j] = top4[j].token_id;
                        os.logits[j] = top4[j].logit;
                    }
                    os.conf = eval_step_confidence(step, prev_tok);
                    out_oracle->push_back(os);
                }
                if (conf_thresh_ > 0.0f && has_conf_head_) {
                    if (draft_rank_ == 0) {
                        float c = eval_step_confidence(step, prev_tok);
                        cum_conf *= c;
                        if (step >= 1 && (c < conf_thresh_ || cum_conf < conf_thresh_ * 0.4f)) {
                            stop_early = 1u;
                        }
                    }
                    if (draft_ws_ > 1) {
                        rdma_broadcast(rdma_, &stop_early, sizeof(uint32_t), 0);
                    }
                }
            } else {
                auto q_dist = eval_markov_full_dist(step, prev_tok, sp);
                if (conf_thresh_ > 0.0f && has_conf_head_ && draft_rank_ == 0) {
                    float c = eval_step_confidence(step, prev_tok);
                    cum_conf *= c;
                    if (step >= 1 && (c < conf_thresh_ || cum_conf < conf_thresh_ * 0.4f)) {
                        stop_early = 1u;
                    }
                }
                if (draft_rank_ == 0) picked = sample_from_map(q_dist);
                if (draft_ws_ > 1) {
                    uint32_t msg[2] = {picked, stop_early};
                    rdma_broadcast(rdma_, msg, sizeof(msg), 0);
                    picked = msg[0];
                    stop_early = msg[1];
                }
                if (!stop_early) out_probs.push_back(std::move(q_dist));
            }

            if (stop_early) break;

            out_drafts.push_back(picked);
            prev_tok = picked;
        }
        if (dprof) {
            dprof->markov_ms += (now_s() - t_stage) * 1000.0;
        }
    }

    ErgoEngine* target_ = nullptr;
    MMContext* ctx_ = nullptr;
    RdmaContext* rdma_ = nullptr;
    int rank_ = 0;
    int world_size_ = 1;
    int draft_rank_ = 0;
    int draft_ws_ = 1;
    bool local_rank0_ = false;
    bool draft_stream_enabled_ = true;
    int warm_layers_ = 12;
    bool pld_enabled_ = true;
    std::vector<uint16_t> anchor_emb_bf16_;
    std::vector<uint16_t> mask_emb_bf16_;
    int hq_loc_ = 32;
    int hk_loc_ = 4;
    int i_loc_ = 8192;
    int v_full_ = 262144;
    int v_loc_ = 131072;
    int spec_k_ = 7;
    float conf_thresh_ = 0.0f;
    int spec_tree_budget_ = 0;
    float tree_branch_thresh_ = 0.06f;
    bool draft_q4_ = true;
    bool draft_lm_q4_ = false;
    bool draft_markov_q8_ = true;

    MetalArena* arena_ = nullptr;
    Slice w_fc_, w_hidden_norm_, w_final_norm_, w_markov_w1_, w_markov_w2_;
    Slice w_markov_w2_q8_, w_markov_w2_sc_, w_lm_q_, w_lm_s_;
    std::vector<DSparkLayerWeights> layers_;
    std::vector<Slice> k_caches_, v_caches_;
    bool has_conf_head_ = false;
    std::vector<float> conf_w_;
    float conf_b_ = 0.0f;

    Slice s_ctx_fc_loc_, s_ctx_hidden_, s_ctx_kv_;
    Slice s_blk_toks_, s_blk_h_, s_blk_x_, s_blk_qkv_, s_blk_q_, s_blk_k_, s_blk_v_;
    Slice s_blk_attn_, s_blk_delta_, s_blk_gate_, s_blk_up_, s_blk_mid_;
    Slice s_base_logits_, s_step_logits_, s_top4_part_, s_top4_out_;

    MMPipeline* pso_embed_ = nullptr;
    MMPipeline* pso_rms_ = nullptr;
    MMPipeline* pso_rms_zc_ = nullptr;
    MMPipeline* pso_ctx_kv_ = nullptr;
    MMPipeline* pso_blk_qk_rope_ = nullptr;
    MMPipeline* pso_attn_sk_ = nullptr;
    MMPipeline* pso_attn_gqa8_sk_ = nullptr;
    MMPipeline* pso_swiglu_ = nullptr;
    MMPipeline* pso_markov_add_ = nullptr;
    MMPipeline* pso_markov_t4p1_ = nullptr;
    MMPipeline* pso_markov_t4p1_q8_ = nullptr;
    MMPipeline* pso_markov_t4p2_ = nullptr;
    MMPipeline* pso_markov_t64p2_ = nullptr;
    MMPipeline* pso_q4_m8_2r_ = nullptr;
    MMPipeline* pso_q4_f32_m8_2r_ = nullptr;
    MMPipeline* pso_q4_mb_ = nullptr;
    MMPipeline* pso_q4_f32_mb_ = nullptr;

    int cached_ctx_len_ = 0;
    std::vector<uint32_t> cached_tokens_;
    int pld_streak_ = 0;
    int pld_cooldown_ = 0;
    DSparkStats stats_;
    std::mt19937_64 rng_{42};
};

} // namespace ergo
