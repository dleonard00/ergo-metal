#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#include "arena.hpp"
#include "safetensors.hpp"

namespace ergo {

struct ErgoConfig {
    int hidden_size = 8192;
    int num_hidden_layers = 64;
    int num_attention_heads = 64;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int vocab_size = 262144;
    float rms_norm_eps = 1e-12f;
    float rope_theta = 1000000.0f;
    int max_position_embeddings = 1048576;
    int global_attention_every_n_layers = 4;
    float global_attention_scale = 1.0f; // 1.0 when null
    int local_attention_window = 512;
    int num_dense_blocks = 1;
    int first_dense_intermediate_size = 32768;
    int num_experts = 256;
    int num_experts_per_tok = 8;
    int moe_intermediate_size = 4096;
    int shared_intermediate_size = 8192;
    float moe_routed_scaling_factor = 2.8284271247461903f;

    bool is_local_layer(int lid) const { return (lid + 1) % global_attention_every_n_layers != 0; }
    bool is_moe_layer(int lid) const { return num_experts > 0 && lid >= num_dense_blocks; }

    static bool load(const std::string& path, ErgoConfig& cfg) {
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        std::string txt((size_t)sz, '\0');
        std::fread(txt.data(), 1, (size_t)sz, fp);
        std::fclose(fp);

        size_t i = 0;
        mini_json::skip_ws(txt, i);
        if (i >= txt.size() || txt[i] != '{') return false;
        ++i;
        while (i < txt.size()) {
            mini_json::skip_ws(txt, i);
            if (i >= txt.size() || txt[i] == '}') break;
            std::string k = mini_json::parse_string(txt, i);
            mini_json::skip_ws(txt, i);
            if (i < txt.size() && txt[i] == ':') ++i;
            mini_json::skip_ws(txt, i);
            if (k == "hidden_size") cfg.hidden_size = (int)mini_json::parse_int(txt, i);
            else if (k == "num_hidden_layers") cfg.num_hidden_layers = (int)mini_json::parse_int(txt, i);
            else if (k == "num_attention_heads") cfg.num_attention_heads = (int)mini_json::parse_int(txt, i);
            else if (k == "num_key_value_heads") cfg.num_key_value_heads = (int)mini_json::parse_int(txt, i);
            else if (k == "head_dim") cfg.head_dim = (int)mini_json::parse_int(txt, i);
            else if (k == "vocab_size") cfg.vocab_size = (int)mini_json::parse_int(txt, i);
            else if (k == "rms_norm_eps") cfg.rms_norm_eps = (float)mini_json::parse_double(txt, i);
            else if (k == "rope_theta") cfg.rope_theta = (float)mini_json::parse_double(txt, i);
            else if (k == "max_position_embeddings") cfg.max_position_embeddings = (int)mini_json::parse_int(txt, i);
            else if (k == "global_attention_every_n_layers") cfg.global_attention_every_n_layers = (int)mini_json::parse_int(txt, i);
            else if (k == "local_attention_window") cfg.local_attention_window = (int)mini_json::parse_int(txt, i);
            else if (k == "num_dense_blocks") cfg.num_dense_blocks = (int)mini_json::parse_int(txt, i);
            else if (k == "first_dense_intermediate_size") cfg.first_dense_intermediate_size = (int)mini_json::parse_int(txt, i);
            else if (k == "num_experts") cfg.num_experts = (int)mini_json::parse_int(txt, i);
            else if (k == "num_experts_per_tok") cfg.num_experts_per_tok = (int)mini_json::parse_int(txt, i);
            else if (k == "moe_intermediate_size") cfg.moe_intermediate_size = (int)mini_json::parse_int(txt, i);
            else if (k == "shared_intermediate_size") cfg.shared_intermediate_size = (int)mini_json::parse_int(txt, i);
            else if (k == "moe_routed_scaling_factor") cfg.moe_routed_scaling_factor = (float)mini_json::parse_double(txt, i);
            else if (k == "global_attention_scale") {
                if (txt.compare(i, 4, "null") == 0) { i += 4; cfg.global_attention_scale = 1.0f; }
                else cfg.global_attention_scale = (float)mini_json::parse_double(txt, i);
            } else {
                mini_json::skip_value(txt, i);
            }
            mini_json::skip_ws(txt, i);
            if (i < txt.size() && txt[i] == ',') ++i;
        }
        return true;
    }
};

struct LayerWeights {
    Slice attention_norm;           // [H] f32
    Slice post_attention_norm;      // [H] f32
    Slice post_attn_branch_coeff;   // [H] f32 (precomputed sigmoid(s))
    Slice post_attn_res_coeff;      // [H] f32 (precomputed sqrt(1 - sig^2))
    Slice ffn_norm;                 // [H] f32
    Slice post_ffn_norm;            // [H] f32
    Slice post_ffn_branch_coeff;    // [H] f32
    Slice post_ffn_res_coeff;       // [H] f32

    // Attention (TP-sharded)
    Slice q_norm;                   // [D] f32
    Slice k_norm;                   // [D] f32
    Slice wqkv;                     // [(HQ_loc + 2*HK_loc)*D, H] bf16
    Slice wo;                       // [H, HQ_loc*D] bf16

    // Layer 0 dense FFN (TP-sharded)
    Slice dense_up;                 // [I_dense/ws, H] bf16
    Slice dense_down;               // [H, I_dense/ws] bf16

    // MoE layers 1..63
    Slice gate_kernel;              // [E, H] bf16 (transposed from ckpt [H, E]!)
    Slice router_bias;              // [E] f32
    Slice rep_map;                  // [E] u32: (slot_r1 << 16) | slot_r0 for Move 2 dynamic EP balance
    Slice up_proj;                  // [E_loc, I_moe, H/2] u8
    Slice up_proj_scale;            // [E_loc, I_moe, H/32] u8
    Slice down_proj;                // [E_loc, H, I_moe/2] u8
    Slice down_proj_scale;          // [E_loc, H, I_moe/32] u8
    Slice expert_output_norm_scale; // [E_loc, H] f32
    Slice shared_up;                // [I_sh/ws, H] bf16 (transposed + row-sharded!)
    Slice shared_down;              // [H, I_sh/ws] bf16 (transposed + col-sharded!)
    Slice shared_output_norm_scale; // [H] f32
};

struct ModelWeights {
    ErgoConfig cfg;
    int rank = 0;
    int world_size = 1;
    int hq_local = 0;
    int hk_local = 0;
    int e_home = 0;
    int ep_rep = 0;
    int e_local = 0;
    int v_local = 0;

    Slice tok_embeddings;           // [V, H] f32
    Slice norm_weight;              // [H] f32
    Slice lm_head;                  // [V_local, H] bf16 (TP vocab-sharded!)
    std::vector<LayerWeights> layers;

    static void precompute_residual(const float* scale, float* branch_c, float* res_c, int H) {
        for (int i = 0; i < H; ++i) {
            double s = (double)scale[i];
            double sig = 1.0 / (1.0 + std::exp(-s));
            branch_c[i] = (float)sig;
            if (s < 1.0) {
                res_c[i] = (float)std::sqrt(std::max(1.0 - sig * sig, 0.0));
            } else {
                res_c[i] = (float)(sig * std::sqrt(2.0 * std::exp(-s) + std::exp(-2.0 * s)));
            }
        }
    }

    // Parse Move 2 hot-expert table JSON: {"layers": {"1": {"r0_hot": [...], "r1_hot": [...]}, ...}}
    static bool load_hot_experts_json(const std::string& path, int num_layers, int e_home, int R,
                                      std::vector<std::vector<int>>& r0_hot,
                                      std::vector<std::vector<int>>& r1_hot) {
        r0_hot.assign((size_t)num_layers, {});
        r1_hot.assign((size_t)num_layers, {});
        if (path == "__synthetic__") {
            for (int l = 0; l < num_layers; ++l) {
                for (int r = 0; r < R; ++r) {
                    r0_hot[l].push_back(r);
                    r1_hot[l].push_back(e_home + r);
                }
            }
            return true;
        }
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) {
            fprintf(stderr, "[weights] Failed to open hot-experts JSON: %s\n", path.c_str());
            return false;
        }
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        std::string txt((size_t)sz, '\0');
        std::fread(txt.data(), 1, (size_t)sz, fp);
        std::fclose(fp);

        auto parse_int_arr = [&](size_t& i, std::vector<int>& dst) {
            mini_json::skip_ws(txt, i);
            if (i >= txt.size() || txt[i] != '[') { mini_json::skip_value(txt, i); return; }
            ++i;
            while (i < txt.size()) {
                mini_json::skip_ws(txt, i);
                if (i >= txt.size() || txt[i] == ']') { if (i < txt.size()) ++i; break; }
                dst.push_back((int)mini_json::parse_int(txt, i));
                mini_json::skip_ws(txt, i);
                if (i < txt.size() && txt[i] == ',') ++i;
            }
        };

        size_t i = 0;
        mini_json::skip_ws(txt, i);
        if (i >= txt.size() || txt[i] != '{') return false;
        ++i;
        while (i < txt.size()) {
            mini_json::skip_ws(txt, i);
            if (i >= txt.size() || txt[i] == '}') break;
            std::string k = mini_json::parse_string(txt, i);
            mini_json::skip_ws(txt, i);
            if (i < txt.size() && txt[i] == ':') ++i;
            mini_json::skip_ws(txt, i);
            if (k == "layers" && i < txt.size() && txt[i] == '{') {
                ++i;
                while (i < txt.size()) {
                    mini_json::skip_ws(txt, i);
                    if (i >= txt.size() || txt[i] == '}') { if (i < txt.size()) ++i; break; }
                    std::string lk = mini_json::parse_string(txt, i);
                    int lid = std::atoi(lk.c_str());
                    mini_json::skip_ws(txt, i);
                    if (i < txt.size() && txt[i] == ':') ++i;
                    mini_json::skip_ws(txt, i);
                    if (i < txt.size() && txt[i] == '{') {
                        ++i;
                        while (i < txt.size()) {
                            mini_json::skip_ws(txt, i);
                            if (i >= txt.size() || txt[i] == '}') { if (i < txt.size()) ++i; break; }
                            std::string fk = mini_json::parse_string(txt, i);
                            mini_json::skip_ws(txt, i);
                            if (i < txt.size() && txt[i] == ':') ++i;
                            if (fk == "r0_hot" && lid >= 0 && lid < num_layers) parse_int_arr(i, r0_hot[lid]);
                            else if (fk == "r1_hot" && lid >= 0 && lid < num_layers) parse_int_arr(i, r1_hot[lid]);
                            else mini_json::skip_value(txt, i);
                            mini_json::skip_ws(txt, i);
                            if (i < txt.size() && txt[i] == ',') ++i;
                        }
                    } else {
                        mini_json::skip_value(txt, i);
                    }
                    mini_json::skip_ws(txt, i);
                    if (i < txt.size() && txt[i] == ',') ++i;
                }
            } else {
                mini_json::skip_value(txt, i);
            }
            mini_json::skip_ws(txt, i);
            if (i < txt.size() && txt[i] == ',') ++i;
        }

        // Validate, deduplicate, and top-up to exact R entries per layer
        auto sanitize = [&](std::vector<int>& v, int lo, int hi) {
            std::vector<int> out;
            std::vector<uint8_t> seen((size_t)(hi - lo), 0);
            for (int e : v) {
                if (e >= lo && e < hi && !seen[(size_t)(e - lo)]) {
                    seen[(size_t)(e - lo)] = 1;
                    out.push_back(e);
                    if ((int)out.size() == R) break;
                }
            }
            for (int e = lo; e < hi && (int)out.size() < R; ++e) {
                if (!seen[(size_t)(e - lo)]) out.push_back(e);
            }
            v = std::move(out);
        };
        for (int l = 0; l < num_layers; ++l) {
            sanitize(r0_hot[l], 0, e_home);
            sanitize(r1_hot[l], e_home, 2 * e_home);
        }
        return true;
    }

    bool load_from_dir(const std::string& model_dir, MetalArena& arena, MMPipeline* first_touch_pso,
                       int r, int ws, int num_threads = 8,
                       int ep_rep_req = 0, const std::string& hot_experts_path = "") {
        rank = r;
        world_size = ws;
        if (!ErgoConfig::load(model_dir + "/config.json", cfg)) {
            fprintf(stderr, "[weights] Failed to load %s/config.json\n", model_dir.c_str());
            return false;
        }
        SafetensorsIndex idx;
        if (!idx.load_directory(model_dir)) {
            fprintf(stderr, "[weights] Failed to index safetensors in %s\n", model_dir.c_str());
            return false;
        }

        hq_local = cfg.num_attention_heads / ws;
        hk_local = cfg.num_key_value_heads / ws;
        e_home   = cfg.num_experts / ws;
        ep_rep   = (ws == 2 && ep_rep_req > 0) ? std::min(ep_rep_req, e_home) : 0;
        if (e_home + ep_rep > 256) ep_rep = std::max(0, 256 - e_home);
        e_local  = e_home + ep_rep;
        v_local  = cfg.vocab_size / ws;

        std::vector<std::vector<int>> r0_hot, r1_hot;
        if (ep_rep > 0) {
            if (!load_hot_experts_json(hot_experts_path, cfg.num_hidden_layers, e_home, ep_rep, r0_hot, r1_hot)) {
                return false;
            }
            fprintf(stderr, "[weights] rank %d: Move 2 EP replication ACTIVE: e_home=%d + ep_rep=%d -> e_local=%d (table=%s)\n",
                    rank, e_home, ep_rep, e_local, hot_experts_path.c_str());
        }

        const size_t H = (size_t)cfg.hidden_size;
        const size_t D = (size_t)cfg.head_dim;
        const size_t qkv_rows_loc = (size_t)(hq_local + 2 * hk_local) * D;
        const size_t wo_cols_loc  = (size_t)hq_local * D;

        // Pre-compute exact per-bank arena hints (bank 0: tok_emb + L0..split-1, bank 1: Lsplit..L-1 + norm + lm_head)
        // so ZERO slabs span the bank boundary AND same-bank first-fit wastes < 0.5 GiB across 20 slabs!
        const int split_l = (cfg.num_hidden_layers >= 8) ? (cfg.num_hidden_layers / 2) : cfg.num_hidden_layers;
        size_t bank_est[2] = {0, 0};
        {
            auto al = [](size_t b) { return (b + 4095ull) & ~4095ull; };
            bank_est[0] += al((size_t)v_local * H * 4); // TP=2 vocab-sharded FP32 tok_embeddings (-4.0 GiB/Mac!)
            int head_b = (split_l < cfg.num_hidden_layers) ? 1 : 0;
            bank_est[head_b] += al(H * 4) + al((size_t)v_local * H * 2);
            for (int lid = 0; lid < cfg.num_hidden_layers; ++lid) {
                int b = (lid < split_l) ? 0 : 1;
                bank_est[b] += 8 * al(H * 4) + 2 * al(D * 4) + al(qkv_rows_loc * H * 2) + al(H * wo_cols_loc * 2);
                if (!cfg.is_moe_layer(lid)) {
                    size_t id_loc = (size_t)(cfg.first_dense_intermediate_size / ws);
                    bank_est[b] += al(id_loc * H * 2) + al(H * id_loc * 2);
                } else {
                    size_t E = (size_t)cfg.num_experts;
                    size_t El = (size_t)e_local;
                    size_t Im = (size_t)cfg.moe_intermediate_size;
                    size_t Is = (size_t)(cfg.shared_intermediate_size / ws);
                    bank_est[b] += al(E * H * 2) + al(E * 4) + al(E * 4) + al(El * Im * (H / 2)) + al(El * Im * (H / 32))
                                 + al(El * H * (Im / 2)) + al(El * H * (Im / 32)) + al(El * H * 4)
                                 + al(Is * H * 2) + al(H * Is * 2) + al(H * 4);
                }
            }
            arena.set_total_hint(bank_est[0] + bank_est[1] + 128ull * 1024ull * 1024ull);
        }

        // 1. Pre-allocate ALL slices in bank-isolated 16 GiB Metal slabs (bank 0 first, then bank 1)!
        arena.set_bank(0, bank_est[0] + 64ull * 1024ull * 1024ull);
        tok_embeddings = arena.alloc((size_t)v_local * H * 4);

        layers.resize(cfg.num_hidden_layers);
        for (int lid = 0; lid < cfg.num_hidden_layers; ++lid) {
            if (lid == split_l && split_l < cfg.num_hidden_layers) {
                arena.set_bank(1, bank_est[1] + 64ull * 1024ull * 1024ull);
                // Put boundary layer (split_l - 1) PostFFN tiny vectors in bank 1 so bank 0 & bank 1 share ZERO slabs!
                auto& blw = layers[split_l - 1];
                blw.post_ffn_norm            = arena.alloc(H * 4);
                blw.post_ffn_branch_coeff    = arena.alloc(H * 4);
                blw.post_ffn_res_coeff       = arena.alloc(H * 4);
                if (cfg.is_moe_layer(split_l - 1)) {
                    blw.shared_output_norm_scale = arena.alloc(H * 4);
                }
            }
            const bool defer_post_ffn = (split_l < cfg.num_hidden_layers && lid == split_l - 1);
            auto& lw = layers[lid];
            lw.attention_norm         = arena.alloc(H * 4);
            lw.post_attention_norm    = arena.alloc(H * 4);
            lw.post_attn_branch_coeff = arena.alloc(H * 4);
            lw.post_attn_res_coeff    = arena.alloc(H * 4);
            lw.ffn_norm               = arena.alloc(H * 4);
            if (!defer_post_ffn) {
                lw.post_ffn_norm          = arena.alloc(H * 4);
                lw.post_ffn_branch_coeff  = arena.alloc(H * 4);
                lw.post_ffn_res_coeff     = arena.alloc(H * 4);
            }

            lw.q_norm = arena.alloc(D * 4);
            lw.k_norm = arena.alloc(D * 4);
            lw.wqkv   = arena.alloc(qkv_rows_loc * H * 2);
            lw.wo     = arena.alloc(H * wo_cols_loc * 2);

            if (!cfg.is_moe_layer(lid)) {
                size_t id_loc = (size_t)(cfg.first_dense_intermediate_size / ws);
                lw.dense_up   = arena.alloc(id_loc * H * 2);
                lw.dense_down = arena.alloc(H * id_loc * 2);
            } else {
                size_t E = (size_t)cfg.num_experts;
                size_t El = (size_t)e_local;
                size_t Im = (size_t)cfg.moe_intermediate_size;
                size_t Is = (size_t)(cfg.shared_intermediate_size / ws);

                lw.gate_kernel              = arena.alloc(E * H * 2);
                lw.router_bias              = arena.alloc(E * 4);
                lw.rep_map                  = arena.alloc(E * 4);
                lw.up_proj                  = arena.alloc(El * Im * (H / 2));
                lw.up_proj_scale            = arena.alloc(El * Im * (H / 32));
                lw.down_proj                = arena.alloc(El * H * (Im / 2));
                lw.down_proj_scale          = arena.alloc(El * H * (Im / 32));
                lw.expert_output_norm_scale = arena.alloc(El * H * 4);
                lw.shared_up                = arena.alloc(Is * H * 2);
                lw.shared_down              = arena.alloc(H * Is * 2);
                if (!defer_post_ffn) {
                    lw.shared_output_norm_scale = arena.alloc(H * 4);
                }
            }
        }
        norm_weight    = arena.alloc(H * 4);
        lm_head        = arena.alloc((size_t)v_local * H * 2);

        // 2. Commit residency set & run UltraFusion GPU first-touch BEFORE any CPU pread!
        arena.commit_and_first_touch(first_touch_pso);

        // 3. Parallel F_NOCACHE pread across all layers + head/embed!
        std::atomic<int> next_task{-1}; // -1 = embed/norm/lm_head, 0..L-1 = layers
        std::atomic<bool> failed{false};

        auto worker = [&]() {
            SafetensorsIndex::AlignedBounce bounce(4u * 1024u * 1024u); // 16 KiB aligned Direct-DMA buffer
            std::string open_path;
            int fd = -1;

            auto ensure_fd = [&](const std::string& path) -> int {
                if (path == open_path && fd >= 0) return fd;
                if (fd >= 0) ::close(fd);
                fd = ::open(path.c_str(), O_RDONLY);
                if (fd >= 0) {
                    SafetensorsIndex::configure_direct_io(fd);
                }
                open_path = path;
                return fd;
            };

            auto read_full = [&](const std::string& key, void* dst) -> bool {
                auto it = idx.tensors.find(key);
                if (it == idx.tensors.end()) {
                    fprintf(stderr, "[weights] Missing tensor: %s\n", key.c_str());
                    return false;
                }
                int f = ensure_fd(it->second.file_path);
                if (f < 0) return false;
                return SafetensorsIndex::pread_exact(f, dst, (size_t)it->second.nbytes, it->second.file_offset, bounce);
            };

            auto read_range = [&](const std::string& key, void* dst, uint64_t byte_off, size_t nbytes) -> bool {
                auto it = idx.tensors.find(key);
                if (it == idx.tensors.end()) {
                    fprintf(stderr, "[weights] Missing tensor: %s\n", key.c_str());
                    return false;
                }
                int f = ensure_fd(it->second.file_path);
                if (f < 0) return false;
                return SafetensorsIndex::pread_exact(f, dst, nbytes, it->second.file_offset + byte_off, bounce);
            };

            while (!failed.load(std::memory_order_relaxed)) {
                int task = next_task.fetch_add(1);
                if (task >= cfg.num_hidden_layers) break;

                if (task == -1) {
                    // TP=2 vocab-sharded FP32 tok_embeddings: [V_local, H] FP32 (100% bit-exact, -4.0 GiB/Mac!)
                    size_t emb_row_bytes = H * 4;
                    uint64_t emb_off = (uint64_t)rank * (uint64_t)v_local * emb_row_bytes;
                    if (!read_range("tok_embeddings.weight", tok_embeddings.cpu_ptr, emb_off, (size_t)v_local * emb_row_bytes)) {
                        failed = true; break;
                    }
                    if (!read_full("norm.weight", norm_weight.cpu_ptr)) { failed = true; break; }
                    // TP vocab-sharded lm_head: [V_local, H] bf16
                    size_t row_bytes = H * 2;
                    uint64_t off = (uint64_t)rank * (uint64_t)v_local * row_bytes;
                    if (!read_range("output.weight", lm_head.cpu_ptr, off, (size_t)v_local * row_bytes)) {
                        failed = true; break;
                    }
                    continue;
                }

                int lid = task;
                auto& lw = layers[lid];
                std::string p = "layers." + std::to_string(lid) + ".";
                std::vector<float> tmp_scale(H);

                if (!read_full(p + "attention_norm.weight", lw.attention_norm.cpu_ptr) ||
                    !read_full(p + "post_attention_norm.weight", lw.post_attention_norm.cpu_ptr) ||
                    !read_full(p + "post_attention_residual.scale", tmp_scale.data())) {
                    failed = true; break;
                }
                precompute_residual(tmp_scale.data(),
                                    (float*)lw.post_attn_branch_coeff.cpu_ptr,
                                    (float*)lw.post_attn_res_coeff.cpu_ptr, (int)H);

                if (!read_full(p + "ffn_norm.weight", lw.ffn_norm.cpu_ptr) ||
                    !read_full(p + "post_ffn_norm.weight", lw.post_ffn_norm.cpu_ptr) ||
                    !read_full(p + "post_ffn_residual.scale", tmp_scale.data())) {
                    failed = true; break;
                }
                precompute_residual(tmp_scale.data(),
                                    (float*)lw.post_ffn_branch_coeff.cpu_ptr,
                                    (float*)lw.post_ffn_res_coeff.cpu_ptr, (int)H);

                if (!read_full(p + "attention.q_norm.weight", lw.q_norm.cpu_ptr) ||
                    !read_full(p + "attention.k_norm.weight", lw.k_norm.cpu_ptr)) {
                    failed = true; break;
                }

                // Sharded wqkv: Q [HQ*D, H], K [HK*D, H], V [HK*D, H]
                {
                    size_t q_tot = (size_t)cfg.num_attention_heads * D;
                    size_t kv_tot = (size_t)cfg.num_key_value_heads * D;
                    size_t q_loc = (size_t)hq_local * D;
                    size_t kv_loc = (size_t)hk_local * D;
                    size_t rb = H * 2;
                    uint8_t* dst = (uint8_t*)lw.wqkv.cpu_ptr;
                    if (!read_range(p + "attention.wqkv.weight", dst,
                                    (uint64_t)rank * q_loc * rb, q_loc * rb) ||
                        !read_range(p + "attention.wqkv.weight", dst + q_loc * rb,
                                    (uint64_t)(q_tot + (size_t)rank * kv_loc) * rb, kv_loc * rb) ||
                        !read_range(p + "attention.wqkv.weight", dst + (q_loc + kv_loc) * rb,
                                    (uint64_t)(q_tot + kv_tot + (size_t)rank * kv_loc) * rb, kv_loc * rb)) {
                        failed = true; break;
                    }
                }

                // Col-sharded wo: ckpt [H, HQ*D] -> local [H, HQ_loc*D]
                {
                    size_t full_cols = (size_t)cfg.num_attention_heads * D;
                    size_t loc_cols = (size_t)hq_local * D;
                    std::vector<uint16_t> full_wo(H * full_cols);
                    if (!read_full(p + "attention.wo.weight", full_wo.data())) { failed = true; break; }
                    uint16_t* dst = (uint16_t*)lw.wo.cpu_ptr;
                    size_t c0 = (size_t)rank * loc_cols;
                    for (size_t row = 0; row < H; ++row) {
                        std::memcpy(dst + row * loc_cols, full_wo.data() + row * full_cols + c0, loc_cols * 2);
                    }
                }

                if (!cfg.is_moe_layer(lid)) {
                    // Dense layer 0: up [I_dense, H] row-sharded, down [H, I_dense] col-sharded
                    size_t id_full = (size_t)cfg.first_dense_intermediate_size;
                    size_t id_loc = id_full / (size_t)ws;
                    if (!read_range(p + "feed_forward.up.weight", lw.dense_up.cpu_ptr,
                                    (uint64_t)rank * id_loc * H * 2, id_loc * H * 2)) {
                        failed = true; break;
                    }
                    std::vector<uint16_t> full_dn(H * id_full);
                    if (!read_full(p + "feed_forward.down.weight", full_dn.data())) { failed = true; break; }
                    uint16_t* dst = (uint16_t*)lw.dense_down.cpu_ptr;
                    size_t c0 = (size_t)rank * id_loc;
                    for (size_t row = 0; row < H; ++row) {
                        std::memcpy(dst + row * id_loc, full_dn.data() + row * id_full + c0, id_loc * 2);
                    }
                } else {
                    size_t E = (size_t)cfg.num_experts;
                    size_t El = (size_t)e_local;
                    size_t Im = (size_t)cfg.moe_intermediate_size;
                    size_t Is_full = (size_t)cfg.shared_intermediate_size;
                    size_t Is_loc = Is_full / (size_t)ws;

                    // gate_kernel: ckpt [H, E] bf16 -> transpose to [E, H] bf16!
                    {
                        std::vector<uint16_t> gk(H * E);
                        if (!read_full(p + "feed_forward.gate_kernel", gk.data())) { failed = true; break; }
                        uint16_t* dst = (uint16_t*)lw.gate_kernel.cpu_ptr;
                        for (size_t h = 0; h < H; ++h) {
                            for (size_t e = 0; e < E; ++e) {
                                dst[e * H + h] = gk[h * E + e];
                            }
                        }
                    }
                    if (!read_full(p + "feed_forward.router_bias", lw.router_bias.cpu_ptr)) { failed = true; break; }

                    // EP=2 home experts (contiguous slice [rank*e_home : (rank+1)*e_home]!)
                    uint64_t one_up_w = (uint64_t)Im * (H / 2);
                    uint64_t one_up_s = (uint64_t)Im * (H / 32);
                    uint64_t one_dn_w = (uint64_t)H * (Im / 2);
                    uint64_t one_dn_s = (uint64_t)H * (Im / 32);
                    uint64_t one_en   = (uint64_t)H * 4;

                    uint64_t home_up_w = (uint64_t)e_home * one_up_w;
                    uint64_t home_up_s = (uint64_t)e_home * one_up_s;
                    uint64_t home_dn_w = (uint64_t)e_home * one_dn_w;
                    uint64_t home_dn_s = (uint64_t)e_home * one_dn_s;
                    uint64_t home_en   = (uint64_t)e_home * one_en;

                    if (!read_range(p + "feed_forward.up_proj", lw.up_proj.cpu_ptr, (uint64_t)rank * home_up_w, (size_t)home_up_w) ||
                        !read_range(p + "feed_forward.up_proj_scale", lw.up_proj_scale.cpu_ptr, (uint64_t)rank * home_up_s, (size_t)home_up_s) ||
                        !read_range(p + "feed_forward.down_proj", lw.down_proj.cpu_ptr, (uint64_t)rank * home_dn_w, (size_t)home_dn_w) ||
                        !read_range(p + "feed_forward.down_proj_scale", lw.down_proj_scale.cpu_ptr, (uint64_t)rank * home_dn_s, (size_t)home_dn_s) ||
                        !read_range(p + "feed_forward.expert_output_norm.scale", lw.expert_output_norm_scale.cpu_ptr, (uint64_t)rank * home_en, (size_t)home_en)) {
                        failed = true; break;
                    }

                    // Move 2: Load replicated peer hot experts into local slots [e_home .. e_home + ep_rep - 1]
                    // and build deterministic rep_map[g] = (slot_r1 << 16) | slot_r0!
                    uint32_t* rmap = (uint32_t*)lw.rep_map.cpu_ptr;
                    if (ws == 2) {
                        for (int g = 0; g < e_home; ++g) rmap[g] = 0xFFFF0000u | (uint32_t)g;
                        for (int g = e_home; g < (int)E; ++g) rmap[g] = ((uint32_t)(g - e_home) << 16) | 0x0000FFFFu;
                    } else {
                        for (int g = 0; g < (int)E; ++g) rmap[g] = 0xFFFF0000u | (uint32_t)g;
                    }
                    if (ep_rep > 0) {
                        for (int rr = 0; rr < ep_rep; ++rr) {
                            int g0 = r0_hot[lid][rr]; // home on r0, replicated onto r1 slot e_home + rr
                            int g1 = r1_hot[lid][rr]; // home on r1, replicated onto r0 slot e_home + rr
                            uint32_t rep_slot = (uint32_t)(e_home + rr);
                            rmap[g0] = (rep_slot << 16) | (uint32_t)g0;
                            rmap[g1] = ((uint32_t)(g1 - e_home) << 16) | rep_slot;

                            uint64_t ge = (uint64_t)((rank == 0) ? g1 : g0);
                            if (!read_range(p + "feed_forward.up_proj", (uint8_t*)lw.up_proj.cpu_ptr + (size_t)rep_slot * one_up_w, ge * one_up_w, (size_t)one_up_w) ||
                                !read_range(p + "feed_forward.up_proj_scale", (uint8_t*)lw.up_proj_scale.cpu_ptr + (size_t)rep_slot * one_up_s, ge * one_up_s, (size_t)one_up_s) ||
                                !read_range(p + "feed_forward.down_proj", (uint8_t*)lw.down_proj.cpu_ptr + (size_t)rep_slot * one_dn_w, ge * one_dn_w, (size_t)one_dn_w) ||
                                !read_range(p + "feed_forward.down_proj_scale", (uint8_t*)lw.down_proj_scale.cpu_ptr + (size_t)rep_slot * one_dn_s, ge * one_dn_s, (size_t)one_dn_s) ||
                                !read_range(p + "feed_forward.expert_output_norm.scale", (uint8_t*)lw.expert_output_norm_scale.cpu_ptr + (size_t)rep_slot * one_en, ge * one_en, (size_t)one_en)) {
                                failed = true; break;
                            }
                        }
                        if (failed.load(std::memory_order_relaxed)) break;
                    }

                    // Shared expert: stored as [in, out] in checkpoint!
                    // shared_up_proj: ckpt [H, Is_full] -> transpose [Is_full, H], row-shard [Is_loc, H]
                    {
                        std::vector<uint16_t> su(H * Is_full);
                        if (!read_full(p + "feed_forward.shared_up_proj", su.data())) { failed = true; break; }
                        uint16_t* dst = (uint16_t*)lw.shared_up.cpu_ptr;
                        size_t r0 = (size_t)rank * Is_loc;
                        for (size_t r_i = 0; r_i < Is_loc; ++r_i) {
                            for (size_t h = 0; h < H; ++h) {
                                dst[r_i * H + h] = su[h * Is_full + (r0 + r_i)];
                            }
                        }
                    }
                    // shared_down_proj: ckpt [Is_full, H] -> transpose [H, Is_full], col-shard [H, Is_loc]
                    {
                        std::vector<uint16_t> sd(Is_loc * H);
                        uint64_t off = (uint64_t)rank * Is_loc * H * 2;
                        if (!read_range(p + "feed_forward.shared_down_proj", sd.data(), off, Is_loc * H * 2)) {
                            failed = true; break;
                        }
                        uint16_t* dst = (uint16_t*)lw.shared_down.cpu_ptr;
                        for (size_t c_i = 0; c_i < Is_loc; ++c_i) {
                            for (size_t h = 0; h < H; ++h) {
                                dst[h * Is_loc + c_i] = sd[c_i * H + h];
                            }
                        }
                    }
                    if (!read_full(p + "feed_forward.shared_expert_output_norm.scale", lw.shared_output_norm_scale.cpu_ptr)) {
                        failed = true; break;
                    }
                }
            }
            if (fd >= 0) ::close(fd);
        };

        std::vector<std::thread> pool;
        int nt = std::max(1, std::min(num_threads, cfg.num_hidden_layers + 1));
        for (int t = 0; t < nt; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
        return !failed.load();
    }
};

} // namespace ergo
