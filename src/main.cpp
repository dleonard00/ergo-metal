#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "dspark.hpp"
#include "engine.hpp"
#include "rdma_transport.h"
#include "server.hpp"
#include "tokenizer.hpp"

using namespace ergo;

static std::atomic<bool> g_stop{false};
static void on_signal(int) { g_stop.store(true); }

static void print_usage() {
    fprintf(stderr,
        "Usage: ergo-metal <serve|bench|spec-bench|test-dir> [options]\n"
        "  --model <dir>          Path to Amazon-FMR/Ergo directory\n"
        "  --draft-model <dir>    Path to Amazon-FMR/Ergo-dspark directory (lossless spec decode)\n"
        "  --spec-k <1..8>        DSpark max draft tokens per cycle (default 8)\n"
        "  --spec-conf <float>    Adaptive-K confidence-head early-exit threshold (default 0.25, 0.0=off)\n"
        "  --spec-tree <0..16>    Move 37 VanillaMarkov speculative tree max nodes (default 0=linear, e.g. 12)\n"
        "  --spec-tree-thresh <f> Tree branch probability threshold (default 0.06)\n"
        "  --draft-bf16           Keep Ergo-dspark 5L backbone in BF16 instead of Q4_H16\n"
        "  --draft-lm-q4          Use draft-only Q4_H16 lm_head (target keeps exact BF16 lm_head)\n"
        "  --draft-markov-bf16    Keep Ergo-dspark Markov W2 in BF16 instead of INT8\n"
        "  --ep-rep <0..32>       Move 2 hot peer experts replicated per Mac (default 0=off, 16=+34.9 GiB/Mac)\n"
        "  --hot-experts <path>   Path to calibrated hot_experts_ergo.json\n"
        "  --metallib <path>      Path to ergo.metallib\n"
        "  --rank <0|1>           Cluster rank (default 0)\n"
        "  --world <1|2>          Cluster world size (default 1)\n"
        "  --peer-ip <ip>         Bind/peer IP for RDMA TCP side-channel (default 192.168.0.1)\n"
        "  --rdma-port <port>     RDMA TCP bootstrap port (default 52559)\n"
        "  --rdma-dev0 <dev>      Primary RDMA device (default rdma_en13)\n"
        "  --rdma-dev1 <dev>      Secondary RDMA device (default rdma_en4)\n"
        "  --rdma-dev2 <dev>      Third RDMA device (default rdma_en3)\n"
        "  --rdma-dev3 <dev>      Fourth RDMA device (default rdma_en2)\n"
        "  --host <ip>            HTTP bind host (default 0.0.0.0)\n"
        "  --port <port>          HTTP bind port (default 8092)\n"
        "  --ctx <n>              Max global KV context length (default 1048576)\n"
        "  --slots <n>            Concurrent KV slots for continuous batching (default 16 for serve, 1 otherwise)\n"
        "  --chunk <n>            Prefill chunk size (default 4096)\n"
        "  --moe-prefill-min <n>  Crossover to NAX BM=32 MoE prefill (default 161)\n"
        "  --model-id <name>      Public OpenAI model id (default Ergo)\n"
        "  --prompt-len <n>       For bench: synthetic prompt length (default 1024)\n"
        "  --decode-len <n>       For bench: decode tokens (default 128)\n"
        "  --runs <n>             For bench: number of runs (default 3)\n"
    );
}

int main(int argc, char** argv) {
    if (argc < 2) { print_usage(); return 2; }
    std::string cmd = argv[1];

    std::string model_dir = "models/Ergo";
    std::string draft_dir;
    std::string metallib = "build/ergo.metallib";
    std::string peer_ip = "192.168.0.1";
    std::string dev0 = "rdma_en13";
    std::string dev1 = "rdma_en4";
    std::string dev2 = "rdma_en3";
    std::string dev3 = "rdma_en2";
    std::string host = "0.0.0.0";
    std::string model_id = "Ergo";
    int rank = 0, world = 1, rdma_port = 52559, http_port = 8092;
    int prompt_len = 1024, decode_len = 128, runs = 3;
    int spec_k = 8;
    float spec_conf = 0.25f;
    int spec_tree = 0;
    float spec_tree_thresh = 0.06f;
    bool draft_q4 = true;
    bool draft_lm_q4 = false;
    bool draft_markov_q8 = true;
    EngineConfig ecfg;
    if (cmd == "serve") { ecfg.num_slots = 16; ecfg.max_ctx = 1048576; }

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* f) -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "Missing arg for %s\n", f); std::exit(2); }
            return argv[++i];
        };
        if (a == "--model") model_dir = need("--model");
        else if (a == "--draft-model") draft_dir = need("--draft-model");
        else if (a == "--spec-k") spec_k = std::stoi(need("--spec-k"));
        else if (a == "--spec-conf") spec_conf = std::stof(need("--spec-conf"));
        else if (a == "--spec-tree") spec_tree = std::stoi(need("--spec-tree"));
        else if (a == "--spec-tree-thresh") spec_tree_thresh = std::stof(need("--spec-tree-thresh"));
        else if (a == "--draft-bf16") draft_q4 = false;
        else if (a == "--draft-lm-q4") draft_lm_q4 = true;
        else if (a == "--draft-markov-bf16") draft_markov_q8 = false;
        else if (a == "--ep-rep") ecfg.ep_rep = std::stoi(need("--ep-rep"));
        else if (a == "--hot-experts") ecfg.hot_experts_path = need("--hot-experts");
        else if (a == "--metallib") metallib = need("--metallib");
        else if (a == "--rank") rank = std::stoi(need("--rank"));
        else if (a == "--world") world = std::stoi(need("--world"));
        else if (a == "--peer-ip") peer_ip = need("--peer-ip");
        else if (a == "--rdma-port") rdma_port = std::stoi(need("--rdma-port"));
        else if (a == "--rdma-dev0") dev0 = need("--rdma-dev0");
        else if (a == "--rdma-dev1") dev1 = need("--rdma-dev1");
        else if (a == "--rdma-dev2") dev2 = need("--rdma-dev2");
        else if (a == "--rdma-dev3") dev3 = need("--rdma-dev3");
        else if (a == "--host") host = need("--host");
        else if (a == "--port") http_port = std::stoi(need("--port"));
        else if (a == "--ctx") ecfg.max_ctx = std::stoi(need("--ctx"));
        else if (a == "--slots") ecfg.num_slots = std::stoi(need("--slots"));
        else if (a == "--chunk") ecfg.chunk_size = std::stoi(need("--chunk"));
        else if (a == "--moe-prefill-min") ecfg.moe_prefill_min = std::stoi(need("--moe-prefill-min"));
        else if (a == "--pipe-min") ecfg.pipe_prefill_min = std::stoi(need("--pipe-min"));
        else if (a == "--model-id") model_id = need("--model-id");
        else if (a == "--prompt-len") prompt_len = std::stoi(need("--prompt-len"));
        else if (a == "--decode-len") decode_len = std::stoi(need("--decode-len"));
        else if (a == "--runs") runs = std::stoi(need("--runs"));
        else if (a == "--profile") ecfg.profile = true;
        else { fprintf(stderr, "Unknown flag: %s\n", a.c_str()); return 2; }
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);

    RdmaContext* rdma = nullptr;
    if (world > 1) {
        rdma = rdma_init_rails(rank, world, peer_ip.c_str(), (uint16_t)rdma_port,
                               dev0.c_str(),
                               dev1.empty() ? nullptr : dev1.c_str(),
                               dev2.empty() ? nullptr : dev2.c_str(),
                               dev3.empty() ? nullptr : dev3.c_str());
        if (!rdma) {
            fprintf(stderr, "[main] FATAL: rdma_init_rails failed\n");
            return 1;
        }
    }

    if (!draft_dir.empty()) {
        ecfg.capture_aux = true;
    }

    ErgoEngine engine;
    if (!engine.init(metallib, model_dir, rank, world, rdma, ecfg)) {
        fprintf(stderr, "[main] FATAL: engine.init failed\n");
        if (rdma) rdma_destroy(rdma);
        return 1;
    }

    DSparkDrafter* dspark = nullptr;
    if (!draft_dir.empty()) {
        dspark = new DSparkDrafter();
        if (!dspark->init(engine, draft_dir, spec_k, spec_conf, draft_q4, draft_lm_q4, draft_markov_q8)) {
            fprintf(stderr, "[main] FATAL: dspark->init failed\n");
            delete dspark;
            engine.destroy();
            if (rdma) rdma_destroy(rdma);
            return 1;
        }
        if (spec_tree > 0) {
            dspark->set_spec_tree(spec_tree, spec_tree_thresh);
        }
    }

    if (world > 1) rdma_barrier(rdma);

    if (cmd == "test-dir") {
        // Run forward pass on a tiny synthetic checkpoint and dump logits [tail, V] for Python parity check!
        int seq_len = (prompt_len > 0 && prompt_len != 128) ? prompt_len : 20;
        std::vector<uint32_t> toks((size_t)seq_len);
        for (int i = 0; i < seq_len; ++i) toks[i] = (uint32_t)((i % 200) + 1);
        int tail = std::min(seq_len, 64);

        engine.reset_cache();
        engine.forward_tokens(toks.data(), seq_len, 0, tail);
        int V = engine.weights().v_local;
        std::vector<float> full_logits((size_t)tail * (size_t)V);
        std::memcpy(full_logits.data(), engine.local_logits_ptr(), full_logits.size() * sizeof(float));

        double max_diff = 0.0;
        if (seq_len <= 64) {
            // Incremental cached decode (prefill 8 + single-token decode steps past SWA window!)
            engine.reset_cache();
            std::vector<float> cached_logits((size_t)seq_len * (size_t)V);
            engine.forward_tokens(toks.data(), 8, 0, 8);
            std::memcpy(cached_logits.data(), engine.local_logits_ptr(), 8 * (size_t)V * sizeof(float));
            for (int t = 8; t < seq_len; ++t) {
                engine.forward_tokens(&toks[t], 1, t, 1);
                std::memcpy(cached_logits.data() + (size_t)t * (size_t)V, engine.local_logits_ptr(), (size_t)V * sizeof(float));
            }
            for (size_t i = 0; i < full_logits.size(); ++i) {
                max_diff = std::max(max_diff, (double)std::fabs(full_logits[i] - cached_logits[i]));
            }
            fprintf(stderr, "[test-dir] Full prefill (B=%d) vs Cached decode (past SWA): max_diff=%.6f\n", seq_len, max_diff);
        }

        std::string out_bin = model_dir + "/metal_logits.bin";
        FILE* fp = std::fopen(out_bin.c_str(), "wb");
        if (fp) {
            std::fwrite(full_logits.data(), sizeof(float), full_logits.size(), fp);
            std::fclose(fp);
        }
        engine.destroy();
        if (rdma) rdma_destroy(rdma);
        return (max_diff < 0.05) ? 0 : 1;
    }

    if (cmd == "test-tree") {
        // Verify 12-node branching speculative tree attention (local SWA-6 RoPE + global NoPE)
        // AND in-place KV compaction of a non-spine winning path against exact sequential path eval!
        int V = engine.weights().v_local;
        std::vector<uint32_t> prefix = {1, 2, 3, 4, 5, 6, 7, 8};
        int ctx0 = (int)prefix.size();

        // 12-node topological tree:
        //   spine:    0 -> 1 -> 2 -> 3 -> 4 -> 5
        //   branch A: 1 -> 6 -> 7 -> 8
        //   branch B: 2 -> 9 -> 10
        //   branch C: 0 -> 11
        const uint32_t tree_toks[12] = {10, 21, 22, 23, 24, 25, 36, 37, 38, 49, 50, 61};
        const int parent[12]         = {-1,  0,  1,  2,  3,  4,  1,  6,  7,  2,  9,  0};
        uint32_t depth[12];
        TreeMask tm{};
        for (int i = 0; i < 12; ++i) {
            depth[i] = (parent[i] < 0) ? 0u : (depth[parent[i]] + 1u);
            tm.pos[i] = (uint32_t)ctx0 + depth[i];
            tm.anc_mask[i] = (parent[i] < 0) ? 1u : (tm.anc_mask[parent[i]] | (1u << i));
        }

        // 1. Run ONE tree-masked forward pass
        engine.reset_cache();
        engine.forward_tokens(prefix.data(), ctx0, 0, 1);
        engine.forward_tokens(tree_toks, 12, ctx0, 12, &tm);
        std::vector<float> tree_logits(12 * (size_t)V);
        std::memcpy(tree_logits.data(), engine.local_logits_ptr(), tree_logits.size() * sizeof(float));

        // 2. Compact non-spine winning path {0, 1, 6, 7, 8} and decode 3 more tokens!
        const uint32_t win_idx[5] = {0, 1, 6, 7, 8};
        const uint32_t post_toks[3] = {71, 72, 73};
        engine.compact_tree_kv_and_aux(ctx0, win_idx, 5);
        std::vector<float> post_logits(3 * (size_t)V);
        for (int s = 0; s < 3; ++s) {
            engine.forward_tokens(&post_toks[s], 1, ctx0 + 5 + s, 1);
            std::memcpy(post_logits.data() + (size_t)s * V, engine.local_logits_ptr(), (size_t)V * sizeof(float));
        }

        // 3. Compare every tree node against exact sequential path evaluation!
        double max_tree_diff = 0.0;
        for (int i = 0; i < 12; ++i) {
            std::vector<uint32_t> path;
            for (int cur = i; cur >= 0; cur = parent[cur]) path.push_back(tree_toks[cur]);
            std::reverse(path.begin(), path.end());
            std::vector<uint32_t> full = prefix;
            full.insert(full.end(), path.begin(), path.end());

            engine.reset_cache();
            engine.forward_tokens(full.data(), (int)full.size(), 0, 1);
            const float* ref = engine.local_logits_ptr();
            const float* got = tree_logits.data() + (size_t)i * V;
            double nd = 0.0;
            for (int v = 0; v < V; ++v) nd = std::max(nd, (double)std::fabs(ref[v] - got[v]));
            max_tree_diff = std::max(max_tree_diff, nd);
        }

        // 4. Compare 3 post-compaction decode steps against exact sequential B=1 decode from scratch!
        std::vector<uint32_t> win_prefix = prefix;
        for (int k = 0; k < 5; ++k) win_prefix.push_back(tree_toks[win_idx[k]]);
        engine.reset_cache();
        engine.forward_tokens(win_prefix.data(), (int)win_prefix.size(), 0, 1);
        double max_post_diff = 0.0;
        for (int s = 0; s < 3; ++s) {
            engine.forward_tokens(&post_toks[s], 1, ctx0 + 5 + s, 1);
            const float* ref_p = engine.local_logits_ptr();
            const float* got_p = post_logits.data() + (size_t)s * V;
            for (int v = 0; v < V; ++v) {
                max_post_diff = std::max(max_post_diff, (double)std::fabs(ref_p[v] - got_p[v]));
            }
        }

        fprintf(stderr, "[test-tree] 12-node tree max_diff=%.6f | post-compact(0,1,6,7,8)+3 decode max_diff=%.6f\n",
                max_tree_diff, max_post_diff);
        engine.destroy();
        if (rdma) rdma_destroy(rdma);
        return (max_tree_diff < 0.05 && max_post_diff < 0.05) ? 0 : 1;
    }

    if (cmd == "test-ep-rep") {
        // Verify Move 2 replicated weight loading + zero-RDMA deterministic dynamic EP load balancing
        // against world=1 reference across B in {1, 4, 12} on all MoE layers!
        int H = engine.cfg().hidden_size;
        int L = engine.cfg().num_hidden_layers;
        EngineConfig c0 = ecfg; c0.ep_rep = 4; c0.hot_experts_path = "__synthetic__";
        ErgoEngine eng0, eng1;
        if (!eng0.init(metallib, model_dir, 0, 2, nullptr, c0) ||
            !eng1.init(metallib, model_dir, 1, 2, nullptr, c0)) {
            fprintf(stderr, "[test-ep-rep] FATAL: failed to init 2-rank test engines\n");
            engine.destroy();
            return 1;
        }
        std::mt19937 rng(12345);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        double max_diff = 0.0;
        int sum_skew_bal = 0, n_checks = 0;
        for (int B : {1, 4, 12}) {
            std::vector<uint16_t> x_bf16((size_t)B * H);
            for (size_t i = 0; i < x_bf16.size(); ++i) {
                float f = dist(rng);
                uint32_t u; std::memcpy(&u, &f, 4);
                x_bf16[i] = (uint16_t)(u >> 16);
            }
            for (int lid = 0; lid < L; ++lid) {
                if (!engine.cfg().is_moe_layer(lid)) continue;
                std::vector<float> ref_out, r0_out, r1_out;
                engine.run_moe_layer_local(lid, B, x_bf16.data(), ref_out);
                int u0 = eng0.run_moe_layer_local(lid, B, x_bf16.data(), r0_out);
                int u1 = eng1.run_moe_layer_local(lid, B, x_bf16.data(), r1_out);
                for (size_t i = 0; i < ref_out.size(); ++i) {
                    double d = std::fabs((double)(r0_out[i] + r1_out[i]) - (double)ref_out[i]);
                    if (d > max_diff) max_diff = d;
                }
                sum_skew_bal += std::abs(u0 - u1);
                n_checks++;
            }
        }
        fprintf(stderr, "[test-ep-rep] Move 2 (ep_rep=4) vs world=1 ref across B={1,4,12} (%d layer checks): max_diff=%.6f | mean |U0-U1|=%.2f\n",
                n_checks, max_diff, (double)sum_skew_bal / std::max(1, n_checks));
        eng0.destroy();
        eng1.destroy();
        engine.destroy();
        if (rdma) rdma_destroy(rdma);
        return (max_diff < 1e-3) ? 0 : 1;
    }

    if (cmd == "calibrate-hot-experts") {
        if (!dspark) {
            fprintf(stderr, "[main] FATAL: calibrate-hot-experts requires --draft-model <dir>\n");
            engine.destroy();
            if (rdma) rdma_destroy(rdma);
            return 2;
        }
        ErgoTokenizer tok;
        if (!tok.load(model_dir + "/tokenizer.model")) {
            delete dspark;
            engine.destroy();
            if (rdma) rdma_destroy(rdma);
            return 1;
        }
        // 6 strictly OUT-OF-SAMPLE calibration prompts (disjoint from bench_harness.py & spec-bench!)
        const std::vector<std::string> cal_prompts = {
            "Write a TypeScript async rate limiter using a token bucket algorithm with unit tests and clear complexity notes.",
            "Prove why the square root of 3 is irrational and derive the continued fraction expansion of sqrt(3) step by step.",
            "Explain how Linux epoll edge-triggered mode differs from level-triggered mode and show the correct non-blocking read loop in C.",
            "Design a normalized relational database schema for an airline reservation system handling seat holds, overbooking, and cancellations.",
            "Compare B+ trees and LSM trees for write-heavy time-series workloads, including compaction amplification and point lookup latency.",
            "Summarize the key tradeoffs between Raft and Paxos consensus protocols for a 5-node geo-distributed key-value store."
        };
        SampleParams sp{0.0f, 0.99f, 0, 42};
        dspark->set_spec_k(8);
        dspark->set_conf_thresh(0.25f);
        dspark->set_spec_tree(12, 0.08f);
        engine.set_moe_probe(true);
        for (const auto& pr : cal_prompts) {
            ChatMessage m{"user", pr, "", {}};
            auto pids = tok.apply_chat_template({m}, "", true);
            engine.reset_cache();
            dspark->reset_cache();
            uint32_t t = dspark->prefill_and_sample(pids, sp, nullptr);
            int gen = 1;
            while (gen < 128 && !tok.is_eos(t)) {
                auto batch = dspark->spec_step(t, sp, 128 - gen);
                for (uint32_t bt : batch) {
                    t = bt; ++gen;
                    if (tok.is_eos(t) || gen >= 128) break;
                }
            }
        }
        auto my_moe = engine.moe_probe_samples();
        engine.set_moe_probe(false);
        std::vector<ErgoEngine::MoeProbeSample> peer_moe(my_moe.size());
        if (world > 1 && !my_moe.empty()) {
            rdma_exchange(rdma, my_moe.data(), peer_moe.data(),
                          my_moe.size() * sizeof(ErgoEngine::MoeProbeSample));
        }
        if (rank == 0) {
            uint64_t hit_cnt[64][256] = {{0}};
            int n_samples = 0;
            for (size_t i = 0; i < my_moe.size(); ++i) {
                if (my_moe[i].B < 2) continue;
                uint32_t lid = my_moe[i].lid;
                uint64_t r0_lo = my_moe[i].mask_lo, r0_hi = my_moe[i].mask_hi;
                uint64_t r1_lo = peer_moe[i].mask_lo, r1_hi = peer_moe[i].mask_hi;
                for (int b = 0; b < 64; ++b) {
                    if (r0_lo & (1ull << b)) hit_cnt[lid][b]++;
                    if (r0_hi & (1ull << b)) hit_cnt[lid][64 + b]++;
                    if (r1_lo & (1ull << b)) hit_cnt[lid][128 + b]++;
                    if (r1_hi & (1ull << b)) hit_cnt[lid][192 + b]++;
                }
                n_samples++;
            }
            std::string out_path = ecfg.hot_experts_path;
            FILE* fp = std::fopen(out_path.c_str(), "wb");
            if (!fp) {
                fprintf(stderr, "[calibrate-hot-experts] FATAL: cannot write %s\n", out_path.c_str());
            } else {
                fprintf(fp, "{\n  \"num_layers\": 64,\n  \"num_experts\": 256,\n  \"max_r\": 32,\n  \"samples\": %d,\n  \"layers\": {\n", n_samples);
                for (int l = 1; l < 64; ++l) {
                    std::vector<std::pair<uint64_t, int>> v0, v1;
                    for (int e = 0; e < 128; ++e) v0.push_back({hit_cnt[l][e], e});
                    for (int e = 0; e < 128; ++e) v1.push_back({hit_cnt[l][128 + e], 128 + e});
                    std::sort(v0.rbegin(), v0.rend());
                    std::sort(v1.rbegin(), v1.rend());
                    fprintf(fp, "    \"%d\": {\"r0_hot\": [", l);
                    for (int k = 0; k < 32; ++k) fprintf(fp, "%s%d", k ? "," : "", v0[k].second);
                    fprintf(fp, "], \"r1_hot\": [");
                    for (int k = 0; k < 32; ++k) fprintf(fp, "%s%d", k ? "," : "", v1[k].second);
                    fprintf(fp, "]}%s\n", (l < 63) ? "," : "");
                }
                fprintf(fp, "  }\n}\n");
                std::fclose(fp);
                printf("[calibrate-hot-experts] Wrote out-of-sample hot-expert table (%d verify layer samples) to %s\n",
                       n_samples, out_path.c_str());
                fflush(stdout);
            }
        }
        delete dspark;
        engine.destroy();
        if (rdma) rdma_destroy(rdma);
        return 0;
    }

    if (cmd == "bench") {
        std::vector<uint32_t> prompt((size_t)prompt_len);
        for (int i = 0; i < prompt_len; ++i) prompt[i] = (uint32_t)(1000 + (i * 37) % 100000);
        SampleParams sp{0.0f, 0.99f, 0, 42};

        for (int r = 0; r < runs; ++r) {
            engine.reset_cache();
            struct timespec t0, t1, t2;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            uint32_t tok = engine.prefill_and_sample(prompt, sp, nullptr);
            clock_gettime(CLOCK_MONOTONIC, &t1);
            auto pf_st = engine.stats();
            double d_ag = 0, d_ahw = 0, d_asub = 0, d_aenc = 0, d_ar = 0;
            double d_mg = 0, d_mhw = 0, d_msub = 0, d_menc = 0, d_mr = 0, d_lm = 0, d_tk = 0;
            for (int d = 1; d < decode_len; ++d) {
                tok = engine.decode_step_and_sample(tok, sp);
                auto st = engine.stats();
                d_ag += st.prof_attn_gpu_ms; d_ahw += st.prof_attn_hw_ms; d_asub += st.prof_attn_sub_ms; d_aenc += st.prof_attn_enc_ms; d_ar += st.prof_attn_rdma_ms;
                d_mg += st.prof_moe_gpu_ms;  d_mhw += st.prof_moe_hw_ms;  d_msub += st.prof_moe_sub_ms;  d_menc += st.prof_moe_enc_ms;  d_mr += st.prof_moe_rdma_ms;
                d_lm += st.prof_lmhead_ms;   d_tk += st.prof_topk_ms;
            }
            clock_gettime(CLOCK_MONOTONIC, &t2);
            double prefill_s = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
            double decode_s  = (t2.tv_sec - t1.tv_sec) + (t2.tv_nsec - t1.tv_nsec) * 1e-9;
            int nd = std::max(1, decode_len - 1);
            if (rank == 0) {
                printf("run %d: prefill %d tok in %.3fs (%.2f tok/s) | decode %d tok in %.3fs (%.2f tok/s) | last_tok=%u\n",
                       r + 1, prompt_len, prefill_s, (double)prompt_len / prefill_s,
                       decode_len - 1, decode_s, (double)(decode_len - 1) / decode_s, tok);
                if (ecfg.profile) {
                    printf("  [prof prefill] attn_gpu=%.1fms attn_rdma=%.1fms moe_gpu=%.1fms moe_rdma=%.1fms lmhead=%.1fms topk=%.1fms\n",
                           pf_st.prof_attn_gpu_ms, pf_st.prof_attn_rdma_ms, pf_st.prof_moe_gpu_ms,
                           pf_st.prof_moe_rdma_ms, pf_st.prof_lmhead_ms, pf_st.prof_topk_ms);
                    printf("  [prof decode ] attn_gpu=%.2fms (enc=%.2f sub=%.2f hw=%.2f post=%.2f) attn_rdma=%.2fms | moe_gpu=%.2fms (enc=%.2f sub=%.2f hw=%.2f post=%.2f) moe_rdma=%.2fms lm=%.2f tk=%.2f\n",
                           d_ag / nd, d_aenc / nd, d_asub / nd, d_ahw / nd, (d_ag - d_aenc - d_asub - d_ahw) / nd, d_ar / nd,
                           d_mg / nd, d_menc / nd, d_msub / nd, d_mhw / nd, (d_mg - d_menc - d_msub - d_mhw) / nd, d_mr / nd,
                           d_lm / nd, d_tk / nd);
                }
                fflush(stdout);
            }
        }
        engine.destroy();
        if (rdma) rdma_destroy(rdma);
        return 0;
    }

    if (cmd == "spec-bench") {
        if (!dspark) {
            fprintf(stderr, "[main] FATAL: spec-bench requires --draft-model <dir>\n");
            engine.destroy();
            if (rdma) rdma_destroy(rdma);
            return 2;
        }
        ErgoTokenizer tok;
        if (!tok.load(model_dir + "/tokenizer.model")) {
            delete dspark;
            engine.destroy();
            if (rdma) rdma_destroy(rdma);
            return 1;
        }

        const std::vector<std::pair<std::string, std::string>> prompts = {
            {"math", "Solve step by step: What is 17 * 29 + 43 * 19? Give the final answer clearly."},
            {"code", "Write a clean C++ function that implements an LRU cache with O(1) get and put operations using std::list and std::unordered_map."},
            {"tech", "Explain how Apple Silicon unified memory and dual-rail Thunderbolt RDMA work together for tensor-parallel LLM inference in 3 concise paragraphs."},
        };

        SampleParams sp{0.0f, 0.99f, 0, 42};

        // 1. Greedy exactness gate on prompt 0: compare 32 tokens with spec=off vs spec=on (K=spec_k)!
        {
            ChatMessage m{"user", prompts[0].second, "", {}};
            auto pids = tok.apply_chat_template({m}, "", true);
            fprintf(stderr, "[spec-bench] rank %d starting spec-verify (pids=%zu)...\n", rank, pids.size());
            engine.reset_cache();
            dspark->reset_cache();
            std::vector<uint32_t> ref_toks;
            uint32_t t = engine.prefill_and_sample(pids, sp, nullptr);
            ref_toks.push_back(t);
            for (int i = 1; i < 32 && !tok.is_eos(t); ++i) {
                t = engine.decode_step_and_sample(t, sp);
                ref_toks.push_back(t);
            }
            fprintf(stderr, "[spec-bench] rank %d ref done (%zu tok), running spec-tree=12 verify...\n", rank, ref_toks.size());

            engine.reset_cache();
            dspark->reset_cache();
            dspark->reset_stats();
            dspark->set_spec_k(spec_k);
            dspark->set_spec_tree(12, 0.05f);
            std::vector<uint32_t> spec_toks;
            t = dspark->prefill_and_sample(pids, sp, nullptr);
            spec_toks.push_back(t);
            while ((int)spec_toks.size() < (int)ref_toks.size() && !tok.is_eos(t)) {
                auto batch = dspark->spec_step(t, sp, (int)ref_toks.size() - (int)spec_toks.size());
                for (uint32_t bt : batch) {
                    spec_toks.push_back(bt);
                    t = bt;
                    if (tok.is_eos(t) || spec_toks.size() >= ref_toks.size()) break;
                }
            }
            int match_n = 0;
            for (size_t i = 0; i < std::min(ref_toks.size(), spec_toks.size()); ++i) {
                if (ref_toks[i] == spec_toks[i]) match_n++;
                else break;
            }
            if (rank == 0) {
                const auto& vst = dspark->stats();
                double vcyc = std::max(1.0, (double)vst.cycles);
                printf("[spec-verify T12] greedy exact match vs spec=off: %d/%zu tokens (%s) | acc_len=%.2f bwins=%llu | draft=%.1fms inj=%.1fms ver=%.1fms/cyc\n",
                       match_n, ref_toks.size(), (match_n == (int)ref_toks.size()) ? "PASS BIT-EXACT" : "MISMATCH",
                       vst.mean_accept_len(), (unsigned long long)vst.tree_branch_wins,
                       vst.draft_ms / vcyc, vst.inject_ms / vcyc, vst.verify_ms / vcyc);
                if (match_n < (int)ref_toks.size()) {
                    printf("  first diff at %d: ref=%u spec=%u\n", match_n, ref_toks[match_n], spec_toks[match_n]);
                }
                fflush(stdout);
            }
        }

        // 2. A/B Sweep: Linear Control vs Move 37 VanillaMarkov Speculative Tree threshold tuning!
        struct SpecCfg { int k; float conf; int tree; float t_thresh; const char* tag; };
        const SpecCfg configs[] = {
            {8, 0.25f,  0, 0.00f, "LIN-c25"},
            {8, 0.25f, 10, 0.08f, "T10-08 "},
            {8, 0.25f, 12, 0.08f, "T12-08 "},
            {8, 0.25f, 12, 0.10f, "T12-10 "},
            {8, 0.25f, 12, 0.12f, "T12-12 "},
        };
        for (const auto& sc : configs) {
            dspark->set_spec_k(sc.k);
            dspark->set_conf_thresh(sc.conf);
            dspark->set_spec_tree(sc.tree, sc.t_thresh);
            double sum_tok_s = 0.0;
            double tot_s = 0.0;
            int tot_toks = 0;
            dspark->reset_stats();
            for (const auto& pr : prompts) {
                ChatMessage m{"user", pr.second, "", {}};
                auto pids = tok.apply_chat_template({m}, "", true);
                engine.reset_cache();
                dspark->reset_cache();
                auto prev_st = dspark->stats();
                uint32_t t = dspark->prefill_and_sample(pids, sp, nullptr);
                struct timespec t0, t1;
                clock_gettime(CLOCK_MONOTONIC, &t0);
                int gen = 1;
                while (gen < decode_len && !tok.is_eos(t)) {
                    auto batch = dspark->spec_step(t, sp, decode_len - gen);
                    for (uint32_t bt : batch) {
                        t = bt;
                        ++gen;
                        if (tok.is_eos(t) || gen >= decode_len) break;
                    }
                }
                clock_gettime(CLOCK_MONOTONIC, &t1);
                double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
                int dec = std::max(1, gen - 1);
                tot_s += dt;
                tot_toks += dec;
                sum_tok_s += (double)dec / dt;
                if (rank == 0) {
                    const auto& cs = dspark->stats();
                    double dc = std::max(1.0, (double)(cs.cycles - prev_st.cycles));
                    double da = (double)(cs.emitted - prev_st.emitted) / dc;
                    uint64_t bw = cs.tree_branch_wins - prev_st.tree_branch_wins;
                    printf("  [%s %-4s] %d tok in %.3fs (%.2f tok/s) | acc=%.2f bw=%llu | d=%.1f i=%.1f v=%.1fms/cyc\n",
                           sc.tag, pr.first.c_str(), dec, dt, (double)dec / dt, da, (unsigned long long)bw,
                           (cs.draft_ms - prev_st.draft_ms) / dc,
                           (cs.inject_ms - prev_st.inject_ms) / dc,
                           (cs.verify_ms - prev_st.verify_ms) / dc);
                    fflush(stdout);
                }
            }
            const auto& st = dspark->stats();
            if (rank == 0) {
                double cyc = std::max(1.0, (double)st.cycles);
                printf("=> [%s] SUMMARY: %.2f tok/s agg (%.2f mean) | acc_len=%.2f | avgB=%.2f | bwins=%llu/%llu | draft=%.1fms inj=%.1fms ver=%.1fms /cyc\n",
                       sc.tag, (double)tot_toks / tot_s, sum_tok_s / prompts.size(),
                       st.mean_accept_len(),
                       sc.tree > 0 ? (double)st.tree_nodes_total / cyc : (1.0 + (double)st.proposed / cyc),
                       (unsigned long long)st.tree_branch_wins, (unsigned long long)st.cycles,
                       st.draft_ms / cyc, st.inject_ms / cyc, st.verify_ms / cyc);
                fflush(stdout);
            }
        }

        // 3. Stochastic (T=0.6) SpecInfer/Sequoia tree verification smoke test on prompt 1 (code, 64 tok)
        {
            SampleParams sp06{0.6f, 0.99f, 0, 42};
            dspark->set_spec_k(8);
            dspark->set_conf_thresh(0.25f);
            dspark->set_spec_tree(12, 0.08f);
            dspark->reset_stats();
            dspark->seed_rng(42);
            engine.seed_rng(42);
            ChatMessage m{"user", prompts[1].second, "", {}};
            auto pids = tok.apply_chat_template({m}, "", true);
            engine.reset_cache();
            dspark->reset_cache();
            uint32_t t = dspark->prefill_and_sample(pids, sp06, nullptr);
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            int gen = 1;
            while (gen < 64 && !tok.is_eos(t)) {
                auto batch = dspark->spec_step(t, sp06, 64 - gen);
                for (uint32_t bt : batch) {
                    t = bt; ++gen;
                    if (tok.is_eos(t) || gen >= 64) break;
                }
            }
            clock_gettime(CLOCK_MONOTONIC, &t1);
            double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
            if (rank == 0) {
                const auto& st = dspark->stats();
                double cyc = std::max(1.0, (double)st.cycles);
                printf("=> [T12-08 T=0.6 code] %d tok in %.3fs (%.2f tok/s) | acc_len=%.2f | avgB=%.2f | bwins=%llu/%llu | d=%.1f i=%.1f v=%.1fms/cyc\n",
                       gen - 1, dt, (double)(gen - 1) / dt, st.mean_accept_len(),
                       (double)st.tree_nodes_total / cyc,
                       (unsigned long long)st.tree_branch_wins, (unsigned long long)st.cycles,
                       st.draft_ms / cyc, st.inject_ms / cyc, st.verify_ms / cyc);
                fflush(stdout);
            }
        }

        delete dspark;
        engine.destroy();
        if (rdma) rdma_destroy(rdma);
        return 0;
    }

    if (cmd == "stage0-probe") {
        if (!dspark) {
            fprintf(stderr, "[main] FATAL: stage0-probe requires --draft-model <dir>\n");
            engine.destroy();
            if (rdma) rdma_destroy(rdma);
            return 2;
        }
        ErgoTokenizer tok;
        if (!tok.load(model_dir + "/tokenizer.model")) {
            delete dspark;
            engine.destroy();
            if (rdma) rdma_destroy(rdma);
            return 1;
        }

        // ====================================================================
        // PROBE 0A: Exact T_ver(B) & per-stage profile for B in {1,2,4,6,8,10,12}
        // ====================================================================
        {
            engine.set_profile(true);
            std::vector<uint32_t> seed_prompt(64);
            for (int i = 0; i < 64; ++i) seed_prompt[i] = (uint32_t)(1000 + i * 17);
            SampleParams sp{0.0f, 0.99f, 0, 42};
            engine.reset_cache();
            engine.prefill_and_sample(seed_prompt, sp, nullptr);

            const int bs[] = {1, 2, 4, 6, 8, 10, 12};
            if (rank == 0) {
                printf("\n=== PROBE 0A: T_ver(B) & Per-Stage Breakdown (ctx=64, 8 timed calls) ===\n");
                printf("  B  | total_ms | attn_gpu(hw)    | attn_rdma | moe_gpu(hw)     | moe_rdma | lmhead | topk  | attn_GB/s\n");
                printf("-----+----------+-----------------+-----------+-----------------+----------+--------+-------+----------\n");
                fflush(stdout);
            }
            for (int B : bs) {
                std::vector<uint32_t> tids((size_t)B);
                for (int i = 0; i < B; ++i) tids[i] = (uint32_t)(2000 + i * 97 + B * 13);
                // 2 warmup calls
                for (int w = 0; w < 2; ++w) {
                    engine.forward_tokens(tids.data(), B, 64, B);
                }
                double sum_tot = 0, sum_ag = 0, sum_ahw = 0, sum_ar = 0, sum_mg = 0, sum_mhw = 0, sum_mr = 0, sum_lm = 0, sum_tk = 0;
                const int NREP = 8;
                for (int r = 0; r < NREP; ++r) {
                    if (world > 1) rdma_barrier(rdma);
                    struct timespec t0, t1;
                    clock_gettime(CLOCK_MONOTONIC, &t0);
                    engine.forward_tokens(tids.data(), B, 64, B);
                    clock_gettime(CLOCK_MONOTONIC, &t1);
                    sum_tot += ((t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9) * 1000.0;
                    auto st = engine.stats();
                    sum_ag += st.prof_attn_gpu_ms; sum_ahw += st.prof_attn_hw_ms; sum_ar += st.prof_attn_rdma_ms;
                    sum_mg += st.prof_moe_gpu_ms;  sum_mhw += st.prof_moe_hw_ms;  sum_mr += st.prof_moe_rdma_ms;
                    sum_lm += st.prof_lmhead_ms;   sum_tk += st.prof_topk_ms;
                }
                if (rank == 0) {
                    double ag = sum_ag / NREP, ahw = sum_ahw / NREP;
                    double mg = sum_mg / NREP, mhw = sum_mhw / NREP;
                    double attn_bw = 9.664 / (ag * 1e-3);
                    printf(" %2d  | %7.2f  | %6.2f (%6.2f) | %9.2f | %6.2f (%6.2f) | %8.2f | %6.2f | %5.2f | %7.1f\n",
                           B, sum_tot / NREP, ag, ahw, sum_ar / NREP,
                           mg, mhw, sum_mr / NREP, sum_lm / NREP, sum_tk / NREP, attn_bw);
                    fflush(stdout);
                }
            }
            engine.set_profile(false);
        }

        // ====================================================================
        // PROBE 0B + 0C + 0D: 6-prompt panel (128 tok/prompt, K=8, conf=0.0)
        //   - Ergo-dspark per-stage breakdown
        //   - Move 37 Markov Top-2/3/4 + depth-2 continuation oracle
        //   - Move 2 EP=2 skew & hot-expert Zipf oracle
        // ====================================================================
        const std::vector<std::pair<std::string, std::string>> panel = {
            {"code_dp", "Write a concise Python implementation of Dijkstra's shortest path algorithm using heapq, with type annotations and a 3-line usage example."},
            {"math_num", "Compute the sum of all integers from 1 to 1000 that are divisible by 3 or 5, showing the inclusion-exclusion formula step by step."},
            {"systems_rdma", "Explain how InfiniBand RDMA Write with Immediate works in a 2-node AllReduce over Thunderbolt, covering memory registration, queue pairs, and completion queues."},
            {"sql_window", "Write a PostgreSQL query using window functions to find the top 3 highest-earning employees per department along with their salary delta from the department median."},
            {"rust_lockfree", "Explain the difference between Acquire/Release and SeqCst memory ordering in Rust atomics with a concrete producer-consumer ring buffer example."},
            {"debug_race", "A multithreaded C++ HTTP server occasionally returns truncated responses under load when reusing a shared response buffer. List the top 4 root causes and exact fixes."},
        };

        SampleParams sp{0.0f, 0.99f, 0, 42};
        dspark->set_spec_k(8);
        dspark->set_conf_thresh(0.0f);
        dspark->reset_stats();
        engine.set_moe_probe(true);

        DSparkDrafter::DraftStageProfile dprof_tot{};
        int tot_cycles = 0, tot_rejects = 0;
        int hit_r2 = 0, hit_r3 = 0, hit_r4 = 0, hit_miss = 0;
        int cont_trials = 0, cont_hits = 0;

        // Bucketed by confidence_head c: [0:<0.25, 1:0.25-0.45, 2:0.45-0.65, 3:>=0.65]
        int cb_tot[4] = {0}, cb_rej[4] = {0}, cb_r2[4] = {0}, cb_r3[4] = {0};
        // Bucketed by logit margin (l0 - l1): [0:<0.5, 1:0.5-1.0, 2:1.0-2.0, 3:>=2.0]
        int mb_tot[4] = {0}, mb_rej[4] = {0}, mb_r2[4] = {0};

        // Store per-cycle oracle summaries for tree gain simulation
        struct CycLog { int n_acc; bool r2_hit; bool cont_hit; float rej_conf; float rej_margin; int rej_step; };
        std::vector<CycLog> cyc_logs;

        // Capture 10 sibling-pair candidate sets for sibling overlap probe
        std::vector<std::vector<uint32_t>> sib_batches, lin_batches;

        for (const auto& pr : panel) {
            ChatMessage m{"user", pr.second, "", {}};
            auto pids = tok.apply_chat_template({m}, "", true);
            engine.reset_cache();
            dspark->reset_cache();
            uint32_t t = dspark->prefill_and_sample(pids, sp, nullptr);
            int gen = 1;
            bool pending_cont = false;
            uint32_t pending_cont_tok = 0;
            size_t pending_log_idx = 0;

            while (gen < 128 && !tok.is_eos(t)) {
                std::vector<DSparkDrafter::OracleStep> oracle;
                int n_acc = 0;
                uint32_t bonus = 0, target0 = 0, cont_tok = 0;
                bool has_cont = false;
                auto batch = dspark->spec_step_probe(t, 128 - gen, oracle, n_acc, bonus,
                                                     target0, cont_tok, has_cont, dprof_tot);
                if (rank == 0) {
                    if (pending_cont) {
                        cont_trials++;
                        if (target0 == pending_cont_tok) {
                            cont_hits++;
                            if (pending_log_idx < cyc_logs.size()) cyc_logs[pending_log_idx].cont_hit = true;
                        }
                        pending_cont = false;
                    }
                    if (!oracle.empty()) {
                        tot_cycles++;
                        // Record accepted + rejected step calibration
                        int lim = std::min((int)oracle.size(), n_acc + 1);
                        for (int s = 0; s < lim; ++s) {
                            float c = oracle[s].conf;
                            float mg = oracle[s].logits[0] - oracle[s].logits[1];
                            int ci = (c < 0.25f) ? 0 : (c < 0.45f) ? 1 : (c < 0.65f) ? 2 : 3;
                            int mi = (mg < 0.5f) ? 0 : (mg < 1.0f) ? 1 : (mg < 2.0f) ? 2 : 3;
                            cb_tot[ci]++;
                            mb_tot[mi]++;
                            if (s == n_acc && n_acc < (int)oracle.size()) {
                                cb_rej[ci]++;
                                mb_rej[mi]++;
                            }
                        }
                        bool is_r2 = false;
                        float rc = 1.0f, rmg = 10.0f;
                        if (n_acc < (int)oracle.size()) {
                            tot_rejects++;
                            rc = oracle[n_acc].conf;
                            rmg = oracle[n_acc].logits[0] - oracle[n_acc].logits[1];
                            int ci = (rc < 0.25f) ? 0 : (rc < 0.45f) ? 1 : (rc < 0.65f) ? 2 : 3;
                            int mi = (rmg < 0.5f) ? 0 : (rmg < 1.0f) ? 1 : (rmg < 2.0f) ? 2 : 3;
                            if (bonus == oracle[n_acc].cands[1]) {
                                hit_r2++; cb_r2[ci]++; mb_r2[mi]++; is_r2 = true;
                            } else if (bonus == oracle[n_acc].cands[2]) {
                                hit_r3++; cb_r3[ci]++;
                            } else if (bonus == oracle[n_acc].cands[3]) {
                                hit_r4++;
                            } else {
                                hit_miss++;
                            }
                        }
                        pending_log_idx = cyc_logs.size();
                        cyc_logs.push_back({n_acc, is_r2, false, rc, rmg, n_acc});
                        if (has_cont) {
                            pending_cont = true;
                            pending_cont_tok = cont_tok;
                        }
                        if (oracle.size() >= 8 && sib_batches.size() < 10) {
                            std::vector<uint32_t> sb(8), lb(8);
                            for (int s = 0; s < 4; ++s) {
                                sb[2 * s] = oracle[s].cands[0];
                                sb[2 * s + 1] = oracle[s].cands[1];
                            }
                            for (int s = 0; s < 8; ++s) lb[s] = oracle[s].cands[0];
                            sib_batches.push_back(sb);
                            lin_batches.push_back(lb);
                        }
                    }
                }
                for (uint32_t bt : batch) {
                    t = bt;
                    ++gen;
                    if (tok.is_eos(t) || gen >= 128) break;
                }
            }
        }

        // Gather Move 2 samples from both ranks BEFORE clearing moe_probe
        auto my_moe = engine.moe_probe_samples();
        std::vector<ErgoEngine::MoeProbeSample> peer_moe(my_moe.size());
        if (world > 1 && !my_moe.empty()) {
            rdma_exchange(rdma, my_moe.data(), peer_moe.data(),
                          my_moe.size() * sizeof(ErgoEngine::MoeProbeSample));
        }

        // Sibling overlap test: broadcast 10 sib_batches + 10 lin_batches from rank 0
        uint32_t n_sib = (uint32_t)sib_batches.size();
        if (world > 1) rdma_broadcast(rdma, &n_sib, sizeof(n_sib), 0);
        if (rank != 0) {
            sib_batches.assign(n_sib, std::vector<uint32_t>(8, 0));
            lin_batches.assign(n_sib, std::vector<uint32_t>(8, 0));
        }
        double sib_u_avg = 0.0, lin_u_avg = 0.0;
        if (n_sib > 0) {
            for (uint32_t i = 0; i < n_sib; ++i) {
                if (world > 1) {
                    rdma_broadcast(rdma, sib_batches[i].data(), 8 * sizeof(uint32_t), 0);
                    rdma_broadcast(rdma, lin_batches[i].data(), 8 * sizeof(uint32_t), 0);
                }
            }
            engine.set_moe_probe(true);
            for (uint32_t i = 0; i < n_sib; ++i) {
                engine.forward_tokens(lin_batches[i].data(), 8, 64, 1);
            }
            auto lin_s = engine.moe_probe_samples();
            engine.set_moe_probe(true);
            for (uint32_t i = 0; i < n_sib; ++i) {
                engine.forward_tokens(sib_batches[i].data(), 8, 64, 1);
            }
            auto sib_s = engine.moe_probe_samples();
            engine.set_moe_probe(false);

            auto mean_u = [](const std::vector<ErgoEngine::MoeProbeSample>& v) {
                double s = 0.0;
                for (const auto& x : v) s += (double)(__builtin_popcountll(x.mask_lo) + __builtin_popcountll(x.mask_hi));
                return v.empty() ? 0.0 : s / (double)v.size();
            };
            lin_u_avg = mean_u(lin_s);
            sib_u_avg = mean_u(sib_s);
        } else {
            engine.set_moe_probe(false);
        }

        if (rank == 0) {
            const auto& ds = dspark->stats();
            double cyc = std::max(1.0, (double)ds.cycles);
            printf("\n=== PROBE 0B: Ergo-dspark Per-Stage Breakdown (K=8, conf=0, %llu cycles) ===\n",
                   (unsigned long long)ds.cycles);
            printf("  draft_5L   : %.2f ms/cyc\n", dprof_tot.l5_ms / cyc);
            printf("  draft_lmhd : %.2f ms/cyc\n", dprof_tot.lmhead_ms / cyc);
            printf("  draft_mkv  : %.2f ms/cyc (8 steps -> %.2f ms/step)\n", dprof_tot.markov_ms / cyc, dprof_tot.markov_ms / (cyc * 8.0));
            printf("  draft_tot  : %.2f ms/cyc | inject: %.2f ms/cyc | verify(B=9): %.2f ms/cyc\n",
                   ds.draft_ms / cyc, ds.inject_ms / cyc, ds.verify_ms / cyc);
            printf("  baseline K=8 linear acc_len = %.3f (%.1f%% accept)\n", ds.mean_accept_len(), ds.accept_rate());

            printf("\n=== PROBE 0C: Move 37 VanillaMarkov Speculative Tree Oracle (%d cycles, %d rejections) ===\n",
                   tot_cycles, tot_rejects);
            double rdenom = std::max(1.0, (double)tot_rejects);
            printf("  Rejected target in Markov rank-2: %d/%d (%.1f%%)\n", hit_r2, tot_rejects, 100.0 * hit_r2 / rdenom);
            printf("  Rejected target in Markov rank-3: %d/%d (%.1f%%)\n", hit_r3, tot_rejects, 100.0 * hit_r3 / rdenom);
            printf("  Rejected target in Markov rank-4: %d/%d (%.1f%%)\n", hit_r4, tot_rejects, 100.0 * hit_r4 / rdenom);
            printf("  Rejected target rank > 4        : %d/%d (%.1f%%)\n", hit_miss, tot_rejects, 100.0 * hit_miss / rdenom);
            printf("  Depth-2 continuation hit rate (given rank-2 hit): %d/%d (%.1f%%)\n",
                   cont_hits, cont_trials, 100.0 * cont_hits / std::max(1.0, (double)cont_trials));
            printf("  Sibling expert overlap (B=8, rank 0 local U/layer): linear=%.2f vs 4x2-siblings=%.2f (%.1f%% fewer unique experts!)\n",
                   lin_u_avg, sib_u_avg, 100.0 * (lin_u_avg - sib_u_avg) / std::max(1e-6, lin_u_avg));

            const char* clabs[4] = {"c < 0.25", "0.25..0.45", "0.45..0.65", "c >= 0.65"};
            printf("  By confidence_head bucket:\n");
            for (int i = 0; i < 4; ++i) {
                printf("    %-10s: steps=%4d rej=%3d (rej%%=%5.1f%%) | r2_hit=%3d (%.1f%% of rej) r3_hit=%2d\n",
                       clabs[i], cb_tot[i], cb_rej[i], 100.0 * cb_rej[i] / std::max(1, cb_tot[i]),
                       cb_r2[i], 100.0 * cb_r2[i] / std::max(1, cb_rej[i]), cb_r3[i]);
            }
            const char* mlabs[4] = {"m < 0.5", "0.5..1.0", "1.0..2.0", "m >= 2.0"};
            printf("  By Markov logit margin (l1 - l2):\n");
            for (int i = 0; i < 4; ++i) {
                printf("    %-10s: steps=%4d rej=%3d (rej%%=%5.1f%%) | r2_hit=%3d (%.1f%% of rej)\n",
                       mlabs[i], mb_tot[i], mb_rej[i], 100.0 * mb_rej[i] / std::max(1, mb_tot[i]),
                       mb_r2[i], 100.0 * mb_r2[i] / std::max(1, mb_rej[i]));
            }
            // Exact simulated E[acc_len] with top-2 branch at rejected step (1-step and 2-step)
            double sum_lin = 0, sum_t1 = 0, sum_t2 = 0;
            for (const auto& cl : cyc_logs) {
                sum_lin += (double)(cl.n_acc + 1);
                sum_t1 += (double)(cl.n_acc + 1 + (cl.r2_hit ? 1 : 0));
                sum_t2 += (double)(cl.n_acc + 1 + (cl.r2_hit ? 1 : 0) + (cl.cont_hit ? 1 : 0));
            }
            double nc = std::max(1.0, (double)cyc_logs.size());
            printf("  Oracle E[emitted/cycle]: linear=%.3f | +top2_leaf=%.3f (+%.1f%%) | +top2_depth2=%.3f (+%.1f%%)\n",
                   sum_lin / nc, sum_t1 / nc, 100.0 * (sum_t1 - sum_lin) / sum_lin,
                   sum_t2 / nc, 100.0 * (sum_t2 - sum_lin) / sum_lin);

            // ================================================================
            // PROBE 0D: Move 2 EP=2 Skew & Hot-Expert Replication Oracle
            // ================================================================
            printf("\n=== PROBE 0D: Move 2 EP=2 Rank Skew & Hot-Expert Replication Oracle ===\n");
            // Filter to B == 9 (verify calls)
            uint64_t hit_cnt[64][256] = {{0}};
            double sum_u0 = 0, sum_u1 = 0, sum_umax = 0, sum_uavg = 0;
            int n_ver_layers = 0;
            for (size_t i = 0; i < my_moe.size(); ++i) {
                if (my_moe[i].B < 4) continue;
                uint32_t lid = my_moe[i].lid;
                uint64_t r0_lo = my_moe[i].mask_lo, r0_hi = my_moe[i].mask_hi;
                uint64_t r1_lo = peer_moe[i].mask_lo, r1_hi = peer_moe[i].mask_hi;
                int u0 = __builtin_popcountll(r0_lo) + __builtin_popcountll(r0_hi);
                int u1 = __builtin_popcountll(r1_lo) + __builtin_popcountll(r1_hi);
                sum_u0 += u0; sum_u1 += u1;
                sum_umax += std::max(u0, u1);
                sum_uavg += 0.5 * (u0 + u1);
                n_ver_layers++;
                for (int b = 0; b < 64; ++b) {
                    if (r0_lo & (1ull << b)) hit_cnt[lid][b]++;
                    if (r0_hi & (1ull << b)) hit_cnt[lid][64 + b]++;
                    if (r1_lo & (1ull << b)) hit_cnt[lid][128 + b]++;
                    if (r1_hi & (1ull << b)) hit_cnt[lid][192 + b]++;
                }
            }
            double nv = std::max(1.0, (double)n_ver_layers);
            double avg_umax = sum_umax / nv, avg_uavg = sum_uavg / nv;
            printf("  Verify layer samples (B>=4): %d | mean U0=%.2f U1=%.2f | mean max(U0,U1)=%.2f vs ideal (U0+U1)/2=%.2f (skew=+%.2f experts = +%.1f%%)\n",
                   n_ver_layers, sum_u0 / nv, sum_u1 / nv, avg_umax, avg_uavg,
                   avg_umax - avg_uavg, 100.0 * (avg_umax - avg_uavg) / std::max(1e-6, avg_uavg));

            // Simulate replicating top-R hottest experts per layer (R/2 from rank0->rank1, R/2 from rank1->rank0,
            // or global top-R across 0..255!) with deterministic 2-pass dynamic balancing
            const int Rs[] = {8, 16, 24, 32, 48};
            for (int R : Rs) {
                // Pick top-R global experts per layer (each replicated to the opposite rank -> total extra = R experts across both ranks = R/2 per rank, OR R per rank = 2R global hot experts!)
                // Here R = extra experts loaded PER MAC (R/2 + R/2 = R slots per Mac -> top-R from rank0 replicated to rank1, top-R from rank1 replicated to rank0 = 2R replicated total, cost = R * 2.18 GiB/Mac!)
                uint64_t rep_r0_lo[64] = {0}, rep_r0_hi[64] = {0}, rep_r1_lo[64] = {0}, rep_r1_hi[64] = {0};
                double tot_hits = 0, cov_hits = 0;
                for (int l = 1; l < 64; ++l) {
                    // Top-R from rank 0 (0..127) -> replicated onto rank 1
                    std::vector<std::pair<uint64_t, int>> v0, v1;
                    for (int e = 0; e < 128; ++e) { v0.push_back({hit_cnt[l][e], e}); tot_hits += hit_cnt[l][e]; }
                    for (int e = 0; e < 128; ++e) { v1.push_back({hit_cnt[l][128 + e], e}); tot_hits += hit_cnt[l][128 + e]; }
                    std::sort(v0.rbegin(), v0.rend());
                    std::sort(v1.rbegin(), v1.rend());
                    for (int k = 0; k < R && k < 128; ++k) {
                        int e0 = v0[k].second;
                        cov_hits += v0[k].first;
                        if (e0 < 64) rep_r0_lo[l] |= (1ull << e0); else rep_r0_hi[l] |= (1ull << (e0 - 64));
                        int e1 = v1[k].second;
                        cov_hits += v1[k].first;
                        if (e1 < 64) rep_r1_lo[l] |= (1ull << e1); else rep_r1_hi[l] |= (1ull << (e1 - 64));
                    }
                }
                double sim_umax = 0.0;
                for (size_t i = 0; i < my_moe.size(); ++i) {
                    if (my_moe[i].B < 4) continue;
                    uint32_t l = my_moe[i].lid;
                    uint64_t r0_lo = my_moe[i].mask_lo, r0_hi = my_moe[i].mask_hi;
                    uint64_t r1_lo = peer_moe[i].mask_lo, r1_hi = peer_moe[i].mask_hi;
                    int fixed0 = __builtin_popcountll(r0_lo & ~rep_r0_lo[l]) + __builtin_popcountll(r0_hi & ~rep_r0_hi[l]);
                    int fixed1 = __builtin_popcountll(r1_lo & ~rep_r1_lo[l]) + __builtin_popcountll(r1_hi & ~rep_r1_hi[l]);
                    int flex   = __builtin_popcountll(r0_lo & rep_r0_lo[l]) + __builtin_popcountll(r0_hi & rep_r0_hi[l])
                               + __builtin_popcountll(r1_lo & rep_r1_lo[l]) + __builtin_popcountll(r1_hi & rep_r1_hi[l]);
                    // Greedy assign each flex expert to argmin(c0, c1)
                    int c0 = fixed0, c1 = fixed1;
                    for (int f = 0; f < flex; ++f) { if (c0 <= c1) c0++; else c1++; }
                    sim_umax += std::max(c0, c1);
                }
                double s_umax = sim_umax / nv;
                double red_pct = 100.0 * (avg_umax - s_umax) / std::max(1e-6, avg_umax);
                printf("  R=%2d/Mac (+%5.1f GiB/Mac): hot_cov=%5.1f%% | sim max(U0,U1)=%.2f (vs %.2f, -%.2f experts = -%.2f%% MoE time)\n",
                       R, R * 2.18, 100.0 * cov_hits / std::max(1.0, tot_hits),
                       s_umax, avg_umax, avg_umax - s_umax, red_pct);
            }
            fflush(stdout);
        }

        delete dspark;
        engine.destroy();
        if (rdma) rdma_destroy(rdma);
        return 0;
    }

    if (cmd == "serve") {
        ErgoTokenizer tok;
        if (!tok.load(model_dir + "/tokenizer.model")) {
            delete dspark;
            engine.destroy();
            if (rdma) rdma_destroy(rdma);
            return 1;
        }
        // Pre-warm all 3 Metal 4 residency banks (bank 0, bank 1, bank 2) before serving HTTP
        // so the very first user request hits 100% resident weights (zero cold bank-wiring latency).
        {
            std::vector<uint32_t> warm = {1, 2, 3, 4};
            SampleParams wsp{0.0f, 0.99f, 0, 42};
            uint32_t wt = dspark ? dspark->prefill_and_sample(warm, wsp, nullptr)
                                 : engine.prefill_and_sample(warm, wsp, nullptr);
            if (dspark) {
                (void)dspark->spec_step(wt, wsp, 8);
                dspark->reset_cache();
                dspark->reset_stats();
            }
            engine.reset_cache();
            if (world > 1) rdma_barrier(rdma);
        }
        ErgoHttpServer srv(engine, tok, model_id, dspark);
        int rc = 0;
        if (rank == 0) {
            rc = srv.run_http_server(host, http_port, g_stop);
        } else {
            srv.run_worker_loop(g_stop);
        }
        delete dspark;
        engine.destroy();
        if (rdma) rdma_destroy(rdma);
        return rc;
    }

    fprintf(stderr, "Unknown command: %s\n", cmd.c_str());
    engine.destroy();
    if (rdma) rdma_destroy(rdma);
    return 2;
}
