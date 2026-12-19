# `ergo-metal` — Bare-Metal Metal 4.1 + Quad-Rail TB5 RDMA Engine for Amazon Ergo (1.1T / 55B Active)

A standalone, zero-Python-runtime **C++20 / Objective-C++ / Metal 4.1 (NAX) / `libibverbs`** distributed inference engine and OpenAI + Anthropic-compatible HTTP/SSE server for **[`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo)** (1.1 trillion total / 55 billion active MXFP4 MoE) with lossless **[`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark)** speculative Markov tree decoding and 4-slot continuous batching across **dual 512 GB Apple M5 Ultra Mac Studios**.

**100% Lossless Quality:** Official MXFP4 routed-expert weights, BF16 dense/attention/shared/LM-head weights, FP32 embeddings/norms/residual stream, BF16 KV cache, and mathematically lossless speculative tree verification (`32/32 BIT-EXACT` greedy parity + SpecInfer/Sequoia sequential residual tree rejection sampling).

---

## Headline Results (`v4.0.0` Move 37 Round 2 Qualified — Dual 512 GB Apple M5 Ultra Mac Studios)

| Metric | `mlx-lm` Baseline (TP=2) | `ergo-metal` v3.0.0 (R1) | **`ergo-metal` v4.0.0 (R2)** | vs R1 / vs MLX |
|---|---:|---:|---:|---:|
| **`c1` Decode Median (`T=0.0`, 6-prompt)** | 14.59 tok/s | 27.31 tok/s | **30.26 tok/s** *(spec-bench **35.90** agg)* | **+10.8% / 2.07×** |
| **`c1` Decode Median (`T=0.6`, 6-prompt)** | — | 29.03 tok/s | **30.20 tok/s** *(math **51.56**, sql **37.79**)* | **+4.0% / 3.54× math** |
| **`c4` Concurrent Aggregate (`SLOTS=4`, `T=0.6` / `T=0.0`)** | N/A | N/A (`c1` only) | **38.45 / 35.53 tok/s** *(9.61 / 8.88 per stream)* | **NEW (2.64× vs MLX)** |
| **Cold 1.8K Prefill (`1,865` real tok)** | 545.1 tok/s | 914.4 tok/s | **1,282.4 tok/s** | **+40.2% / 2.35×** |
| **Cold 7.2K Prefill (`7,240` real tok)** | 544.2 tok/s | 928.6 tok/s | **1,366.5 tok/s** | **+47.2% / 2.51×** |
| **Warm 7.2K Prefix TTFT (`7,238` cached)** | 146.8 ms | 101.9 ms | **85.1 ms** | **-16.5% / 1.72×** |
| **Cold 16K Prefill / Warm 16K TTFT (`3/3` Needle PASS)** | — | — | **1,323.1 tok/s / 164.9 ms** | **3/3 verbatim** |
| **Cold 32K Prefill / Warm 32K TTFT** | — | — | **1,261.9 tok/s / 262.8 ms** *(28.2 dec)* | **32K cached** |
| **62.5K Needle Prefill / Decode (`3/3` PASS)** | — | 691.2 / 32.32 tok/s | **1,148.7 tok/s / 30.75 tok/s** | **+66.2% prefill** |
| **117K Needle Prefill / Decode (`3/3` PASS)** | — | — | **989.1 tok/s / 29.59 tok/s** | **NEW (117K verbatim)** |
| **Cold Startup Wall-Clock** | ~60.0 s | 28.4 s *(ep_rep=4)* | **35.6 s** *(31.8 s @ 10.74 GiB/s, ep_rep=24)* | **1.69× vs MLX** |
| **Peak Unified Memory / RSS / Swap Growth** | 312.9 GiB / 620 MiB | 323.7 GiB | **377.3 GiB / 347.3 GiB RSS / 0.00 MB growth** | **0 `IOGPU` errors** |

---

## Target Hardware & Setup

- **Compute Nodes:** 2× Apple Mac Studio with **Apple M5 Ultra** (80-core Metal 4.1 + NAX GPU, **819–990 GB/s** unified memory bandwidth each, **512 GB unified memory** per node = 1 TB pooled).
- **Interconnect:** **Quad-rail Thunderbolt 5 RDMA** (`libibverbs` `IBV_QPT_UC` across `rdma_en13` + `rdma_en4` + `rdma_en3` + `rdma_en2`).
- **OS & Toolchain:** macOS 26.2+ / macOS 27+, CommandLineTools (`clang++ -std=c++20`) — **Zero-Xcode runtime Metal 4.1 compilation (`ERGO_RUNTIME_METAL=1`)** supported natively on Rank 1 (`tops-mac-studio`) without Xcode installed!

---

## Intended Model Weights

| Role | Hugging Face Repository | Footprint |
|---|---|---|
| **Target Model (MXFP4 MoE + BF16 Dense)** | [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) | ~342 GiB/Mac (TP=2 + EP=2 + `ep_rep=24`) |
| **Speculative Drafter (DSpark 3.24B)** | [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) | 6.48 GB BF16 (~2.4 GiB/Mac load-time Q4_H16) |

```bash
hf download Amazon-FMR/Ergo --local-dir "$HOME/models/Ergo"
hf download Amazon-FMR/Ergo-dspark --local-dir "$HOME/models/Ergo-dspark"
```

*(Transfer checkpoints between Mac Studios at 9+ GB/s using `tbcp`.)*

---

## What Changed in `v4.0.0` (Move 37 Round 2)

1. **Wave 1 — Single-Bank Residency + `NSActivityLatencyCritical` + Zero-Xcode Runtime Metal 4.1 (`native/metal_bridge.{h,mm}`, `src/engine.hpp`):**
   - Replaced 3-bank split queues with **Single-Bank Residency** by default to eliminate macOS desktop `iogpu.dynamic_lwm` bank-switch evictions, added `NSActivityLatencyCritical`, mutex-guarded idle residency keepalive, 12-thread Direct-DMA `F_NOCACHE` loader, and runtime Metal 4.1 compilation fallback (`ERGO_RUNTIME_METAL=1`) verified live on CommandLineTools-only `tops-mac-studio`.
2. **Wave 2 — Prefill Super-Kernels + Zero-RSS `CHUNK=4096` Pool A/B Aliasing (`metal/kernels_r2.metal`, `src/engine.hpp`):**
   - **Direct-Gather `BM=128 BN=64(32G+32U) BK=128` Padded `Ws[64×136]` 8-SG MXFP4 MoE** (`moe_build_ep_buckets_128_r2`, `moe_mxfp4_up_seg128_r2`, `moe_mxfp4_dn_seg128_r2`).
   - **`BQ=64 BK=64` Direct-KV + Direct-Q 8-SG `FlashPrefill v4`** (`flash_prefill_gqa_d128_v4_r2`) + **`64×128` Swizzled BF16 NAX** (`gemm_bf16_nax_swiz_64x128_r2`) + **Hoisted-LUT Unpack-Once MXFP4 Verify** (`moe_mxfp4_verify_{up,down}_r2`).
   - Pool A/B scratch aliasing raises chunk size from `3072 → 4096` with zero extra RSS.
3. **Wave 3 — Zero-Copy `12 MiB` Prefill RDMA + Zero-Barrier Ping-Pong Streamed Decode/Verify RDMA + 1-Ahead Event Pipelining (`native/rdma_transport.{h,c}`, `src/engine.hpp`):**
   - **Slot 0 (`132 MiB`, `11 × 12 MiB` sub-MRs):** Zero-copy `B=4096` `rdma_zc_exchange` (`3 MiB/rail`, `52.9 GB/s` bidir observed on Attn) with GPU-fused `post_norm_residual_next_norm_zc_r2` and `moe_finalize_residual_next_norm_{bf16,f32}_zc_r2`.
   - **Slot 1 (`12 MiB`):** Dual-size zero-barrier ping-pong streamed RDMA (`rdma_stream_begin_dual`, `rdma_stream_exchange_only`, `rdma_stream_repost_recv`) collapsing **126 per-layer barriers → 1 barrier**, paired with 1-ahead GPU-side `MTLSharedEvent` command-buffer pipelining across `L1..L63`.
4. **Wave 4 — Multi-Slot Continuous Batching (`SLOTS=4`) + Fused Q8 Markov Top-64 + Anthropic `/v1/messages` + LRU Tokenizer (`src/server.hpp`, `src/dspark.hpp`, `src/tokenizer.hpp`):**
   - 4-slot multi-stream KV cache + lockstep `DECODE_BATCH` scheduler + zero-branch 2-row/SG **`gemv_bf16_m4_2r_r2`** (`38.45 tok/s` aggregate at `c4 T=0.6`, `35.53 tok/s` at `c4 T=0.0`).
   - Single-pass `dspark_markov_top64_phase2_r2` eliminates `s_step_logits_` DRAM round-trips for `T>0`, `k_out=1` greedy fast path, 256-entry turn-boundary LRU tokenizer cache, and full **Anthropic `/v1/messages`** (non-streaming + SSE) alongside OpenAI `/v1/chat/completions` & `/v1/completions`.
5. **Wave 5 — Move 37 Structural Breakthroughs:**
   - **Move 37B (`ERGO_PLD=1`):** Zero-cost deterministic 6-gram Prompt-Lookup Hybrid running identically on both ranks (`0` RDMA, `< 5 µs` scan, `0.00 ms` draft on hit, 100% lossless greedy).
   - **Move 37C (`router_ep_balance_prefill_r2`):** Zero-RDMA Whole-Expert Prefill EP Load Balancing using the 24 already-resident hot-replicated experts (`--ep-rep 24`), preserving `BM=128` NAX tile density and lifting 7.2K prefill to **1,366.5 tok/s** (`+47.2%` vs R1) and 62.5K prefill to **1,148.7 tok/s** (`+66.2%` vs R1).
   - **Move 37D (`dspark_rms_norm_zc_r2` + TP=2 Zero-Barrier Ping-Pong Streamed + 1-Ahead Pipelined DSpark):** Collapses all 10 draft AllReduces across 5 layers into 1 barrier while retaining full `1,638 GB/s` dual-Mac memory bandwidth (`draft_ms = 5.3–7.67 ms/cyc`, `6.2%` of cycle), plus tuned `--spec-tree-thresh 0.10` (`spec-bench` `35.90 tok/s agg`, `math 51.56 tok/s` live HTTP). *(Move 37A `ERGO_LOCAL_DRAFT=1` was A/B tested and rejected as default because `2.38 GiB` Q4 DSpark is bandwidth-bound and faster TP=2; kept opt-in.)*

---

## Fresh-Start Thunderbolt 5 RDMA Setup

Both Mac Studios require native macOS RDMA enabled (`rdma_ctl enable` in Recovery), up to 4 certified Thunderbolt 5 cables, static Thunderbolt Bridge IPs (`192.168.0.1` / `192.168.0.2`), and passwordless SSH (`mac-rank1`).

See the complete guide in **[`docs/TB5_RDMA_SETUP.md`](docs/TB5_RDMA_SETUP.md)**.

---

## Build, CLI Flags, Environment Variables & Usage

### 1. Build & Sync

```bash
./em build
PEER_HOST=mac-rank1 ./em sync
```

*(Rank 1 does **not** need Xcode; pass `ERGO_RUNTIME_METAL=1` to compile Metal 4.1 kernels at runtime from `metal/*.metal` using CommandLineTools only.)*

### 2. Start the Dual-Mac Server

```bash
PEER_HOST=mac-rank1 \
MODEL_DIR="$HOME/models/Ergo" \
DRAFT_DIR="$HOME/models/Ergo-dspark" \
./em start
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `PEER_HOST` / `ERGO_PEER_HOST` | `mac-rank1` | SSH host alias for Rank 1 Mac Studio |
| `PEER_ROOT` / `ERGO_PEER_ROOT` | `$HOME/ergo-metal` | Remote directory on Rank 1 |
| `MODEL_DIR` / `ERGO_MODEL` | `$HOME/models/Ergo` | `Amazon-FMR/Ergo` directory on Rank 0 |
| `PEER_MODEL_DIR` | *(same as `MODEL_DIR`)* | `Amazon-FMR/Ergo` directory on Rank 1 |
| `DRAFT_DIR` / `ERGO_DRAFT_MODEL` | `$HOME/models/Ergo-dspark` | `Ergo-dspark` directory (`ERGO_DRAFT_MODEL=""` disables spec decode) |
| `PEER_DRAFT_DIR` | *(same as `DRAFT_DIR`)* | `Ergo-dspark` directory on Rank 1 |
| `PORT` / `ERGO_METAL_PORT` | `8092` | HTTP API port |
| `RDMA_PORT` / `ERGO_RDMA_PORT` | `52559` | RDMA handshake TCP port |
| `RANK0_IP` / `ERGO_PEER_IP` | `192.168.0.1` | Rank 0 Thunderbolt Bridge IPv4 |
| `RDMA_DEV0..3` | `rdma_en13, rdma_en4, rdma_en3, rdma_en2` | Active RDMA HCA device names |
| `ERGO_SLOTS` | `4` | Concurrent continuous-batching KV cache slots |
| `ERGO_CHUNK` | `4096` | Prefill chunk size (Pool A/B aliased) |
| `ERGO_EP_REP` | `24` | Calibrated hot-replicated MXFP4 experts/Mac |
| `ERGO_SPEC_K` / `ERGO_SPEC_CONF` | `8` / `0.25` | Max speculative width & adaptive confidence cutoff |
| `ERGO_SPEC_TREE` / `ERGO_SPEC_TREE_THRESH` | `12` / `0.10` | Markov speculative tree node budget & branch threshold |
| `ERGO_RUNTIME_METAL` | `0` | Set to `1` for Zero-Xcode runtime Metal 4.1 `.metal` compilation |
| `ERGO_PLD` / `ERGO_PREFILL_EP_BAL` | `1` / `1` | Move 37B 6-gram Prompt Lookup / Move 37C Prefill EP balancing |
| `SKIP_CONFLICT_CHECK` | `0` | Set to `1` when managed by an external orchestrator |

### 3. API Usage Examples

```bash
# Smoke test (health, models, reasoning, tool calling, non-text 400)
./em test

# OpenAI Chat Completions (streaming)
curl -sN http://127.0.0.1:8092/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Ergo",
    "messages": [{"role": "user", "content": "Write an O(n log n) patience-sorting LIS algorithm in Python."}],
    "max_tokens": 512,
    "temperature": 0.6,
    "stream": true
  }'

# Anthropic Messages API (streaming)
curl -sN http://127.0.0.1:8092/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Ergo",
    "max_tokens": 256,
    "stream": true,
    "messages": [{"role": "user", "content": "What is 17 * 19? Reply with only the number."}]
  }'

# Stop cleanly
PEER_HOST=mac-rank1 ./em stop
```

---

## Acknowledgements & Credits

`ergo-metal` builds upon, adapts, and benchmarks against pioneering open-source Apple Silicon, Metal 4.1 + NAX, and speculative decoding research from the community:

- **Amazon Frontier Model Research** — [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) and [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) model architectures, native MXFP4 weights, and DSpark Markov speculative drafter.
- **`@LazyLocalLLM` (Loaf)** — [X post (M5 Ultra benchmarks)](https://x.com/LazyLocalLLM/status/2131403134408991219) and [`LazyLocalLLM/glm53-m5-ultra`](https://github.com/LazyLocalLLM/glm53-m5-ultra) (`engine/opt-v8b.patch`): directly inspired our `BM=128 BN=64 BK=128` padded `Ws[64×136]` threadgroup layout and direct-gather 8-SG MXFP4 MoE prefill super-kernels (`moe_mxfp4_up_seg128_r2`, `moe_mxfp4_dn_seg128_r2`).
- **`@u1tra_instinct` (`drowzeys`)** — [`drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit`](https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit): upstream Apple M5 Ultra Metal/TensorFold MoE kernel design that `@LazyLocalLLM`'s patches built on.
- **`@ashxhart` (Ash Hart) & TensorFold contributors** — TensorFold Apple Silicon Metal engine architecture underlying the upstream M5 Ultra work.
- **Apple MLX Team** — [`ml-explore/mlx`](https://github.com/ml-explore/mlx): Metal 4.1 NAX reference kernels and ground-truth numerical parity verification (`tools/test_gpu_parity.py`).
- **`bleugreen` & `jundot` (`oMLX` PR `#6203`)** — [`jundot/omlx#6203`](https://github.com/jundot/omlx/pull/6203): GPU batched candidate / top-k filtering design adapted here for single-pass fused `dspark_markov_top64_phase2_r2` and `T>0` candidate extraction.
- **Speculative Decoding, Prompt Lookup & Attention Research** — [Leviathan, Kalman & Matias (2023)](https://arxiv.org/abs/2211.17192) and [Chen et al. (2023)](https://arxiv.org/abs/2302.01318) for exact lossless `T>0` rejection sampling; [SpecInfer (Miao et al., 2023)](https://arxiv.org/abs/2305.09781) and [Sequoia (Chen et al., 2024)](https://arxiv.org/abs/2402.12374) for lossless speculative tree verification; [Prompt Lookup Decoding (Saxena, 2023)](https://github.com/apoorvumang/prompt-lookup-decoding) for Move 37B zero-cost n-gram drafting; [FlashAttention-2 (Dao, 2023)](https://arxiv.org/abs/2307.08691) for `BQ=64 BK=64` Direct-KV `FlashPrefill v4`.
- **Optimization Methodology & Skills** — [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) (roofline modeling, noise-controlled A/B hill-climbing, JSONL ledgers, live HTTP qualification gates) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)), plus `tbcp` for native macOS Thunderbolt 5 RDMA transfers.

---

## License

MIT License — see [`LICENSE`](LICENSE). Model weights remain subject to their respective upstream licenses.
