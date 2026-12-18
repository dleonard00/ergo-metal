# `ergo-metal` — Bare-Metal Metal 4.1 + Quad-Rail TB5 RDMA Engine for Amazon Ergo (1.1T / 55B Active)

A standalone, zero-Python-runtime **C++20 / Objective-C++ / Metal 4.1 (NAX) / `libibverbs`** distributed inference engine and OpenAI-compatible HTTP/SSE server for **[`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo)** (1.1 trillion total / 55 billion active MXFP4 MoE) with lossless **[`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark)** speculative Markov tree decoding across **dual 512 GB Apple M5 Ultra Mac Studios**.

**100% Lossless Quality:** Official MXFP4 routed-expert weights, BF16 dense/attention/shared/LM-head weights, FP32 embeddings/norms/residual stream, BF16 KV cache, and mathematically lossless speculative tree verification (exact greedy + SpecInfer/Sequoia sequential residual tree rejection sampling).

---

## Headline Results (v3.0.0 Qualified — Dual 512 GB Apple M5 Ultra Mac Studios)

| Metric | `mlx-lm` Baseline (TP=2) | `ergo-metal` v1.0.0 | `ergo-metal` v2.0.0 | **`ergo-metal` v3.0.0** | Speedup vs MLX |
|---|---:|---:|---:|---:|---:|
| **`c1` Decode Median (`T=0.6`, 6-prompt)** | 14.59 tok/s *(T=0)* | 23.89 tok/s | 25.73 tok/s | **29.03 tok/s** *(24.64–44.20)* | **1.99×** |
| **`c1` Math Decode (`T=0.0`)** | 14.59 tok/s | — | 43.42 tok/s | **46.48 tok/s** *(spec-bench **49.95**)* | **3.19×** |
| **`c1` Code Decode (`T=0.0` / `T=0.6`)** | 14.59 tok/s | 27.39 tok/s | 33.07 tok/s | **32.67 / 35.32 tok/s** | **2.24× – 2.42×** |
| **Short-Prompt Median TTFT (~80 tok)** | 523.1 ms | 266.8 ms | 258.6 ms | **256.4 ms** | **2.04×** |
| **Cold 1.8K Prefill (`1,865` real tok)** | 545.1 tok/s | 719.2 tok/s | 725.4 tok/s | **921.0 tok/s** | **1.69×** |
| **Cold 7.2K Prefill (`7,241` real tok)** | 544.2 tok/s | 883.0 tok/s | 705.2 tok/s | **928.6 tok/s** *(raw **976.1**)* | **1.71×** |
| **Warm 7.2K Prefix TTFT (`7,240` cached)** | 146.8 ms | 139.3 ms | 88.3 ms | **89.1 ms** | **1.65×** |
| **35K Needle Prefill / Decode (3/3 PASS)** | — | — | PASS | **806.2 tok/s / 33.23 tok/s** | 3/3 verbatim |
| **62.5K Needle Prefill / Decode (3/3 PASS)** | — | PASS | PASS | **691.2 tok/s / 32.32 tok/s** | **4.19×** vs v2 decode |
| **Cold Startup Wall-Clock** | ~60.0 s | 36.0 s | 42.0 s | **28.4 s** *(21.2 s weight load)* | **2.11×** |
| **Peak Unified Memory / Swap** | 312.9 GiB / 620 MiB | 316.4 GiB | 315.9 GiB | **323.7 GiB / 37.5 MiB** | **0 `IOGPU` errors** |

---

## Target Hardware & Setup

- **Compute Nodes:** 2× Apple Mac Studio with **Apple M5 Ultra** (80-core Metal 4.1 + NAX GPU, **990.7 GB/s** unified memory bandwidth each, **512 GB unified memory** per node = 1 TB pooled).
- **Interconnect:** **Quad-rail Thunderbolt 5 RDMA** (`libibverbs` `IBV_QPT_UC` across `rdma_en13` + `rdma_en4` + `rdma_en3` + `rdma_en2`).
- **OS & Toolchain:** macOS 26.2+ / macOS 27+, Xcode Command Line Tools (`xcrun metal -std=metal4.1`, `clang++ -std=c++20`).

---

## Intended Model Weights

| Role | Hugging Face Repository | Footprint |
|---|---|---|
| **Target Model (MXFP4 MoE + BF16 Dense)** | [`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo) | ~303 GiB/Mac (TP=2 + EP=2) |
| **Speculative Drafter (DSpark 3.24B)** | [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark) | 6.48 GB BF16 (~2.4 GiB/Mac load-time Q4_H16) |

```bash
hf download Amazon-FMR/Ergo --local-dir "$HOME/models/Ergo"
hf download Amazon-FMR/Ergo-dspark --local-dir "$HOME/models/Ergo-dspark"
```

*(Transfer checkpoints between Mac Studios at 9+ GB/s using `tbcp`.)*

---

## What Changes Were Made & Metrics Optimized

1. **Hybrid TP=2 + EP=2 + Quad-Rail TB5 RDMA (`src/engine.hpp`, `native/rdma_transport.c`):**
   - TP=2 across Attention (`32` Q / `4` KV heads/Mac), L0 Dense ReLU² FFN, Shared Experts, vocab-sharded FP32 embeddings & `lm_head` (`131,072` rows/Mac).
   - EP=2 across 256 routed MXFP4 experts (`128` home + `4` Move-2 calibrated hot-replicated experts/Mac via `--ep-rep 4`, bit-exact `max_diff = 0.000000`), fusing routed + shared outputs into a single combined quad-rail TB5 RDMA AllReduce per layer.
2. **3-Bank Split-Queue Residency + `< 2 µs` `MTLSharedEvent` Spin-Wait (`native/metal_bridge.mm`, `src/arena.hpp`):**
   - Strictly disjoint weight banks (`bank 0`: `L0..31` ~152 GiB; `bank 1`: `L32..63` ~152 GiB; `bank 2`: `Ergo-dspark` ~2.4 GiB), keeping every command queue strictly `< 240 GiB` (zero `IOGPU FAILED To Free` errors on both Studios) and cutting cold load to **21.2 s** via 16 KiB Direct-DMA `F_NOCACHE` pread.
3. **Zero-Backbone-Cost `VanillaMarkov` Speculative Tree (`src/dspark.hpp`, `metal/kernels_dspark.metal`):**
   - Runs the 5-layer Q4_H16 draft backbone + Q4 draft `lm_head` **once** (`B=8`), then attaches rank-2/3 `VanillaMarkov` side branches + depth-2/3 continuations (`--spec-tree 12 --spec-tree-thresh 0.08`) for `+0.1 ms` draft cost, with race-free in-place winning-path KV compaction (`max_diff = 0.000000`) and exact greedy + SpecInfer/Sequoia stochastic rejection sampling.
4. **Adaptive Chunked Prefill (`--chunk 3072`) + `BQ=32` FlashPrefill v2 + `BK=32` 4-SG MXFP4 NAX:**
   - Adaptive chunk tapering (`3072 → 2048 → 1536`) lifts 7.2K prefill to **928.6 tok/s** (raw **976.1 tok/s**) and 62.5K needle decode to **32.32 tok/s** (**4.19×** faster than v2.0.0 at 62.5K!).

---

## How We Did It & Skills Used

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill):** Roofline modeling (`THEORY.md`), structured experiment ledger (`ledger.jsonl`, `best-config.json`), 7/7 GPU parity suite (`tools/test_gpu_parity.py`), and 35K/62.5K needle qualification (`tools/test_needle_32k.py`).
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)): Unlocked the **Zero-Backbone-Cost `VanillaMarkov` Speculative Tree**, **3-Bank Split-Queue Residency**, and **Zero-RDMA Hot-Expert Replication (`--ep-rep 4`)**.
- **`tbcp`:** Native macOS Thunderbolt 5 RDMA transfer and diagnostics (`tbcp doctor` / `tbcp bench`) for moving 600+ GB checkpoints across Mac Studios at 9+ GB/s.

---

## Self-Contained Recreation Prompt

Want to recreate `ergo-metal` from scratch on your own dual Mac Studios? Paste this prompt into your coding agent:

```text
Build a zero-Python-runtime C++20 / Objective-C++ / Metal 4.1 (NAX) / quad-rail macOS Thunderbolt 5 RDMA
(`libibverbs`) distributed inference server for `Amazon-FMR/Ergo` (1.1T total / 55B active MXFP4 MoE,
64 layers, 256 routed experts + shared expert, vocab 262,144) plus lossless `Amazon-FMR/Ergo-dspark`
speculative decoding across two 512 GB Apple M5 Ultra Mac Studios.

Requirements:
1. Preserve 100% lossless target precision: official MXFP4 routed experts, BF16 dense/attention/shared/lm_head,
   FP32 embeddings/norms/residual, BF16 KV cache, and exact greedy + SpecInfer/Sequoia tree rejection sampling.
2. Implement hybrid TP=2 (Attention, L0 Dense, Shared Expert, vocab-sharded embeddings & lm_head) + EP=2
   (128 home + 4 calibrated replicated hot experts/Mac) over quad-rail TB5 RDMA (`IBV_QPT_UC`) with a dedicated
   control QP and 0% idle CPU on Rank 1.
3. Implement 3-Bank Split-Queue Metal 4.1 residency (`< 160 GiB/bank`, 0 IOGPU FAILED To Free errors) with
   < 2 us MTLSharedEvent spin-wait and Direct-DMA F_NOCACHE loading (< 30 s total startup).
4. Quantize `Ergo-dspark` at load to Q4_H16 + INT8 Markov W2, fuse single-pass Markov top-4, and build a
   zero-backbone-cost 12-node VanillaMarkov speculative tree with race-free in-place winning-path KV compaction.
5. Expose `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health` with reasoning & tool-call parsing.
6. Hill-climb with roofline ceilings and a ledger until T=0.6 c1 >= 29 tok/s, math >= 46 tok/s, 7.2K prefill >= 920 tok/s,
   and 35K & 62.5K 3/3 verbatim needle tests pass at > 32 tok/s decode.
```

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

### 2. Start the Dual-Mac Server

```bash
PEER_HOST=mac-rank1 \
MODEL_DIR="$HOME/models/Ergo" \
DRAFT_DIR="$HOME/models/Ergo-dspark" \
./em start
```

*(You can also run `./start.sh`, which forwards directly to `./em`.)*

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `PEER_HOST` / `ERGO_PEER_HOST` | `mac-rank1` | SSH host alias for Rank 1 Mac Studio |
| `PEER_ROOT` / `ERGO_PEER_ROOT` | `$HOME/ergo-metal` | Remote directory on Rank 1 |
| `MODEL_DIR` / `ERGO_MODEL` | `$HOME/models/Ergo` | `Amazon-FMR/Ergo` directory on Rank 0 |
| `PEER_MODEL_DIR` | *(same as `MODEL_DIR`)* | `Amazon-FMR/Ergo` directory on Rank 1 |
| `DRAFT_DIR` / `ERGO_DRAFT_MODEL` | `$HOME/models/Ergo-dspark` | `Ergo-dspark` directory (set `""` to disable spec decode) |
| `PEER_DRAFT_DIR` | *(same as `DRAFT_DIR`)* | `Ergo-dspark` directory on Rank 1 |
| `PORT` / `ERGO_METAL_PORT` | `8092` | HTTP API port |
| `RDMA_PORT` / `ERGO_RDMA_PORT` | `52559` | RDMA handshake TCP port |
| `RANK0_IP` / `ERGO_PEER_IP` | `192.168.0.1` | Rank 0 Thunderbolt Bridge IPv4 |
| `RDMA_DEV0..3` | `rdma_en13, rdma_en4, rdma_en3, rdma_en2` | Active RDMA HCA device names |
| `ERGO_SPEC_K` / `ERGO_SPEC_CONF` | `8` / `0.25` | Max speculative width & adaptive confidence cutoff |
| `ERGO_SPEC_TREE` / `ERGO_SPEC_TREE_THRESH` | `12` / `0.08` | Markov speculative tree node budget & branch threshold |
| `ERGO_EP_REP` / `ERGO_CHUNK` | `4` / `3072` | Replicated hot experts & prefill chunk size |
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

# Stop cleanly
PEER_HOST=mac-rank1 ./em stop
```

---

## License

MIT License — see [`LICENSE`](LICENSE). Model weights remain subject to their respective upstream licenses.
