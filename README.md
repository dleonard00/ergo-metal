# ergo-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A standalone, zero-Python C++20, Objective-C++, and Apple Metal 4.1 distributed inference engine and HTTP server for **[`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo)** (1.1 trillion total / 55 billion active parameters Mixture-of-Experts using 4-bit micro-scaled `MXFP4` experts and 16-bit `BF16` dense layers) paired with lossless **[`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark)** (`DSpark` 3.24B speculative tree drafter). It is specifically optimized for **two Apple M5 Ultra Mac Studios (512 GB unified memory each, 1 TB pooled) connected directly via four Thunderbolt 5 cables using direct memory-to-memory transfers (RDMA)**, serving the full native **1,048,576-token (1M)** context window in lossless 16-bit (`BF16`) conversation memory.

## Performance at a Glance

![Amazon Ergo Performance Comparison](docs/performance.svg)

| Metric | Stock `mlx-lm` Baseline | `ergo-metal` | Improvement |
|---|---:|---:|---|
| **Single-User Generation (Deterministic)** | 14.59 tokens/s | **32.95 median / 44.10 peak** (bench: **47.21**) | **2.3x faster** (3.0x peak) |
| **Single-User Generation (Sampling, T=0.6)** | 14.45 tokens/s | **34.61 median / 38.85 peak tokens/s** | **2.4x faster** (2.7x peak; lossless Markov tree) |
| **Code & File Editing (Verbatim Lookup)** | 14.53 decode / 12.73 e2e tokens/s | **77.81 decode / 71.02 end-to-end tokens/s** | **5.4x faster** decode (**5.6x** e2e, 100% verbatim) |
| **Multi-User (4 / 8 / 16 Simultaneous Users)** | Single-user only | **40.7** (4 users) / **67.1** (8 users) / **98.4 aggregate** (**103.1** combined decode, 16 users) | True 16-user paged batching |
| **1.8K / 4K / 7.2K Cold Prompt Reading** | 545.1 / — / 544.2 tokens/s | **1,486.4** (1.8K) / **1,579.3** (4K) / **1,751.7 tokens/s** (7.2K) | **2.7x / 3.2x faster** |
| **16K / 117K Cold Prompt Reading** | 603.2 / 544.0 tokens/s | **1,525.8** (16K) / **1,174.2 tokens/s** (117K) | **2.5x / 2.2x faster** |
| **Full Native 1M Context (`1,048,576`)** | 1M (~14.5 tok/s short, ~620 MiB swap) | **12/12 needles PASS** up to **1,040,957 tokens** (all 64/64 pages) | Lossless 16-bit KV, **0.00 MiB swap** |
| **16K / 117K Repeat Prompt Latency** | 156.1 ms / 364.4 ms exact (**29.5 s / 242.5 s** tail-edit) | **86.8 ms** (29K) / **439.3 ms** (117K, **227x**) | **153x / 552x faster** on tail-edited multi-turn prompts |
| **Cold Start Time** | ~60.0 s | **35.39 s** (10.7 GiB/s load + 1.19 s drafter) | **1.7x faster startup** |
| **Peak Memory (Cold → Full 1M Pool)** | 312.9 GiB (620 MiB swap) | **375.5 GiB** cold → **399.6 GiB** peak node (**393.4 GiB** `phys_footprint` / **347.5 GiB** RSS) | **+0.00 MiB swap** on both Mac Studios |

### Verified Full-1M Long-Context Ladder (`BF16` Lazy 16K-Paged Global KV)

All four context tiers passed **3/3 verbatim 3-needle-in-a-haystack retrieval** (10% / 50% / 90% depth) with **`+0.00 MiB` swap delta** on both Mac Studios and zero short-context regression in back-to-back A/B vs the prior 131K build (**+13.4%** c1 `T=0`, **+12.0%** c1 `T=0.6`, **97.0%** c4, **+9.3%** c8, **+0.6%** c16 at `93.4 tok/s`, plus `1,579` 4K / `1,526` 16K cold prefill):

| Context Tier | 3-Needle Recall | Cold Prefill | Decode @ Context | Global KV Pages (16K/pg) | Peak Node / `phys_footprint` / RSS (per Mac) | Swap Delta |
|---:|:---:|---:|---:|:---:|---:|:---:|
| **133,050 tokens** | **3/3 PASS** | `1,043.7 tok/s` | **`25.3 tok/s`** | `24 / 64` (12.0 GiB) | `379.6` / `373.4` / `347.4 GiB` | `+0.00 MiB` |
| **267,328 tokens** | **3/3 PASS** | `767.7 tok/s` | **`19.6 tok/s`** | `32 / 64` (16.0 GiB) | `383.6` / `377.4` / `347.5 GiB` | `+0.00 MiB` |
| **529,607 tokens** | **3/3 PASS** | `502.1 tok/s` | **`14.3 tok/s`** | `48 / 64` (24.0 GiB) | `391.6` / `385.4` / `347.5 GiB` | `+0.00 MiB` |
| **1,040,957 tokens** | **3/3 PASS** | `298.5 tok/s` | **`9.7 tok/s`** | **`64 / 64`** (32.0 GiB) | **`399.6` / `393.4` / `347.5 GiB`** | **`+0.00 MiB`** |

## What This Engine Accomplishes

- **Full native 1,048,576-token context in lossless 16-bit memory:** Lazily allocates 16,384-token (`512 MiB`) Global KV pages on demand (`8 GiB` warm across 16 pages at startup → `32 GiB` max/Mac across 64 pages), keeping cold memory identical to 131K while staying 60+ GiB below the 460 GiB/Mac budget with zero swap.
- **Runs a 1.1-trillion-parameter model at 33–44 tokens/s single-user and ~100 tokens/s multi-user:** Outperforms stock `mlx-lm` by **2.3x** on single-user generation, **3.2x** on 7.2K prompt reading, and **5.4x** on verbatim code editing—with zero short-context slowdown from the 1M paged upgrade.
- **100% lossless quality from short prompts to 1M tokens:** Preserves official `MXFP4` expert weights, 16-bit dense layers, 32-bit embeddings and residual stream, 16-bit KV cache, and 64-bit fixed-point 1M RoPE—passing 12/12 needle checks from 133K to 1.04M tokens and bit-exact greedy repeatability.
- **Complete API coverage and Zero-Xcode portability:** Serves streaming and non-streaming OpenAI (`/v1/chat/completions`, `/v1/completions`) and Anthropic (`/v1/messages`) APIs with reasoning, tool calls, 15 s SSE keepalives during long prefills, HTTP 400 non-text and over-context (`> 1,048,576`) guards, and runtime Metal 4.1 compilation on a Command Line Tools–only second Mac Studio.

## Quality & Accuracy (`gBench`)

Evaluated live against the native HTTP server with Google DeepMind's [`gBench`](https://github.com/google-deepmind/gbench) suite (`--eval-limit 10`, text-only model):

- **Golden Set:** **PASS 14/14** — verified streaming & non-streaming OpenAI `tool_calls`, `role: "tool"` / chat-template handling, math, code, safety, and structured output.
- **Tier 2 Overall (8/8 Text Suites):** **`74.8%` raw** (#1 raw overall across all 25 bare-metal engines & #1 text model) → **`75.9%` nuanced** (spirit-of-the-test formatting audit; `+3.5` pts over Dec 17 baseline).
- **Standout Suites:** `MMLU-Redux` **100.0%**, `GSM8K` **100.0%**, `SEAL-Tools` **97.1%**, `Multilingual MMLU` **80.0%**, `AMC/AIME` **80.0%**, `ARC-AGI` **60.0%**.

## How We Achieved These Improvements

- **Lazy 16K-Paged `BF16` Global KV Pool & 64-Bit Fixed-Point 1M RoPE:** Replaces the fixed contiguous KV slab with a non-contiguous 64-page pool (`16,384` tokens = `512 MiB` per page/Mac across all 16 global layers, pre-warming `8 GiB` and expanding lazily up to `32 GiB`), nested-page Direct-KV Metal 4.1 NAX FlashPrefill, 128-split decode occupancy at 256K–1M, rank-synchronized LRU idle-slot eviction, and 64-bit fixed-point fractional-turn RoPE (`2.71e-7` max error at position `1,048,575` vs `6.83e-2` in naive FP32).
- **Asymmetric Overlapping Zero-Copy Prompt Reading:** Splitting the compute-heavy attention and shared feed-forward stages into two aligned chunks while keeping routed `MXFP4` experts at full chunk width (reading expert weights once instead of twice) hides **98.7%** of attention Thunderbolt transfer time behind active GPU math—pushing 7.2K prompt reading to **1,751.7 tokens/s** and 117K reading to **1,174.2 tokens/s** with zero precision change.
- **Overlapped Shared Layers, Fused Routing & Hot-Expert Replication:** Overlaps expert routing with shared feed-forward layers, fuses routing and bucketing into single GPU dispatches (-26.8% expert GPU time on single-token steps), and replicates the 24 most frequently used experts across both Mac Studios so prompt workloads stay balanced across both GPUs with zero extra network traffic.
- **Lossless `DSpark` Markov Tree + Escalating Prompt Lookup:** Runs Amazon's 3.24B `DSpark` drafter in compact 4-bit weights across both Macs with zero-barrier Thunderbolt synchronization, a 12-node Markov speculative tree verified with exact lossless rejection sampling, 32K tail-only context injection on ultra-long prompts, and roofline-scaled speculation width at 256K–1M. On verbatim code and file edits, escalating prompt-lookup decoding hits **77.8 tokens/s** with zero drafting cost.
- **Zero-Barrier Thunderbolt 5 Transfers & Single-Bank GPU Stability:** Direct-memory zero-copy prompt transfers reach **52.9 GB/s** bidirectional across four Thunderbolt 5 cables, ping-pong buffers collapse 126 per-layer barriers into one, and single-bank GPU residency with an idle keepalive eliminates macOS memory eviction stalls and swap growth.

## Development Methodology

This engine was built and tuned using **AI coding-agent skills**—reusable Markdown playbooks that guide an AI coding assistant through a disciplined engineering workflow:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Enforces roofline ceiling calculations, controlled A/B benchmarking, strict memory limits, and bitwise numerical parity gates.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Challenges default engineering assumptions once incremental tuning flattens out—inspiring asymmetric 5-stage prompt overlap, hot-replicated expert load balancing, and the lazy 16K-paged 1M KV pool.
- **[`tbcp`](https://github.com/dleonard00/tbcp):** A native macOS utility for copying large model weights directly between two Macs over Thunderbolt at 9+ GB/s.

## Getting Started

### Hardware Requirements

- **Two Apple Mac Studios with Apple M5 Ultra** (512 GB unified memory each, 1 TB pooled; 80-core GPU with up to 990 GB/s memory bandwidth per Mac).
- **Four Thunderbolt 5 cables** connected directly between the two Mac Studios with macOS direct memory-to-memory transfers (RDMA) enabled, static Thunderbolt Bridge IPs (`192.168.0.1` / `192.168.0.2`), and passwordless SSH (`mac-rank1`). See **[`docs/TB5_RDMA_SETUP.md`](docs/TB5_RDMA_SETUP.md)**.
- **OS & Tools:** macOS 26.2+ (or macOS 27+) and Xcode Command Line Tools (`clang++ -std=c++20`; no full Xcode required on the second Mac Studio).

### Download Model Weights

Download the target model ([`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo), ~342 GiB/Mac) and `DSpark` drafter ([`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark), 6.48 GB) onto both Mac Studios (transfer between Macs over Thunderbolt with [`tbcp`](https://github.com/dleonard00/tbcp)):

```bash
hf download Amazon-FMR/Ergo --local-dir "$HOME/models/Ergo"
hf download Amazon-FMR/Ergo-dspark --local-dir "$HOME/models/Ergo-dspark"
```

### Build & Run

```bash
# Build native server and sync to the second Mac Studio
./em build
PEER_HOST=mac-rank1 ./em sync

# Start the dual-Mac server (defaults to full 1,048,576 context)
PEER_HOST=mac-rank1 \
MODEL_DIR="$HOME/models/Ergo" \
DRAFT_DIR="$HOME/models/Ergo-dspark" \
./em start

# Run built-in smoke tests (health, models, reasoning, tool calling)
./em test

# Stop cleanly
PEER_HOST=mac-rank1 ./em stop
```

Key environment variables include `PORT` (default `8092`), `PEER_HOST` (default `mac-rank1`), `MODEL_DIR`, `DRAFT_DIR` (set `ERGO_DRAFT_MODEL=""` to disable speculative decoding), `ERGO_CTX` (default `1048576`), `ERGO_SLOTS` (default `16`), `ERGO_WARM_KV_PAGES` / `ERGO_MAX_KV_PAGES` (default `16` warm = `8 GiB` / `64` max = `32 GiB` per Mac), `ERGO_EP_REP` (default `24` hot-replicated experts per Mac), and `ERGO_RUNTIME_METAL=1` (compile Metal 4.1 shaders at runtime without Xcode).

### Quick API Test

```bash
# OpenAI Chat Completions (streaming)
curl -sN http://127.0.0.1:8092/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Ergo","messages":[{"role":"user","content":"Write an O(n log n) patience-sorting LIS algorithm in Python."}],"max_tokens":512,"temperature":0.6,"stream":true}'

# Anthropic Messages API (streaming)
curl -sN http://127.0.0.1:8092/v1/messages \
  -H "Content-Type: application/json" \
  -d '{"model":"Ergo","max_tokens":256,"stream":true,"messages":[{"role":"user","content":"What is 17 * 19? Reply with only the number."}]}'
```

## Credits & Acknowledgements

- **Amazon Frontier Model Research:** Model architecture, native `MXFP4` weights, and `DSpark` Markov speculative drafter ([`Amazon-FMR/Ergo`](https://huggingface.co/Amazon-FMR/Ergo), [`Amazon-FMR/Ergo-dspark`](https://huggingface.co/Amazon-FMR/Ergo-dspark)).
- **`@LazyLocalLLM` (Loaf)** — [X post (M5 Ultra benchmarks)](https://x.com/LazyLocalLLM/status/2131403134408991219) and [`LazyLocalLLM/glm53-m5-ultra`](https://github.com/LazyLocalLLM/glm53-m5-ultra): Directly inspired our padded direct-gather Mixture-of-Experts prompt-reading kernels.
- **`@u1tra_instinct` (`drowzeys`)** — [`drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit`](https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit): Upstream Apple M5 Ultra Metal Mixture-of-Experts kernel design.
- **`@ashxhart` (Ash Hart) & TensorFold contributors:** Apple Silicon Metal engine architecture underlying the upstream M5 Ultra work.
- **Apple MLX Team ([`ml-explore/mlx`](https://github.com/ml-explore/mlx)):** Metal 4.1 matrix reference kernels and numerical parity verification.
- **`bleugreen` & `jundot` ([`jundot/omlx#6203`](https://github.com/jundot/omlx/pull/6203)):** GPU batched candidate and top-k filtering design adapted for fused Markov top-64 extraction.
- **Speculative Decoding, Prompt Lookup & Attention Research:** [Leviathan, Kalman & Matias (2023)](https://arxiv.org/abs/2211.17192), [Chen et al. (2023)](https://arxiv.org/abs/2302.01318), [SpecInfer (Miao et al., 2023)](https://arxiv.org/abs/2305.09781), [Sequoia (Chen et al., 2024)](https://arxiv.org/abs/2402.12374), [Prompt Lookup Decoding (Saxena, 2023)](https://github.com/apoorvumang/prompt-lookup-decoding), and [FlashAttention-2 (Dao, 2023)](https://arxiv.org/abs/2307.08691).
- **Optimization Methodology:** [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`DannyMac180/skills/move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
