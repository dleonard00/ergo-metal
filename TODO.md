# `ergo-metal` — TODO & Next Optimization Roadmap

Current production state (**v2.0.0**, 100% lossless, running on `:8092`):
- **`c1` Decode (`T=0.0`):** `28.96 tok/s` median (`33.07` code, `43.42` math; `1.99×` MLX), `25.73 tok/s` at `T=0.6`, `34.04 tok/s` agg on `spec-bench`
- **Prefill & TTFT:** `258.6 ms` short TTFT, `88.3 ms` warm 7.2K TTFT, `725 / 705 tok/s` cold 1.8K / 7.2K prefill (`chunk=2048`), `35K & 62.5K` needle 3/3 PASS
- **Memory & Stability:** `315.9 GiB/Mac` peak (`< 420 GiB` cap), `390 MiB` swap, **0 `IOGPU` `FAILED To Free` errors** on both Mac Studios

Below are the known bottlenecks, unfinished opportunities, and feature gaps prioritized for the next iterations.

---

## P0 — High-Leverage Speed & Memory-Residency Wins

- [ ] **Unlock Move 2 (`--ep-rep 8..16`, est. `+7–9%` decode -> `~31–37 tok/s`) without `IOGPU` bank thrashing**
  - *Context:* Move 2 (`router_ep_balance_assign` + `configs/hot_experts_ergo.json`) is already implemented and bit-exact (`test-ep-rep` `max_diff = 0.000000`), and Probe 0D showed `-8.5%` (`R=8`) to `-9.1%` (`R=16`) MoE time saved. However, on stock macOS Tahoe (`iogpu.wired_limit_mb=0`, `iogpu.dynamic_lwm=1`), exceeding `~308 GiB` wired on desktop `bottom` triggers `3.4 s/step` bank eviction.
  - *Options to test:*
    1. Benchmark `--ep-rep 16` after explicitly tuning macOS wired limits (`sudo sysctl iogpu.wired_limit_mb=430080` and/or `iogpu.dynamic_lwm=0`) on both Studios and verify `0` `IOGPU` errors & `< 420 GiB` peak.
    2. Reduce baseline wired footprint below `295 GiB` so `R=4..8` fits *under* macOS's default `~308 GiB` desktop cliff (e.g., shard `tok_embeddings` `[262144, 8192]` FP32 across TP=2 -> saves `4.0 GiB/Mac`, or store `tok_embeddings` in BF16 if verified lossless -> saves `4.0 GiB/Mac`, shrink `kv_arena_` scratch by sizing `Bgpu = 1024` for `chunk=2048` -> saves `~1 GiB/Mac`).

- [ ] **Recover `930 tok/s` Prefill (`--chunk 4096`) Without Hitting the `~1.8 s` `IOGPU` Idle-Bank Eviction Timer**
  - *Context:* `--chunk 4096` achieves `929.3 tok/s` raw prefill (vs `705–768 tok/s` at `--chunk 2048`), but keeps each of the 2 weight banks idle for `~2.2 s > 1.8 s`, causing a `~2.9 s` re-wire stall on the first decode token (`pos = 4096`). A `signalEvent` keep-alive (`mm_bank_touch`) caused synchronous contention during MoE.
  - *Next steps:* Test `--chunk 2560` / `--chunk 3072` (finding the exact ceiling `< 1.8 s/bank`), or test splitting into 4 weight banks (`L0..15`, `L16..31`, `L32..47`, `L48..63`, `~75 GiB` each) or alternating chunk sizes (`4096` for early chunks, `1024` for the final chunk before decode).

- [ ] **Fix `62.5K` Long-Context Decode Speed (`7.7 tok/s` at `62.5K` vs `24.15 tok/s` at `35K`)**
  - *Context:* At `34,769` tokens, decode runs at `24.15 tok/s`, whereas at `62,464` tokens decode dropped to `7.72 tok/s` (down from `24.23 tok/s` in v1.0.0) even with `spec_tree` disabled above `ctx >= 4096`.
  - *Next steps:* Profile `bench --prompt-len 62000 --decode-len 32 --profile` to separate (a) `IOGPU` idle-bank re-wiring during 31-chunk `62.5K` prefill, (b) `flash_decode_d128_splitk` KV-cache bandwidth at `num_splits=32` (`62,464 / 32 = 1,952` keys/split -> try `num_splits = 64` or GQA 8-Q-head-per-KV-head tiled loading so each KV row is read from DRAM **1× instead of 8×**!), and (c) `Ergo-dspark` acceptance rate after its `32,768` sliding window wraps.

- [ ] **Overlap `Ergo-dspark` `inject_context` (`1.4 ms`) & Cut Remaining CPU/GPU/RDMA Gaps**
  - Launch `inject_context` (bank 2) asynchronously while target `lm_head` + `topk` + RDMA exchange finishes, or fuse `fc` + `hidden_norm` + `kv_proj` for `N <= 12` commit tokens into fewer command buffers (currently `inject_context` submits multiple bank-2 commits).
  - Profile the remaining `~13–17 ms/forward` `post` gap in `attn_gpu` + `moe_gpu` under `MTLSharedEvent` spin-wait (`128` sequential GPU->CPU->RDMA->GPU barriers per forward pass).

---

## P1 — Speculative Decoding (Move 37 Tree & `Ergo-dspark`)

- [ ] **Smooth Context-Aware & Acceptance-Aware Adaptive Tree Policy**
  - Replace the hard `cached_ctx_len_ >= 4096` binary cutoff in `src/dspark.hpp` with a smooth cost model: `B_max(ctx)` tapering `12 -> 10 -> 8 -> linear` based on measured `T_ver(B, ctx)` and a rolling EMA of recent acceptance length / branch win rate.
  - Prune low-value branches dynamically using expected marginal tokens per millisecond (`ΔE[tok] / ΔT_ver`) rather than a fixed probability threshold (`0.08`).

- [ ] **Eliminate Heap Allocations in `T > 0` Stochastic Tree Verification**
  - `spec_step_tree` and `merged_prob_dist` currently allocate multiple `std::unordered_map<uint32_t, double>` per node on every cycle when `temperature > 0`. Replace with flat pre-allocated `TopKEntry` arrays (`<= 128` entries) for zero-malloc stochastic rejection sampling.

- [ ] **Improve Prefix-Cache Consistency Across Varying Prefill Batch Sizes**
  - Currently, a 43-token system prompt cached during a `B >= 128` tool-call prefill (`NAX` + BF16 MoE RDMA) differs slightly in BF16 rounding from the same 43-token prefix cached during a `B < 128` prefill (FP32 MoE RDMA), shifting greedy tie-breaks (`26.38` vs `28.96 tok/s` on `bench_harness.py`).
  - *Fix:* Normalize system-prompt prefill path or optionally cache the default system prompt once at startup via `forward_tokens` so all chat requests share an identical deterministic prefix.

---

## P2 — Serving Architecture, Concurrency & Startup

- [ ] **Multi-Slot / Radix Prefix KV Cache**
  - Currently `ErgoEngine` maintains a single linear `cached_tokens_` slot; alternating between two conversations or switching tool definitions invalidates the entire prefix cache. Adding a small radix/LRU block pool (e.g., 4–8 prefix slots for common system prompts + tool schemas) keeps warm TTFT at `~88 ms` across concurrent clients.

- [ ] **Concurrent Request Batching (`c > 1`)**
  - `src/server.hpp` currently serializes HTTP requests (`c = 1`). Implement continuous batching (paged KV cache + per-sequence positions in `flash_decode_d128_splitk` + batched verify/decode) to unlock `2–4×` aggregate throughput for multi-user / agentic workloads.

- [ ] **Opt-In Quantized KV Cache (FP8 / INT8) for `>128K` Context**
  - Keep BF16 KV cache as the 100% lossless default, and add an opt-in `--kv-dtype fp8` flag to halve global KV RAM (`2.0 -> 1.0 GiB` at 64K, enabling `256K–512K` context within the `420 GiB` cap) and double long-context FlashDecode bandwidth.

- [ ] **Faster Cold Startup (`42 s` -> `< 25 s`)**
  - Current weight load runs at `~9–10 GiB/s` (`30–33 s`) plus `~8 s` 3-bank warmup. Profile NVMe concurrency (`num_threads = 12–16`, `F_RDADVISE` ahead-of-time hints, overlapping `gpu_first_touch_pages` per slab with `pread` of previous slabs) to approach the `~21 s` SSD floor in `THEORY.md`.

---

## P3 — OpenAI API Parity, Observability & Ops Hygiene

- [ ] **Client Disconnect & Mid-Generation Cancellation**
  - Detect closed client sockets during SSE streaming in `src/server.hpp` and broadcast a clean `CANCEL` control message over RDMA/TCP so Rank 0 and Rank 1 abort promptly instead of generating to `max_tokens`.

- [ ] **OpenAI API Feature Completeness**
  - Add support for `stop` sequences, `seed` (forwarded to `SampleParams`), `presence_penalty` / `frequency_penalty`, `logprobs` / `top_logprobs`, and `response_format` (`json_object` / constrained decoding).

- [ ] **Structured Metrics & Automated Qualification Command**
  - Add a `/metrics` (Prometheus-style) endpoint exposing per-request TTFT, decode tok/s, `dspark` accept rate, `tree_branch_wins`, prefix-cache hit rate, and live wired/GPU memory.
  - Add `./em qualify` to run the full qualification checklist in one command (`make clean && ./em build`, `test_gpu_parity.py`, `./em sync`, `./em start`, `./em test`, `bench_harness.py` at `T=0.0` & `T=0.6`, `test_needle_32k.py`, `mem_macos.sh`, and both-node `IOGPU` log audit).
  - Prune or move temporary Stage 0 diagnostic code (`stage0-probe` / `spec_step_probe`) out of the core serving headers (`src/dspark.hpp`, `src/main.cpp`) into a separate diagnostic header/tool to keep runtime code lean.
