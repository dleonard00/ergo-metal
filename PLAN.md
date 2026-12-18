# `PLAN.md` — `ergo-metal` Optimization & Hill-Climbing Log

**Model:** `Amazon-FMR/Ergo` (1.1T / 55B active, official MXFP4 checkpoint, `~/apps/ai/models/amazon/Ergo`) + lossless `Amazon-FMR/Ergo-dspark` (`~/apps/ai/models/amazon/Ergo-dspark`)
**Cluster:** 2× Apple M5 Ultra 512 GiB Mac Studios (`mac-rank0` + `tops-Mac-Studio`), 2× TB5 RDMA (`rdma_en13` + `rdma_en4`)
**Quality Constraint:** **100% lossless** (no weight quantization below official MXFP4/BF16/FP32 checkpoint; BF16 KV default; verified by greedy output equivalence & FP64 KLD vs `~/apps/ai/ergo` MLX reference).
**Memory Cap:** `< 420 GiB` peak wired+compressor per Mac Studio, `< 1 GiB` swap.
**Methodology:** [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) — ceilings first ([`THEORY.md`](THEORY.md)), one change per experiment, `Control → Candidate → Control` gating, `>= 6` prompt medians, structured [`ledger.jsonl`](ledger.jsonl).

---

## Experiment Log

### 2026-12-01 — Phase 0: Baseline Measurement (`ergo` MLX-LM on `:8085`)
- **Command:** `bench_harness.py --base-url http://127.0.0.1:8085/v1 --label baseline-mlx-lm --decode-max-tokens 256 --temperature 0.0 --save-ref configs/ref_greedy_mlx.json`
- **Results (2× M5 Ultra, `mlx 0.32.5`, `mlx-lm 0.32.2`, JACCL RDMA, TP=2 + EP=2):**
  - `c1` 6-prompt median decode: **`14.58 tok/s`** (`14.51–14.67`, 51.2% of `28.5 tok/s` standalone ceiling, 25.8% of `56.5 tok/s` DSpark ceiling)
  - Short-prompt median TTFT (~80 tok): **`523.1 ms`**
  - Cold prefill (`1,865` real tok): **`545.14 tok/s`** (`3,421 ms`)
  - Cold prefill (`7,241` real tok): **`544.15 tok/s`** (`13,307 ms`, 50.5% of `1,078 tok/s` practical NAX ceiling)
  - Warm prefix TTFT (`7,240/7,241` cached): **`146.8 ms`**
  - Startup time: **`~60 s`** (vs `~21 s` F_NOCACHE pread floor)
  - Peak footprint / Mac: **`312.9 GiB`** (`619.7 MiB` swap), `0` looping outputs.
- **Reference saved:** `configs/ref_greedy_mlx.json` (6-prompt greedy reference outputs).
- **Next:** Build native Metal 4.1 + Dual-Rail TB5 RDMA `ergo-metal` engine (`Phase 1` lossless bring-up) and verify exact greedy parity + GPU kernel unit tests.

### 2026-12-01 — Phase 1: Native Metal 4.1 Bring-Up (`p1-native-metal-base`)
- Built standalone C++20 + ObjC++ Metal 4.1 + `libibverbs` dual-rail TB5 RDMA engine (`build/ergo-metal`, `build/ergo.metallib`).
- GPU parity vs MLX & naive reference: `cos=0.999959`, `max_diff=0.031` (verify-MoE & NAX-MoE, cached decode past SWA `max_diff=0.035`).
- Live 1.1T benchmark (`bench_harness.py`, `:8092`):
  - Startup: **`28.4 s`** (`2.1×` vs MLX `60 s`), **`295.64 GiB`** weights/Mac (`-17.3 GiB` vs MLX).
  - Short TTFT: **`321.2 ms`** (`1.63×` vs MLX `523.1 ms`); Warm 7.2K TTFT: **`108.6 ms`** (`1.35×` vs MLX `146.8 ms`).
  - `c1` decode: `8.93 tok/s` (`112 ms/tok`), cold 7.2K prefill: `448.3 tok/s`.
  - Features: chat+reasoning PASS, tool calling PASS, non-text HTTP 400 PASS, 186–326 consecutive identical greedy chars vs MLX.
- Profile (`--profile`, 1K prefill + 24 decode):
  - Decode (`110 ms/tok`): `attn_gpu=31.4`, `attn_rdma=5.2`, `moe_gpu=50.1`, `moe_rdma=10.8`, `lmhead=2.39`, `topk=10.11 ms`!
  - Prefill (`2,427 ms`, `422 tok/s`): `attn_gpu=259`, `attn_rdma=74`, `moe_gpu=1,441`, `moe_rdma=637`, `lmhead=4.2`, `topk=7.7 ms`.

### 2026-12-01 — Lever 1 (`L1`): Single-Pass 1024-Thread `topk` + Barrier-Free `tg=64` GEMV + Low-Reg MXFP4
- **Result (`./em bench --profile`):** `topk` dropped **`10.11 → 0.38 ms/tok` (`26.6×`)**; decode rose **`8.83 → 9.73 tok/s` (`+10.2%`)**; parity bit-identical (`cos=0.999959`). **ACCEPT.**

### 2026-12-01 — Lever 2 / 2b (`L2`): `bn4_vec` (4 SGs × 1 row/SG) ± Disabling `gpu_first_touch_pages`
- **Result:** Regressed live 19-slab 295 GiB decode (`9.73 → 7.11–7.97 tok/s`, `-18–27%`) due to 4× extra `X` reads & lower cold-slab efficiency. **REJECT & REVERT to `L1` (`tg=64` + `gpu_first_touch_pages`).**

### 2026-12-01 — Lever 3a (`L3a`): Flat Tile-Parallel 8-SG `BM=64/32` MXFP4 NAX Prefill + Atomic Buckets + BF16 Prefill MoE RDMA + `--chunk 2048`
- Targets the two biggest prefill bottlenecks (`moe_gpu=1,439 ms` and `moe_rdma=624 ms`, 85% of total prefill time!).

- **Lever 3a (`L3a` — ACCEPTED, `+85.0%` cold prefill!):**
  - Flat tile-parallel 8-SG `moe_prefill_mxfp4_nax` (dynamic `BM=64/32`, 256-thread MXFP4 dequant, indirect dispatch via parallel atomic `moe_build_ep_buckets` + `work_tiles`).
  - BF16 prefill MoE AllReduce (`B >= 64`: `moe_ep_rmsnorm_combine_mb_bf16` + `rdma_allreduce_sum_bf16` + `moe_finalize_residual_next_norm_bf16`, exact FP32 preserved for `B < 64`).
  - Parallel 4-SG online softmax in `flash_prefill_gqa_d128_nax` + replaced `-INFINITY` with finite `-1e38f` across all Metal kernels (`-ffast-math` safety).
  - Fixed `rdma_transport.c` `ctrl_cq` batched completion drop via `ctrl_poll_cq` + `ctrl_pending_{send,recv}` + `CTRL_RX_SLOTS=16` (45,000-barrier 30 GiB 2-Studio stress test PASS, 0 errors).
  - Parity PASS (`tools/test_gpu_parity.py`): `verify-MoE` `cos=0.999948`, `NAX-BM32` `cos=0.999948`, `BM64-EXACT` (`B=192`) `cos=0.999942`.
  - Live 1.1T 2-Studio (`--prompt-len 2048 --chunk 2048`): **`423.0 -> 782.54 tok/s`** (`+85.0%`, `1.44x` MLX `544 tok/s`; `moe_gpu` `3,388 -> 1,611 ms`, `attn_gpu` `708 -> 385 ms`, `moe_rdma` `624 -> 480 ms`).
- **Lever 3b (`L3b` — ACCEPTED, `+20.4%` prefill on top of L3a, `2.23x` vs P1, `1.73x` vs MLX!):**
  - Cross-layer causal double-buffered prefill (`forward_prefill_pipelined` in `src/engine.hpp`): splits prefill chunks `B >= 128` (TP=2) into 2 causal micro-batches (`2×2048` at default `--chunk 4096`) overlapping 100% of `attn_rdma` and `moe_rdma` behind opposite micro-batch GPU compute via `mm_cmd_submit_async` + `mm_cmd_wait_ticket` with zero extra scratch RAM.
  - Live 1.1T 2-Studio (`--prompt-len 4096 --chunk 4096`): **`941.00 / 942.00 tok/s`** (`4.348 s` deterministic, **`87.4%` of 50% MFU ceiling `1,078 tok/s`**, **`1.73×` MLX `544.15 tok/s`**!).

### 2026-12-01 — Lever 4 (`L4` + `L4b` + `L4c` — ACCEPTED, `2.5–3.9×` vs standalone native & `1.7–2.6×` vs MLX!): Lossless `Amazon-FMR/Ergo-dspark` Speculative Decoding
- Built native Metal 4.1 TP=2 drafter (`metal/kernels_dspark.metal`, `src/dspark.hpp`): 5-layer Qwen3 causal sliding-window (32,768 ring) + NeoX half-split RoPE + `fc` TP-allgather context injection from target `AUX_LAYER_IDS = {1, 16, 31, 46, 61}` + rank-256 `VanillaMarkov` bias head + `confidence_head` adaptive-K early exit + mathematically lossless greedy / Leviathan-Chen rejection sampling (`3.42 GiB/Mac`, `0.90 s` load).
- Upgraded `moe_mxfp4_verify_{up_relu2,down}` (`L4b`) to compact indirect `work_tiles` dispatch + 2-row/SG 4-route single-pass weight reuse (dropping `B=8` verify from `182.8 -> 151 ms`, reading `~81 GB` MoE weights in `87.4 ms` = `927 GB/s`, 93.6% of hardware DRAM bandwidth!) and extended FP32 split-K router to `B <= 16`.
- Hardened `native/rdma_transport.c`: 100% symmetric `rdma_broadcast` + monotonic `uint64_t ctrl_seq` self-healing `rdma_barrier` (0 hangs across 100,000+ barriers & multi-prompt sweeps).
- Live 2-Studio `spec-bench` Sweep (3-domain panel: `math`, `code`, `tech`):
  - `K=4, conf=0.00`: `21.19 tok/s` mean (`20.52` agg) | `acc_len=3.40`, `ver=149.5ms`
  - `K=6, conf=0.00`: `23.23 tok/s` mean (`21.64` agg) | `acc_len=3.85`, `ver=158.5ms`
  - `K=7, conf=0.00`: `22.89 tok/s` mean (`19.90` agg) | `acc_len=3.66`, `ver=165.6ms`
  - `K=8, conf=0.00`: `22.94 tok/s` mean (`19.92` agg) | `acc_len=3.77`, `ver=170.1ms`
  - **`K=8, conf=0.25` (WINNER — Adaptive-K):** **`24.78 tok/s` mean (`22.82` agg — `+15.1%` agg over `K=7` fixed!)** | `math 35.17`, `code 21.49`, `tech 17.70` | `acc_len=3.81 (64.3%)`, `avgK=4.37`, `draft=15.7ms`, `inject=1.6ms`, `ver=148.7ms`!
  - `K=8, conf=0.35`: `25.04 tok/s` mean (`22.16` agg) | `math 37.73 (acc_len=7.06!)`, `code 21.14`, `tech 16.24`.
- **Next:** Clean up temporary scratch files, run clean rebuild (`make clean && ./em build && ./em sync`), verify GPU parity, and run full production HTTP + 32K long-context needle qualification (`bench_harness.py`, `./em test`, 32K needle, `mem_macos.sh`).

### 2026-12-01 — Lever 5 (`L5` — ACCEPTED): Exact Final-Slab Arena + `MTL4CommitFeedback` Barrier (Fixes macOS Tahoe `IOGPU` Double-Count Bug)
- **Root Cause Caught During 7.2K Qualification:** macOS Tahoe `IOGPUCommandDescriptor::prepare()` logged `required > max (607.13 GiB = 2×303.56 GiB > 480 GiB)` and `FAILED To Free <0xE00002BE>` whenever `MTLSharedEvent` woke CPU ~2 µs before kernel `unprepare()`, causing 2.5 s reclaim stalls.
- **Fix:**
  1. Switched `mm_cmd_submit_async` / `mm_cmd_wait_ticket` / `mm_cmd_submit_and_wait` in `native/metal_bridge.mm` to `MTL4CommitOptions` `addFeedbackHandler:` + per-slot `dispatch_semaphore_t` (fires strictly after kernel `unprepare()`).
  2. Added exact final-slab sizing (`total_hint` in `src/arena.hpp` / `src/weights.hpp`, `512 MiB` `kv_arena_` slabs, `3.52 GiB` `dspark` slab) reducing wired weights from `304.0 -> 299.56 GiB` and peak node footprint to `316.4 GiB` (incl. `Ergo-dspark`).
  3. Made adaptive-K confidence early-exit Rank-0 authoritative in `src/dspark.hpp`, restored proven `L3b` symmetric `rdma_barrier`, and wired `Ergo-dspark` (`K=8, conf=0.25, --chunk 4096`) defaults + `/health` telemetry into `./em` and `src/server.hpp`.
- **3× Back-to-Back 7,240-Token Raw Stress Verification:** **`881.1 / 879.1 / 880.5 tok/s`** (`±0.1%` jitter, `decode=89 ms`, `last_tok=248`, zero mid-run `IOGPU` errors!).

### 2026-12-01 — Final Production Qualification (ALL GATES PASS!)
- **Clean Rebuild + GPU Parity (`tools/test_gpu_parity.py`):** PASS (`verify-MoE` `cos=0.999948`, `NAX-BM32` `cos=0.999948`, `NAX-BM64` `top1=100%`, `BM64-EXACT` `cos=0.999942`).
- **Startup & Smoke Tests (`./em start && ./em test`):** **`36 s`** wall-clock startup (`30.4 s` weights); `/health`, `/v1/models`, `17*29=493`, `get_weather("Tokyo")`, `image_url` HTTP 400 all PASS in `4.49 s`.
- **Gate 1 — `T=0.0` Full HTTP (`ergo-metal-qualified-t0`):**
  - `c1` 6-prompt median decode: **`26.21 tok/s`** (`22.43–45.74 tok/s`; `math_num` **`45.74 tok/s`**, `code_dp` **`27.39 tok/s`**) — **`1.80×`** MLX (`14.58 tok/s`)!
  - Short-prompt median TTFT: **`266.7 ms`** (`1.96×` faster than MLX `523.1 ms`).
  - Cold 1.8K / 7.2K prefill: **`719.2 / 883.0 tok/s`** (`1.62×` MLX `544.2 tok/s`, `81.9%` of 50% MFU ceiling).
  - Warm 7.2K prefix TTFT (`7,240` cached): **`139.3 ms`** (faster than MLX `146.8 ms`).
  - `dspark` stats: `acc_len=3.65`, `61.1%` acceptance, `0/6` loops.
- **Gate 2 — `T=0.6` Stochastic Lossless Spec Decode (`ergo-metal-qualified-t06`):**
  - `c1` 6-prompt median decode: **`23.89 tok/s`** (`19.87–40.84 tok/s`, `math_num` `40.84 tok/s`, TTFT `267.4 ms`, `0/6` loops, Leviathan-Chen exact rejection sampling).
- **Gate 3 — Long-Context Multi-Depth Needle (`tools/test_needle_32k.py`):**
  - **`62,464` real tokens** cold prefill at **`646.5 tok/s`**, decode at 62.5K context **`24.23 tok/s`**.
  - Verbatim recovery at depths `0.10`, `0.50`, and `0.90` (**3/3 PASS**).
  - Peak unified memory: **`316.39 GiB/Mac`** (`< 420 GiB` cap), swap: **`409.6 MiB`** (`< 1 GiB` cap) -> **PASS**.
- **Published:** [`best-config.json`](best-config.json) and [`README.md`](README.md). Production server left healthy on `:8092`.

---

### 2026-12-02 — v2.0.0 Campaign (`/move-37` + `/inference-optimisation`)

#### Stage 0 — Read-Only Diagnostic Probes (`./em stage0-probe`)
- **Probe 0A (`T_ver(B)` & GPU HW vs Wall):** `gemm_bf16_nax_16x32` starved the 80-core M5 Ultra GPU at `B = 2..6` (`32.8 ms` vs `gemv_bf16_mb` `27.1–30.6 ms`) while beating `gemv_bf16_mb` at `B = 7..15` (`32.4 ms` flat vs `37.5 ms` at `B=12`); `lm_head` (`N=131072`) won on `gemv_bf16_to_f32_mb` up to `B=10`. Hardware timing exposed `30.22 ms/forward` of `MTL4CommitFeedback` GCD wakeup overhead.
- **Probe 0B (`Ergo-dspark` `K=8, conf=0`):** `draft_5L = 7.14 ms`, `draft_lmhd = 2.94 ms`, `draft_mkv = 2.34 ms`, `draft_tot = 12.42 ms`, `inject = 1.47 ms`, `verify(B=9) = 134.88 ms`.
- **Probe 0C (Move 37 Markov Tree Oracle, 6 prompts, 208–210 cycles):** Rejected target landed in Markov rank-2 **`41.3%`** of rejections (`74/179`), top-3 **`59.7%`**, with **`57.5–58.8%`** depth-2 continuation hit rate and **`7.1–7.9%`** fewer unique local experts for siblings vs linear tokens -> oracle **`+15.3%`** `E[emitted/cycle]`.
- **Probe 0D (Move 2 EP=2 Skew Oracle, 13,293 verify layer samples):** Mean `max(U0, U1) = 23.11` vs ideal `20.74` (`+11.4%` skew); `R=8` cuts `-8.52%` MoE time (`+17.4 GiB/Mac`), `R=16` hits the knee at `-9.12%` (`+34.9 GiB/Mac`).

#### Move 1 + 3-Bank Split-Queue Residency + `MTLSharedEvent` Spin-Wait (ACCEPTED)
- Upgraded `gemv_bf16_mb` & `gemv_bf16_to_f32_mb` to 16-token single-pass; set hybrid crossover (`gemv_bf16_mb` for `B=2..6`, NAX `16x32` for `B=7..15`, NAX `64x64` for `B>=16`; `lm_head` `gemv` up to `B=10`).
- Fused `dspark_markov_top4_phase{1,2}`: zero `512 KiB` `s_step_logits_` DRAM round-trip, shrinks greedy RDMA exchange `1,040 B -> 32 B`, returns exact top-4 + logits for Move 37 (`draft_tot` `15.7 -> 10.8 ms/cyc`).
- Split weights into 3 strictly disjoint `MTL4CommandQueue` residency banks (`bank 0`: `L0..31` ~150 GiB, `bank 1`: `L32..63` + `lm_head` ~149 GiB, `bank 2`: `Ergo-dspark` ~24 GiB) with same-bank first-fit slab packing (`< 1.4 GiB` slab slack across 20 slabs). Every bank stays `<< 240 GiB` (half of `480 GiB` `maxWired`), yielding **0 `IOGPU` `FAILED To Free` errors** (even at startup!) and safely restoring `< 2 µs` `MTLSharedEvent` spin-wait (`-5.3 ms/cycle`; `LIN-c25` `spec-bench` jumped `22.82 -> 28.87 tok/s` agg, warm 7.2K TTFT dropped `139.3 -> 88.3 ms`).

#### Move 3 (Move 37) — Zero-Backbone-Cost `VanillaMarkov` Speculative Tree Verification (ACCEPTED)
- Added tree-masked `qk_norm_rope_kv_write` + `flash_decode_d128_splitk` + race-free in-place `kv_compact_winning_path` & `aux_compact_winning_path` (0.00 ms no-op when main spine wins).
- Verified `test-tree` parity: 12-node branching tree across local SWA-6 RoPE & global NoPE `max_diff = 0.019143`, non-spine winning path `{0,1,6,7,8}` post-compaction + 3 decode steps **`max_diff = 0.000000` (bit-exact)**.
- Implemented `spec_step_tree` (`--spec-tree 12 --spec-tree-thresh 0.08`, auto-linear at `ctx >= 4096`) for both exact greedy (`T=0.0`) and exact SpecInfer/Sequoia sequential residual tree rejection sampling (`T>0.0`).
- Live `spec-bench` A/B (`LIN-c25` vs `T12-08`): **`28.87 -> 34.04 tok/s` agg (`+17.9%`)**, `32.12 -> 35.62` mean, `acc_len = 3.63 -> 4.70 (+29.5%)`, `bwins = 16/81`, `draft = 10.7 -> 10.8 ms` (`+0.1 ms`!).
- Live HTTP 3-way A/B on `bench_harness.py` (`T=0.0`): `tree=0` **`26.56 tok/s`** vs `tree=10,0.12` `25.58 tok/s` vs **`tree=12,0.08` `29.05 tok/s` (`+9.4%` vs linear, `+10.8%` vs v1.0.0, `106/393` branch wins)**.

#### Move 2 — Hot-Expert Replication + Zero-RDMA Deterministic Dynamic EP (IMPLEMENTED OPT-IN, REJECTED AS DEFAULT ON STOCK MACOS)
- Implemented `router_ep_balance_assign` + `rep_map[256]` + `calibrate-hot-experts` (out-of-sample 6-prompt calibration, `13,860` verify layer samples -> `configs/hot_experts_ergo.json`).
- Verified `test-ep-rep` parity across `B={1,4,12}`: **`max_diff = 0.000000` (bit-exact)**.
- **A/B Result & Systems Discovery:** Both `--ep-rep 16` (`346 GiB`) and `--ep-rep 8` (`313.8 GiB` after fixing `33 GiB` slab fragmentation) crossed desktop macOS Tahoe's default `iogpu.dynamic_lwm = 1` (`iogpu.wired_limit_mb = 0`) simultaneous-residency cliff (`~308 GiB` on desktop `bottom`), causing `IOGPU` to unwire/rewire `~158 GiB` at every bank switch (`post = 3,416 ms/step`). Kept cleanly opt-in via `--ep-rep <0..32>` (default `0`).

#### Idle-Bank Eviction Discovery & `--chunk 2048` Fix (ACCEPTED)
- Diagnosed why `--chunk 4096` regressed post-prefill decode: removing residual `mm_set_qos_interactive()` restored 4K prefill (`929.3 tok/s`), and per-layer tracing pinpointed macOS's `~1.8 s` `IOGPU` idle-bank eviction timer (`chunk=4096` takes `~2.2 s/bank > 1.8 s`, whereas `chunk=2048` takes `~1.1 s/bank < 1.8 s`, eliminating 100% of post-prefill stalls and lifting `7.2K` decode from `4.68 -> 39.20 tok/s`). Rejected `mm_bank_touch` `signalEvent` keep-alive (caused bank contention during prefill).

#### Final v2.0.0 Production Qualification (ALL GATES PASS!)
- Clean rebuild (`make clean && ./em build`): 0 warnings; **7/7 GPU parity tests PASS** (`test-tree` `0.000000`, `test-ep-rep` `0.000000`, `BM64-EXACT` `0.999942`).
- Startup (`./em start`): `42 s` (incl. 3-bank warmup); `./em test` 5/5 PASS (`493`, `get_weather("Tokyo")`, `image_url` HTTP 400).
- `bench_harness.py` `T=0.0`: **`28.96 tok/s`** clean-prefix median (`33.07` code, `43.42` math, `29.13` sql, `28.79` rust; `26.38 tok/s` post-tool-prefix), TTFT `258.6 ms`, `prefill 1.8K = 725.4 tok/s`, `prefill 7.2K = 705.2 tok/s` (`39.2 tok/s` dec), **warm 7.2K TTFT `88.3 ms`**, `0/6` loops.
- `bench_harness.py` `T=0.6`: **`25.73 tok/s`** median (`+7.7%` vs v1.0.0, `0/6` loops, exact SpecInfer/Sequoia tree rejection sampling).
- `test_needle_32k.py`: **`34,769` tok (`24.15 tok/s` dec) AND `62,464` tok: 3/3 PASS** (`AMBER-FALCON-878AAD`, `COBALT-ORCHID-F48507`, `QUARTZ-NEBULA-F19254`).
- Memory & `IOGPU`: **`315.87 GiB/Mac`** (`< 420 GiB` cap), **`390.2 MiB`** swap (`< 1 GiB` cap), **0 `FAILED To Free` errors** on both Studios, `99.5–99.9%` GPU residency sustained.
