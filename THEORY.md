# `THEORY.md` — Hardware Roofline & Theoretical Ceilings for `Amazon-FMR/Ergo` (MXFP4) on 2× Apple M5 Ultra 512 GiB

Computed before optimization per [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill).

---

## 1. Measured Cluster Hardware (`2× Apple M5 Ultra 512 GiB`)

Previously measured directly on this exact cluster (`mac-rank0` + `tops-Mac-Studio`, `applegpu_g17d`, Metal 4.1, dual-rail TB5 `rdma_en13` + `rdma_en4`):

| Hardware Capability | Per Mac Studio (`M5 Ultra`) | Combined (`TP=2 / EP=2`) |
|---|---:|---:|
| Unified Memory / Safe Wired Cap | `512 GiB / 460 GiB` | `1,024 GiB / 920 GiB` |
| Grid-Striped GPU DRAM Bandwidth (2 GiB D2D) | **`990.7 GB/s`** | **`1,981.4 GB/s`** |
| Metal 4.1 NAX BF16×BF16→FP32 (`4096³`) | **`120.8 TFLOPS`** | **`241.6 TFLOPS`** |
| Metal 4.1 NAX FP16×FP4→FP32 (`4096³`) | **`123.7 TFLOPS`** | **`247.4 TFLOPS`** |
| Dual-Rail TB5 RDMA (`rdma_en13` + `rdma_en4`) 4 KB RTT | `6.5 µs` | `6.5 µs` |
| Dual-Rail RDMA AllReduce (16 KB / 32 KB / 64 KB) | `11.7 / 12.0 / 12.3 µs` | `1.5–1.6 ms` across 128 calls |
| Dual-Rail RDMA Pipelined AllReduce (`16 MiB` FP32 / `128 MiB` BF16) | **`8.45 / 14.35 GB/s` algbw** | `~16.9 / 28.7 GB/s` bidir wire |

---

## 2. Exact Checkpoint Byte Accounting (`Amazon-FMR/Ergo`, MXFP4)

Architecture: 64 layers (`L0` dense ReLU², `L1..L63` MoE), `H=8192`, `V=262,144`, `Q=64`, `KV=8`, `D=128`, 48 local SWA-512 GPT-J RoPE layers + 16 global NoPE layers, 256 routed MXFP4 experts (top-8, `I_moe=4096`, per-expert output RMSNorm) + 1 BF16 shared expert (`I_sh=8192`).

Sharding: **TP=2** for Attention, L0 Dense FFN, Shared Experts, and LM Head; **EP=2** for Routed Experts (128 experts/Mac, required so per-expert output RMSNorm executes locally with zero extra collectives).

### Static Weight Footprint (Per Mac Studio)

| Component | Shape per Mac | Dtype | Layers | Bytes / Mac |
|---|---|---|---:|---:|
| `tok_embeddings` (replicated) | `[262144, 8192]` | FP32 | 1 | `8.590 GB` |
| `lm_head` (`output.weight`, **TP=2 vocab-sharded**) | `[131072, 8192]` | BF16 | 1 | `2.147 GB` |
| Attention `wqkv` + `wo` (TP=2) | `[5120, 8192]` + `[8192, 4096]` | BF16 | 64 | `9.664 GB` |
| L0 Dense FFN `up` + `down` (TP=2) | `[16384, 8192]` + `[8192, 16384]` | BF16 | 1 | `0.537 GB` |
| Shared Expert `up` + `down` (TP=2) | `[4096, 8192]` + `[8192, 4096]` | BF16 | 63 | `8.456 GB` |
| Router `gate_kernel` (replicated) | `[8192, 256]` | BF16 | 63 | `0.264 GB` |
| Routed Experts `up_proj` + `down_proj` + scales (EP=2) | `128 × ([4096, 4096] + [8192, 2048])` U8 + U8 scales | MXFP4 | 63 | `304.35 GB` |
| Norms, Residual Scales, Expert Output Norm Scales | FP32 vectors + `[128, 8192]` | FP32 | 64 | `0.273 GB` |
| **Total Target Model Weights / Mac** | | | | **`334.28 GB` (`311.3 GiB`)** |
| Optional Lossless Drafter `Amazon-FMR/Ergo-dspark` (TP=2, 5L BF16, shares embed & lm_head) | 5 dense Qwen3 layers + `fc` + Markov head | BF16 | 5 | **`3.25 GB` (`3.03 GiB`)** |
| **Total with Lossless DSpark Drafter** | | | | **`337.53 GB` (`314.3 GiB`)** |

*(Compare vs `ergo` MLX baseline: `324.4 GB` active with replicated `4.29 GB` `lm_head`. Sharding `lm_head` saves `2.15 GB` RAM AND halves `lm_head` decode read bytes!)*

---

## 3. Single-User (`c1`) Decode Theoretical Ceiling (Memory-Bandwidth Bound)

### 3A. Standalone Target Decode (`B=1`, short context, lossless)

Bytes read per token on the **bottleneck rank**:
- Dense attention `wqkv` + `wo` (TP=2, 64L): `9.664 GB`
- L0 dense FFN (TP=2, 1L): `0.537 GB`
- Shared experts (TP=2, 63L): `8.456 GB`
- Router `gate_kernel` (63L): `0.264 GB`
- `lm_head` (TP=2 vocab-sharded): `2.147 GB` (vs `4.295 GB` if replicated!)
- Norms + scales: `~0.04 GB`
- **Dense subtotal per Mac:** **`21.11 GB`**
- **Routed experts (EP=2, 63L, MXFP4 = `37.75 MB/expert`):**
  - Ideal balanced average (4.00 experts/Mac): `4.00 × 37.75 MB × 63 = 9.51 GB`
  - **Realistic per-layer max-of-2-ranks** (`E[max(X, 8-X)]` for `X ~ Bin(8, 0.5)` is `5.094` experts/layer!): `5.094 × 37.75 MB × 63 = 12.11 GB`
  - *(Note: MLX baseline read dummy expert 0 on all 8 slots when un-compacted!)*
- **Total bytes read per token on bottleneck rank:**
  - Ideal balanced: `30.62 GB` → `30.62 / 990.7 = 30.9 ms` → **`32.4 tok/s`**
  - With Binomial EP=2 rank-skew (`5.094` experts/layer): **`33.22 GB`** → `33.22 / 990.7 = 33.5 ms` + `~1.6 ms` RDMA wire = **`35.1 ms`** → **`28.5 tok/s` practical standalone ceiling!**
- **MLX Baseline (`14.5 tok/s` = `69.0 ms/tok`):** currently at **50.9% of the standalone ceiling** (massive room from eliminating dummy-expert reads, TP-sharding `lm_head`, UltraFusion first-touch + striping, and fused Metal 4.1 kernels!).

### 3B. Lossless Speculative Decode (`Amazon-FMR/Ergo-dspark`, `block_size=8`, exact rejection sampling)

With `k = 7` drafted tokens (`B = 8` verify batch):
- Expected unique routed experts per layer across `B=8` tokens (`256` experts, top-8):
  - `E_unique = 256 × (1 - (248/256)^8) = 57.4` experts/layer total → **`~28.7` unique experts/Mac** (with slight rank skew `~30.5` experts/Mac).
  - Routed expert bytes for `B=8` verify: `30.5 × 37.75 MB × 63 = 72.5 GB` (with deduplicated expert loads!).
- Target dense + `lm_head` bytes (read ONCE for all 8 tokens!): `21.11 GB`.
- Total `B=8` verify bytes / Mac: **`93.6 GB`** → `93.6 / 990.7 = 94.5 ms` + `~3 ms` RDMA + compute overhead ≈ **`~105–115 ms/verify`**!
- `Ergo-dspark` 5-layer BF16 draft pass (`3.25 GB` weights + `2.15 GB` TP-sharded `lm_head` = `5.4 GB` / Mac): `5.4 / 990.7` ≈ **`~8–12 ms/draft`**!
- Total cycle time (`verify + draft`): **`~115–125 ms/cycle`**.
- **Ceilings by accepted length `a` (tokens/cycle, `1..8`):**

| Mean Accepted Length `a` | Cycle Time (Floor) | Lossless Speculative Ceiling | vs MLX `14.5 tok/s` |
|---:|---:|---:|---:|
| `a = 3.5` (hard prose) | `~115 ms` | **`30.4 tok/s`** | `2.10×` |
| `a = 5.0` (mixed/reasoning) | `~115 ms` | **`43.5 tok/s`** | `3.00×` |
| `a = 6.5` (code/structured) | `~115 ms` | **`56.5 tok/s`** | `3.90×` |
| `a = 7.5` (high-match code/RAG) | `~115 ms` | **`65.2 tok/s`** | `4.50×` |

*(Wait: what about smaller `k = 3` (`B = 4` verify)? Let's check! At `B = 4`, unique experts/Mac ≈ `15.1` → `35.9 GB` + `21.1 GB` dense = **`57.0 GB`** → `~62 ms` verify + `10 ms` draft = **`~72 ms/cycle`**! If `a = 3.2`, `3.2 / 0.072 = 44.4 tok/s`, and if `a = 3.7`, **`51.4 tok/s`**! Sweeping `K ∈ {3, 5, 7}` will be a prime hill-climb lever!)*

---

## 4. Prefill Theoretical Ceiling (Compute Bound)

Active linear parameters per token: `~55B` → `FLOPs/token ≈ 2 × 55×10⁹ = 110 GFLOPs/token`.
- Combined measured peak NAX compute: **`241.6 TFLOPS`** (BF16) / **`247.4 TFLOPS`** (FP4).
- Practical 50% MFU ceiling (`120.8 TFLOPS`):
  - Short/4K prefill (`110 GFLOPs/tok` + `~2.1 GFLOPs/tok` attn): **`~1,078 tok/s`**!
  - 32K prefill (`110` + `16.8` GFLOPs/tok on 16 global layers): **`~953 tok/s`**!
- **MLX Baseline (`540 tok/s` at 7.3K):** currently at **~50% of practical ceiling** (`25%` MFU). Metal 4.1 NAX `BM=32/64` + cross-layer causal RDMA overlap should push prefill toward **`800–1,050+ tok/s`**!

---

## 5. KV Cache Budget & Startup Floor

- **KV per token per Mac (TP=2: `4` KV heads, `D=128`, BF16 = 2 bytes):**
  - 48 local SWA-512 layers: fixed `48 × 2 × 512 × 4 × 128 × 2 B` = **`0.050 GB` (`48 MiB`)** total regardless of context length!
  - 16 global NoPE layers: `16 × 2 × 4 × 128 × 2 B` = **`32,768 B/token` (`32 KiB/token`)**!
  - At `131,072` (128K) context: **`4.05 GiB/Mac`** (BF16 lossless)!
  - At `1,048,576` (1M) context: **`32.05 GiB/Mac`** (BF16 lossless) — fits easily in `460 GiB - 314 GiB = 146 GiB` headroom!
- **Startup floor:** `311.3 GiB` read via `F_NOCACHE` `pread` at `~15 GiB/s` = **`~21 s`** (vs `~60 s` in MLX!).
