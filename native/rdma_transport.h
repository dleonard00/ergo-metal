#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RdmaContext RdmaContext;

// Dual-rail Apple Thunderbolt RDMA transport (2-node TP=2, rank 0 & rank 1).
// Uses native /usr/lib/librdma.dylib (libibverbs IBV_QPT_UC) matching Apple's JACCL protocol.
// Pre-registers 16 KiB page-aligned communication buffers (<= max_mr_size 15.6 MiB)
// that can also be zero-copy wrapped as MTLBuffers.

// Default chunk buffer size per slot: 8 MiB (well within Apple's 0xfa0000 = 15.625 MiB MR cap).
#define RDMA_SLOT_BYTES (8u * 1024u * 1024u)

// Maximum Thunderbolt RDMA rails (4x TB5 on dual M5 Ultra Mac Studios).
#define RDMA_MAX_RAILS 4

// Initialize 2-rank RDMA link over up to 2 Thunderbolt RDMA devices (e.g. "rdma_en13", "rdma_en4").
// dev1 may be NULL or "" for single-rail fallback.
// For rank 0: bind_or_peer_ip is bind IP (e.g. "192.168.0.1" or "0.0.0.0").
// For rank 1: bind_or_peer_ip is rank 0 IP (e.g. "192.168.0.1").
RdmaContext* rdma_init(int rank, int world_size,
                       const char* bind_or_peer_ip, uint16_t port,
                       const char* dev0, const char* dev1);

// Initialize 2-rank RDMA link over up to 4 Thunderbolt RDMA devices
// (e.g. "rdma_en13", "rdma_en4", "rdma_en3", "rdma_en2"). NULL/empty entries are skipped.
RdmaContext* rdma_init_rails(int rank, int world_size,
                             const char* bind_or_peer_ip, uint16_t port,
                             const char* dev0, const char* dev1,
                             const char* dev2, const char* dev3);

void rdma_destroy(RdmaContext* ctx);

int rdma_rank(const RdmaContext* ctx);
int rdma_num_rails(const RdmaContext* ctx);

// Direct pointers to 16 KiB page-aligned send/recv staging buffers (RDMA_SLOT_BYTES each)
// for zero-copy Metal wrapping via mm_buf_wrap_nocopy().
void* rdma_send_buf(RdmaContext* ctx);
void* rdma_recv_buf(RdmaContext* ctx);
size_t rdma_slot_bytes(const RdmaContext* ctx);

// Synchronous barrier across both ranks (over RDMA).
int rdma_barrier(RdmaContext* ctx);

// Raw bidirectional exchange: sends `nbytes` from `send_ptr` to peer and receives
// `nbytes` from peer into `recv_ptr` simultaneously, striped across all active rails.
int rdma_exchange(RdmaContext* ctx, const void* send_ptr, void* recv_ptr, size_t nbytes);

// All-Reduce Sum (BF16: uint16_t IEEE bfloat16, FP32-accurate NEON accumulate).
// in_ptr and out_ptr may alias.
int rdma_allreduce_sum_bf16(RdmaContext* ctx, const uint16_t* in_ptr, uint16_t* out_ptr, size_t count);

// All-Reduce Sum (FP32, NEON vectorized). in_ptr and out_ptr may alias.
int rdma_allreduce_sum_f32(RdmaContext* ctx, const float* in_ptr, float* out_ptr, size_t count);

// All-Gather: each rank supplies `bytes_per_rank` at `in_ptr`; `out_ptr` receives
// [rank0_bytes, rank1_bytes] (2 * bytes_per_rank total).
int rdma_allgather(RdmaContext* ctx, const void* in_ptr, void* out_ptr, size_t bytes_per_rank);

// Row-interleaved BF16 All-Gather (P10-L2 POOLED_TP):
// Each rank supplies [num_rows, half_cols] BF16 at `in_ptr` (may alias ctx->send_buf for zero-copy!).
// `out_ptr` receives [num_rows, 2 * half_cols] BF16 with row b = [rank0_row_b, rank1_row_b].
int rdma_allgather_interleave_bf16(RdmaContext* ctx, const uint16_t* in_ptr, uint16_t* out_ptr,
                                   size_t num_rows, size_t half_cols);

// Broadcast `nbytes` from `root_rank` (0 or 1) to the other rank in `buf_ptr`.
int rdma_broadcast(RdmaContext* ctx, void* buf_ptr, size_t nbytes, int root_rank);

// Reliable blocking control broadcast from rank 0 to rank 1 over the TCP side-channel
// (0% idle CPU while rank 1 waits between HTTP requests).
int rdma_ctrl_broadcast(RdmaContext* ctx, void* buf_ptr, size_t nbytes);

#ifdef __cplusplus
}
#endif
