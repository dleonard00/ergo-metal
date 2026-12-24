#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RdmaContext RdmaContext;

// Quad-rail Apple Thunderbolt 5 RDMA transport (2-node TP=2, rank 0 & rank 1).
// Uses native /usr/lib/librdma.dylib (libibverbs IBV_QPT_UC) matching Apple's JACCL protocol.
// Pre-registers 16 KiB page-aligned communication buffers in <=12 MiB sub-MRs (within Apple's
// 15.625 MiB max_mr_size cap) that are zero-copy wrapped as Metal 4 MTLBuffers:
//   - Slot 0: 132 MiB (11 x 12 MiB sub-MRs) -> 64.35 GB/s zero-copy prefill (up to B=4096 MoE pair!)
//   - Slot 1:  12 MiB ( 1 x 12 MiB sub-MR)  -> dual-size zero-barrier ping-pong decode/verify stream

#define RDMA_SLOT_BYTES        (132u * 1024u * 1024u)
#define RDMA_SLOT1_BYTES       (72u * 1024u * 1024u)
#define RDMA_STREAM_MAX_BYTES  (6u * 1024u * 1024u)

// Maximum Thunderbolt RDMA rails (4x TB5 on dual M5 Ultra Mac Studios).
#define RDMA_MAX_RAILS 4

RdmaContext* rdma_init(int rank, int world_size,
                       const char* bind_or_peer_ip, uint16_t port,
                       const char* dev0, const char* dev1);

RdmaContext* rdma_init_rails(int rank, int world_size,
                             const char* bind_or_peer_ip, uint16_t port,
                             const char* dev0, const char* dev1,
                             const char* dev2, const char* dev3);

void rdma_destroy(RdmaContext* ctx);

int rdma_rank(const RdmaContext* ctx);
int rdma_num_rails(const RdmaContext* ctx);

// Direct pointers to 16 KiB page-aligned send/recv staging buffers for zero-copy Metal wrapping.
void* rdma_send_buf(RdmaContext* ctx);
void* rdma_recv_buf(RdmaContext* ctx);
void* rdma_send_buf_slot(RdmaContext* ctx, int slot);
void* rdma_recv_buf_slot(RdmaContext* ctx, int slot);
size_t rdma_slot_bytes(const RdmaContext* ctx);
size_t rdma_slot_bytes_idx(const RdmaContext* ctx, int slot);
size_t rdma_stream_max_bytes(const RdmaContext* ctx);

// Synchronous barrier across both ranks (over RDMA ctrl_qp).
int rdma_barrier(RdmaContext* ctx);

// Zero-copy waved exchange directly between send_slots[0] <-> recv_slots[0] (up to 132 MiB):
// Stripes each <=12 MiB wave as 1 WQE/rail (<=3 MiB/rail -> 64.35 GB/s bidir, zero CPU memcpy!).
int rdma_zc_exchange(RdmaContext* ctx, size_t nbytes);
// Zero-copy waved exchange on arbitrary slot (0 or 1) and byte offset (for 5-stage overlapping prefill!).
int rdma_zc_exchange_slot_off(RdmaContext* ctx, int slot, size_t byte_off, size_t nbytes);

// Dual-Size Zero-Barrier Ping-Pong Streamed RDMA (63 MoE layers x 2 = 126 AllReduces -> 1 barrier!).
// Slot 0 carries Attn BF16 (nbytes0), Slot 1 carries MoE FP32 pair (nbytes1); both <= rdma_stream_max_bytes.
int rdma_stream_begin_dual(RdmaContext* ctx, size_t nbytes0, size_t nbytes1);
int rdma_stream_repost_recv(RdmaContext* ctx, int slot);
int rdma_stream_exchange_only(RdmaContext* ctx, int slot);
int rdma_stream_allreduce_sum_bf16(RdmaContext* ctx, int slot, uint16_t* out_ptr, size_t count);
int rdma_stream_allreduce_sum_f32(RdmaContext* ctx, int slot, float* out_ptr, size_t count);

// Raw bidirectional exchange: sends `nbytes` from `send_ptr` to peer and receives
// `nbytes` from peer into `recv_ptr` simultaneously, striped across all active rails.
int rdma_exchange(RdmaContext* ctx, const void* send_ptr, void* recv_ptr, size_t nbytes);

// All-Reduce Sum (BF16: uint16_t IEEE bfloat16, FP32-accurate NEON accumulate).
int rdma_allreduce_sum_bf16(RdmaContext* ctx, const uint16_t* in_ptr, uint16_t* out_ptr, size_t count);

// All-Reduce Sum (FP32, NEON vectorized). in_ptr and out_ptr may alias.
int rdma_allreduce_sum_f32(RdmaContext* ctx, const float* in_ptr, float* out_ptr, size_t count);

// All-Gather: each rank supplies `bytes_per_rank` at `in_ptr`; `out_ptr` receives
// [rank0_bytes, rank1_bytes] (2 * bytes_per_rank total).
int rdma_allgather(RdmaContext* ctx, const void* in_ptr, void* out_ptr, size_t bytes_per_rank);

// Row-interleaved BF16 All-Gather.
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
