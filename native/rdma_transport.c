#include "rdma_transport.h"

#include <arpa/inet.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define MAX_RAILS RDMA_MAX_RAILS
#define CQ_ENTRIES 128
#define MAX_WR 32
// Chunk size per RDMA wire message (Apple TB RDMA max WQE size: 1 MiB)
#define WIRE_CHUNK_BYTES (1024u * 1024u)
// Dual-rail stripe threshold: 32 KiB keeps 16 KiB Attn AllReduce on 1 rail (halves doorbell overhead),
// while striping 64 KiB MoE across 2 rails and >= 256 KiB prefill tensors across all active rails (up to 4!).
#define DUAL_RAIL_THRESHOLD (32768u)
#define QUAD_RAIL_THRESHOLD (524288u)
// Dedicated control QP (64-byte exact-length pre-posted rendezvous ring)
#define CTRL_MSG_BYTES 64u
#define CTRL_RX_SLOTS 4u
#define WR_TAG_MASK (0xFULL << 60)
#define WR_TAG_SEND (1ULL << 60)
#define WR_TAG_RECV (2ULL << 60)

typedef struct {
    int lid;
    int qpn;
    int psn;
    int sgid_index;
    union ibv_gid gid;
} PeerDest;

typedef struct {
    char name[64];
    struct ibv_context* ctx;
    struct ibv_pd* pd;
    struct ibv_cq* cq;
    struct ibv_qp* qp;
    struct ibv_mr* mr_send[2];
    struct ibv_mr* mr_recv[2];
    PeerDest local;
    PeerDest remote;
} Rail;

typedef struct {
    void* handle;
    struct ibv_device** (*get_device_list)(int*);
    const char* (*get_device_name)(struct ibv_device*);
    struct ibv_context* (*open_device)(struct ibv_device*);
    void (*free_device_list)(struct ibv_device**);
    int (*close_device)(struct ibv_context*);
    struct ibv_pd* (*alloc_pd)(struct ibv_context*);
    int (*dealloc_pd)(struct ibv_pd*);
    struct ibv_cq* (*create_cq)(struct ibv_context*, int, void*, struct ibv_comp_channel*, int);
    int (*destroy_cq)(struct ibv_cq*);
    struct ibv_qp* (*create_qp)(struct ibv_pd*, struct ibv_qp_init_attr*);
    int (*destroy_qp)(struct ibv_qp*);
    int (*query_port)(struct ibv_context*, uint8_t, struct ibv_port_attr*);
    int (*query_gid)(struct ibv_context*, uint8_t, int, union ibv_gid*);
    int (*modify_qp)(struct ibv_qp*, struct ibv_qp_attr*, int);
    struct ibv_mr* (*reg_mr)(struct ibv_pd*, void*, size_t, int);
    int (*dereg_mr)(struct ibv_mr*);
} IbvApi;

struct RdmaContext {
    IbvApi api;
    int rank;
    int world_size;
    int num_rails;
    int tcp_fd;
    Rail rails[MAX_RAILS];

    // Dedicated control QP on dev0 with its own ibv_context/PD carrying ONLY exact-64B
    // rendezvous tokens with CTRL_RX_SLOTS pre-posted RECVs (100% drop-free on IBV_QPT_UC
    // AND isolated IORdmaUserClient teardown so ibv_destroy_qp never hits kr=0xe00002c2!).
    struct ibv_context* ctrl_ctx;
    struct ibv_pd* ctrl_pd;
    struct ibv_cq* ctrl_cq;
    struct ibv_qp* ctrl_qp;
    struct ibv_mr* mr_ctrl_s;
    struct ibv_mr* mr_ctrl_r;
    PeerDest ctrl_local;
    PeerDest ctrl_remote;

    void* send_buf;         // aliases send_slots[0] (8 MiB, zero-copy MTLBuffer wrapped)
    void* recv_buf;         // aliases recv_slots[0] (8 MiB, zero-copy MTLBuffer wrapped)
    void* send_slots[2];    // 2 x 8 MiB ping-pong MRs (each <= 15.625 MiB Apple TB RDMA MR cap)
    void* recv_slots[2];
    void* ctrl_send_buf;
    void* ctrl_recv_buf;
    size_t slot_bytes;
};

static int load_ibv_api(IbvApi* api) {
    memset(api, 0, sizeof(*api));
    api->handle = dlopen("/usr/lib/librdma.dylib", RTLD_NOW | RTLD_GLOBAL);
    if (!api->handle) {
        api->handle = dlopen("librdma.dylib", RTLD_NOW | RTLD_GLOBAL);
    }
    if (!api->handle) {
        fprintf(stderr, "[rdma] dlopen(librdma.dylib) failed: %s\n", dlerror());
        return -1;
    }
#define SYM(field, symname)                                                   \
    do {                                                                      \
        *(void**)(&api->field) = dlsym(api->handle, #symname);                \
        if (!api->field) {                                                    \
            fprintf(stderr, "[rdma] dlsym(%s) failed: %s\n", #symname, dlerror()); \
            return -1;                                                        \
        }                                                                     \
    } while (0)
    SYM(get_device_list, ibv_get_device_list);
    SYM(get_device_name, ibv_get_device_name);
    SYM(open_device, ibv_open_device);
    SYM(free_device_list, ibv_free_device_list);
    SYM(close_device, ibv_close_device);
    SYM(alloc_pd, ibv_alloc_pd);
    SYM(dealloc_pd, ibv_dealloc_pd);
    SYM(create_cq, ibv_create_cq);
    SYM(destroy_cq, ibv_destroy_cq);
    SYM(create_qp, ibv_create_qp);
    SYM(destroy_qp, ibv_destroy_qp);
    SYM(query_port, ibv_query_port);
    SYM(query_gid, ibv_query_gid);
    SYM(modify_qp, ibv_modify_qp);
    SYM(reg_mr, ibv_reg_mr);
    SYM(dereg_mr, ibv_dereg_mr);
#undef SYM
    return 0;
}

static int tcp_send_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    while (len > 0) {
        ssize_t n = send(fd, p, len, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

static int tcp_recv_all(int fd, void* buf, size_t len) {
    uint8_t* p = (uint8_t*)buf;
    while (len > 0) {
        ssize_t n = recv(fd, p, len, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

static int tcp_bootstrap(int rank, const char* ip, uint16_t port) {
    if (rank == 0) {
        int srv = socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) { perror("[rdma] socket"); return -1; }
        int yes = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        addr.sin_addr.s_addr = (ip && ip[0]) ? inet_addr(ip) : INADDR_ANY;
        if (bind(srv, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
            perror("[rdma] bind");
            close(srv);
            return -1;
        }
        if (listen(srv, 4) < 0) {
            perror("[rdma] listen");
            close(srv);
            return -1;
        }
        int cli = accept(srv, NULL, NULL);
        close(srv);
        if (cli < 0) { perror("[rdma] accept"); return -1; }
        setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
        return cli;
    } else {
        for (int attempt = 0; attempt < 60; attempt++) {
            int fd = socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) { perror("[rdma] socket"); return -1; }
            struct sockaddr_in addr;
            memset(&addr, 0, sizeof(addr));
            addr.sin_family = AF_INET;
            addr.sin_port = htons(port);
            addr.sin_addr.s_addr = inet_addr(ip);
            if (connect(fd, (struct sockaddr*)&addr, sizeof(addr)) == 0) {
                int yes = 1;
                setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
                return fd;
            }
            close(fd);
            usleep(250000);
        }
        fprintf(stderr, "[rdma] connect(%s:%u) timed out\n", ip, port);
        return -1;
    }
}

static int connect_qp_uc(RdmaContext* r, struct ibv_qp* qp, const PeerDest* local,
                         const PeerDest* remote, const char* label) {
    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = IBV_MTU_4096;
    attr.rq_psn = (uint32_t)remote->psn;
    attr.dest_qp_num = (uint32_t)remote->qpn;
    attr.ah_attr.dlid = (uint16_t)remote->lid;
    attr.ah_attr.sl = 0;
    attr.ah_attr.src_path_bits = 0;
    attr.ah_attr.port_num = 1;
    attr.ah_attr.is_global = 0;
    if (remote->gid.global.interface_id) {
        attr.ah_attr.is_global = 1;
        attr.ah_attr.grh.hop_limit = 1;
        attr.ah_attr.grh.dgid = remote->gid;
        attr.ah_attr.grh.sgid_index = (uint8_t)local->sgid_index;
    }
    int mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN;
    int st = r->api.modify_qp(qp, &attr, mask);
    if (st != 0) {
        fprintf(stderr, "[rdma] modify_qp(RTR, %s) failed: %d\n", label, st);
        return -1;
    }

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.sq_psn = (uint32_t)local->psn;
    mask = IBV_QP_STATE | IBV_QP_SQ_PSN;
    st = r->api.modify_qp(qp, &attr, mask);
    if (st != 0) {
        fprintf(stderr, "[rdma] modify_qp(RTS, %s) failed: %d\n", label, st);
        return -1;
    }
    return 0;
}

static inline int qp_post_recv(struct ibv_qp* qp, void* addr, uint32_t len, uint32_t lkey, uint64_t wr_id) {
    struct ibv_sge sge = { .addr = (uint64_t)(uintptr_t)addr, .length = len, .lkey = lkey };
    struct ibv_recv_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = wr_id;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    struct ibv_recv_wr* bad = NULL;
    return ibv_post_recv(qp, &wr, &bad);
}

static inline int qp_post_send(struct ibv_qp* qp, const void* addr, uint32_t len, uint32_t lkey, uint64_t wr_id) {
    struct ibv_sge sge = { .addr = (uint64_t)(uintptr_t)addr, .length = len, .lkey = lkey };
    struct ibv_send_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = wr_id;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_SEND;
    wr.send_flags = IBV_SEND_SIGNALED;
    struct ibv_send_wr* bad = NULL;
    return ibv_post_send(qp, &wr, &bad);
}

static inline int ctrl_post_rx_slot(RdmaContext* ctx, uint32_t slot) {
    uint8_t* ptr = (uint8_t*)ctx->ctrl_recv_buf + (size_t)slot * CTRL_MSG_BYTES;
    return qp_post_recv(ctx->ctrl_qp, ptr, CTRL_MSG_BYTES, ctx->mr_ctrl_r->lkey, WR_TAG_RECV | (uint64_t)slot);
}

static int poll_data_rails(RdmaContext* ctx, int n_rails_used, int expected_completions) {
    int done = 0;
    struct ibv_wc wcs[16];
    while (done < expected_completions) {
        for (int i = 0; i < n_rails_used; i++) {
            int n = ibv_poll_cq(ctx->rails[i].cq, 16, wcs);
            if (n < 0) {
                fprintf(stderr, "[rdma] ibv_poll_cq error on %s: %d\n", ctx->rails[i].name, n);
                return -1;
            }
            for (int k = 0; k < n; k++) {
                if (wcs[k].status != IBV_WC_SUCCESS) {
                    fprintf(stderr, "[rdma] WC error on %s: status=%d wr_id=%llu opcode=%d\n",
                            ctx->rails[i].name, wcs[k].status,
                            (unsigned long long)wcs[k].wr_id, wcs[k].opcode);
                    return -1;
                }
            }
            done += n;
        }
    }
    return 0;
}

static int open_rail(RdmaContext* r, Rail* rail, const char* dev_name,
                     struct ibv_device** devs, int num_devs) {
    memset(rail, 0, sizeof(*rail));
    strncpy(rail->name, dev_name, sizeof(rail->name) - 1);

    struct ibv_device* found = NULL;
    for (int i = 0; i < num_devs; i++) {
        if (strcmp(r->api.get_device_name(devs[i]), dev_name) == 0) {
            found = devs[i];
            break;
        }
    }
    if (!found) {
        fprintf(stderr, "[rdma] Device '%s' not found (%d available)\n", dev_name, num_devs);
        return -1;
    }

    rail->ctx = r->api.open_device(found);
    if (!rail->ctx) { fprintf(stderr, "[rdma] open_device(%s) failed\n", dev_name); return -1; }
    rail->pd = r->api.alloc_pd(rail->ctx);
    if (!rail->pd) { fprintf(stderr, "[rdma] alloc_pd(%s) failed\n", dev_name); return -1; }
    rail->cq = r->api.create_cq(rail->ctx, CQ_ENTRIES, NULL, NULL, 0);
    if (!rail->cq) { fprintf(stderr, "[rdma] create_cq(%s) failed\n", dev_name); return -1; }

    struct ibv_qp_init_attr iattr;
    memset(&iattr, 0, sizeof(iattr));
    iattr.qp_context = rail->ctx;
    iattr.send_cq = rail->cq;
    iattr.recv_cq = rail->cq;
    iattr.cap.max_send_wr = MAX_WR;
    iattr.cap.max_recv_wr = MAX_WR;
    iattr.cap.max_send_sge = 1;
    iattr.cap.max_recv_sge = 1;
    iattr.qp_type = IBV_QPT_UC;

    rail->qp = r->api.create_qp(rail->pd, &iattr);
    if (!rail->qp) {
        fprintf(stderr, "[rdma] create_qp(%s) failed: errno=%d (%s)\n", dev_name, errno, strerror(errno));
        return -1;
    }

    struct ibv_port_attr pattr;
    memset(&pattr, 0, sizeof(pattr));
    if (r->api.query_port(rail->ctx, 1, &pattr) != 0) {
        fprintf(stderr, "[rdma] query_port(%s) failed\n", dev_name);
        return -1;
    }

    union ibv_gid gid;
    memset(&gid, 0, sizeof(gid));
    int found_gid = 0;
    int gid_idx = 1;
    for (int i = 0; i < pattr.gid_tbl_len; i++) {
        union ibv_gid tmp;
        if (r->api.query_gid(rail->ctx, 1, i, &tmp) == 0) {
            uint64_t lo = 0;
            uint16_t hi1 = 0, hi2 = 0;
            memcpy(&lo, &tmp.raw[0], 8);
            memcpy(&hi1, &tmp.raw[8], 2);
            memcpy(&hi2, &tmp.raw[10], 2);
            if (lo == 0 && hi1 == 0 && hi2 == 0xffff) {
                gid = tmp;
                gid_idx = i;
                found_gid = 1;
                break;
            }
        }
    }
    if (!found_gid) {
        fprintf(stderr, "[rdma] No IPv4-mapped GID on %s (check com.muse-spark.tb-net)\n", dev_name);
        return -1;
    }

    rail->local.lid = pattr.lid;
    rail->local.qpn = (int)rail->qp->qp_num;
    rail->local.psn = 7;
    rail->local.sgid_index = gid_idx;
    rail->local.gid = gid;

    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    for (int s = 0; s < 2; s++) {
        rail->mr_send[s] = r->api.reg_mr(rail->pd, r->send_slots[s], r->slot_bytes, access);
        rail->mr_recv[s] = r->api.reg_mr(rail->pd, r->recv_slots[s], r->slot_bytes, access);
        if (!rail->mr_send[s] || !rail->mr_recv[s]) {
            fprintf(stderr, "[rdma] reg_mr(%s, slot=%d) failed (errno=%d)\n", dev_name, s, errno);
            return -1;
        }
    }

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.port_num = 1;
    attr.pkey_index = 0;
    attr.qp_access_flags = access;
    int mask = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
    if (r->api.modify_qp(rail->qp, &attr, mask) != 0) {
        fprintf(stderr, "[rdma] modify_qp(INIT, %s) failed\n", dev_name);
        return -1;
    }
    return 0;
}

static int open_ctrl_qp(RdmaContext* r, const char* dev_name,
                        struct ibv_device** devs, int num_devs) {
    Rail* r0 = &r->rails[0];
    struct ibv_device* found = NULL;
    for (int i = 0; i < num_devs; i++) {
        if (strcmp(r->api.get_device_name(devs[i]), dev_name) == 0) {
            found = devs[i];
            break;
        }
    }
    if (!found) { fprintf(stderr, "[rdma] ctrl device '%s' not found\n", dev_name); return -1; }
    r->ctrl_ctx = r->api.open_device(found);
    if (!r->ctrl_ctx) { fprintf(stderr, "[rdma] open_device(ctrl) failed\n"); return -1; }
    r->ctrl_pd = r->api.alloc_pd(r->ctrl_ctx);
    if (!r->ctrl_pd) { fprintf(stderr, "[rdma] alloc_pd(ctrl) failed\n"); return -1; }
    r->ctrl_cq = r->api.create_cq(r->ctrl_ctx, CQ_ENTRIES, NULL, NULL, 0);
    if (!r->ctrl_cq) { fprintf(stderr, "[rdma] create_cq(ctrl) failed\n"); return -1; }

    struct ibv_qp_init_attr iattr;
    memset(&iattr, 0, sizeof(iattr));
    iattr.qp_context = r->ctrl_ctx;
    iattr.send_cq = r->ctrl_cq;
    iattr.recv_cq = r->ctrl_cq;
    iattr.cap.max_send_wr = MAX_WR;
    iattr.cap.max_recv_wr = MAX_WR;
    iattr.cap.max_send_sge = 1;
    iattr.cap.max_recv_sge = 1;
    iattr.qp_type = IBV_QPT_UC;

    r->ctrl_qp = r->api.create_qp(r->ctrl_pd, &iattr);
    if (!r->ctrl_qp) {
        fprintf(stderr, "[rdma] create_qp(ctrl) failed: errno=%d (%s)\n", errno, strerror(errno));
        return -1;
    }

    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    size_t ctrl_sz = (size_t)sysconf(_SC_PAGESIZE);
    if (ctrl_sz < 4096) ctrl_sz = 4096;
    r->mr_ctrl_s = r->api.reg_mr(r->ctrl_pd, r->ctrl_send_buf, ctrl_sz, access);
    r->mr_ctrl_r = r->api.reg_mr(r->ctrl_pd, r->ctrl_recv_buf, ctrl_sz, access);
    if (!r->mr_ctrl_s || !r->mr_ctrl_r) {
        fprintf(stderr, "[rdma] reg_mr(ctrl) failed\n");
        return -1;
    }

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.port_num = 1;
    attr.pkey_index = 0;
    attr.qp_access_flags = access;
    int mask = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
    if (r->api.modify_qp(r->ctrl_qp, &attr, mask) != 0) {
        fprintf(stderr, "[rdma] modify_qp(INIT, ctrl) failed\n");
        return -1;
    }

    r->ctrl_local = r0->local;
    r->ctrl_local.qpn = (int)r->ctrl_qp->qp_num;
    r->ctrl_local.psn = 19;
    return 0;
}

static int tcp_barrier(RdmaContext* ctx) {
    uint32_t tok = 0xCAFEBABEu;
    uint32_t peer = 0;
    if (ctx->rank == 0) {
        if (tcp_send_all(ctx->tcp_fd, &tok, sizeof(tok)) != 0) return -1;
        if (tcp_recv_all(ctx->tcp_fd, &peer, sizeof(peer)) != 0) return -1;
    } else {
        if (tcp_recv_all(ctx->tcp_fd, &peer, sizeof(peer)) != 0) return -1;
        if (tcp_send_all(ctx->tcp_fd, &tok, sizeof(tok)) != 0) return -1;
    }
    return (peer == tok) ? 0 : -1;
}

RdmaContext* rdma_init_rails(int rank, int world_size,
                             const char* bind_or_peer_ip, uint16_t port,
                             const char* dev0, const char* dev1,
                             const char* dev2, const char* dev3) {
    if (world_size != 2 || (rank != 0 && rank != 1) || !dev0 || !dev0[0]) {
        fprintf(stderr, "[rdma] Invalid args (rank=%d world=%d)\n", rank, world_size);
        return NULL;
    }

    RdmaContext* ctx = (RdmaContext*)calloc(1, sizeof(RdmaContext));
    if (!ctx) return NULL;
    ctx->rank = rank;
    ctx->world_size = world_size;
    ctx->tcp_fd = -1;
    ctx->slot_bytes = RDMA_SLOT_BYTES;

    if (load_ibv_api(&ctx->api) != 0) { rdma_destroy(ctx); return NULL; }

    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    size_t ctrl_sz = page >= 4096 ? page : 4096;
    if (posix_memalign(&ctx->send_slots[0], page, ctx->slot_bytes) != 0 ||
        posix_memalign(&ctx->recv_slots[0], page, ctx->slot_bytes) != 0 ||
        posix_memalign(&ctx->send_slots[1], page, ctx->slot_bytes) != 0 ||
        posix_memalign(&ctx->recv_slots[1], page, ctx->slot_bytes) != 0 ||
        posix_memalign(&ctx->ctrl_send_buf, page, ctrl_sz) != 0 ||
        posix_memalign(&ctx->ctrl_recv_buf, page, ctrl_sz) != 0) {
        fprintf(stderr, "[rdma] posix_memalign failed\n");
        rdma_destroy(ctx);
        return NULL;
    }
    ctx->send_buf = ctx->send_slots[0];
    ctx->recv_buf = ctx->recv_slots[0];
    memset(ctx->send_slots[0], 0, ctx->slot_bytes);
    memset(ctx->recv_slots[0], 0, ctx->slot_bytes);
    memset(ctx->send_slots[1], 0, ctx->slot_bytes);
    memset(ctx->recv_slots[1], 0, ctx->slot_bytes);
    memset(ctx->ctrl_send_buf, 0, ctrl_sz);
    memset(ctx->ctrl_recv_buf, 0, ctrl_sz);

    int num_devs = 0;
    struct ibv_device** devs = ctx->api.get_device_list(&num_devs);
    if (!devs || num_devs == 0) {
        fprintf(stderr, "[rdma] No RDMA devices found (is rdma_ctl enabled?)\n");
        rdma_destroy(ctx);
        return NULL;
    }

    const char* cand[MAX_RAILS] = { dev0, dev1, dev2, dev3 };
    const char* req_devs[MAX_RAILS] = { NULL, NULL, NULL, NULL };
    int n_req = 0;
    for (int i = 0; i < MAX_RAILS; i++) {
        if (cand[i] && cand[i][0] && strcmp(cand[i], "none") != 0) {
            req_devs[n_req++] = cand[i];
        }
    }
    for (int i = 0; i < n_req; i++) {
        if (open_rail(ctx, &ctx->rails[i], req_devs[i], devs, num_devs) != 0) {
            ctx->api.free_device_list(devs);
            rdma_destroy(ctx);
            return NULL;
        }
        ctx->num_rails++;
    }
    if (open_ctrl_qp(ctx, req_devs[0], devs, num_devs) != 0) {
        ctx->api.free_device_list(devs);
        rdma_destroy(ctx);
        return NULL;
    }
    ctx->api.free_device_list(devs);

    ctx->tcp_fd = tcp_bootstrap(rank, bind_or_peer_ip, port);
    if (ctx->tcp_fd < 0) { rdma_destroy(ctx); return NULL; }

    // Exchange PeerDest structs for data rails + ctrl QP over TCP
    PeerDest local_dests[MAX_RAILS + 1];
    PeerDest remote_dests[MAX_RAILS + 1];
    for (int i = 0; i < ctx->num_rails; i++) local_dests[i] = ctx->rails[i].local;
    local_dests[ctx->num_rails] = ctx->ctrl_local;
    size_t xbytes = (size_t)(ctx->num_rails + 1) * sizeof(PeerDest);
    if (rank == 0) {
        if (tcp_send_all(ctx->tcp_fd, local_dests, xbytes) != 0 ||
            tcp_recv_all(ctx->tcp_fd, remote_dests, xbytes) != 0) {
            fprintf(stderr, "[rdma] TCP destination exchange failed\n");
            rdma_destroy(ctx);
            return NULL;
        }
    } else {
        if (tcp_recv_all(ctx->tcp_fd, remote_dests, xbytes) != 0 ||
            tcp_send_all(ctx->tcp_fd, local_dests, xbytes) != 0) {
            fprintf(stderr, "[rdma] TCP destination exchange failed\n");
            rdma_destroy(ctx);
            return NULL;
        }
    }

    for (int i = 0; i < ctx->num_rails; i++) {
        ctx->rails[i].remote = remote_dests[i];
        if (connect_qp_uc(ctx, ctx->rails[i].qp, &ctx->rails[i].local, &ctx->rails[i].remote, ctx->rails[i].name) != 0) {
            rdma_destroy(ctx);
            return NULL;
        }
    }
    ctx->ctrl_remote = remote_dests[ctx->num_rails];
    if (connect_qp_uc(ctx, ctx->ctrl_qp, &ctx->ctrl_local, &ctx->ctrl_remote, "ctrl_qp") != 0) {
        rdma_destroy(ctx);
        return NULL;
    }

    // Pre-post CTRL_RX_SLOTS exact-64B RECV buffers on ctrl_qp BEFORE TCP init barrier!
    for (uint32_t s = 0; s < CTRL_RX_SLOTS; s++) {
        if (ctrl_post_rx_slot(ctx, s) != 0) {
            fprintf(stderr, "[rdma] initial ctrl_post_rx_slot(%u) failed\n", s);
            rdma_destroy(ctx);
            return NULL;
        }
    }

    // Double TCP barrier ensures both peers have all QPs in RTS AND ctrl_qp RECVs armed!
    if (tcp_barrier(ctx) != 0 || tcp_barrier(ctx) != 0) {
        fprintf(stderr, "[rdma] Initial TCP barrier failed\n");
        rdma_destroy(ctx);
        return NULL;
    }

    if (rdma_barrier(ctx) != 0) {
        fprintf(stderr, "[rdma] Initial RDMA barrier failed\n");
        rdma_destroy(ctx);
        return NULL;
    }

    return ctx;
}

RdmaContext* rdma_init(int rank, int world_size,
                       const char* bind_or_peer_ip, uint16_t port,
                       const char* dev0, const char* dev1) {
    return rdma_init_rails(rank, world_size, bind_or_peer_ip, port, dev0, dev1, NULL, NULL);
}

static void reset_qp_quiet(RdmaContext* ctx, struct ibv_qp* qp) {
    if (!ctx || !qp || !ctx->api.modify_qp) return;
    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RESET;
    ctx->api.modify_qp(qp, &attr, IBV_QP_STATE);
}

void rdma_destroy(RdmaContext* ctx) {
    if (!ctx) return;
    if (ctx->tcp_fd >= 0) close(ctx->tcp_fd);
    // Strict libibverbs LIFO teardown: reset & destroy QPs & CQs BEFORE deregistering MRs.
    if (ctx->ctrl_qp) {
        reset_qp_quiet(ctx, ctx->ctrl_qp);
        ctx->api.destroy_qp(ctx->ctrl_qp);
    }
    if (ctx->ctrl_cq) ctx->api.destroy_cq(ctx->ctrl_cq);
    if (ctx->mr_ctrl_s) ctx->api.dereg_mr(ctx->mr_ctrl_s);
    if (ctx->mr_ctrl_r) ctx->api.dereg_mr(ctx->mr_ctrl_r);
    if (ctx->ctrl_pd) ctx->api.dealloc_pd(ctx->ctrl_pd);
    if (ctx->ctrl_ctx) ctx->api.close_device(ctx->ctrl_ctx);
    for (int i = 0; i < ctx->num_rails; i++) {
        Rail* rail = &ctx->rails[i];
        if (rail->qp) {
            reset_qp_quiet(ctx, rail->qp);
            ctx->api.destroy_qp(rail->qp);
        }
        if (rail->cq) ctx->api.destroy_cq(rail->cq);
        for (int s = 0; s < 2; s++) {
            if (rail->mr_send[s]) ctx->api.dereg_mr(rail->mr_send[s]);
            if (rail->mr_recv[s]) ctx->api.dereg_mr(rail->mr_recv[s]);
        }
        if (rail->pd) ctx->api.dealloc_pd(rail->pd);
        if (rail->ctx) ctx->api.close_device(rail->ctx);
    }
    free(ctx->send_slots[0]);
    free(ctx->recv_slots[0]);
    free(ctx->send_slots[1]);
    free(ctx->recv_slots[1]);
    free(ctx->ctrl_send_buf);
    free(ctx->ctrl_recv_buf);
    free(ctx);
}

int rdma_rank(const RdmaContext* ctx) { return ctx ? ctx->rank : -1; }
int rdma_num_rails(const RdmaContext* ctx) { return ctx ? ctx->num_rails : 0; }
void* rdma_send_buf(RdmaContext* ctx) { return ctx ? ctx->send_buf : NULL; }
void* rdma_recv_buf(RdmaContext* ctx) { return ctx ? ctx->recv_buf : NULL; }
size_t rdma_slot_bytes(const RdmaContext* ctx) { return ctx ? ctx->slot_bytes : 0; }

// Drop-free 64-byte rendezvous on dedicated ctrl_qp (always has 4 pre-posted 64B RECVs!).
int rdma_barrier(RdmaContext* ctx) {
    if (!ctx || !ctx->ctrl_qp) return -1;
    if (qp_post_send(ctx->ctrl_qp, ctx->ctrl_send_buf, CTRL_MSG_BYTES, ctx->mr_ctrl_s->lkey, WR_TAG_SEND | 1ULL) != 0)
        return -1;
    int got_send = 0, got_recv = 0;
    uint32_t rx_slot = 0;
    struct ibv_wc wcs[8];
    while (!got_send || !got_recv) {
        int n = ibv_poll_cq(ctx->ctrl_cq, 8, wcs);
        if (n < 0) return -1;
        for (int k = 0; k < n; k++) {
            if (wcs[k].status != IBV_WC_SUCCESS) {
                fprintf(stderr, "[rdma] ctrl_qp WC error: status=%d wr_id=0x%llx opcode=%d\n",
                        wcs[k].status, (unsigned long long)wcs[k].wr_id, wcs[k].opcode);
                return -1;
            }
            if ((wcs[k].wr_id & WR_TAG_MASK) == WR_TAG_SEND) {
                got_send = 1;
            } else if ((wcs[k].wr_id & WR_TAG_MASK) == WR_TAG_RECV) {
                got_recv = 1;
                rx_slot = (uint32_t)(wcs[k].wr_id & 0xFFu);
            }
        }
    }
    return ctrl_post_rx_slot(ctx, rx_slot);
}

// One-way 64-byte ready signal on ctrl_qp: receiver calls ctrl_signal_ready() AFTER posting data RECV;
// sender calls ctrl_wait_ready() BEFORE posting data SEND.
static int ctrl_signal_ready(RdmaContext* ctx) {
    if (qp_post_send(ctx->ctrl_qp, ctx->ctrl_send_buf, CTRL_MSG_BYTES, ctx->mr_ctrl_s->lkey, WR_TAG_SEND | 2ULL) != 0)
        return -1;
    struct ibv_wc wcs[4];
    while (1) {
        int n = ibv_poll_cq(ctx->ctrl_cq, 4, wcs);
        if (n < 0) return -1;
        for (int k = 0; k < n; k++) {
            if (wcs[k].status != IBV_WC_SUCCESS) return -1;
            if ((wcs[k].wr_id & WR_TAG_MASK) == WR_TAG_SEND) return 0;
        }
    }
}

static int ctrl_wait_ready(RdmaContext* ctx) {
    struct ibv_wc wcs[4];
    while (1) {
        int n = ibv_poll_cq(ctx->ctrl_cq, 4, wcs);
        if (n < 0) return -1;
        for (int k = 0; k < n; k++) {
            if (wcs[k].status != IBV_WC_SUCCESS) return -1;
            if ((wcs[k].wr_id & WR_TAG_MASK) == WR_TAG_RECV) {
                uint32_t slot = (uint32_t)(wcs[k].wr_id & 0xFFu);
                return ctrl_post_rx_slot(ctx, slot);
            }
        }
    }
}

static inline int choose_rails(const RdmaContext* ctx, size_t nbytes) {
    if (ctx->num_rails <= 1 || nbytes < DUAL_RAIL_THRESHOLD) return 1;
    if (ctx->num_rails >= 3 && nbytes >= QUAD_RAIL_THRESHOLD) return ctx->num_rails;
    return (ctx->num_rails >= 2) ? 2 : 1;
}

// Posts all RECVs for [0 .. nbytes) in ping-pong `slot` (0 or 1) across active rails, synchronizes
// via ctrl_qp so peer RECVs are guaranteed armed (100% drop-free on IBV_QPT_UC), then posts all
// SENDs and returns immediately while TB5 RDMA DMA executes asynchronously in hardware!
static int post_slot_async_exchange(RdmaContext* ctx, int slot, size_t nbytes,
                                    int* out_use_rails, int* out_expected) {
    const int use_rails = choose_rails(ctx, nbytes);
    uint8_t* sb = (uint8_t*)ctx->send_slots[slot];
    uint8_t* rb = (uint8_t*)ctx->recv_slots[slot];

    int n_recvs = 0;
    int n_sends = 0;
    if (nbytes <= WIRE_CHUNK_BYTES * (size_t)use_rails) {
        size_t pos = 0;
        for (int i = 0; i < use_rails; i++) {
            size_t len = (i + 1 == use_rails)
                ? (nbytes - pos)
                : (((nbytes - pos) / (size_t)(use_rails - i)) & ~((size_t)63u));
            if (len == 0 && i + 1 < use_rails) len = (nbytes - pos) / (size_t)(use_rails - i);
            Rail* r = &ctx->rails[i];
            if (qp_post_recv(r->qp, rb + pos, (uint32_t)len, r->mr_recv[slot]->lkey, 100 + (uint64_t)i) != 0)
                return -1;
            pos += len;
            n_recvs++;
        }
        if (rdma_barrier(ctx) != 0) return -1;
        pos = 0;
        for (int i = 0; i < use_rails; i++) {
            size_t len = (i + 1 == use_rails)
                ? (nbytes - pos)
                : (((nbytes - pos) / (size_t)(use_rails - i)) & ~((size_t)63u));
            if (len == 0 && i + 1 < use_rails) len = (nbytes - pos) / (size_t)(use_rails - i);
            Rail* r = &ctx->rails[i];
            if (qp_post_send(r->qp, sb + pos, (uint32_t)len, r->mr_send[slot]->lkey, 200 + (uint64_t)i) != 0)
                return -1;
            pos += len;
            n_sends++;
        }
    } else {
        size_t pos = 0;
        int rail_idx = 0;
        while (pos < nbytes) {
            size_t chunk = nbytes - pos;
            if (chunk > WIRE_CHUNK_BYTES) chunk = WIRE_CHUNK_BYTES;
            Rail* r = &ctx->rails[rail_idx];
            if (qp_post_recv(r->qp, rb + pos, (uint32_t)chunk, r->mr_recv[slot]->lkey, 1000 + (uint64_t)n_recvs) != 0)
                return -1;
            pos += chunk;
            rail_idx = (rail_idx + 1) % use_rails;
            n_recvs++;
        }
        if (rdma_barrier(ctx) != 0) return -1;
        pos = 0;
        rail_idx = 0;
        while (pos < nbytes) {
            size_t chunk = nbytes - pos;
            if (chunk > WIRE_CHUNK_BYTES) chunk = WIRE_CHUNK_BYTES;
            Rail* r = &ctx->rails[rail_idx];
            if (qp_post_send(r->qp, sb + pos, (uint32_t)chunk, r->mr_send[slot]->lkey, 2000 + (uint64_t)n_sends) != 0)
                return -1;
            pos += chunk;
            rail_idx = (rail_idx + 1) % use_rails;
            n_sends++;
        }
    }
    *out_use_rails = use_rails;
    *out_expected = n_recvs + n_sends;
    return 0;
}

// Internal exchange of <= RDMA_SLOT_BYTES already sitting in ctx->send_buf (slot 0) -> ctx->recv_buf.
static int exchange_slot(RdmaContext* ctx, size_t nbytes) {
    if (nbytes == 0) return 0;
    int use_rails = 1, expected = 0;
    if (post_slot_async_exchange(ctx, 0, nbytes, &use_rails, &expected) != 0) return -1;
    return poll_data_rails(ctx, use_rails, expected);
}

int rdma_exchange(RdmaContext* ctx, const void* send_ptr, void* recv_ptr, size_t nbytes) {
    if (!ctx) return -1;
    if (nbytes == 0) return 0;

    if (send_ptr == ctx->send_buf && recv_ptr == ctx->recv_buf && nbytes <= ctx->slot_bytes) {
        return exchange_slot(ctx, nbytes);
    }

    const uint8_t* sp = (const uint8_t*)send_ptr;
    uint8_t* rp = (uint8_t*)recv_ptr;
    size_t off = 0;
    while (off < nbytes) {
        size_t chunk = nbytes - off;
        if (chunk > ctx->slot_bytes) chunk = ctx->slot_bytes;
        if (sp + off != (const uint8_t*)ctx->send_buf) {
            memcpy(ctx->send_buf, sp + off, chunk);
        }
        if (exchange_slot(ctx, chunk) != 0) return -1;
        if (rp + off != (uint8_t*)ctx->recv_buf) {
            memcpy(rp + off, ctx->recv_buf, chunk);
        }
        off += chunk;
    }
    return 0;
}

// Fast 16-wide unrolled ARM64 NEON BF16 -> FP32 add -> BF16 (round-to-nearest-even)
static inline void neon_add_bf16_range(const uint16_t* a, const uint16_t* b, uint16_t* out, size_t n) {
    size_t i = 0;
    const uint32x4_t v_0x7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t v_one = vdupq_n_u32(1u);
    for (; i + 16 <= n; i += 16) {
        uint16x8_t va0 = vld1q_u16(a + i);
        uint16x8_t vb0 = vld1q_u16(b + i);
        uint16x8_t va1 = vld1q_u16(a + i + 8);
        uint16x8_t vb1 = vld1q_u16(b + i + 8);

        float32x4_t fs0 = vaddq_f32(vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(va0)), 16)),
                                    vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(vb0)), 16)));
        float32x4_t fs1 = vaddq_f32(vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(va0)), 16)),
                                    vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(vb0)), 16)));
        float32x4_t fs2 = vaddq_f32(vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(va1)), 16)),
                                    vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(vb1)), 16)));
        float32x4_t fs3 = vaddq_f32(vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(va1)), 16)),
                                    vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(vb1)), 16)));

        uint32x4_t u0 = vreinterpretq_u32_f32(fs0);
        uint32x4_t u1 = vreinterpretq_u32_f32(fs1);
        uint32x4_t u2 = vreinterpretq_u32_f32(fs2);
        uint32x4_t u3 = vreinterpretq_u32_f32(fs3);

        u0 = vaddq_u32(u0, vaddq_u32(v_0x7fff, vandq_u32(vshrq_n_u32(u0, 16), v_one)));
        u1 = vaddq_u32(u1, vaddq_u32(v_0x7fff, vandq_u32(vshrq_n_u32(u1, 16), v_one)));
        u2 = vaddq_u32(u2, vaddq_u32(v_0x7fff, vandq_u32(vshrq_n_u32(u2, 16), v_one)));
        u3 = vaddq_u32(u3, vaddq_u32(v_0x7fff, vandq_u32(vshrq_n_u32(u3, 16), v_one)));

        vst1q_u16(out + i,     vcombine_u16(vmovn_u32(vshrq_n_u32(u0, 16)), vmovn_u32(vshrq_n_u32(u1, 16))));
        vst1q_u16(out + i + 8, vcombine_u16(vmovn_u32(vshrq_n_u32(u2, 16)), vmovn_u32(vshrq_n_u32(u3, 16))));
    }
    for (; i + 4 <= n; i += 4) {
        uint16x4_t va16 = vld1_u16(a + i);
        uint16x4_t vb16 = vld1_u16(b + i);
        uint32x4_t va32 = vshlq_n_u32(vmovl_u16(va16), 16);
        uint32x4_t vb32 = vshlq_n_u32(vmovl_u16(vb16), 16);
        float32x4_t fs = vaddq_f32(vreinterpretq_f32_u32(va32), vreinterpretq_f32_u32(vb32));
        uint32x4_t us = vreinterpretq_u32_f32(fs);
        uint32x4_t lsb = vandq_u32(vshrq_n_u32(us, 16), v_one);
        uint32x4_t rounded = vaddq_u32(us, vaddq_u32(v_0x7fff, lsb));
        vst1_u16(out + i, vmovn_u32(vshrq_n_u32(rounded, 16)));
    }
    for (; i < n; i++) {
        uint32_t ua = ((uint32_t)a[i]) << 16;
        uint32_t ub = ((uint32_t)b[i]) << 16;
        float fa, fb;
        memcpy(&fa, &ua, 4);
        memcpy(&fb, &ub, 4);
        float fs = fa + fb;
        uint32_t us;
        memcpy(&us, &fs, 4);
        us += 0x7FFFu + ((us >> 16) & 1u);
        out[i] = (uint16_t)(us >> 16);
    }
}

typedef struct {
    const uint16_t* a;
    const uint16_t* b;
    uint16_t* out;
    size_t n;
    size_t chunks;
} NeonBf16Ctx;

static void neon_add_bf16_worker(void* raw, size_t idx) {
    const NeonBf16Ctx* c = (const NeonBf16Ctx*)raw;
    size_t start = (c->n * idx) / c->chunks;
    size_t end   = (c->n * (idx + 1)) / c->chunks;
    if (end > start) {
        neon_add_bf16_range(c->a + start, c->b + start, c->out + start, end - start);
    }
}

static inline void neon_add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, size_t n) {
    // Only dispatch 8 GCD threads for >= 4 MiB (prefill); decode/verify (<= 2 MiB) finishes in <10 us single-threaded!
    if (n >= 2097152u) {
        NeonBf16Ctx c = { a, b, out, n, 8u };
        dispatch_apply_f(8u, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &c, neon_add_bf16_worker);
    } else {
        neon_add_bf16_range(a, b, out, n);
    }
}

static inline void neon_add_f32(const float* a, const float* b, float* out, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(out + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
    }
    for (; i < n; i++) {
        out[i] = a[i] + b[i];
    }
}

typedef struct {
    const uint16_t* add_a;
    const uint16_t* add_b;
    uint16_t* add_out;
    size_t add_n;
    const uint16_t* copy_src;
    uint16_t* copy_dst;
    size_t copy_n;
    size_t chunks;
} PipeCpuCtx;

static void pipe_cpu_worker(void* raw, size_t idx) {
    const PipeCpuCtx* c = (const PipeCpuCtx*)raw;
    if (c->add_n > 0) {
        size_t s0 = (c->add_n * idx) / c->chunks;
        size_t e0 = (c->add_n * (idx + 1u)) / c->chunks;
        if (e0 > s0) neon_add_bf16_range(c->add_a + s0, c->add_b + s0, c->add_out + s0, e0 - s0);
    }
    if (c->copy_n > 0) {
        size_t s1 = (c->copy_n * idx) / c->chunks;
        size_t e1 = (c->copy_n * (idx + 1u)) / c->chunks;
        if (e1 > s1) memcpy(c->copy_dst + s1, c->copy_src + s1, (e1 - s1) * sizeof(uint16_t));
    }
}

int rdma_allreduce_sum_bf16(RdmaContext* ctx, const uint16_t* in_ptr, uint16_t* out_ptr, size_t count) {
    if (!ctx) return -1;
    if (count == 0) return 0;

    // 4-Rail + Dual-8 MiB Ping-Pong Pipelined AllReduce for > 8 MiB prefill tensors!
    // Uses two independent 8 MiB MRs (send_slots[0/1], recv_slots[0/1]): each 8 MiB slot stripes
    // symmetrically across all 4 TB5 rails (2 x 1 MiB WQEs/rail, 1 ctrl barrier per 8 MiB), while
    // 8 GCD P-core threads overlap neon_add_bf16(chunk c-1) + memcpy(chunk c+1) on the other slot!
    const size_t max_elems = ctx->slot_bytes / sizeof(uint16_t);
    if (count > max_elems && (const void*)in_ptr != ctx->send_buf && (const void*)out_ptr != ctx->send_buf) {
        const size_t num_chunks = (count + max_elems - 1u) / max_elems;
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        const size_t c0_elems = (count < max_elems) ? count : max_elems;
        {
            PipeCpuCtx pc = { NULL, NULL, NULL, 0, in_ptr, (uint16_t*)ctx->send_slots[0], c0_elems, 8u };
            dispatch_apply_f(8u, q, &pc, pipe_cpu_worker);
        }

        size_t prev_off = 0;
        size_t prev_elems = 0;
        for (size_t c = 0; c < num_chunks; c++) {
            const size_t cur_off = c * max_elems;
            size_t cur_elems = count - cur_off;
            if (cur_elems > max_elems) cur_elems = max_elems;
            const size_t cur_bytes = cur_elems * sizeof(uint16_t);
            const int s = (int)(c & 1u);
            const int o = 1 - s;

            int use_rails = 1;
            int expected = 0;
            if (post_slot_async_exchange(ctx, s, cur_bytes, &use_rails, &expected) != 0)
                return -1;

            PipeCpuCtx pc = { NULL, NULL, NULL, 0, NULL, NULL, 0, 8u };
            if (c > 0) {
                pc.add_a = (const uint16_t*)ctx->send_slots[o];
                pc.add_b = (const uint16_t*)ctx->recv_slots[o];
                pc.add_out = out_ptr + prev_off;
                pc.add_n = prev_elems;
            }
            if (c + 1u < num_chunks) {
                const size_t next_off = (c + 1u) * max_elems;
                size_t next_elems = count - next_off;
                if (next_elems > max_elems) next_elems = max_elems;
                pc.copy_src = in_ptr + next_off;
                pc.copy_dst = (uint16_t*)ctx->send_slots[o];
                pc.copy_n = next_elems;
            }
            if (pc.add_n > 0 || pc.copy_n > 0) {
                dispatch_apply_f(8u, q, &pc, pipe_cpu_worker);
            }

            if (poll_data_rails(ctx, use_rails, expected) != 0) return -1;
            prev_off = cur_off;
            prev_elems = cur_elems;
        }

        const int last_s = (int)((num_chunks - 1u) & 1u);
        {
            PipeCpuCtx pc = {
                (const uint16_t*)ctx->send_slots[last_s], (const uint16_t*)ctx->recv_slots[last_s],
                out_ptr + prev_off, prev_elems, NULL, NULL, 0, 8u
            };
            dispatch_apply_f(8u, q, &pc, pipe_cpu_worker);
        }
        return 0;
    }

    size_t off = 0;
    while (off < count) {
        size_t chunk = count - off;
        if (chunk > max_elems) chunk = max_elems;
        size_t nbytes = chunk * sizeof(uint16_t);
        if ((const void*)(in_ptr + off) != ctx->send_buf) {
            memcpy(ctx->send_buf, in_ptr + off, nbytes);
        }
        if (exchange_slot(ctx, nbytes) != 0) return -1;
        neon_add_bf16((const uint16_t*)ctx->send_buf, (const uint16_t*)ctx->recv_buf, out_ptr + off, chunk);
        off += chunk;
    }
    return 0;
}

int rdma_allreduce_sum_f32(RdmaContext* ctx, const float* in_ptr, float* out_ptr, size_t count) {
    if (!ctx) return -1;
    if (count == 0) return 0;
    size_t max_elems = ctx->slot_bytes / sizeof(float);
    size_t off = 0;
    while (off < count) {
        size_t chunk = count - off;
        if (chunk > max_elems) chunk = max_elems;
        size_t nbytes = chunk * sizeof(float);
        if ((const void*)(in_ptr + off) != ctx->send_buf) {
            memcpy(ctx->send_buf, in_ptr + off, nbytes);
        }
        if (exchange_slot(ctx, nbytes) != 0) return -1;
        neon_add_f32((const float*)ctx->send_buf, (const float*)ctx->recv_buf, out_ptr + off, chunk);
        off += chunk;
    }
    return 0;
}

int rdma_allgather(RdmaContext* ctx, const void* in_ptr, void* out_ptr, size_t bytes_per_rank) {
    if (!ctx) return -1;
    if (bytes_per_rank == 0) return 0;
    uint8_t* dst_self = (uint8_t*)out_ptr + (size_t)ctx->rank * bytes_per_rank;
    uint8_t* dst_peer = (uint8_t*)out_ptr + (size_t)(1 - ctx->rank) * bytes_per_rank;
    if (dst_self != (const uint8_t*)in_ptr) {
        memmove(dst_self, in_ptr, bytes_per_rank);
    }
    return rdma_exchange(ctx, dst_self, dst_peer, bytes_per_rank);
}

int rdma_allgather_interleave_bf16(RdmaContext* ctx, const uint16_t* in_ptr, uint16_t* out_ptr,
                                   size_t num_rows, size_t half_cols) {
    if (!ctx) return -1;
    if (num_rows == 0 || half_cols == 0) return 0;
    size_t row_bytes = half_cols * sizeof(uint16_t);
    size_t nbytes = num_rows * row_bytes;
    if (nbytes > ctx->slot_bytes) {
        // Fallback for > 8 MiB per rank
        uint8_t* tmp = (uint8_t*)malloc(nbytes * 2u);
        if (!tmp) return -1;
        int rc = rdma_allgather(ctx, in_ptr, tmp, nbytes);
        if (rc == 0) {
            const uint8_t* r0 = tmp;
            const uint8_t* r1 = tmp + nbytes;
            uint8_t* dst = (uint8_t*)out_ptr;
            for (size_t b = 0; b < num_rows; b++) {
                memcpy(dst + (2u * b) * row_bytes, r0 + b * row_bytes, row_bytes);
                memcpy(dst + (2u * b + 1u) * row_bytes, r1 + b * row_bytes, row_bytes);
            }
        }
        free(tmp);
        return rc;
    }
    if ((const void*)in_ptr != ctx->send_buf) {
        memcpy(ctx->send_buf, in_ptr, nbytes);
    }
    if (exchange_slot(ctx, nbytes) != 0) return -1;
    const uint8_t* r0 = (ctx->rank == 0) ? (const uint8_t*)ctx->send_buf : (const uint8_t*)ctx->recv_buf;
    const uint8_t* r1 = (ctx->rank == 0) ? (const uint8_t*)ctx->recv_buf : (const uint8_t*)ctx->send_buf;
    uint8_t* dst = (uint8_t*)out_ptr;
    if (num_rows == 1u) {
        memcpy(dst, r0, row_bytes);
        memcpy(dst + row_bytes, r1, row_bytes);
    } else {
        for (size_t b = 0; b < num_rows; b++) {
            memcpy(dst + (2u * b) * row_bytes, r0 + b * row_bytes, row_bytes);
            memcpy(dst + (2u * b + 1u) * row_bytes, r1 + b * row_bytes, row_bytes);
        }
    }
    return 0;
}

int rdma_broadcast(RdmaContext* ctx, void* buf_ptr, size_t nbytes, int root_rank) {
    if (!ctx || (root_rank != 0 && root_rank != 1)) return -1;
    if (nbytes == 0) return 0;

    uint8_t* bp = (uint8_t*)buf_ptr;
    const int use_rails = choose_rails(ctx, nbytes);
    const size_t wave_cap = WIRE_CHUNK_BYTES * (size_t)use_rails;
    size_t off = 0;

    while (off < nbytes) {
        size_t chunk = nbytes - off;
        if (chunk > wave_cap) chunk = wave_cap;
        uint8_t* sb = (uint8_t*)ctx->send_slots[0];
        uint8_t* rb = (uint8_t*)ctx->recv_slots[0];

        if (ctx->rank != root_rank) {
            size_t pos = 0;
            for (int i = 0; i < use_rails; i++) {
                size_t len = (i + 1 == use_rails)
                    ? (chunk - pos)
                    : (((chunk - pos) / (size_t)(use_rails - i)) & ~((size_t)63u));
                if (len == 0 && i + 1 < use_rails) len = (chunk - pos) / (size_t)(use_rails - i);
                Rail* r = &ctx->rails[i];
                if (qp_post_recv(r->qp, rb + pos, (uint32_t)len, r->mr_recv[0]->lkey, 10 + (uint64_t)i) != 0)
                    return -1;
                pos += len;
            }
            if (ctrl_signal_ready(ctx) != 0) return -1;
            if (poll_data_rails(ctx, use_rails, use_rails) != 0) return -1;
            memcpy(bp + off, rb, chunk);
        } else {
            memcpy(sb, bp + off, chunk);
            if (ctrl_wait_ready(ctx) != 0) return -1;
            size_t pos = 0;
            for (int i = 0; i < use_rails; i++) {
                size_t len = (i + 1 == use_rails)
                    ? (chunk - pos)
                    : (((chunk - pos) / (size_t)(use_rails - i)) & ~((size_t)63u));
                if (len == 0 && i + 1 < use_rails) len = (chunk - pos) / (size_t)(use_rails - i);
                Rail* r = &ctx->rails[i];
                if (qp_post_send(r->qp, sb + pos, (uint32_t)len, r->mr_send[0]->lkey, 20 + (uint64_t)i) != 0)
                    return -1;
                pos += len;
            }
            if (poll_data_rails(ctx, use_rails, use_rails) != 0) return -1;
        }
        off += chunk;
    }
    return 0;
}

int rdma_ctrl_broadcast(RdmaContext* ctx, void* buf_ptr, size_t nbytes) {
    if (!ctx || ctx->tcp_fd < 0) return -1;
    if (nbytes == 0) return 0;
    if (ctx->rank == 0) {
        return tcp_send_all(ctx->tcp_fd, buf_ptr, nbytes);
    } else {
        return tcp_recv_all(ctx->tcp_fd, buf_ptr, nbytes);
    }
}
