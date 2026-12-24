#import "metal_bridge.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/resource.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <atomic>
#include <vector>

static uint64_t monotonic_ns(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    return mach_absolute_time() * tb.numer / tb.denom;
}

struct MMBuffer {
    id<MTLBuffer> buf;
    id<MTLResidencySet> slab_res; // non-nil only for mm_buf_alloc_slab() weight slabs
    uint64_t last_cmd_id;
    void* contents;
    uint64_t gpu_addr;
    size_t size;
};

struct MMPipeline {
    id<MTLComputePipelineState> pso;
    uint32_t max_threads;
    uint32_t simd_width;
};

struct MMArgTable {
    id<MTL4ArgumentTable> table;
};

static constexpr size_t CONST_RING_SIZE = 8 * 1024 * 1024; // 8 MiB total (1 MiB per rotating CMD_RING slot)
static constexpr int CMD_RING = 8; // Rotating (allocator, cmdbuf, const_slice) slots for 1-ahead pipelining
static constexpr size_t CONST_SLOT_SIZE = CONST_RING_SIZE / CMD_RING;
static constexpr int NUM_BANKS = 3; // 0: single-bank default (or L0..31 split), 1: L32..63 split, 2: dspark split

struct MMContext {
    id<MTLDevice> device;
    id<MTLLibrary> library;
    id<MTL4CommandQueue> queues[NUM_BANKS];
    id<MTLResidencySet> bank_res[NUM_BANKS];
    bool bank_dirty[NUM_BANKS];
    int active_bank;
    id<MTL4CommandQueue> queue; // alias to queues[active_bank]
    id<MTL4CommandAllocator> allocators[CMD_RING];
    id<MTL4CommandBuffer> cmdbufs[CMD_RING];
    dispatch_semaphore_t slot_sems[CMD_RING];
    id<MTL4CommandBuffer> cmdbuf; // active slot for current encoding
    int ring_idx;
    id<MTL4ComputeCommandEncoder> encoder;
    id<MTLResidencySet> residency; // shared across all banks (single-bank holds all weights + KV + dspark!)
    id<MTLSharedEvent> event;      // GPU -> CPU completion event
    id<MTLSharedEvent> cpu_event;  // CPU -> GPU RDMA-ready event (1-ahead pre-submission!)
    MTLSharedEventListener* listener;
    dispatch_queue_t event_queue;
    uint64_t event_counter;
    uint64_t cpu_event_counter;
    uint64_t cmd_id;

    MMBuffer* const_buf;
    size_t const_offset;
    bool residency_dirty;
    id<NSObject> latency_activity;

    // Lightweight idle residency keepalive: prevents macOS 27's ~2.5s idle-unwire collector
    // from unwiring the 314 GiB single-bank arena during idle server gaps between HTTP requests.
    pthread_mutex_t queue_lock;
    pthread_t ka_thread;
    bool ka_started;
    std::atomic<bool> ka_stop;
    std::atomic<bool> ka_armed;
    std::atomic<uint64_t> last_submit_ns;
    id<MTL4CommandAllocator> ka_alloc;
    id<MTL4CommandBuffer> ka_cb;
    id<MTLSharedEvent> ka_event;
    id<MTLComputePipelineState> ka_pso;
    id<MTL4ArgumentTable> ka_at;
    id<MTLBuffer> ka_buf;
    uint64_t ka_counter;
};

static void* residency_keepalive_main(void* arg) {
    MMContext* ctx = (MMContext*)arg;
    while (!ctx->ka_stop.load(std::memory_order_acquire)) {
        usleep(250000); // 250 ms poll
        if (ctx->ka_stop.load(std::memory_order_acquire)) break;
        if (!ctx->ka_armed.load(std::memory_order_acquire)) continue;
        uint64_t now = monotonic_ns();
        uint64_t last = ctx->last_submit_ns.load(std::memory_order_acquire);
        if (now < last || (now - last) < 700000000ULL) continue; // active within 700 ms
        if (pthread_mutex_trylock(&ctx->queue_lock) != 0) continue; // inference holds queue
        uint64_t ticket = 0;
        if (!ctx->ka_stop.load(std::memory_order_acquire) && ctx->queues[0] && ctx->residency &&
            ctx->ka_alloc && ctx->ka_cb && ctx->ka_pso && ctx->ka_at) {
            @autoreleasepool {
                [ctx->ka_alloc reset];
                [ctx->ka_cb beginCommandBufferWithAllocator:ctx->ka_alloc];
                id<MTL4ComputeCommandEncoder> enc = [ctx->ka_cb computeCommandEncoder];
                [enc setComputePipelineState:ctx->ka_pso];
                [enc setArgumentTable:ctx->ka_at];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [enc endEncoding];
                [ctx->ka_cb endCommandBuffer];
                id<MTL4CommandBuffer> cbs[1] = { ctx->ka_cb };
                [ctx->queues[0] commit:cbs count:1];
                ticket = ++ctx->ka_counter;
                [ctx->queues[0] signalEvent:ctx->ka_event value:ticket];
                ctx->last_submit_ns.store(monotonic_ns(), std::memory_order_release);
            }
        }
        pthread_mutex_unlock(&ctx->queue_lock);
        if (ticket > 0) {
            @autoreleasepool {
                [ctx->ka_event waitUntilSignaledValue:ticket timeoutMS:5000];
            }
        }
    }
    return nullptr;
}

static NSString* strip_common_includes(NSString* src) {
    if (!src) return @"";
    NSString* s = [src stringByReplacingOccurrencesOfString:@"#include \"common.metal\"" withString:@""];
    s = [s stringByReplacingOccurrencesOfString:@"#include <metal_tensor>" withString:@""];
    s = [s stringByReplacingOccurrencesOfString:@"#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>" withString:@""];
    s = [s stringByReplacingOccurrencesOfString:@"using namespace mpp::tensor_ops;" withString:@""];
    return s;
}

extern "C" {

MMContext* mm_init(const char* metallib_path) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "[metal] MTLCreateSystemDefaultDevice() failed\n");
            return nullptr;
        }

        NSError* err = nil;
        id<MTLLibrary> lib = nil;
        if (metallib_path && metallib_path[0] != '\0') {
            NSString* pathStr = [NSString stringWithUTF8String:metallib_path];
            BOOL isDir = NO;
            BOOL exists = [[NSFileManager defaultManager] fileExistsAtPath:pathStr isDirectory:&isDir];
            const char* force_rt = getenv("ERGO_RUNTIME_METAL");
            if (exists && !isDir && [pathStr hasSuffix:@".metallib"] && !(force_rt && atoi(force_rt) == 1)) {
                NSURL* url = [NSURL fileURLWithPath:pathStr];
                lib = [dev newLibraryWithURL:url error:&err];
            }
            if (!lib) {
                // Zero-Xcode runtime Metal 4.1 compilation fallback (works with CommandLineTools only!)
                NSString* metalDir = isDir ? pathStr : [[pathStr stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"../metal"];
                if (![[NSFileManager defaultManager] fileExistsAtPath:[metalDir stringByAppendingPathComponent:@"common.metal"]]) {
                    metalDir = [[pathStr stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"metal"];
                }
                NSString* cSrc = [NSString stringWithContentsOfFile:[metalDir stringByAppendingPathComponent:@"common.metal"]
                                                           encoding:NSUTF8StringEncoding error:&err];
                NSString* k1   = [NSString stringWithContentsOfFile:[metalDir stringByAppendingPathComponent:@"kernels_ergo.metal"]
                                                           encoding:NSUTF8StringEncoding error:&err];
                NSString* k2   = [NSString stringWithContentsOfFile:[metalDir stringByAppendingPathComponent:@"kernels_prefill.metal"]
                                                           encoding:NSUTF8StringEncoding error:&err];
                NSString* k3   = [NSString stringWithContentsOfFile:[metalDir stringByAppendingPathComponent:@"kernels_dspark.metal"]
                                                           encoding:NSUTF8StringEncoding error:&err];
                NSString* k4   = [NSString stringWithContentsOfFile:[metalDir stringByAppendingPathComponent:@"kernels_r2.metal"]
                                                           encoding:NSUTF8StringEncoding error:nil];
                NSString* k5   = [NSString stringWithContentsOfFile:[metalDir stringByAppendingPathComponent:@"kernels_r3.metal"]
                                                           encoding:NSUTF8StringEncoding error:nil];
                if (cSrc && k1 && k2 && k3) {
                    NSString* header = @"#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n";
                    NSString* combined = [NSString stringWithFormat:@"%@\n%@\n%@\n%@\n%@\n%@\n%@\n",
                                          cSrc, header,
                                          strip_common_includes(k1),
                                          strip_common_includes(k2),
                                          strip_common_includes(k3),
                                          strip_common_includes(k4),
                                          strip_common_includes(k5)];
                    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
                    opts.languageVersion = MTLLanguageVersion4_0;
                    if (@available(macOS 26.0, *)) {
                        opts.languageVersion = (MTLLanguageVersion)0x40001; // Metal 4.1
                    }
                    opts.mathMode = MTLMathModeFast;
                    lib = [dev newLibraryWithSource:combined options:opts error:&err];
                    if (lib) {
                        fprintf(stderr, "[metal] Compiled Metal 4.1 library at runtime from %s\n", metalDir.UTF8String);
                    }
                }
                if (!lib) {
                    fprintf(stderr, "[metal] Failed to load/compile Metal library '%s': %s\n",
                            metallib_path, err ? err.localizedDescription.UTF8String : "unknown");
                    return nullptr;
                }
            }
        }

        MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
        rdesc.label = @"ergo-metal-shared-res";
        rdesc.initialCapacity = 256;
        id<MTLResidencySet> res = [dev newResidencySetWithDescriptor:rdesc error:&err];
        if (!res) {
            fprintf(stderr, "[metal] newResidencySetWithDescriptor failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }
        [res commit];

        id<MTL4CommandQueue> queues[NUM_BANKS];
        id<MTLResidencySet> bank_res[NUM_BANKS];
        for (int b = 0; b < NUM_BANKS; ++b) {
            MTL4CommandQueueDescriptor* qdesc = [[MTL4CommandQueueDescriptor alloc] init];
            qdesc.label = [NSString stringWithFormat:@"ergo-metal-q-%d", b];
            queues[b] = [dev newMTL4CommandQueueWithDescriptor:qdesc error:&err];
            if (!queues[b]) {
                fprintf(stderr, "[metal] newMTL4CommandQueueWithDescriptor(%d) failed: %s\n",
                        b, err ? err.localizedDescription.UTF8String : "unknown");
                return nullptr;
            }
            MTLResidencySetDescriptor* bdesc = [[MTLResidencySetDescriptor alloc] init];
            bdesc.label = [NSString stringWithFormat:@"ergo-metal-bank-%d", b];
            bdesc.initialCapacity = 64;
            bank_res[b] = [dev newResidencySetWithDescriptor:bdesc error:&err];
            if (!bank_res[b]) {
                fprintf(stderr, "[metal] newResidencySetWithDescriptor(bank %d) failed: %s\n",
                        b, err ? err.localizedDescription.UTF8String : "unknown");
                return nullptr;
            }
            [bank_res[b] commit];
            [queues[b] addResidencySet:res];
            [queues[b] addResidencySet:bank_res[b]];
        }

        id<MTL4CommandAllocator> allocs[CMD_RING];
        id<MTL4CommandBuffer> cbs[CMD_RING];
        for (int i = 0; i < CMD_RING; i++) {
            allocs[i] = [dev newCommandAllocator];
            cbs[i] = [dev newCommandBuffer];
            if (!allocs[i] || !cbs[i]) {
                fprintf(stderr, "[metal] newCommandAllocator/newCommandBuffer(%d) failed\n", i);
                return nullptr;
            }
        }

        id<MTLSharedEvent> ev = [dev newSharedEvent];
        id<MTLSharedEvent> cpu_ev = [dev newSharedEvent];
        if (!ev || !cpu_ev) {
            fprintf(stderr, "[metal] newSharedEvent failed\n");
            return nullptr;
        }
        dispatch_queue_t eq = dispatch_queue_create("com.ergo-metal.event", DISPATCH_QUEUE_SERIAL);
        MTLSharedEventListener* listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:eq];

        MMContext* ctx = new MMContext();
        ctx->device = dev;
        ctx->library = lib;
        for (int b = 0; b < NUM_BANKS; ++b) {
            ctx->queues[b] = queues[b];
            ctx->bank_res[b] = bank_res[b];
            ctx->bank_dirty[b] = false;
        }
        ctx->active_bank = 0;
        ctx->queue = queues[0];
        for (int i = 0; i < CMD_RING; i++) {
            ctx->allocators[i] = allocs[i];
            ctx->cmdbufs[i] = cbs[i];
            ctx->slot_sems[i] = dispatch_semaphore_create(0);
        }
        ctx->cmdbuf = cbs[0];
        ctx->ring_idx = 0;
        ctx->encoder = nil;
        ctx->residency = res;
        ctx->event = ev;
        ctx->cpu_event = cpu_ev;
        ctx->listener = listener;
        ctx->event_queue = eq;
        ctx->event_counter = 0;
        ctx->cpu_event_counter = 0;
        ctx->cmd_id = 0;
        ctx->const_buf = nullptr;
        ctx->const_offset = 0;
        ctx->residency_dirty = false;
        ctx->latency_activity = [[NSProcessInfo processInfo]
            beginActivityWithOptions:(NSActivityUserInitiated | NSActivityLatencyCritical | NSActivityIdleSystemSleepDisabled)
                              reason:@"ergo-metal TP=2 realtime Metal4 inference"];

        pthread_mutex_init(&ctx->queue_lock, nullptr);
        ctx->ka_started = false;
        ctx->ka_stop.store(false, std::memory_order_relaxed);
        ctx->ka_armed.store(false, std::memory_order_relaxed);
        ctx->last_submit_ns.store(monotonic_ns(), std::memory_order_relaxed);
        ctx->ka_alloc = [dev newCommandAllocator];
        ctx->ka_cb = [dev newCommandBuffer];
        ctx->ka_event = [dev newSharedEvent];
        ctx->ka_pso = nil;
        ctx->ka_at = nil;
        ctx->ka_buf = nil;
        ctx->ka_counter = 0;
        {
            NSString* ka_src = @"#include <metal_stdlib>\nusing namespace metal;\nkernel void mm_ka_noop(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) { if (tid == 0) out[0] += 1u; }\n";
            NSError* ka_err = nil;
            id<MTLLibrary> ka_lib = [dev newLibraryWithSource:ka_src options:nil error:&ka_err];
            id<MTLFunction> ka_fn = ka_lib ? [ka_lib newFunctionWithName:@"mm_ka_noop"] : nil;
            if (ka_fn) {
                ctx->ka_pso = [dev newComputePipelineStateWithFunction:ka_fn error:&ka_err];
            }
            MTL4ArgumentTableDescriptor* katd = [[MTL4ArgumentTableDescriptor alloc] init];
            katd.maxBufferBindCount = 1;
            katd.maxTextureBindCount = 0;
            katd.maxSamplerStateBindCount = 0;
            katd.initializeBindings = YES;
            ctx->ka_at = [dev newArgumentTableWithDescriptor:katd error:&ka_err];
            ctx->ka_buf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
            if (ctx->ka_at && ctx->ka_buf) {
                [ctx->residency addAllocation:ctx->ka_buf];
                ctx->residency_dirty = true;
                [ctx->ka_at setAddress:ctx->ka_buf.gpuAddress atIndex:0];
            }
        }
        if (ctx->ka_alloc && ctx->ka_cb && ctx->ka_event && ctx->ka_pso && ctx->ka_at && ctx->ka_buf) {
            if (pthread_create(&ctx->ka_thread, nullptr, residency_keepalive_main, ctx) == 0) {
                ctx->ka_started = true;
            }
        }

        ctx->const_buf = mm_buf_alloc(ctx, CONST_RING_SIZE);
        if (!ctx->const_buf) {
            mm_destroy(ctx);
            return nullptr;
        }
        mm_residency_commit(ctx);
        return ctx;
    }
}

void mm_residency_release(MMContext* ctx) {
    if (!ctx) return;
    if (ctx->ka_started) {
        ctx->ka_stop.store(true, std::memory_order_release);
        pthread_join(ctx->ka_thread, nullptr);
        ctx->ka_started = false;
    }
    @autoreleasepool {
        pthread_mutex_lock(&ctx->queue_lock);
        if (ctx->ka_event && ctx->ka_counter > 0 && ctx->ka_event.signaledValue < ctx->ka_counter) {
            [ctx->ka_event waitUntilSignaledValue:ctx->ka_counter timeoutMS:5000];
        }
        if (ctx->event && ctx->event_counter > 0 && ctx->event.signaledValue < ctx->event_counter) {
            [ctx->event waitUntilSignaledValue:ctx->event_counter timeoutMS:10000];
        }
        ctx->ka_cb = nil;
        ctx->ka_alloc = nil;
        ctx->ka_event = nil;
        ctx->ka_pso = nil;
        ctx->ka_at = nil;
        ctx->ka_buf = nil;
        ctx->encoder = nil;
        ctx->cmdbuf = nil;
        for (int i = 0; i < CMD_RING; i++) {
            ctx->cmdbufs[i] = nil;
            ctx->allocators[i] = nil;
        }
        for (int b = 0; b < NUM_BANKS; ++b) {
            if (ctx->queues[b] && ctx->residency) {
                [ctx->queues[b] removeResidencySet:ctx->residency];
            }
            if (ctx->queues[b] && ctx->bank_res[b]) {
                [ctx->queues[b] removeResidencySet:ctx->bank_res[b]];
            }
            if (ctx->bank_res[b]) {
                [ctx->bank_res[b] removeAllAllocations];
                [ctx->bank_res[b] commit];
                [ctx->bank_res[b] endResidency];
                ctx->bank_dirty[b] = false;
                ctx->bank_res[b] = nil;
            }
            ctx->queues[b] = nil;
        }
        ctx->queue = nil;
        if (ctx->residency) {
            [ctx->residency removeAllAllocations];
            [ctx->residency commit];
            [ctx->residency endResidency];
            ctx->residency_dirty = false;
            ctx->residency = nil;
        }
        ctx->ka_armed.store(false, std::memory_order_release);
        if (ctx->latency_activity) {
            [[NSProcessInfo processInfo] endActivity:ctx->latency_activity];
            ctx->latency_activity = nil;
        }
        pthread_mutex_unlock(&ctx->queue_lock);
    }
}

void mm_destroy(MMContext* ctx) {
    if (!ctx) return;
    @autoreleasepool {
        mm_residency_release(ctx);
        if (ctx->const_buf) {
            ctx->const_buf->buf = nil;
            delete ctx->const_buf;
            ctx->const_buf = nullptr;
        }
        if (ctx->latency_activity) {
            [[NSProcessInfo processInfo] endActivity:ctx->latency_activity];
            ctx->latency_activity = nil;
        }
        ctx->queue = nil;
        ctx->residency = nil;
        ctx->listener = nil;
        ctx->event = nil;
        ctx->cpu_event = nil;
        ctx->library = nil;
        ctx->device = nil;
        pthread_mutex_destroy(&ctx->queue_lock);
        delete ctx;
    }
}

void mm_get_device_info(MMContext* ctx, MMDeviceInfo* out_info) {
    if (!ctx || !out_info) return;
    @autoreleasepool {
        memset(out_info, 0, sizeof(*out_info));
        const char* name = ctx->device.name.UTF8String;
        if (name) {
            strncpy(out_info->device_name, name, sizeof(out_info->device_name) - 1);
        }
        out_info->memory_size = [[NSProcessInfo processInfo] physicalMemory];
        out_info->max_recommended_working_set_size = ctx->device.recommendedMaxWorkingSetSize;
        out_info->max_buffer_length = ctx->device.maxBufferLength;
        out_info->supports_metal4 = 1;
    }
}

MMBuffer* mm_buf_alloc(MMContext* ctx, size_t size) {
    if (!ctx || size == 0) return nullptr;
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b) {
            fprintf(stderr, "[metal] newBufferWithLength(%zu) failed\n", size);
            return nullptr;
        }
        pthread_mutex_lock(&ctx->queue_lock);
        if (ctx->residency) {
            [ctx->residency addAllocation:b];
            ctx->residency_dirty = true;
        }
        pthread_mutex_unlock(&ctx->queue_lock);

        MMBuffer* out = new MMBuffer();
        out->buf = b;
        out->slab_res = nil;
        out->last_cmd_id = 0;
        out->contents = b.contents;
        out->gpu_addr = b.gpuAddress;
        out->size = size;
        return out;
    }
}

MMBuffer* mm_buf_alloc_bank(MMContext* ctx, size_t size, int bank) {
    if (!ctx || size == 0) return nullptr;
    if (bank < 0 || bank >= NUM_BANKS) return mm_buf_alloc(ctx, size);
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b) {
            fprintf(stderr, "[metal] newBufferWithLength(bank %d, %zu) failed\n", bank, size);
            return nullptr;
        }
        pthread_mutex_lock(&ctx->queue_lock);
        [ctx->bank_res[bank] addAllocation:b];
        ctx->bank_dirty[bank] = true;
        pthread_mutex_unlock(&ctx->queue_lock);

        MMBuffer* out = new MMBuffer();
        out->buf = b;
        out->slab_res = nil;
        out->last_cmd_id = 0;
        out->contents = b.contents;
        out->gpu_addr = b.gpuAddress;
        out->size = size;
        return out;
    }
}

void mm_buf_attach_bank(MMContext* ctx, MMBuffer* buf, int bank) {
    if (!ctx || !buf || !buf->buf || bank < 0 || bank >= NUM_BANKS) return;
    @autoreleasepool {
        pthread_mutex_lock(&ctx->queue_lock);
        [ctx->bank_res[bank] addAllocation:buf->buf];
        ctx->bank_dirty[bank] = true;
        pthread_mutex_unlock(&ctx->queue_lock);
    }
}

void mm_cmd_set_bank(MMContext* ctx, int bank) {
    if (!ctx || bank < 0 || bank >= NUM_BANKS) return;
    ctx->active_bank = bank;
    ctx->queue = ctx->queues[bank];
}

MMBuffer* mm_buf_alloc_slab(MMContext* ctx, size_t size) {
    if (!ctx || size == 0) return nullptr;
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b) {
            fprintf(stderr, "[metal] newBufferWithLength(slab %zu) failed\n", size);
            return nullptr;
        }
        NSError* err = nil;
        MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
        rdesc.label = @"ergo-weight-slab";
        rdesc.initialCapacity = 2;
        id<MTLResidencySet> sres = [ctx->device newResidencySetWithDescriptor:rdesc error:&err];
        if (!sres) {
            fprintf(stderr, "[metal] newResidencySetWithDescriptor(slab) failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }
        [sres addAllocation:b];
        [sres commit];
        [sres requestResidency];

        MMBuffer* out = new MMBuffer();
        out->buf = b;
        out->slab_res = sres;
        out->last_cmd_id = 0;
        out->contents = b.contents;
        out->gpu_addr = b.gpuAddress;
        out->size = size;
        return out;
    }
}

void mm_cmd_use_buf(MMContext* ctx, MMBuffer* buf) {
    if (!ctx || !ctx->cmdbuf || !buf || !buf->slab_res) return;
    if (buf->last_cmd_id == ctx->cmd_id) return;
    [ctx->cmdbuf useResidencySet:buf->slab_res];
    buf->last_cmd_id = ctx->cmd_id;
}

MMBuffer* mm_buf_wrap_nocopy(MMContext* ctx, void* aligned_ptr, size_t size) {
    if (!ctx || !aligned_ptr || size == 0) return nullptr;
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->device newBufferWithBytesNoCopy:aligned_ptr
                                                         length:size
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
        if (!b) {
            fprintf(stderr, "[metal] newBufferWithBytesNoCopy(%p, %zu) failed\n", aligned_ptr, size);
            return nullptr;
        }
        pthread_mutex_lock(&ctx->queue_lock);
        if (ctx->residency) {
            [ctx->residency addAllocation:b];
            ctx->residency_dirty = true;
        }
        pthread_mutex_unlock(&ctx->queue_lock);

        MMBuffer* out = new MMBuffer();
        out->buf = b;
        out->slab_res = nil;
        out->last_cmd_id = 0;
        out->contents = b.contents;
        out->gpu_addr = b.gpuAddress;
        out->size = size;
        return out;
    }
}

void mm_buf_free(MMContext* ctx, MMBuffer* buf) {
    if (!buf) return;
    @autoreleasepool {
        if (buf->slab_res) {
            [buf->slab_res removeAllAllocations];
            [buf->slab_res commit];
            [buf->slab_res endResidency];
            buf->slab_res = nil;
        } else if (ctx && buf->buf) {
            pthread_mutex_lock(&ctx->queue_lock);
            if (ctx->residency) {
                [ctx->residency removeAllocation:buf->buf];
                ctx->residency_dirty = true;
            }
            for (int b = 0; b < NUM_BANKS; ++b) {
                if (ctx->bank_res[b]) {
                    [ctx->bank_res[b] removeAllocation:buf->buf];
                    ctx->bank_dirty[b] = true;
                }
            }
            pthread_mutex_unlock(&ctx->queue_lock);
        }
        buf->buf = nil;
        delete buf;
    }
}

void* mm_buf_contents(const MMBuffer* buf) {
    return buf ? buf->contents : nullptr;
}

uint64_t mm_buf_gpu_addr(const MMBuffer* buf) {
    return buf ? buf->gpu_addr : 0;
}

size_t mm_buf_size(const MMBuffer* buf) {
    return buf ? buf->size : 0;
}

int mm_residency_commit(MMContext* ctx) {
    if (!ctx) return -1;
    @autoreleasepool {
        pthread_mutex_lock(&ctx->queue_lock);
        if (ctx->residency_dirty && ctx->residency) {
            [ctx->residency commit];
            [ctx->residency requestResidency];
            ctx->residency_dirty = false;
            ctx->ka_armed.store(true, std::memory_order_release);
            ctx->last_submit_ns.store(monotonic_ns(), std::memory_order_release);
        }
        for (int b = 0; b < NUM_BANKS; ++b) {
            if (ctx->bank_dirty[b] && ctx->bank_res[b]) {
                [ctx->bank_res[b] commit];
                [ctx->bank_res[b] requestResidency];
                ctx->bank_dirty[b] = false;
            }
        }
        pthread_mutex_unlock(&ctx->queue_lock);
        return 0;
    }
}

MMPipeline* mm_pipeline_create(MMContext* ctx, const char* fn_name) {
    if (!ctx || !ctx->library || !fn_name) return nullptr;
    @autoreleasepool {
        id<MTLFunction> fn = [ctx->library newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
        if (!fn) {
            fprintf(stderr, "[metal] Function '%s' not found in metallib\n", fn_name);
            return nullptr;
        }
        NSError* err = nil;
        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        id<MTLComputePipelineState> pso = [ctx->device newComputePipelineStateWithDescriptor:desc
                                                                                     options:MTLPipelineOptionNone
                                                                                  reflection:nil
                                                                                       error:&err];
        if (!pso) {
            fprintf(stderr, "[metal] Pipeline '%s' build failed: %s\n",
                    fn_name, err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }
        MMPipeline* out = new MMPipeline();
        out->pso = pso;
        out->max_threads = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
        out->simd_width = (uint32_t)pso.threadExecutionWidth;
        return out;
    }
}

void mm_pipeline_destroy(MMPipeline* pipe) {
    if (!pipe) return;
    @autoreleasepool {
        pipe->pso = nil;
        delete pipe;
    }
}

uint32_t mm_pipeline_max_threads(const MMPipeline* pipe) {
    return pipe ? pipe->max_threads : 0;
}

uint32_t mm_pipeline_simd_width(const MMPipeline* pipe) {
    return pipe ? pipe->simd_width : 0;
}

MMArgTable* mm_argtable_create(MMContext* ctx, uint32_t max_buffers) {
    if (!ctx) return nullptr;
    @autoreleasepool {
        MTL4ArgumentTableDescriptor* desc = [[MTL4ArgumentTableDescriptor alloc] init];
        desc.maxBufferBindCount = max_buffers;
        desc.maxTextureBindCount = 0;
        desc.maxSamplerStateBindCount = 0;
        desc.initializeBindings = YES;
        NSError* err = nil;
        id<MTL4ArgumentTable> at = [ctx->device newArgumentTableWithDescriptor:desc error:&err];
        if (!at) {
            fprintf(stderr, "[metal] newArgumentTableWithDescriptor failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return nullptr;
        }
        MMArgTable* out = new MMArgTable();
        out->table = at;
        return out;
    }
}

void mm_argtable_destroy(MMArgTable* at) {
    if (!at) return;
    @autoreleasepool {
        at->table = nil;
        delete at;
    }
}

void mm_argtable_set_addr(MMArgTable* at, uint32_t index, uint64_t gpu_addr) {
    if (!at || !at->table) return;
    [at->table setAddress:gpu_addr atIndex:index];
}

uint64_t mm_push_constants(MMContext* ctx, const void* data, size_t size) {
    if (!ctx || !ctx->const_buf || !data || size == 0) return 0;
    size_t aligned = (size + 255u) & ~((size_t)255u);
    size_t slot_base = (size_t)ctx->ring_idx * CONST_SLOT_SIZE;
    size_t slot_end  = slot_base + CONST_SLOT_SIZE;
    if (ctx->const_offset + aligned > slot_end) {
        fprintf(stderr, "[metal] FATAL: const ring slot %d overflow (%zu + %zu > %zu)\n",
                ctx->ring_idx, ctx->const_offset, aligned, slot_end);
        abort();
    }
    uint8_t* dst = (uint8_t*)ctx->const_buf->contents + ctx->const_offset;
    memcpy(dst, data, size);
    uint64_t addr = ctx->const_buf->gpu_addr + ctx->const_offset;
    ctx->const_offset += aligned;
    return addr;
}

int mm_cmd_begin(MMContext* ctx) {
    if (!ctx) return -1;
    @autoreleasepool {
        if (ctx->residency_dirty || ctx->bank_dirty[ctx->active_bank]) {
            mm_residency_commit(ctx);
        }
        ctx->ring_idx = (ctx->ring_idx + 1) % CMD_RING;
        ctx->cmd_id++;
        id<MTL4CommandAllocator> alloc = ctx->allocators[ctx->ring_idx];
        ctx->cmdbuf = ctx->cmdbufs[ctx->ring_idx];
        [alloc reset];
        [ctx->cmdbuf beginCommandBufferWithAllocator:alloc];
        ctx->const_offset = (size_t)ctx->ring_idx * CONST_SLOT_SIZE;
        return 0;
    }
}

int mm_enc_begin(MMContext* ctx) {
    if (!ctx) return -1;
    ctx->encoder = [ctx->cmdbuf computeCommandEncoder];
    return ctx->encoder ? 0 : -1;
}

void mm_enc_set_pipeline(MMContext* ctx, MMPipeline* pipe) {
    if (!ctx || !ctx->encoder || !pipe) return;
    [ctx->encoder setComputePipelineState:pipe->pso];
}

void mm_enc_set_argtable(MMContext* ctx, MMArgTable* at) {
    if (!ctx || !ctx->encoder || !at) return;
    [ctx->encoder setArgumentTable:at->table];
}

void mm_enc_set_tg_mem(MMContext* ctx, size_t bytes, uint32_t index) {
    if (!ctx || !ctx->encoder) return;
    [ctx->encoder setThreadgroupMemoryLength:bytes atIndex:index];
}

void mm_enc_barrier(MMContext* ctx) {
    if (!ctx || !ctx->encoder) return;
    [ctx->encoder barrierAfterEncoderStages:MTLStageDispatch
                        beforeEncoderStages:MTLStageDispatch
                          visibilityOptions:MTL4VisibilityOptionDevice];
}

void mm_enc_dispatch_tg(MMContext* ctx, uint32_t gx, uint32_t gy, uint32_t gz,
                        uint32_t tx, uint32_t ty, uint32_t tz) {
    if (!ctx || !ctx->encoder) return;
    [ctx->encoder dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                 threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

void mm_enc_dispatch_tg_indirect(MMContext* ctx, uint64_t indirect_gpu_addr,
                                 uint32_t tx, uint32_t ty, uint32_t tz) {
    if (!ctx || !ctx->encoder || indirect_gpu_addr == 0) return;
    [ctx->encoder dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirect_gpu_addr
                                   threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

void mm_enc_dispatch_threads(MMContext* ctx, uint32_t gx, uint32_t gy, uint32_t gz,
                             uint32_t tx, uint32_t ty, uint32_t tz) {
    if (!ctx || !ctx->encoder) return;
    [ctx->encoder dispatchThreads:MTLSizeMake(gx, gy, gz)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

void mm_enc_copy_buf(MMContext* ctx, MMBuffer* src, size_t src_off,
                     MMBuffer* dst, size_t dst_off, size_t size) {
    if (!ctx || !ctx->encoder || !src || !dst) return;
    [ctx->encoder copyFromBuffer:src->buf
                    sourceOffset:src_off
                        toBuffer:dst->buf
               destinationOffset:dst_off
                            size:size];
}

void mm_enc_end(MMContext* ctx) {
    if (!ctx || !ctx->encoder) return;
    [ctx->encoder endEncoding];
    ctx->encoder = nil;
}

uint64_t mm_cmd_submit_async(MMContext* ctx) {
    if (!ctx) return 0;
    @autoreleasepool {
        [ctx->cmdbuf endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = { ctx->cmdbuf };
        int slot = ctx->ring_idx;
        dispatch_semaphore_t sem = ctx->slot_sems[slot];
        MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            if (fb.error != nil) {
                fprintf(stderr, "[metal] Async commit error: %s\n", fb.error.localizedDescription.UTF8String);
            }
            dispatch_semaphore_signal(sem);
        }];
        pthread_mutex_lock(&ctx->queue_lock);
        [ctx->queue commit:cbs count:1 options:opts];
        ctx->last_submit_ns.store(monotonic_ns(), std::memory_order_release);
        pthread_mutex_unlock(&ctx->queue_lock);
        return (uint64_t)(slot + 1);
    }
}

int mm_cmd_wait_ticket(MMContext* ctx, uint64_t ticket) {
    if (!ctx || ticket == 0) return -1;
    int slot = (int)(ticket - 1);
    if (slot < 0 || slot >= CMD_RING) return -1;
    if (dispatch_semaphore_wait(ctx->slot_sems[slot], dispatch_time(DISPATCH_TIME_NOW, 60LL * NSEC_PER_SEC)) != 0) {
        fprintf(stderr, "[metal] FATAL: GPU feedback wait timeout (60s) on slot=%d\n", slot);
        return -1;
    }
    return 0;
}

void mm_set_qos_interactive(void) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    setpriority(PRIO_DARWIN_PROCESS, 0, 0);
}

static uint64_t spin_wait_ns(void) {
    static int64_t cached = -1;
    if (cached < 0) {
        const char* env = getenv("ERGO_SPIN_WAIT_MS");
        int ms = env ? atoi(env) : 5;
        if (ms < 0) ms = 0;
        if (ms > 100) ms = 100;
        cached = (int64_t)ms * 1000000LL;
    }
    return (uint64_t)cached;
}

uint64_t mm_alloc_gpu_ticket(MMContext* ctx) {
    return ctx ? (++ctx->event_counter) : 0;
}

uint64_t mm_alloc_cpu_ticket(MMContext* ctx) {
    return ctx ? (++ctx->cpu_event_counter) : 0;
}

void mm_cmd_submit_pipelined_ex(MMContext* ctx, uint64_t wait_gpu_val, uint64_t wait_cpu_val, uint64_t signal_gpu_val) {
    if (!ctx) return;
    [ctx->cmdbuf endCommandBuffer];
    id<MTL4CommandBuffer> cbs[1] = { ctx->cmdbuf };
    pthread_mutex_lock(&ctx->queue_lock);
    if (wait_gpu_val > 0) {
        [ctx->queue waitForEvent:ctx->event value:wait_gpu_val];
    }
    if (wait_cpu_val > 0) {
        [ctx->queue waitForEvent:ctx->cpu_event value:wait_cpu_val];
    }
    [ctx->queue commit:cbs count:1];
    if (signal_gpu_val > 0) {
        [ctx->queue signalEvent:ctx->event value:signal_gpu_val];
    }
    ctx->last_submit_ns.store(monotonic_ns(), std::memory_order_release);
    pthread_mutex_unlock(&ctx->queue_lock);
}

void mm_cmd_submit_pipelined(MMContext* ctx, uint64_t wait_cpu_val, uint64_t signal_gpu_val) {
    mm_cmd_submit_pipelined_ex(ctx, 0, wait_cpu_val, signal_gpu_val);
}

int mm_wait_gpu_event(MMContext* ctx, uint64_t target) {
    if (!ctx || target == 0) return 0;
    const uint64_t spin_budget = spin_wait_ns();
    uint64_t spin_start = spin_budget ? monotonic_ns() : 0ULL;
    while (ctx->event.signaledValue < target) {
        if (spin_budget == 0ULL || (monotonic_ns() - spin_start) > spin_budget) {
            if (![ctx->event waitUntilSignaledValue:target timeoutMS:60000]) {
                fprintf(stderr, "[metal] FATAL: MTLSharedEvent wait timeout (60s) target=%llu cur=%llu\n",
                        (unsigned long long)target, (unsigned long long)ctx->event.signaledValue);
                return -1;
            }
            break;
        }
        #if defined(__aarch64__)
        asm volatile("yield" ::: "memory");
        #endif
    }
    return 0;
}

void mm_signal_cpu_event(MMContext* ctx, uint64_t val) {
    if (!ctx || val == 0) return;
    ctx->cpu_event.signaledValue = val;
}

int mm_cmd_submit_and_wait(MMContext* ctx, MMCommitTiming* timing) {
    if (!ctx) return -1;
    if (!timing) {
        [ctx->cmdbuf endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = { ctx->cmdbuf };
        pthread_mutex_lock(&ctx->queue_lock);
        uint64_t target = ++ctx->event_counter;
        [ctx->queue commit:cbs count:1];
        [ctx->queue signalEvent:ctx->event value:target];
        ctx->last_submit_ns.store(monotonic_ns(), std::memory_order_release);
        pthread_mutex_unlock(&ctx->queue_lock);
        return mm_wait_gpu_event(ctx, target);
    }
    @autoreleasepool {
        uint64_t t0 = monotonic_ns();
        [ctx->cmdbuf endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = { ctx->cmdbuf };

        __block uint64_t gpu_start = 0;
        __block uint64_t gpu_end = 0;
        __block int commit_status = 0;

        dispatch_semaphore_t sem = ctx->slot_sems[ctx->ring_idx];
        MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            if (fb.error != nil) {
                fprintf(stderr, "[metal] Commit error: %s\n", fb.error.localizedDescription.UTF8String);
                commit_status = -1;
            }
            if (timing) {
                gpu_start = (uint64_t)(fb.GPUStartTime * 1e9);
                gpu_end = (uint64_t)(fb.GPUEndTime * 1e9);
            }
            dispatch_semaphore_signal(sem);
        }];
        pthread_mutex_lock(&ctx->queue_lock);
        [ctx->queue commit:cbs count:1 options:opts];
        ctx->last_submit_ns.store(monotonic_ns(), std::memory_order_release);
        pthread_mutex_unlock(&ctx->queue_lock);
        uint64_t t_after_sub = monotonic_ns();
        if (dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 60LL * NSEC_PER_SEC)) != 0) {
            fprintf(stderr, "[metal] FATAL: Commit feedback wait timeout (60s)\n");
            return -1;
        }
        if (timing) {
            timing->gpu_start_ns = gpu_start;
            timing->gpu_end_ns = gpu_end;
            timing->submit_ns = t_after_sub - t0;
            timing->wall_ns = monotonic_ns() - t0;
            timing->status = commit_status;
        }
        return commit_status;
    }
}

} // extern "C"
