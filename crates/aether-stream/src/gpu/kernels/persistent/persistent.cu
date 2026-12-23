// K5.1 persistent loader with warp specialization.
//
// One CTA, three working warps:
//   warp 0 FETCH     — claim host ring slots into a shared fetch→xform queue,
//                      up to one entry per lane at a time
//   warp 1 TRANSFORM — pop fetch queue, light touch / classify, push compute q
//   warp 2 COMPUTE   — pop compute queue, account completion
//
// The control block and ring live in mapped pinned host memory, so the host
// posts with plain stores and never issues a CUDA call against a stream the
// kernel occupies. Host → device words (`tail`, `stop`, ring entries) are
// read at system scope with acquire/relaxed loads; device → host words
// (`head`, `completed`) are published with system-scope release stores. Each
// of those is a trip over the bus, which is why FETCH spends one on `tail`
// and one on `head` per group of entries, not per entry.
//
// Exit: COMPUTE is the only thread that knows how much work is finished, so
// it alone decides. Once `stop` is observed, the `tail` read after it is the
// final post count; when `completed` reaches it every posted item has been
// fetched and computed, both local queues are empty, and the kernel exits.
//
// Payload bodies are still placeholders (count work) — RDMA/gather fill
// lands on the same queues. TODO(HARDWARE): prove under MPS + RDMA producers.

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#error "persistent needs sm_70 for __nanosleep and .sys-scoped ld/st; see NVRTC_ARCH_FLOOR"
#endif

// Mirrors `PersistentWork` in persistent/mod.rs.
struct PersistentWork {
    unsigned int kind;
    unsigned long long payload;
    unsigned int len;
};
static_assert(sizeof(PersistentWork) == 24, "host layout");
static_assert(__builtin_offsetof(PersistentWork, payload) == 8, "host layout");
static_assert(__builtin_offsetof(PersistentWork, len) == 16, "host layout");

// Mirrors `PersistentControl` in persistent/mod.rs.
struct PersistentControl {
    unsigned int tail;               // host → device: items posted
    unsigned int stop;               // host → device: nonzero once posting ends
    unsigned int head;               // device → host: items claimed
    unsigned int pad;
    unsigned long long completed;    // device → host: items finished
};
static_assert(sizeof(PersistentControl) == 24, "host layout");
static_assert(__builtin_offsetof(PersistentControl, head) == 8, "host layout");
static_assert(__builtin_offsetof(PersistentControl, completed) == 16, "host layout");

#define LOCAL_CAP 64u                // power of two

#ifndef AETHER_HOST_EXEC
__device__ __forceinline__ unsigned int ld_acquire_sys_u32(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.acquire.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ unsigned int ld_relaxed_sys_u32(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.relaxed.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ unsigned long long ld_relaxed_sys_u64(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_sys_u32(unsigned int* p, unsigned int v) {
    asm volatile("st.release.sys.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_release_sys_u64(unsigned long long* p, unsigned long long v) {
    asm volatile("st.release.sys.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
#endif  // AETHER_HOST_EXEC

extern "C" __global__ void persistent_work_drain(
    PersistentControl* ctl,
    const PersistentWork* ring,
    int capacity
) {
    __shared__ PersistentWork fetch_q[LOCAL_CAP];
    __shared__ PersistentWork compute_q[LOCAL_CAP];
    __shared__ volatile unsigned int fq_head, fq_tail, cq_head, cq_tail, done_flag;

    if (threadIdx.x == 0) {
        fq_head = fq_tail = cq_head = cq_tail = done_flag = 0;
    }
    __syncthreads();

    if (capacity <= 0 || blockIdx.x != 0) return;
    const int warp = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const unsigned int gmask = (unsigned int)(capacity - 1);
    const unsigned int lmask = LOCAL_CAP - 1;

    if (warp == 0) {
        const unsigned int full = 0xffffffffu;
        unsigned int claimed = 0;
        while (true) {
            // Lane 0 sizes the group; the whole warp then moves it.
            bool stop = false;
            unsigned int at = 0;
            unsigned int n = 0;
            if (lane == 0) {
                stop = done_flag != 0;
                at = fq_tail;
                const unsigned int room = LOCAL_CAP - (at - fq_head);
                // Order the slot writes after observing them freed.
                __threadfence_block();
                if (!stop && room != 0) {
                    // Acquire: the entry loads below see what the host wrote
                    // before publishing this tail.
                    n = ld_acquire_sys_u32(&ctl->tail) - claimed;
                    if (n > room) n = room;
                    if (n > 32) n = 32;
                }
            }
            if (__any_sync(full, stop)) break;
            // The barrier carries lane 0's acquire, and the room it saw
            // freed, to every lane.
            __syncwarp();
            n = __shfl_sync(full, n, 0);
            at = __shfl_sync(full, at, 0);
            if (n == 0) {
                __nanosleep(500);
                continue;
            }
            if ((unsigned int)lane < n) {
                const PersistentWork* src = ring + ((claimed + lane) & gmask);
                PersistentWork work;
                work.kind = ld_relaxed_sys_u32(&src->kind);
                work.payload = ld_relaxed_sys_u64(&src->payload);
                work.len = ld_relaxed_sys_u32(&src->len);
                fetch_q[(at + lane) & lmask] = work;
            }
            __syncwarp();
            claimed += n;
            if (lane == 0) {
                // Release: the host may reuse the slots only after the copy.
                st_release_sys_u32(&ctl->head, claimed);
                __threadfence_block();
                fq_tail = at + n;
            }
        }
    } else if (warp == 1 && lane == 0) {
        while (!done_flag) {
            const unsigned int fqh = fq_head;
            const unsigned int fqt = fq_tail;
            const unsigned int cqh = cq_head;
            const unsigned int cqt = cq_tail;
            if (fqh == fqt || cqt - cqh >= LOCAL_CAP) {
                __nanosleep(100);
                continue;
            }
            // Order the entry read after observing its published index.
            __threadfence_block();
            const PersistentWork work = fetch_q[fqh & lmask];
            __threadfence_block();
            fq_head = fqh + 1;
            // Classify hook: the transform stage rewrites `work` here.
            compute_q[cqt & lmask] = work;
            __threadfence_block();
            cq_tail = cqt + 1;
        }
    } else if (warp == 2 && lane == 0) {
        unsigned long long completed = 0;
        while (true) {
            const unsigned int cqh = cq_head;
            const unsigned int cqt = cq_tail;
            if (cqh != cqt) {
                __threadfence_block();
                const PersistentWork work = compute_q[cqh & lmask];
                __threadfence_block();
                cq_head = cqh + 1;
                (void)work;
                completed += 1;
                st_release_sys_u64(&ctl->completed, completed);
                continue;
            }
            if (ld_acquire_sys_u32(&ctl->stop) != 0) {
                // Read after `stop`, so this is the final post count.
                const unsigned int posted = ld_acquire_sys_u32(&ctl->tail);
                if ((unsigned int)completed == posted) {
                    done_flag = 1;
                    break;
                }
            }
            __nanosleep(500);
        }
    }
}
