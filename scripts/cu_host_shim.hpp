// Host-side stand-ins for the CUDA builtins the Tier A kernels use, in two
// modes (scripts/cu-syntax-check.sh runs both):
//
//   default           a plain clang++ parses `common.cuh` + a `.cu` unit with
//                     `-fsyntax-only`: declarations and types, nothing runs.
//   AETHER_HOST_EXEC  the unit runs on a CPU. Every GPU thread of a block is
//                     an OS thread, warp operations are barriers that
//                     exchange values, and blocks run one after another.
//
// Running checks what a kernel computes and that it synchronizes at all. It
// says nothing about PTX memory ordering, block concurrency, or speed; ptxas
// judges the inline PTX and a GPU the rest.

#pragma once

#define __device__
#define __global__
#define __host__
#define __restrict__

struct uint4 {
    unsigned int x, y, z, w;
};
struct float4 {
    float x, y, z, w;
};
struct dim3_shim {
    unsigned int x, y, z;
};

static inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) {
    return uint4{x, y, z, w};
}

#ifndef AETHER_HOST_EXEC

// clang has it, NVRTC does not.
#pragma GCC poison __builtin_offsetof

#define __forceinline__ inline
#define __shared__

static dim3_shim threadIdx, blockIdx, blockDim, gridDim;

// `__syncthreads` and friends come from clang's own nvptx builtins; only
// what it does not declare is stubbed below.
static inline void __syncwarp(unsigned int = 0xffffffffu) {}
static inline void __nanosleep(unsigned int) {}
static inline void __threadfence_block() {}
static inline void __threadfence_system() {}

static inline unsigned int __ballot_sync(unsigned int, bool) { return 0; }
static inline bool __any_sync(unsigned int, bool) { return false; }
static inline bool __all_sync(unsigned int, bool) { return false; }
static inline unsigned int __shfl_sync(unsigned int, unsigned int v, int, int = 32) { return v; }
static inline float __shfl_sync(unsigned int, float v, int, int = 32) { return v; }
static inline unsigned int __shfl_up_sync(unsigned int, unsigned int v, unsigned int, int = 32) {
    return v;
}
static inline float __shfl_down_sync(unsigned int, float v, unsigned int, int = 32) { return v; }
static inline unsigned long long __shfl_sync(
    unsigned int, unsigned long long v, int, int = 32
) {
    return v;
}

static inline int __ffsll(long long) { return 0; }
static inline int __popcll(unsigned long long) { return 0; }
static inline int __popc(unsigned int) { return 0; }
static inline unsigned int __umulhi(unsigned int, unsigned int) { return 0; }
static inline float __expf(float v) { return v; }
static inline float __ldg(const float* p) { return *p; }
static inline unsigned int __ldg(const unsigned int* p) { return *p; }
static inline unsigned long long __ldg(const unsigned long long* p) { return *p; }
static inline unsigned int __float_as_uint(float) { return 0; }
static inline float __uint_as_float(unsigned int) { return 0.0f; }

static inline unsigned int __byte_perm(unsigned int, unsigned int, unsigned int) { return 0; }

template <typename T>
static inline T atomicAdd(T* p, T v) {
    T old = *p;
    *p = static_cast<T>(*p + v);
    return old;
}
template <typename T>
static inline T atomicMax(T* p, T v) {
    T old = *p;
    if (v > old) *p = v;
    return old;
}
template <typename T>
static inline T atomicCAS(T* p, T expected, T desired) {
    T old = *p;
    if (old == expected) *p = desired;
    return old;
}
template <typename T>
static inline T atomicExch(T* p, T v) {
    T old = *p;
    *p = v;
    return old;
}

#else  // AETHER_HOST_EXEC

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#define __forceinline__ inline
// One copy per block, and blocks run in turn. A unit with dynamic shared
// memory (`extern __shared__`) redefines this and provides the array.
#define __shared__ static

namespace host_exec {

// A reusable barrier whose members can leave for good, as a GPU thread does
// by returning while the rest of its warp goes on.
class Barrier {
public:
    explicit Barrier(int members) : members_(members) {}
    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        const unsigned long long round = round_;
        ++waiting_;
        if (waiting_ == members_) {
            release();
        } else {
            released_.wait(lock, [&] { return round_ != round; });
        }
    }
    void leave() {
        std::lock_guard<std::mutex> lock(mutex_);
        --members_;
        if (members_ != 0 && waiting_ == members_) release();
    }

private:
    void release() {
        waiting_ = 0;
        ++round_;
        released_.notify_all();
    }
    std::mutex mutex_;
    std::condition_variable released_;
    int members_;
    int waiting_ = 0;
    unsigned long long round_ = 0;
};

struct Warp {
    Barrier barrier{32};
    unsigned long long slot[32] = {};
};

struct Block {
    explicit Block(int threads) : barrier(threads) {
        for (int w = 0; w < threads; w += 32) warps.emplace_back(new Warp);
    }
    Barrier barrier;
    std::vector<std::unique_ptr<Warp>> warps;
};

inline thread_local Block* block;
inline thread_local Warp* warp;
inline thread_local int lane;

// Every lane's value, once all 32 have offered theirs.
template <typename T>
inline void exchange(T v, T (&all)[32]) {
    static_assert(sizeof(T) <= sizeof(unsigned long long), "fits a slot");
    std::memcpy(&warp->slot[lane], &v, sizeof(T));
    warp->barrier.wait();
    for (int l = 0; l < 32; ++l) std::memcpy(&all[l], &warp->slot[l], sizeof(T));
    // No lane may overwrite its slot until every lane has read it.
    warp->barrier.wait();
}

}  // namespace host_exec

inline thread_local dim3_shim threadIdx, blockIdx, blockDim, gridDim;

inline void __syncwarp(unsigned int = 0xffffffffu) { host_exec::warp->barrier.wait(); }
inline void __syncthreads() { host_exec::block->barrier.wait(); }
inline void __nanosleep(unsigned int) { std::this_thread::yield(); }
inline void __threadfence_block() { std::atomic_thread_fence(std::memory_order_seq_cst); }
inline void __threadfence_system() { std::atomic_thread_fence(std::memory_order_seq_cst); }

template <typename T>
inline T __shfl_sync(unsigned int, T v, int from) {
    T all[32];
    host_exec::exchange(v, all);
    return all[from & 31];
}
template <typename T>
inline T __shfl_up_sync(unsigned int, T v, unsigned int by) {
    T all[32];
    host_exec::exchange(v, all);
    const int from = host_exec::lane - (int)by;
    return from >= 0 ? all[from] : v;
}
template <typename T>
inline T __shfl_down_sync(unsigned int, T v, unsigned int by) {
    T all[32];
    host_exec::exchange(v, all);
    const int from = host_exec::lane + (int)by;
    return from < 32 ? all[from] : v;
}
inline unsigned int __ballot_sync(unsigned int, bool v) {
    bool all[32];
    host_exec::exchange(v, all);
    unsigned int mask = 0;
    for (int l = 0; l < 32; ++l) mask |= (unsigned int)all[l] << l;
    return mask;
}
inline bool __any_sync(unsigned int mask, bool v) { return __ballot_sync(mask, v) != 0; }
inline bool __all_sync(unsigned int mask, bool v) { return __ballot_sync(mask, v) == mask; }

inline int __ffsll(long long v) { return __builtin_ffsll(v); }
inline int __popcll(unsigned long long v) { return __builtin_popcountll(v); }
inline unsigned int __umulhi(unsigned int a, unsigned int b) {
    return (unsigned int)(((unsigned long long)a * b) >> 32);
}
inline unsigned int __byte_perm(unsigned int x, unsigned int y, unsigned int selector) {
    const unsigned long long bytes = ((unsigned long long)y << 32) | x;
    unsigned int out = 0;
    for (int b = 0; b < 4; ++b) {
        const unsigned int from = (selector >> (b * 4)) & 7;
        out |= (unsigned int)((bytes >> (from * 8)) & 0xff) << (b * 8);
    }
    return out;
}

template <typename T>
inline T atomicAdd(T* p, T v) {
    return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
}
template <typename T>
inline T atomicMax(T* p, T v) {
    T old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (v > old
           && !__atomic_compare_exchange_n(
               p, &old, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED
           )) {
    }
    return old;
}

// A vector access off a 16-byte boundary traps on the device.
inline void check_aligned16(const void* p) {
    if (reinterpret_cast<unsigned long long>(p) % 16 != 0) __builtin_trap();
}

inline unsigned int ld_cs_u32(const unsigned int* p) { return *p; }
inline unsigned long long ld_cs_u64(const unsigned long long* p) { return *p; }
inline float ld_cs_f32(const float* p) { return *p; }
inline float4 ld_cs_v4f32(const float* p) {
    check_aligned16(p);
    return float4{p[0], p[1], p[2], p[3]};
}
inline uint4 ld_cs_v4u32(const unsigned int* p) {
    check_aligned16(p);
    return uint4{p[0], p[1], p[2], p[3]};
}
inline void st_cs_u32(unsigned int* p, unsigned int v) { *p = v; }
inline void st_cs_f32(float* p, float v) { *p = v; }
inline void st_cs_v4u32(unsigned int* p, uint4 v) {
    check_aligned16(p);
    p[0] = v.x, p[1] = v.y, p[2] = v.z, p[3] = v.w;
}
inline void st_cs_v4f32(float* p, float4 v) {
    check_aligned16(p);
    p[0] = v.x, p[1] = v.y, p[2] = v.z, p[3] = v.w;
}

inline unsigned long long load_acquire_sys_u64(const unsigned long long* p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
inline void fence_acq_rel_sys() { std::atomic_thread_fence(std::memory_order_acq_rel); }
inline unsigned int ld_acquire_sys_u32(const unsigned int* p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
inline unsigned int ld_relaxed_sys_u32(const unsigned int* p) {
    return __atomic_load_n(p, __ATOMIC_RELAXED);
}
inline unsigned long long ld_relaxed_sys_u64(const unsigned long long* p) {
    return __atomic_load_n(p, __ATOMIC_RELAXED);
}
inline void st_release_sys_u32(unsigned int* p, unsigned int v) {
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}
inline void st_release_sys_u64(unsigned long long* p, unsigned long long v) {
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}

// Run `kernel()` as `grid` blocks of `threads` threads.
template <typename Kernel>
inline void launch(unsigned int grid, unsigned int threads, Kernel kernel) {
    for (unsigned int b = 0; b < grid; ++b) {
        host_exec::Block block((int)threads);
        std::vector<std::thread> running;
        for (unsigned int t = 0; t < threads; ++t) {
            running.emplace_back([&, t] {
                host_exec::block = &block;
                host_exec::warp = block.warps[t / 32].get();
                host_exec::lane = (int)(t % 32);
                threadIdx = {t, 0, 0};
                blockIdx = {b, 0, 0};
                blockDim = {threads, 1, 1};
                gridDim = {grid, 1, 1};
                kernel();
                host_exec::warp->barrier.leave();
                block.barrier.leave();
            });
        }
        for (std::thread& t : running) t.join();
    }
}

#endif  // AETHER_HOST_EXEC
