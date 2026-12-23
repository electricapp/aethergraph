// Shared device helpers for aether-stream GPU kernels (KERNELS.md Tier A).
// Included via string concat / paste into NVRTC units that need Philox or
// FeatureTable slot layout constants. Keep this header freestanding — no
// host includes.

#pragma once

// FeatureTable slot: u64 version @ 0, pad, f32 features @
// AETHER_FEATURE_OFFSET, u64 stamp at align_up(AETHER_FEATURE_OFFSET +
// feature_dim * 4, 8). 16 not 8 so the payload base is 16B-aligned under the
// 64B slot stride, which is what licenses the `.v4` loads. Mirrors core's
// FEATURE_SLOT_HEAD_BYTES; drift fails `common_cuh_matches_core_layout`.
#define AETHER_FEATURE_OFFSET 16

// Verdicts on a row; `RowState` in rdma/layout.rs, same test.
#define AETHER_ROW_STABLE 0
#define AETHER_ROW_CONTENDED 1
#define AETHER_ROW_UNWRITTEN 2

__device__ __forceinline__ int feature_tail_offset(int feature_dim) {
    return (AETHER_FEATURE_OFFSET + feature_dim * 4 + 7) & ~7;
}

// core's `feature_stamp_word`: one 64-bit word's share of a row's stamp.
// Position 0 is the version, position i + 1 the i-th pair of lanes. The shares
// are summed. tests/kernels/stamp_kat.inc holds both sides to the same answers.
__device__ __forceinline__ unsigned long long feature_stamp_word(
    unsigned long long position, unsigned long long word
) {
    unsigned long long x = word ^ (position * 0x9E3779B97F4A7C15ull);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// K5.6: streaming / read-only global loads. `.cs` = cache-streaming
// (evict-first); `.nc` / __ldg = read-only path. Use on once-touched
// payload and neighbor streams so working-set lines stay in L1/L2.
//
// AETHER_HOST_EXEC runs the units on a CPU (scripts/cu_host_shim.hpp), which
// supplies plain loads and stores for every block guarded by it.

#ifndef AETHER_HOST_EXEC
__device__ __forceinline__ unsigned int ld_cs_u32(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ unsigned long long ld_cs_u64(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float ld_cs_f32(const float* p) {
    float v;
    asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float4 ld_cs_v4f32(const float* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_cs_v4u32(const unsigned int* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// Output is written once and consumed by a later kernel: evict-first on the
// way out too, or a compacted batch displaces the next batch's offsets in L2.

__device__ __forceinline__ void st_cs_u32(unsigned int* p, unsigned int v) {
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_cs_v4u32(unsigned int* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void st_cs_v4f32(float* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ void st_cs_f32(float* p, float v) {
    asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
#endif  // AETHER_HOST_EXEC

// Rounds a warp keeps in flight before consuming any. Sized from the
// bandwidth-delay product, not reuse depth — each row is touched once, so
// depth buys in-flight bytes, not hits. ~5 KB/SM BDP on an A10 over 8 resident
// warps is ~640 B/warp; 3 rounds of 32 lanes x 16 B is ~2.4x headroom, at 12
// uint4 registers per lane instead of shared memory.
#define AETHER_GATHER_IN_FLIGHT 3

// Sum of the calling warp's 32 values, on every lane.
__device__ __forceinline__ unsigned long long warp_sum_u64(unsigned long long v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_sync(0xffffffffu, v, lane ^ offset);
    }
    return v;
}

__device__ __forceinline__ unsigned long long stamp_v4(int element, uint4 v) {
    const unsigned long long at = (unsigned long long)(element >> 1) + 1;
    return feature_stamp_word(at, (unsigned long long)v.y << 32 | v.x)
        + feature_stamp_word(at + 1, (unsigned long long)v.w << 32 | v.z);
}

// Copy one row lane-cooperatively from a slot's 16B-aligned payload to `dst`,
// returning on every lane what the payload adds to the row's stamp. Whether the
// row was worth copying is only known afterwards, so a caller that finds the
// stamp wrong leaves `dst` undefined.
__device__ __forceinline__ unsigned long long warp_copy_and_sum(
    const unsigned int* src, unsigned int* dst, int feature_dim
) {
    const int lane = threadIdx.x & 31;
    unsigned long long sum = 0;
    int copied = 0;

    // Vector body, 128 elements per round. Needs a 16B-aligned destination
    // row, which holds when feature_dim is a multiple of 4.
    if ((feature_dim & 3) == 0) {
        const int per_round = 128;
        const int rounds = feature_dim / per_round;
        const int lane_off = lane * 4;
        int r = 0;
        for (; r + AETHER_GATHER_IN_FLIGHT <= rounds; r += AETHER_GATHER_IN_FLIGHT) {
            uint4 v[AETHER_GATHER_IN_FLIGHT];
#pragma unroll
            for (int k = 0; k < AETHER_GATHER_IN_FLIGHT; ++k) {
                v[k] = ld_cs_v4u32(src + (r + k) * per_round + lane_off);
            }
#pragma unroll
            for (int k = 0; k < AETHER_GATHER_IN_FLIGHT; ++k) {
                const int at = (r + k) * per_round + lane_off;
                st_cs_v4u32(dst + at, v[k]);
                sum += stamp_v4(at, v[k]);
            }
        }
        for (; r < rounds; ++r) {
            const int at = r * per_round + lane_off;
            const uint4 v = ld_cs_v4u32(src + at);
            st_cs_v4u32(dst + at, v);
            sum += stamp_v4(at, v);
        }
        copied = rounds * per_round;
    }

    // The remainder, and the whole row when feature_dim % 4 != 0, a pair of
    // elements per lane. An odd last element pairs with zero, not with the
    // slot's padding.
    for (int e = copied + lane * 2; e < feature_dim; e += 64) {
        unsigned long long pair = ld_cs_u64((const unsigned long long*)(src + e));
        const bool whole = e + 1 < feature_dim;
        if (!whole) pair &= 0xffffffffull;
        st_cs_u32(dst + e, (unsigned int)pair);
        if (whole) st_cs_u32(dst + e + 1, (unsigned int)(pair >> 32));
        sum += feature_stamp_word((unsigned long long)(e >> 1) + 1, pair);
    }
    return warp_sum_u64(sum);
}

// Elements per scale in the int8 feature codec. Mirrors core's
// BlockScaledI8::BLOCK (drift fails `common_cuh_matches_core_layout`); a
// multiple of the 16 codes a lane pulls per `.v4`, so no load straddles two.
#define AETHER_QUANT_BLOCK 32

// Warp inclusive scan (Hillis–Steele) over the calling warp's 32 lanes.
__device__ __forceinline__ unsigned int warp_inclusive_scan_u32(unsigned int v) {
    const unsigned int mask = 0xffffffffu;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const unsigned int n = __shfl_up_sync(mask, v, offset);
        if (lane >= offset) v += n;
    }
    return v;
}

// Warp exclusive scan: inclusive(v) - v.
__device__ __forceinline__ unsigned int warp_exclusive_scan_u32(unsigned int v) {
    return warp_inclusive_scan_u32(v) - v;
}

// Philox4x32-10 (Random123). Counter (node_lo, node_hi, layer, draw_group)
// matches aethergraph_core::philox4x32_10 for draw_group 0.
__device__ __forceinline__ uint4 aether_philox4x32_10(
    unsigned long long seed, unsigned int layer, unsigned long long node,
    unsigned int draw_group
) {
    unsigned int c0 = (unsigned int)node, c1 = (unsigned int)(node >> 32);
    unsigned int c2 = layer, c3 = draw_group;
    unsigned int k0 = (unsigned int)seed, k1 = (unsigned int)(seed >> 32);
#pragma unroll
    for (int round = 0; round < 10; ++round) {
        unsigned int hi0 = __umulhi(c0, 0xD2511F53U);
        unsigned int lo0 = c0 * 0xD2511F53U;
        unsigned int hi1 = __umulhi(c2, 0xCD9E8D57U);
        unsigned int lo1 = c2 * 0xCD9E8D57U;
        unsigned int next0 = hi1 ^ c1 ^ k0;
        unsigned int next2 = hi0 ^ c3 ^ k1;
        c0 = next0; c1 = lo1; c2 = next2; c3 = lo0;
        if (round != 9) {
            k0 += 0x9E3779B9U;
            k1 += 0xBB67AE85U;
        }
    }
    return make_uint4(c0, c1, c2, c3);
}

__device__ __forceinline__ unsigned int aether_philox_u32(
    unsigned long long seed, unsigned int layer, unsigned long long node,
    unsigned int draw_index
) {
    const uint4 r = aether_philox4x32_10(seed, layer, node, draw_index >> 2);
    switch (draw_index & 3) {
        case 1: return r.y;
        case 2: return r.z;
        case 3: return r.w;
        default: return r.x;
    }
}
