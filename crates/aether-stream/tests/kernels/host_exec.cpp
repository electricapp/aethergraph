// Runs every device kernel on the CPU against a plain sequential version of
// what it should compute. scripts/cu-syntax-check.sh builds and runs this
// with scripts/cu_host_shim.hpp in AETHER_HOST_EXEC mode; see there for what
// a pass does and does not say about the GPU.

#include "common.cuh"

#include "decompress/decompress.cu"
#include "ibgda/ibgda_post.cu"
#include "persistent/persistent.cu"
#include "quant/feature_dequant.cu"
#include "rows/copy_rows.cu"
#include "sampler/sampler.cu"
#include "seqlock/seqlock_reader.cu"
#include "validate/validate_and_compact.cu"

// Dynamic shared memory: the launcher sizes it, so the unit only declares it.
extern "C" {
float sb[12288];
}
#undef __shared__
#define __shared__
#include "tma/tma_wgmma.cu"

#include <algorithm>
#include <cstddef>
#include <cstdio>

// Field offsets of the structs shared with the host and the NIC. They are
// checked here because NVRTC has no `offsetof`.
static_assert(offsetof(Mlx5RdmaReadWqe, remote_address) == 16, "mlx5 WQE layout");
static_assert(offsetof(Mlx5RdmaReadWqe, byte_count) == 32, "mlx5 WQE layout");
static_assert(offsetof(Mlx5RdmaReadWqe, local_address) == 40, "mlx5 WQE layout");
static_assert(offsetof(PersistentWork, payload) == 8, "host layout");
static_assert(offsetof(PersistentWork, len) == 16, "host layout");
static_assert(offsetof(PersistentControl, head) == 8, "host layout");
static_assert(offsetof(PersistentControl, completed) == 16, "host layout");
static_assert(offsetof(ValidateControl, row_state) == 16, "host layout");
static_assert(offsetof(ValidateControl, rejected) == 28, "host layout");

namespace {

using u8 = unsigned char;
using u32 = unsigned int;
using u64 = unsigned long long;

int failures = 0;

#define CHECK(cond, ...)                          \
    do {                                          \
        if (!(cond)) {                            \
            ++failures;                           \
            std::printf("FAIL %s: ", __func__);   \
            std::printf(__VA_ARGS__);             \
            std::printf("\n");                    \
        }                                         \
    } while (0)

u32 mix(u32 x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// Heap memory on the 16-byte boundary device allocations have, with a canary
// behind it: a write past the end is a kernel bug, not a neighbor's problem.
template <typename T>
class Device {
public:
    explicit Device(size_t n) : n_(n), raw_(n * sizeof(T) + 64 + 16) {
        const u64 at = reinterpret_cast<u64>(raw_.data());
        base_ = reinterpret_cast<T*>(raw_.data() + (16 - at % 16) % 16);
        std::memset(end(), 0xA5, 64);
    }
    explicit Device(const std::vector<T>& v) : Device(v.size()) {
        if (!v.empty()) std::memcpy(base_, v.data(), v.size() * sizeof(T));
    }
    ~Device() {
        for (int i = 0; i < 64; ++i) CHECK(end()[i] == 0xA5, "write past the end of a buffer");
    }
    Device(const Device&) = delete;
    operator T*() { return base_; }

private:
    u8* end() { return reinterpret_cast<u8*>(base_ + n_); }
    size_t n_;
    std::vector<u8> raw_;
    T* base_;
};

// ---- sampler ----------------------------------------------------------------

// aethergraph_core::reservoir_sample.
std::vector<u32> reservoir(const u32* list, u64 degree, int fanout, u64 seed, u32 layer, u64 node) {
    if (degree <= (u64)fanout) return std::vector<u32>(list, list + degree);
    std::vector<u32> kept(list, list + fanout);
    for (u64 t = fanout; t < degree; ++t) {
        const u64 slot = aether_philox_u32(seed, layer, node, (u32)t) % (t + 1);
        if (slot < (u64)fanout) kept[slot] = list[t];
    }
    return kept;
}

void philox_known_answer() {
    // Random123's philox4x32-10 vector for an all-zero counter and key.
    const uint4 r = aether_philox4x32_10(0, 0, 0, 0);
    CHECK(
        r.x == 0x6627e8d5u && r.y == 0xe169c58du && r.z == 0xbc57ac4cu && r.w == 0x9b00dbd8u,
        "%08x %08x %08x %08x", r.x, r.y, r.z, r.w
    );
}

void sampler_matches_algorithm_r() {
    const u64 degrees[] = {0, 1, 5, 31, 32, 33, 40, 127, 128, 129, 1000, 5000};
    std::vector<u64> offsets = {0};
    std::vector<u32> neighbors;
    for (u64 degree : degrees) {
        for (u64 i = 0; i < degree; ++i) neighbors.push_back((u32)(i * 7 + offsets.size()));
        offsets.push_back(neighbors.size());
    }
    const u64 nodes = offsets.size() - 1;
    // Every node, one outside the graph, and more rows than warps.
    std::vector<u64> seeds;
    for (u64 n = 0; n <= nodes; ++n) seeds.push_back(n);
    Device<u64> d_offsets(offsets), d_seeds(seeds);
    Device<u32> d_neighbors(neighbors);

    for (int fanout : {1, 2, 3, 10, 15, 31, 32, 40}) {
        for (u64 seed : {u64{0}, u64{7}, u64{0x123456789abcdefull}}) {
            Device<u32> out(seeds.size() * fanout), counts(seeds.size());
            launch(2, 64, [&] {
                warp_sample_neighbors(
                    d_offsets, d_neighbors, nodes, d_seeds, out, counts, (int)seeds.size(), fanout,
                    seed, 3
                );
            });
            for (u64 n = 0; n < seeds.size(); ++n) {
                const u64 degree = n < nodes ? degrees[n] : 0;
                const u32* list = neighbors.data() + (n < nodes ? offsets[n] : 0);
                std::vector<u32> want;
                if (fanout <= 32) {
                    want = reservoir(list, degree, fanout, seed, 3, n);
                } else if (degree != 0) {
                    for (int d = 0; d < fanout; ++d) {
                        want.push_back(list[aether_philox_u32(seed, 3, n, d) % degree]);
                    }
                }
                CHECK(counts[n] == want.size(), "degree %llu fanout %d count", degree, fanout);
                want.resize(fanout, AETHER_SAMPLE_PAD);
                CHECK(
                    std::equal(want.begin(), want.end(), out + n * fanout),
                    "degree %llu fanout %d seed %llu", degree, fanout, seed
                );
            }
        }
    }
}

// ---- decompress -------------------------------------------------------------

void streamvbyte_decodes_every_length() {
    for (int len : {1, 2, 5, 33, 34, 100, 4096, 4097, 4098, 8193, 8194, 150000}) {
        std::vector<u32> values = {41};
        std::vector<u8> control, data;
        for (int i = 0; i + 1 < len; ++i) {
            const u32 delta = mix(i) >> (8 * (mix(i + 1000000) % 4));
            values.push_back(values.back() + ((delta >> 1) ^ (0u - (delta & 1u))));
            const int bytes = delta < 1u << 8 ? 1 : delta < 1u << 16 ? 2 : delta < 1u << 24 ? 3 : 4;
            if (i % 4 == 0) control.push_back(0);
            control.back() |= (bytes - 1) << (i % 4 * 2);
            for (int b = 0; b < bytes; ++b) data.push_back((u8)(delta >> (8 * b)));
        }
        const int deltas = len - 1;
        std::vector<u32> starts;
        u32 at = 0;
        for (int i = 0; i < deltas; ++i) {
            if (i % AETHER_SVB_BLOCK == 0) starts.push_back(at);
            at += ((control[i / 4] >> (i % 4 * 2)) & 3) + 1;
        }
        const int blocks = (int)starts.size();
        Device<u8> d_control(control), d_data(data);
        Device<u32> d_starts(starts), out(len), sums(blocks);
        launch(3, 64, [&] {
            streamvbyte_decode_blocks(
                d_control, d_data, d_starts, out, sums, deltas, blocks, values[0]
            );
        });
        launch(1, 32, [&] { streamvbyte_scan_sums(sums, blocks); });
        launch(3, 64, [&] { streamvbyte_add_bases(out, sums, deltas, blocks); });
        CHECK(std::equal(values.begin(), values.end(), (u32*)out), "len %d", len);
    }
    // More blocks than the 32 one scan wave takes.
    static_assert(150000 / AETHER_SVB_BLOCK > 32, "the longest case scans in several waves");
}

void elias_fano_decodes_at_every_width() {
    for (u32 low_bits : {0u, 1u, 5u, 17u, 33u, 50u}) {
        const int n = 3000;
        std::vector<u64> values, low((n * (u64)low_bits + 63) / 64 + 1), high;
        u64 value = 0;
        for (int i = 0; i < n; ++i) {
            // Runs of equal values, and jumps that leave high words empty.
            if (i % 3 != 0) value += mix(i) % 7 + ((u64)(i % 500 == 1) << low_bits) * 200;
            values.push_back(value);
            for (u32 b = 0; b < low_bits; ++b) {
                const u64 at = (u64)i * low_bits + b;
                low[at / 64] |= (value >> b & 1) << (at % 64);
            }
            const u64 bit = (value >> low_bits) + i;
            if (high.size() <= bit / 64) high.resize(bit / 64 + 1);
            high[bit / 64] |= 1ull << (bit % 64);
        }
        std::vector<u32> rank;
        u32 before = 0;
        for (u64 word : high) {
            rank.push_back(before);
            before += __popcll(word);
        }
        Device<u64> d_low(low), d_high(high), out(n);
        Device<u32> d_rank(rank);
        launch(2, 64, [&] {
            elias_fano_decode_all(d_low, d_high, d_rank, out, (int)high.size(), low_bits);
        });
        CHECK(std::equal(values.begin(), values.end(), (u64*)out), "low_bits %u", low_bits);
    }
}

// ---- feature rows -----------------------------------------------------------

void dequant_scales_every_code() {
    for (int dim : {1, 16, 100, 128, 384, 512, 544, 1040}) {
        const int rows = 5;
        const int per_row = (dim + AETHER_QUANT_BLOCK - 1) / AETHER_QUANT_BLOCK;
        Device<u8> codes(rows * dim);
        Device<float> scales(rows * per_row), out(rows * dim);
        for (int i = 0; i < rows * dim; ++i) codes[i] = (u8)mix(i);
        for (int i = 0; i < rows * per_row; ++i) scales[i] = 0.25f * (float)(i + 1);
        launch(2, 64, [&] { dequant_block_i8_rows(codes, scales, out, dim, rows); });
        for (int i = 0; i < rows * dim; ++i) {
            const float scale = scales[i / dim * per_row + i % dim / AETHER_QUANT_BLOCK];
            const float want = (float)(signed char)codes[i] * scale;
            CHECK(out[i] == want, "dim %d element %d: %g vs %g", dim, i, out[i], want);
        }
    }
}

void row_copies_land_where_told() {
    for (int words : {1, 4, 100, 128, 130, 384}) {
        const std::vector<u32> from = {5, 0, 2, 2, 7}, to = {0, 3, 4, 6, 1};
        Device<u32> src(8 * words), dst(8 * words), src_rows(from), dst_rows(to);
        for (int i = 0; i < 8 * words; ++i) src[i] = mix(i), dst[i] = 1;
        launch(1, 64, [&] { copy_rows(src, src_rows, dst, dst_rows, words, (int)from.size()); });
        std::vector<u32> want(8 * words, 1);
        for (size_t p = 0; p < from.size(); ++p) {
            for (int w = 0; w < words; ++w) want[to[p] * words + w] = src[from[p] * words + w];
        }
        CHECK(std::equal(want.begin(), want.end(), (u32*)dst), "row_words %d", words);
    }
}

struct Slots {
    int dim, stride;
    Device<u8> bytes;
    Slots(int rows, int d)
        : dim(d), stride((feature_tail_offset(d) + 8 + 63) & ~63), bytes(rows * (size_t)stride) {
        std::memset((u8*)bytes, 0, rows * (size_t)stride);
    }
    char* base() { return reinterpret_cast<char*>((u8*)bytes); }
    char* slot(int row) { return base() + row * (size_t)stride; }
    char* lane(int row, int i) { return slot(row) + AETHER_FEATURE_OFFSET + i * 4; }
    // What the table's writer leaves behind: lanes `first + i` under `head`.
    void publish(int row, u64 head, float first) {
        for (int i = 0; i < dim; ++i) set(row, i, first + (float)i);
        put(slot(row), head);
        put(slot(row) + feature_tail_offset(dim), stamp(row, head));
    }
    // The stamp of the payload now in place, one lane pair at a time.
    u64 stamp(int row, u64 head) {
        u64 sum = feature_stamp_word(0, head);
        for (int i = 0; i < dim; i += 2) {
            u64 pair = 0;
            std::memcpy(&pair, lane(row, i), i + 1 < dim ? 8 : 4);
            sum += feature_stamp_word(i / 2 + 1, pair);
        }
        return sum;
    }
    void set(int row, int i, float v) { std::memcpy(lane(row, i), &v, 4); }
    void set_head(int row, u64 v) { put(slot(row), v); }
    void set_tail(int row, u64 v) { put(slot(row) + feature_tail_offset(dim), v); }

private:
    static void put(char* at, u64 v) { std::memcpy(at, &v, 8); }
};

void stamp_known_answers() {
#define STAMP_KAT(version, d, first, want)                                            \
    {                                                                                 \
        Slots row(1, d);                                                              \
        row.publish(0, version, first);                                               \
        const u64 got = row.stamp(0, version);                                        \
        CHECK(got == want, "version %llu dim %d: %016llx", (u64)version, d, got);     \
    }
#include "stamp_kat.inc"
#undef STAMP_KAT
}

void validate_accepts_only_stamped_rows() {
    for (int dim : {1, 2, 3, 4, 5, 63, 64, 65, 100, 128, 130, 200, 384, 516, 602, 768}) {
        const int rows = 12;
        Slots staged(rows, dim);
        for (int r = 0; r < rows; ++r) staged.publish(r, 2, (float)r * 1000);
        // Another write of row r, for the bytes a torn READ picks up.
        Slots later(rows, dim);
        for (int r = 0; r < rows; ++r) later.publish(r, 4, (float)r * 1000 + 0.5f);
        const auto take = [&](int r, int i) { std::memcpy(staged.lane(r, i), later.lane(r, i), 4); };

        staged.set_head(1, 3);                               // being written
        std::memset(staged.slot(2), 0, staged.stride);       // never written
        staged.set_head(3, 4);                               // next version, old bytes
        staged.set_tail(4, later.stamp(4, 4));               // next stamp, old bytes
        take(5, dim - 1);                                    // one lane from the next write
        take(6, 0);
        for (int i = 0; i < (dim + 1) / 2; ++i) take(7, i);  // half the row from it
        staged.set_head(8, 0);                               // first write, head not seen
        const int bad = 1, none = 2;
        const std::vector<int> want = {0, bad, none, bad, bad, bad, bad, bad, bad, 0, 0, 0};
        // An odd row's stamp does not cover the padding behind it.
        if (dim % 2 == 1) staged.set(9, dim, 7);

        for (bool replay : {false, true}) {
            Device<float> out(rows * dim);
            Device<int> state(rows);
            ValidateControl ctl = {staged.base(), out, state, rows, 0};
            launch(2, 64, [&] {
                if (replay) {
                    validate_and_compact_replay(&ctl, dim, staged.stride);
                } else {
                    validate_and_compact(
                        ctl.staging, out, state, &ctl.rejected, dim, rows, staged.stride
                    );
                }
            });
            CHECK(ctl.rejected == 8, "dim %d rejected %d", dim, ctl.rejected);
            for (int r = 0; r < rows; ++r) {
                CHECK(state[r] == want[r], "dim %d row %d: verdict %d", dim, r, (int)state[r]);
            }
            for (int r : {0, 9, 10, 11}) {
                for (int i = 0; i < dim; ++i) {
                    CHECK(out[r * dim + i] == (float)r * 1000 + (float)i, "dim %d row %d", dim, r);
                }
            }
        }
    }
}

void snapshot_reader_accepts_only_stable_rows() {
    for (int dim : {3, 128, 200}) {
        const int rows = 5;
        Slots slots(rows, dim);
        slots.publish(0, 2, 5), slots.publish(1, 2, 5), slots.publish(3, 2, 5);
        slots.publish(4, 2, 9);
        slots.set_head(1, 3);                                // being written; 2 never was
        slots.set_tail(3, slots.stamp(3, 4));                // stamp of another version
        Device<float> out(rows * dim);
        Device<int> valid(rows);
        launch(1, 96, [&] {
            seqlock_snapshot_rows(slots.base(), out, valid, dim, rows, slots.stride);
        });
        const std::vector<int> want = {1, 0, 0, 0, 1};
        CHECK(std::equal(want.begin(), want.end(), (int*)valid), "dim %d", dim);
        for (int i = 0; i < dim; ++i) {
            CHECK(out[i] == 5 + (float)i, "dim %d element %d", dim, i);
            CHECK(out[4 * dim + i] == 9 + (float)i, "dim %d element %d", dim, i);
        }
    }
}

void dense_tile_multiplies() {
    for (int cols : {5, 8, 132, 602}) {
        const int rows = 6;
        Device<float> a(rows * cols), b(cols), out(rows);
        for (int i = 0; i < rows * cols; ++i) a[i] = (float)(i % 7);
        for (int i = 0; i < cols; ++i) b[i] = (float)(1 + i % 5);
        for (int r = 0; r < rows; ++r) out[r] = 1;
        launch(2, 64, [&] { dense_tile_accumulate(a, b, out, rows, cols); });
        for (int r = 0; r < rows; ++r) {
            float want = 1;
            for (int k = 0; k < cols; ++k) want += a[r * cols + k] * b[k];
            CHECK(out[r] == want, "cols %d row %d: %g vs %g", cols, r, out[r], want);
        }
    }
}

// ---- ibgda ------------------------------------------------------------------

u32 be32(u32 v) { return __builtin_bswap32(v); }
u64 be64(u64 v) { return __builtin_bswap64(v); }

void ibgda_posts_a_whole_batch_then_rings() {
    const u32 depth = 512, qpn = 0x123456;
    Device<u8> ring(depth * MLX5_WQE_BB);
    u32 dbr[2] = {0, 0}, done = 0;
    u64 uar = 0;
    // Between them the batches cross the ring's end and the 16-bit index.
    u32 base = 65536 - 400;
    for (int n : {300, 257}) {
        Device<u64> local(n), remote(n);
        Device<u32> lkeys(n), bytes(n), rkeys(n);
        for (int i = 0; i < n; ++i) {
            local[i] = 0x100000000ull + i, remote[i] = 0x200000000ull + i;
            lkeys[i] = 10 + i, bytes[i] = 64 + i, rkeys[i] = 20 + i;
        }
        // The NIC fetches the moment the register is written, so the whole
        // batch must be in the ring by then, not merely by the end.
        uar = 0;
        int missing = 0;
        std::thread nic([&] {
            while (__atomic_load_n(&uar, __ATOMIC_ACQUIRE) == 0) std::this_thread::yield();
            for (int i = 0; i < n; ++i) {
                const u32 index = (base + i) & 0xffff;
                const auto* first = (const u32*)(ring + (index & (depth - 1)) * MLX5_WQE_BB);
                missing += be32(__atomic_load_n(first, __ATOMIC_RELAXED)) != (index << 8 | 0x10);
            }
        });
        launch(2, 256, [&] {
            ibgda_post_rdma_read(
                ring, dbr, &uar, qpn, depth - 1, base, &done, local, lkeys, bytes, remote, rkeys, n
            );
        });
        nic.join();
        CHECK(missing == 0, "%d of %d WQEs unwritten when the NIC was rung", missing, n);
        for (int i = 0; i < n; ++i) {
            const u32 index = (base + i) & 0xffff;
            const auto* wqe = (const Mlx5RdmaReadWqe*)(ring + (index & (depth - 1)) * MLX5_WQE_BB);
            CHECK(be32(wqe->ctrl_opmod_idx_opcode) == (index << 8 | 0x10), "WQE %d index", i);
            CHECK(be32(wqe->ctrl_qpn_ds) == (qpn << 8 | 3), "WQE %d qpn", i);
            CHECK(wqe->ctrl_fm_ce_se == (i == n - 1 ? 8 : 0), "WQE %d completion flag", i);
            CHECK(be64(wqe->remote_address) == remote[i] && be32(wqe->rkey) == rkeys[i], "WQE %d", i);
            CHECK(be64(wqe->local_address) == local[i] && be32(wqe->lkey) == lkeys[i], "WQE %d", i);
            CHECK(be32(wqe->byte_count) == bytes[i], "WQE %d length", i);
        }
        base += n;
        const u32 last = (base - 1) & 0xffff;
        CHECK(be32(dbr[1]) == (base & 0xffff) && dbr[0] == 0, "doorbell record %08x", dbr[1]);
        CHECK(
            std::memcmp(&uar, ring + (last & (depth - 1)) * MLX5_WQE_BB, 8) == 0,
            "doorbell register is not the last control segment"
        );
        CHECK(done == 0, "counter left at %u", done);
    }
}

// ---- persistent -------------------------------------------------------------

void persistent_drains_everything_posted() {
    for (u32 capacity : {8u, 256u}) {
        PersistentControl ctl = {};
        std::vector<PersistentWork> ring(capacity);
        std::thread device([&] {
            launch(1, 96, [&] { persistent_work_drain(&ctl, ring.data(), (int)capacity); });
        });
        const u32 items = 2000;
        for (u32 i = 0; i < items; ++i) {
            while (i - __atomic_load_n(&ctl.head, __ATOMIC_ACQUIRE) >= capacity) {
                std::this_thread::yield();
            }
            ring[i % capacity] = {1, i, 1};
            __atomic_store_n(&ctl.tail, i + 1, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&ctl.stop, 1u, __ATOMIC_RELEASE);
        device.join();
        CHECK(ctl.completed == items, "capacity %u: %llu", capacity, ctl.completed);
        CHECK(ctl.head == items, "capacity %u claimed %u", capacity, ctl.head);
    }
}

}  // namespace

int main() {
    const struct {
        const char* name;
        void (*run)();
    } tests[] = {
        {"philox_known_answer", philox_known_answer},
        {"sampler_matches_algorithm_r", sampler_matches_algorithm_r},
        {"streamvbyte_decodes_every_length", streamvbyte_decodes_every_length},
        {"elias_fano_decodes_at_every_width", elias_fano_decodes_at_every_width},
        {"dequant_scales_every_code", dequant_scales_every_code},
        {"row_copies_land_where_told", row_copies_land_where_told},
        {"stamp_known_answers", stamp_known_answers},
        {"validate_accepts_only_stamped_rows", validate_accepts_only_stamped_rows},
        {"snapshot_reader_accepts_only_stable_rows", snapshot_reader_accepts_only_stable_rows},
        {"dense_tile_multiplies", dense_tile_multiplies},
        {"ibgda_posts_a_whole_batch_then_rings", ibgda_posts_a_whole_batch_then_rings},
        {"persistent_drains_everything_posted", persistent_drains_everything_posted},
    };
    for (const auto& test : tests) {
        const int before = failures;
        test.run();
        std::printf("%s %s\n", failures == before ? "ok  " : "FAIL", test.name);
        std::fflush(stdout);
    }
    return failures == 0 ? 0 : 1;
}
