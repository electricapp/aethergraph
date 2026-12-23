// K5.2 warp-cooperative neighbor sampler: one warp per seed.
//
// Algorithm R, bit-identical to aethergraph_core::reservoir_sample. Draw t
// is a function of (seed, layer, node, t) alone, and the slot a draw hits is
// owned by the highest t that hit it, so a warp takes the draws in any order
// and keeps the maximum. Nothing in a decision depends on a neighbor's
// value: the reservoir holds positions, and only the `fanout` winners are
// ever read, however large the degree.
//
//   - degree <= fanout: coalesced copy with ld.cs
//   - fanout > 32: with-replacement draws, one Philox lane each
//
// Every row reports how many of its `fanout` slots hold a sample in
// `counts`, and the unused tail is filled with AETHER_SAMPLE_PAD, so a short
// row (degree < fanout, degree 0, or a seed outside the graph) is never read
// as edges to node 0.
//
// A C-tree walker needs only positions resolved to leaves, the same final
// step over a tagged-offset arena.
//
// TODO(HARDWARE): bandwidth counters vs. DRAM roof; C-tree arena on-device.

// Mirrors SAMPLE_PAD in sampler/mod.rs.
#define AETHER_SAMPLE_PAD 0xffffffffu

extern "C" __global__ void warp_sample_neighbors(
    const unsigned long long* offsets,   // num_nodes + 1, validated CSR
    const unsigned int* neighbors,
    unsigned long long num_nodes,
    const unsigned long long* nodes,
    unsigned int* output,                // node_count * fanout
    unsigned int* counts,                // node_count
    int node_count,
    int fanout,
    unsigned long long seed,
    unsigned int layer
) {
    // One reservoir of positions per warp, up to 32 warps a block.
    __shared__ unsigned int reservoirs[32 * 32];

    const int lane = threadIdx.x & 31;
    unsigned int* reservoir = reservoirs + (threadIdx.x >> 5) * 32;
    const long long first_row =
        ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const long long row_stride = ((long long)gridDim.x * blockDim.x) >> 5;

    for (long long row = first_row; row < node_count; row += row_stride) {
        unsigned int* row_out = output + row * fanout;
        const unsigned long long node = nodes[row];
        unsigned long long degree = 0;
        unsigned long long begin = 0;
        if (node < num_nodes) {
            begin = ld_cs_u64(offsets + node);
            degree = ld_cs_u64(offsets + node + 1) - begin;
        }

        unsigned int taken;
        if (degree == 0) {
            taken = 0;
        } else if (fanout > 32) {
            // ---- with-replacement (large fanout): indexed loads ----
            for (int draw = lane; draw < fanout; draw += 32) {
                const unsigned int r =
                    aether_philox_u32(seed, layer, node, (unsigned int)draw);
                row_out[draw] = ld_cs_u32(neighbors + begin + (r % degree));
            }
            taken = (unsigned int)fanout;
        } else if ((unsigned long long)fanout >= degree) {
            // ---- take-all: coalesced streaming copy ----
            for (unsigned long long i = (unsigned long long)lane; i < degree; i += 32) {
                row_out[i] = ld_cs_u32(neighbors + begin + i);
            }
            taken = (unsigned int)degree;
        } else {
            // ---- Algorithm R, fanout <= 32 ----
            if (lane < fanout) reservoir[lane] = (unsigned int)lane;
            __syncwarp();

            // One Philox block carries draws 4g..4g+3, so 32 lanes settle
            // 128 neighbors a pass.
            const unsigned long long first = (unsigned long long)fanout;
            for (unsigned long long g = (first >> 2) + lane; (g << 2) < degree; g += 32) {
                const uint4 block =
                    aether_philox4x32_10(seed, layer, node, (unsigned int)g);
                const unsigned int draws[4] = {block.x, block.y, block.z, block.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const unsigned long long t = (g << 2) + k;
                    if (t < first || t >= degree) continue;
                    const unsigned int slot = draws[k] % (unsigned int)(t + 1);
                    // Hits thin out as fanout / t; the maximum makes their
                    // order, within and across lanes, irrelevant.
                    if (slot < (unsigned int)fanout) {
                        atomicMax(&reservoir[slot], (unsigned int)t);
                    }
                }
            }
            __syncwarp();

            if (lane < fanout) {
                row_out[lane] = ld_cs_u32(neighbors + begin + reservoir[lane]);
            }
            taken = (unsigned int)fanout;
        }

        for (int i = (int)taken + lane; i < fanout; i += 32) {
            row_out[i] = AETHER_SAMPLE_PAD;
        }
        if (lane == 0) {
            counts[row] = taken;
        }
        // The next row reuses this warp's reservoir.
        __syncwarp();
    }
}
