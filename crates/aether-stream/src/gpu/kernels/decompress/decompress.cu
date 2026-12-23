// K5.5 GPU decompression — StreamVByte + Elias-Fano.
//
// Both encodings are sequential as stored; the host uploads the one prefix
// each needs to break that, so every kernel here grid-strides over
// independent pieces.
//
// StreamVByte: blocks of AETHER_SVB_BLOCK deltas, one warp each. The host
// supplies where each block's bytes start. A warp decodes its block relative
// to zero and leaves the block's sum; a scan of the sums gives each block its
// base, which a last pass adds in. Within a block a warp works in waves of
// 32 deltas:
//   1) each lane reads its 2-bit length tag
//   2) warp exclusive scan → byte offsets into the data stream
//   3) gather zigzag deltas, warp inclusive scan → running values
//
// Elias-Fano: one thread per high-bits word. The host supplies how many
// values precede each word, which is all a word needs to decode alone.
//
// TODO(HARDWARE): Blackwell hardware decompress crossover curve.

// Mirrors SVB_BLOCK in decompress/mod.rs. A multiple of the 4 tags in a
// control byte, so no two blocks share one.
#define AETHER_SVB_BLOCK 4096

__device__ __forceinline__ unsigned long long read_low_bits(
    const unsigned long long* low, unsigned int low_bits, unsigned int index
) {
    if (low_bits == 0) return 0;
    const unsigned long long bit = (unsigned long long)index * low_bits;
    const unsigned long long word = bit / 64;
    const unsigned int offset = (unsigned int)(bit % 64);
    if (offset + low_bits <= 64) {
        const unsigned long long mask =
            low_bits == 64 ? ~0ULL : ((1ULL << low_bits) - 1ULL);
        return (ld_cs_u64(low + word) >> offset) & mask;
    }
    const unsigned int lo_bits = 64 - offset;
    const unsigned long long lo_mask = (1ULL << lo_bits) - 1ULL;
    const unsigned long long hi_mask = (1ULL << (low_bits - lo_bits)) - 1ULL;
    const unsigned long long w0 = ld_cs_u64(low + word);
    const unsigned long long w1 = ld_cs_u64(low + word + 1);
    return ((w0 >> offset) & lo_mask) | ((w1 & hi_mask) << lo_bits);
}

// Deltas in `block`, the last one possibly short.
__device__ __forceinline__ int svb_block_len(int deltas, int block) {
    const int rest = deltas - block * AETHER_SVB_BLOCK;
    return rest < AETHER_SVB_BLOCK ? rest : AETHER_SVB_BLOCK;
}

// Decode each block's deltas to values relative to the block's start.
// Block 0 starts from `first`, so its values are already final.
extern "C" __global__ void streamvbyte_decode_blocks(
    const unsigned char* control,
    const unsigned char* data,
    const unsigned int* block_bytes,     // where each block's data starts
    unsigned int* output,                // deltas + 1 values
    unsigned int* block_sums,            // out: each block's last value
    int deltas,
    int blocks,
    unsigned int first
) {
    const unsigned int full = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const int first_block = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int stride = (int)((gridDim.x * blockDim.x) >> 5);
    if (first_block == 0 && lane == 0) output[0] = first;

    for (long long block = first_block; block < blocks; block += stride) {
        const int start = (int)block * AETHER_SVB_BLOCK;
        const int len = svb_block_len(deltas, (int)block);
        unsigned int acc = block == 0 ? first : 0;
        unsigned int data_pos = block_bytes[block];

        for (int done = 0; done < len; done += 32) {
            const int wave = len - done < 32 ? len - done : 32;
            const int delta_index = start + done + lane;
            unsigned int nbytes = 0;
            if (lane < wave) {
                nbytes = ((control[delta_index / 4] >> ((delta_index % 4) * 2)) & 3) + 1;
            }
            const unsigned int before = warp_exclusive_scan_u32(nbytes);

            unsigned int delta = 0;
            if (lane < wave) {
                const unsigned char* p = data + data_pos + before;
                delta = p[0];
                if (nbytes >= 2) delta |= (unsigned int)p[1] << 8;
                if (nbytes >= 3) delta |= (unsigned int)p[2] << 16;
                if (nbytes >= 4) delta |= (unsigned int)p[3] << 24;
                delta = (delta >> 1) ^ (0u - (delta & 1u));
            }

            const unsigned int value = acc + warp_inclusive_scan_u32(delta);
            if (lane < wave) output[delta_index + 1] = value;
            // Lanes past the wave added nothing, so lane 31 has the totals.
            acc = __shfl_sync(full, value, 31);
            data_pos += __shfl_sync(full, before + nbytes, 31);
        }
        if (lane == 0) block_sums[block] = acc;
    }
}

// Exclusive prefix over the block sums, in place: one warp, 32 at a time.
extern "C" __global__ void streamvbyte_scan_sums(unsigned int* block_sums, int blocks) {
    if (blockIdx.x != 0 || threadIdx.x >= 32) return;
    const int lane = threadIdx.x;
    unsigned int base = 0;
    for (int at = lane; at - lane < blocks; at += 32) {
        const unsigned int sum = at < blocks ? block_sums[at] : 0;
        const unsigned int before = warp_exclusive_scan_u32(sum);
        if (at < blocks) block_sums[at] = base + before;
        base += __shfl_sync(0xffffffffu, before + sum, 31);
    }
}

// Shift every block after the first by what precedes it.
extern "C" __global__ void streamvbyte_add_bases(
    unsigned int* output,
    const unsigned int* block_bases,
    int deltas,
    int blocks
) {
    const int lane = threadIdx.x & 31;
    const int first_block = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int stride = (int)((gridDim.x * blockDim.x) >> 5);
    for (long long block = first_block; block < blocks; block += stride) {
        if (block == 0) continue;
        const unsigned int base = block_bases[block];
        unsigned int* values = output + (long long)block * AETHER_SVB_BLOCK + 1;
        const int len = svb_block_len(deltas, (int)block);
        for (int i = lane; i < len; i += 32) values[i] += base;
    }
}

extern "C" __global__ void elias_fano_decode_all(
    const unsigned long long* low,
    const unsigned long long* high,
    const unsigned int* rank,            // values before each high word
    unsigned long long* output,
    int high_words,
    unsigned int low_bits
) {
    const long long first = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long word = first; word < high_words; word += stride) {
        unsigned int i = rank[word];
        for (unsigned long long w = ld_cs_u64(high + word); w != 0; w &= w - 1) {
            const int bit = __ffsll((long long)w) - 1;
            const unsigned long long high_part = (unsigned long long)word * 64 + bit - i;
            output[i] = (high_part << low_bits) | read_low_bits(low, low_bits, i);
            ++i;
        }
    }
}
