// Indexed row copy: dst[dst_rows[i]] = src[src_rows[i]] for each of `count`
// rows of `row_words` 32-bit words.
//
// One warp per copy, so a row streams as consecutive words. Bases are 16-byte
// aligned; rows are too when `row_words` is a multiple of 4, which is what
// lets the vector path run. No destination row may appear twice.

extern "C" __global__ void copy_rows(
    const unsigned int* src,
    const unsigned int* src_rows,    // count
    unsigned int* dst,
    const unsigned int* dst_rows,    // count
    int row_words,
    int count
) {
    const int lane = (int)(threadIdx.x & 31);
    const int first = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int warps = (int)((gridDim.x * blockDim.x) >> 5);

    for (long long i = first; i < count; i += warps) {
        const unsigned int* from = src + (long long)src_rows[i] * row_words;
        unsigned int* to = dst + (long long)dst_rows[i] * row_words;
        if ((row_words & 3) == 0) {
            for (int w = lane * 4; w < row_words; w += 128) {
                st_cs_v4u32(to + w, ld_cs_v4u32(from + w));
            }
        } else {
            for (int w = lane; w < row_words; w += 32) {
                st_cs_u32(to + w, ld_cs_u32(from + w));
            }
        }
    }
}
