// Row validation and feature compaction.
//
// The client READs each slot once. The bytes of one READ can land in any order
// and span several writes, so nothing about the order of head and tail can be
// relied on; what makes acceptance sound is the tail itself, a stamp over the
// head's version and every payload word (reader contract in feature_table.rs).
//
// Accept iff the head is even and nonzero and the tail is the stamp of that
// head and the payload received. Accepted rows compact to `output`; the others
// get their verdict in `row_state`, and their output bytes are undefined.
//
// One warp per row: thread-per-row puts lanes `slot_size` apart, 32 sectors
// per load where 4 would do. Payload traffic is once-touched `ld.global.cs`
// (`.v4` where the aligned base licenses it), AETHER_GATHER_IN_FLIGHT rounds
// in flight (K5.6).

// Mirrors `ValidateControl` in validate/mod.rs: what changes from batch to
// batch, in host-mapped memory.
struct ValidateControl {
    const char* staging;
    float* output;
    int* row_state;
    int batch_size;
    int rejected;                    // device -> host
};
static_assert(sizeof(ValidateControl) == 32, "host layout");
static_assert(__builtin_offsetof(ValidateControl, row_state) == 16, "host layout");
static_assert(__builtin_offsetof(ValidateControl, rejected) == 28, "host layout");

__device__ __forceinline__ void validate_rows(
    const char* staging,
    float* output,
    int* row_state,
    int* rejected,
    int feature_dim,
    int batch_size,
    int slot_size
) {
    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int warps = (int)((gridDim.x * blockDim.x) >> 5);
    if (warps == 0) return;

    const int tail_offset = feature_tail_offset(feature_dim);
    int bad = 0;

    // Grid-stride: the launch sizes the grid to the device, not the batch.
    for (int idx = warp; idx < batch_size; idx += warps) {
        const char* slot = staging + (long long)idx * slot_size;
        // Warp-uniform, so 32 lanes broadcast from one sector.
        const unsigned long long head = *(const unsigned long long*)slot;
        const unsigned long long tail = *(const unsigned long long*)(slot + tail_offset);

        int state = AETHER_ROW_CONTENDED;
        if (head == 0 && tail == 0) {
            state = AETHER_ROW_UNWRITTEN;
        } else if (head != 0 && (head & 1) == 0) {
            const unsigned long long sum = warp_copy_and_sum(
                (const unsigned int*)(slot + AETHER_FEATURE_OFFSET),
                (unsigned int*)(output + (long long)idx * feature_dim),
                feature_dim
            );
            if (sum + feature_stamp_word(0, head) == tail) state = AETHER_ROW_STABLE;
        }

        if (lane == 0) {
            row_state[idx] = state;
            bad += state == AETHER_ROW_STABLE ? 0 : 1;
        }
    }

    // One atomic per warp for the whole run, not one per rejected row.
    if (lane == 0 && bad != 0) {
        atomicAdd(rejected, bad);
    }
}

// Launched per batch, with the batch in the kernel parameters.
extern "C" __global__ void validate_and_compact(
    const char* staging,
    float* output,
    int* row_state,
    int* rejected,
    int feature_dim,
    int batch_size,
    int slot_size
) {
    validate_rows(staging, output, row_state, rejected, feature_dim, batch_size, slot_size);
}

// Captured once and replayed: a graph freezes its parameters, so the batch
// comes from the control block instead.
extern "C" __global__ void validate_and_compact_replay(
    ValidateControl* ctl,
    int feature_dim,
    int slot_size
) {
    const ValidateControl batch = *ctl;
    validate_rows(
        batch.staging, batch.output, batch.row_state, &ctl->rejected, feature_dim,
        batch.batch_size, slot_size
    );
}
