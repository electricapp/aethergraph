// K2.1 IBGDA — the GPU posts a batch of mlx5 RDMA READ WQEs and rings the NIC.
//
// WQE payload is 48 bytes — control, remote-address, then data segment, the
// order the HCA parses — at a 64-byte basic-block stride. WQE index is u16
// (matches host IbgdaQueue). READ i takes index base + i: the host owns the
// producer count and keeps a batch within the queue's free depth, so threads
// claim nothing and a WQE's index names its READ.
//
// Threads write their WQEs in parallel and count themselves done; whoever is
// last publishes the whole batch: doorbell record, then the UAR register,
// the write that makes the HCA fetch. Only the batch's last WQE asks for a
// CQE — the queue completes in order, so that one covers them all.
//
// TODO(HARDWARE): compare against NVSHMEM IBGDA on ConnectX.

#define MLX5_WQE_BB 64
#define MLX5_OPCODE_RDMA_READ 0x10u
#define MLX5_WQE_CTRL_CQ_UPDATE (2u << 2)

struct Mlx5RdmaReadWqe {
    unsigned int ctrl_opmod_idx_opcode;
    unsigned int ctrl_qpn_ds;
    unsigned char ctrl_signature;
    unsigned char ctrl_rsvd[2];
    unsigned char ctrl_fm_ce_se;
    unsigned int ctrl_imm;
    unsigned long long remote_address;
    unsigned int rkey;
    unsigned int remote_reserved;
    unsigned int byte_count;
    unsigned int lkey;
    unsigned long long local_address;
};
static_assert(sizeof(Mlx5RdmaReadWqe) == 48, "mlx5 WQE layout");
static_assert(__builtin_offsetof(Mlx5RdmaReadWqe, remote_address) == 16, "mlx5 WQE layout");
static_assert(__builtin_offsetof(Mlx5RdmaReadWqe, byte_count) == 32, "mlx5 WQE layout");
static_assert(__builtin_offsetof(Mlx5RdmaReadWqe, local_address) == 40, "mlx5 WQE layout");

__device__ __forceinline__ unsigned int bswap32(unsigned int x) {
    return __byte_perm(x, 0, 0x0123);
}

__device__ __forceinline__ unsigned long long bswap64(unsigned long long x) {
    return ((unsigned long long)bswap32((unsigned int)x) << 32)
        | bswap32((unsigned int)(x >> 32));
}

extern "C" __global__ void ibgda_post_rdma_read(
    unsigned char* ring,          // depth * 64 bytes
    unsigned int* dbr,            // doorbell record: [recv, send], big-endian
    unsigned long long* uar,      // the QP's doorbell register
    unsigned int qpn,
    unsigned int depth_mask,      // depth - 1
    unsigned int base,            // index of the batch's first WQE
    unsigned int* done,           // WQEs written this batch; 0 between batches
    const unsigned long long* local_addrs,
    const unsigned int* lkeys,
    const unsigned int* byte_counts,
    const unsigned long long* remote_addrs,
    const unsigned int* rkeys,
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const unsigned int idx = (base + (unsigned int)i) & 0xffffu;
    Mlx5RdmaReadWqe wqe;
    wqe.ctrl_opmod_idx_opcode = bswap32((idx << 8) | MLX5_OPCODE_RDMA_READ);
    wqe.ctrl_qpn_ds = bswap32((qpn << 8) | 3u);
    wqe.ctrl_signature = 0;
    wqe.ctrl_rsvd[0] = wqe.ctrl_rsvd[1] = 0;
    wqe.ctrl_fm_ce_se = i == n - 1 ? (unsigned char)MLX5_WQE_CTRL_CQ_UPDATE : 0;
    wqe.ctrl_imm = 0;
    wqe.remote_address = bswap64(remote_addrs[i]);
    wqe.rkey = bswap32(rkeys[i]);
    wqe.remote_reserved = 0;
    wqe.byte_count = bswap32(byte_counts[i]);
    wqe.lkey = bswap32(lkeys[i]);
    wqe.local_address = bswap64(local_addrs[i]);

    unsigned char* slot = ring + (unsigned long long)(idx & depth_mask) * MLX5_WQE_BB;
    *(Mlx5RdmaReadWqe*)slot = wqe;
    // The WQE is out to every observer before it counts as written.
    __threadfence_system();
    if (atomicAdd(done, 1u) != (unsigned int)n - 1u) return;

    // Every other WQE of the batch was fenced before its count, so all are
    // visible. The record must be too before the register write.
    __threadfence_system();
    *done = 0;
    const unsigned int last = base + (unsigned int)n - 1u;
    ((volatile unsigned int*)dbr)[1] = bswap32((last + 1u) & 0xffffu);
    __threadfence_system();
    // The register takes the first 8 bytes of the last WQE's control segment
    // exactly as they sit in the ring.
    const unsigned int doorbell[2] = {
        bswap32(((last & 0xffffu) << 8) | MLX5_OPCODE_RDMA_READ),
        bswap32((qpn << 8) | 3u),
    };
    *(volatile unsigned long long*)uar =
        (unsigned long long)doorbell[0] | ((unsigned long long)doorbell[1] << 32);
    __threadfence_system();
}
