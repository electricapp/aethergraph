//! K2.1: mlx5 RDMA READ WQE segments from `mlx5_ifc`.
//!
//! This 48-byte builder is ordered as control (bytes 0..16), remote-address
//! (16..32), and data (32..48) — the order the mlx5 HCA parses an RDMA
//! READ/WRITE WQE in (rdma-core's `_mlx5_post_send` writes `set_raddr_seg`
//! straight after the control segment, then the data pointer). `qpn_ds`
//! stores the QP number in bits 31:8 and the 16-byte segment count in bits
//! 5:0. The runtime doorbell record and BlueFlame write remain hardware
//! integration concerns.

/// mlx5 transport opcode for RDMA READ.
pub const MLX5_OPCODE_RDMA_READ: u8 = 0x10;
/// `fm_ce_se` bit: generate a CQ entry on success.
pub const MLX5_WQE_CTRL_CQ_UPDATE: u8 = 2 << 2;
const WQE_SEGMENTS: u32 = 3;

/// A packed mlx5 RDMA READ WQE: ctrl, remote-address, then data segment.
#[repr(C, packed)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mlx5RdmaReadWqe {
    /// `opmod_idx_opcode`, big-endian: opcode occupies bits 7:0.
    pub ctrl_opmod_idx_opcode: [u8; 4],
    /// `qpn_ds`, big-endian: QPN bits 31:8, DS bits 5:0.
    pub ctrl_qpn_ds: [u8; 4],
    pub ctrl_signature: u8,
    pub ctrl_rsvd: [u8; 2],
    /// Fence / CQ-update / solicited bits (`fm_ce_se`).
    pub ctrl_fm_ce_se: u8,
    pub ctrl_imm: [u8; 4],
    /// Remote-address segment (`mlx5_wqe_raddr_seg`): remote address,
    /// remote key, reserved.
    pub remote_address: [u8; 8],
    pub rkey: [u8; 4],
    pub remote_reserved: [u8; 4],
    /// Data segment (`mlx5_wqe_data_seg`): byte count, local key, local
    /// address.
    pub byte_count: [u8; 4],
    pub lkey: [u8; 4],
    pub local_address: [u8; 8],
}

const _: () = assert!(core::mem::size_of::<Mlx5RdmaReadWqe>() == 48);
const _: () = assert!(core::mem::offset_of!(Mlx5RdmaReadWqe, remote_address) == 16);
const _: () = assert!(core::mem::offset_of!(Mlx5RdmaReadWqe, byte_count) == 32);

impl Mlx5RdmaReadWqe {
    /// Whether one data segment can carry `bytes`: its length field is 31
    /// bits (bit 31 marks inline data), and zero encodes the full 2 GiB.
    pub const fn valid_byte_count(bytes: u32) -> bool {
        bytes != 0 && bytes < 1 << 31
    }

    /// Build one RDMA READ WQE with CQ update requested.
    ///
    /// `wqe_counter` is the producer index assigned by the QP.
    ///
    /// # Panics
    /// If `qpn` exceeds the control segment's 24-bit field, or `byte_count`
    /// is not [valid](Self::valid_byte_count).
    pub fn new(
        qpn: u32,
        wqe_counter: u16,
        local_address: u64,
        lkey: u32,
        byte_count: u32,
        remote_address: u64,
        rkey: u32,
    ) -> Self {
        assert!(qpn <= 0x00ff_ffff, "mlx5 QPN exceeds 24 bits");
        assert!(
            Self::valid_byte_count(byte_count),
            "a data segment cannot carry {byte_count} bytes"
        );
        let opmod_idx_opcode = (u32::from(wqe_counter) << 8) | u32::from(MLX5_OPCODE_RDMA_READ);
        let qpn_ds = (qpn << 8) | WQE_SEGMENTS;
        Self {
            ctrl_opmod_idx_opcode: opmod_idx_opcode.to_be_bytes(),
            ctrl_qpn_ds: qpn_ds.to_be_bytes(),
            ctrl_signature: 0,
            ctrl_rsvd: [0; 2],
            ctrl_fm_ce_se: MLX5_WQE_CTRL_CQ_UPDATE,
            ctrl_imm: [0; 4],
            remote_address: remote_address.to_be_bytes(),
            rkey: rkey.to_be_bytes(),
            remote_reserved: [0; 4],
            byte_count: byte_count.to_be_bytes(),
            lkey: lkey.to_be_bytes(),
            local_address: local_address.to_be_bytes(),
        }
    }

    /// The encoded 24-bit QP number.
    pub fn qpn(self) -> u32 {
        u32::from_be_bytes(self.ctrl_qpn_ds) >> 8
    }

    /// The producer index encoded in the control segment.
    pub fn wqe_index(self) -> u16 {
        (u32::from_be_bytes(self.ctrl_opmod_idx_opcode) >> 8) as u16
    }

    /// Number of 16-byte segments consumed by this WQE.
    pub fn segment_count(self) -> u8 {
        (u32::from_be_bytes(self.ctrl_qpn_ds) & 0x3f) as u8
    }

    /// True when CQ update is requested.
    pub fn requests_cq_update(self) -> bool {
        self.ctrl_fm_ce_se & MLX5_WQE_CTRL_CQ_UPDATE != 0
    }
}

// IBGDA path: [`super::ibgda::IbgdaQueue`] + aether-stream GPU WQE kernel.
// TODO(HARDWARE): On the bare-metal ConnectX rig, submit this WQE from GPU
// memory through an IBGDA doorbell and compare completion/data semantics with
// an equivalent NVSHMEM RDMA READ on the same QP.

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{offset_of, size_of};

    /// The segment offsets the HCA parses: control, then remote address,
    /// then the local data pointer.
    #[test]
    fn rdma_read_wqe_has_mlx5_segment_offsets() {
        assert_eq!(size_of::<Mlx5RdmaReadWqe>(), 48);
        assert_eq!(offset_of!(Mlx5RdmaReadWqe, ctrl_opmod_idx_opcode), 0);
        assert_eq!(offset_of!(Mlx5RdmaReadWqe, remote_address), 16);
        assert_eq!(offset_of!(Mlx5RdmaReadWqe, rkey), 24);
        assert_eq!(offset_of!(Mlx5RdmaReadWqe, byte_count), 32);
        assert_eq!(offset_of!(Mlx5RdmaReadWqe, lkey), 36);
        assert_eq!(offset_of!(Mlx5RdmaReadWqe, local_address), 40);
    }

    #[test]
    fn builder_packs_control_remote_and_data_segments() {
        let wqe = Mlx5RdmaReadWqe::new(
            0x12_3456,
            0x42,
            0x1000_2000,
            0x1111_2222,
            4096,
            0x9000_a000,
            0x3333_4444,
        );
        assert_eq!(wqe.qpn(), 0x12_3456);
        assert_eq!(wqe.wqe_index(), 0x42);
        assert_eq!(wqe.segment_count(), 3);
        assert!(wqe.requests_cq_update());
        assert_eq!(u32::from_be_bytes(wqe.ctrl_opmod_idx_opcode), 0x0000_4210);
        assert_eq!(u32::from_be_bytes(wqe.byte_count), 4096);
        assert_eq!(u64::from_be_bytes(wqe.remote_address), 0x9000_a000);
        assert_eq!(u32::from_be_bytes(wqe.rkey), 0x3333_4444);
        assert_eq!(u64::from_be_bytes(wqe.local_address), 0x1000_2000);
        assert_eq!(u32::from_be_bytes(wqe.lkey), 0x1111_2222);
    }
}
