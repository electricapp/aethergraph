//! K1.1: NVMe I/O command SQEs (NVMe Base Specification, Figure 68).
//!
//! The command is byte-addressable because a GPU or a doorbell path writes it
//! as DMA-visible bytes. `NvmeRwSqe` is exactly one 64-byte NVMe SQ entry.

/// NVMe READ opcode.
pub const NVME_OPC_READ: u8 = 0x02;
/// NVMe WRITE opcode.
pub const NVME_OPC_WRITE: u8 = 0x01;
/// NVMe Zone Append opcode (Zoned Namespace command set).
pub const NVME_OPC_ZONE_APPEND: u8 = 0x7d;
/// CDW12 Force Unit Access: complete only once the data is on media.
const CDW12_FUA: u32 = 1 << 30;
const PSDT_SGL: u8 = 0b01 << 6;

/// The command data pointer selected for an NVMe I/O command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NvmeDataPointer {
    /// Physical Region Page addresses.
    Prp { prp1: u64, prp2: u64 },
    /// A pre-encoded, 16-byte SGL descriptor in NVMe wire order.
    Sgl([u8; 16]),
}

/// A packed 64-byte NVMe READ/WRITE/Zone Append submission queue entry.
///
/// Multibyte members are explicitly little-endian byte arrays so this packed
/// layout can be inspected without creating unaligned references.
#[repr(C, packed)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NvmeRwSqe {
    pub opcode: u8,
    pub flags: u8,
    pub command_id: [u8; 2],
    pub nsid: [u8; 4],
    pub cdw2: [u8; 4],
    pub cdw3: [u8; 4],
    pub metadata: [u8; 8],
    /// PRP1 or the first eight bytes of an SGL descriptor.
    pub dptr1: [u8; 8],
    /// PRP2 or the final eight bytes of an SGL descriptor.
    pub dptr2: [u8; 8],
    /// CDW10-15.
    pub cdw10_15: [u8; 24],
}

const _: () = assert!(core::mem::size_of::<NvmeRwSqe>() == 64);

impl NvmeRwSqe {
    /// Build an NVMe READ command. `nlb` is the spec's zero-based block count.
    pub fn read(nsid: u32, command_id: u16, slba: u64, nlb: u16, data: NvmeDataPointer) -> Self {
        Self::rw(NVME_OPC_READ, nsid, command_id, slba, nlb, data)
    }

    /// Build an NVMe WRITE command. `nlb` is the spec's zero-based block count.
    pub fn write(nsid: u32, command_id: u16, slba: u64, nlb: u16, data: NvmeDataPointer) -> Self {
        Self::rw(NVME_OPC_WRITE, nsid, command_id, slba, nlb, data)
    }

    /// Build a Zone Append to the zone starting at `zone_start_lba`. The
    /// controller picks the LBA and returns it in the completion. `nlb` is
    /// the spec's zero-based block count.
    pub fn zone_append(
        nsid: u32,
        command_id: u16,
        zone_start_lba: u64,
        nlb: u16,
        data: NvmeDataPointer,
    ) -> Self {
        Self::rw(
            NVME_OPC_ZONE_APPEND,
            nsid,
            command_id,
            zone_start_lba,
            nlb,
            data,
        )
    }

    fn rw(
        opcode: u8,
        nsid: u32,
        command_id: u16,
        slba: u64,
        nlb: u16,
        data: NvmeDataPointer,
    ) -> Self {
        let (flags, dptr1, dptr2) = match data {
            NvmeDataPointer::Prp { prp1, prp2 } => (0, prp1.to_le_bytes(), prp2.to_le_bytes()),
            NvmeDataPointer::Sgl(sgl) => {
                let mut first = [0; 8];
                let mut second = [0; 8];
                first.copy_from_slice(&sgl[..8]);
                second.copy_from_slice(&sgl[8..]);
                (PSDT_SGL, first, second)
            }
        };
        let mut cdw10_15 = [0; 24];
        cdw10_15[..8].copy_from_slice(&slba.to_le_bytes());
        cdw10_15[8..10].copy_from_slice(&nlb.to_le_bytes());
        Self {
            opcode,
            flags,
            command_id: command_id.to_le_bytes(),
            nsid: nsid.to_le_bytes(),
            cdw2: [0; 4],
            cdw3: [0; 4],
            metadata: [0; 8],
            dptr1,
            dptr2,
            cdw10_15,
        }
    }

    /// Starting LBA encoded in CDW10/11; for a Zone Append, the zone's.
    pub fn slba(self) -> u64 {
        u64::from_le_bytes(self.cdw10_15[..8].try_into().expect("fixed layout"))
    }

    /// Zero-based logical block count encoded in CDW12.
    pub fn nlb(self) -> u16 {
        self.cdw12() as u16
    }

    /// Complete this write only once its data is on non-volatile media,
    /// rather than possibly in the drive's volatile write cache.
    #[must_use]
    pub fn with_fua(self) -> Self {
        self.or_cdw(12, CDW12_FUA)
    }

    /// Set a write's directive type and DSPEC (streams / FDP).
    #[must_use]
    pub fn with_directive(self, dtype: super::NvmeDirective, dspec: u16) -> Self {
        self.or_cdw(12, super::fdp::directive_type_bits(dtype))
            .or_cdw(13, super::fdp::directive_specific_bits(dspec))
    }

    /// Convenience: direct a write to an FDP placement identifier.
    #[must_use]
    pub fn with_fdp_placement(self, placement: super::FdpPlacementId) -> Self {
        self.with_directive(super::NvmeDirective::FlexibleDataPlacement, placement.0)
    }

    /// CDW12 as packed u32.
    pub fn cdw12(self) -> u32 {
        self.cdw(12)
    }

    /// CDW13 as packed u32.
    pub fn cdw13(self) -> u32 {
        self.cdw(13)
    }

    /// Command dword `n`, in 10..=15.
    fn cdw(self, n: usize) -> u32 {
        let at = (n - 10) * 4;
        u32::from_le_bytes(self.cdw10_15[at..at + 4].try_into().expect("fixed layout"))
    }

    fn or_cdw(mut self, n: usize, bits: u32) -> Self {
        let at = (n - 10) * 4;
        let word = (self.cdw(n) | bits).to_le_bytes();
        self.cdw10_15[at..at + 4].copy_from_slice(&word);
        self
    }
}

// BaM path: [`super::bam::BamController`]. FDP: [`Self::with_fdp_placement`].
// TODO(HARDWARE): On the bare-metal ConnectX + sacrificial-NVMe rig, map BAR0
// and VRAM SQ/CQ rings, ring the controller doorbell, and verify BaM READ/WRITE
// completion and data integrity without the host NVMe driver bound. Submit
// concurrent Zone Appends on a ZNS drive or QEMU ZNS namespace and verify each
// completion's LBA advances within its zone and matches written data.

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{offset_of, size_of};

    #[test]
    fn rw_sqe_has_nvme_base_spec_offsets() {
        assert_eq!(size_of::<NvmeRwSqe>(), 64);
        assert_eq!(offset_of!(NvmeRwSqe, opcode), 0);
        assert_eq!(offset_of!(NvmeRwSqe, nsid), 4);
        assert_eq!(offset_of!(NvmeRwSqe, metadata), 16);
        assert_eq!(offset_of!(NvmeRwSqe, dptr1), 24);
        assert_eq!(offset_of!(NvmeRwSqe, dptr2), 32);
        assert_eq!(offset_of!(NvmeRwSqe, cdw10_15), 40);
    }

    #[test]
    fn read_builder_encodes_prps_lba_and_zero_based_nlb() {
        let sqe = NvmeRwSqe::read(
            7,
            0x1234,
            0x1234_5678_9abc_def0,
            15,
            NvmeDataPointer::Prp {
                prp1: 0x1000,
                prp2: 0x2000,
            },
        );
        assert_eq!(sqe.opcode, NVME_OPC_READ);
        assert_eq!(u32::from_le_bytes(sqe.nsid), 7);
        assert_eq!(u16::from_le_bytes(sqe.command_id), 0x1234);
        assert_eq!(sqe.slba(), 0x1234_5678_9abc_def0);
        assert_eq!(sqe.nlb(), 15);
        assert_eq!(u64::from_le_bytes(sqe.dptr1), 0x1000);
    }

    #[test]
    fn fdp_placement_sets_the_directive_and_leaves_the_hints_clear() {
        use super::super::NvmeDirective;
        use super::super::fdp::{FdpPlacementId, directive_specific, directive_type};
        let sqe = NvmeRwSqe::write(1, 2, 3, 7, NvmeDataPointer::Prp { prp1: 0, prp2: 0 })
            .with_fdp_placement(FdpPlacementId(0xAB));
        assert_eq!(
            directive_type(sqe.cdw12()),
            NvmeDirective::FlexibleDataPlacement as u8
        );
        assert_eq!(directive_specific(sqe.cdw13()), 0xAB);
        assert_eq!(sqe.cdw13() & 0xffff, 0, "no Dataset Management hint");
        assert_eq!(sqe.nlb(), 7, "the block count shares CDW12");
    }

    #[test]
    fn zone_append_encodes_the_zone_and_data_size() {
        let data = NvmeDataPointer::Prp {
            prp1: 0x4000,
            prp2: 0x5000,
        };
        let sqe = NvmeRwSqe::zone_append(9, 4, 0x1_0000_0200, 31, data);
        assert_eq!(sqe.opcode, NVME_OPC_ZONE_APPEND);
        assert_eq!(u32::from_le_bytes(sqe.nsid), 9);
        assert_eq!((sqe.slba(), sqe.nlb()), (0x1_0000_0200, 31));
        assert_eq!(sqe.cdw12(), 31);
        assert_eq!(sqe.with_fua().cdw12(), 1 << 30 | 31);
    }

    #[test]
    fn write_builder_selects_sgl_pointer_type() {
        let sgl = [0xA5; 16];
        let sqe = NvmeRwSqe::write(1, 2, 3, 0, NvmeDataPointer::Sgl(sgl));
        assert_eq!(sqe.opcode, NVME_OPC_WRITE);
        assert_eq!(sqe.flags, PSDT_SGL);
        assert_eq!(sqe.dptr1, [0xA5; 8]);
        assert_eq!(sqe.dptr2, [0xA5; 8]);
    }
}
