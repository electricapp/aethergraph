//! K1.2: NVMe directive words for streams and Flexible Data Placement (FDP).
//!
//! A write names its directive in two command dwords: Directive Type (DTYPE)
//! in CDW12 bits 23:20, and Directive Specific (DSPEC) in CDW13 bits 31:16.
//! CDW13 bits 7:0 are Dataset Management hints, not part of the directive.

/// Directive type as carried in CDW12.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum NvmeDirective {
    /// NVMe Streams directive.
    Streams = 0x01,
    /// NVMe Flexible Data Placement directive.
    FlexibleDataPlacement = 0x02,
}

/// Controller-assigned FDP placement identifier.
///
/// The identifier's interpretation is namespace-specific; this type prevents
/// accidentally treating it as a host-side reclaim-unit index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FdpPlacementId(pub u16);

/// CDW12 bits selecting directive `dtype`.
pub const fn directive_type_bits(dtype: NvmeDirective) -> u32 {
    (dtype as u32) << 20
}

/// CDW13 bits carrying the directive-specific value.
pub const fn directive_specific_bits(dspec: u16) -> u32 {
    (dspec as u32) << 16
}

/// Return the DTYPE field from CDW12.
pub const fn directive_type(cdw12: u32) -> u8 {
    ((cdw12 >> 20) & 0xf) as u8
}

/// Return the DSPEC field from CDW13.
pub const fn directive_specific(cdw13: u32) -> u16 {
    (cdw13 >> 16) as u16
}

/// Hot adjacency vs cold features — conventional placement ids for writers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FdpReclaimSplit {
    pub hot_adjacency: FdpPlacementId,
    pub cold_features: FdpPlacementId,
}

impl FdpReclaimSplit {
    pub const fn standard() -> Self {
        Self {
            hot_adjacency: FdpPlacementId(1),
            cold_features: FdpPlacementId(2),
        }
    }
}

// Wired onto [`super::NvmeRwSqe::with_fdp_placement`].
// TODO(HARDWARE): On a real FDP-capable NVMe drive in the bare-metal rig,
// allocate reclaim units, issue writes with each placement identifier, and
// verify controller-reported reclaim-unit accounting and write amplification.

#[cfg(test)]
mod tests {
    use super::*;

    /// Linux agrees on the DTYPE position: `NVME_RW_DTYPE_STREAMS` is bit 4
    /// of the control halfword, which is CDW12's upper half.
    #[test]
    fn directive_fields_sit_in_their_own_dwords() {
        assert_eq!(directive_type_bits(NvmeDirective::Streams), (1 << 4) << 16);
        let cdw12 = directive_type_bits(NvmeDirective::FlexibleDataPlacement) | 0xffff;
        assert_eq!(directive_type(cdw12), 2);
        let cdw13 = directive_specific_bits(0xBEEF);
        assert_eq!(cdw13, 0xBEEF_0000);
        assert_eq!(directive_specific(cdw13), 0xBEEF);
    }
}
