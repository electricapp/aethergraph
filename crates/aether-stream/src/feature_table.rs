//! Seqlock-protected SoA feature table in HugePage RAM.
//!
//! Each node gets a compact slot: a version counter, the feature vector, and a
//! stamp over both. Writers bump the version to odd, write features and stamp,
//! then set the next even version.
//!
//! A local reader re-loads the version after its copy. A remote one cannot, so
//! it checks the stamp instead, which is sound for one one-sided READ of the
//! slot however its bytes were ordered (see the RDMA reader contract on
//! [`FeatureTable::read_node`]).
//!
//! This table is backed by its own [`SlotRegion`] (not the UMEM), addressed by
//! node ID.
//! When RDMA is enabled, the memory is registered with the HCA so GPU nodes
//! can do one-sided reads at <5μs without waking the CPU.

use aether_mem::hooks::{MlockHook, NumaInterleaveHook};
use aether_mem::{MemoryHook, SlotRegion};
use aethergraph_core::{feature_payload_sum, feature_stamp};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};

/// Feature offset within a slot: `u64` head plus 8 bytes of pad. Owned by
/// `aethergraph-core` so host, wire, and device readers share one geometry.
const FEATURE_OFFSET: usize = aethergraph_core::FEATURE_SLOT_HEAD_BYTES;

/// Per-node slot layout:
/// ```text
/// [0..8]           head: AtomicU64, the version (odd=writing, even=ready, 0=uninit)
/// [8..16]          pad
/// [16..16+N]       features: [f32; feature_dim]   (N = feature_dim * 4)
/// [16+N+P..24+N+P] tail: AtomicU64, the stamp     (P = padding to 8-byte align)
/// ```
///
/// Logical slot size = 24 + N + P. The pad after the head keeps the payload
/// 16-byte aligned under the 64-byte stride below, which is what the device
/// gather's `ld.global.cs.v4.f32` requires; the stride rounding absorbs it for
/// every dim not already a multiple of 64, so it costs no DRAM.
///
/// There is no inter-field cache-line padding: head and tail sit directly
/// around the feature payload so a single one-sided RDMA READ of the slot
/// fetches all three. The stored stride (`schema.slot_size`)
/// rounds the compact size up to a 64-byte cache line — the table registers
/// one MR and addresses slots by offset, so page-strided slots would only
/// waste DRAM on dead padding. The gather reads only the live prefix of each
/// slot (through `tail_offset_in_slot + 8`).
pub struct FeatureTable {
    region: SlotRegion,
    node_count: usize,
    feature_dim: usize,
    /// Byte offset from slot start to the tail.
    tail_offset: usize,
}

/// Schema metadata for RDMA advertisement.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FeatureSchema {
    pub node_count: usize,
    pub feature_dim: usize,
    pub slot_size: usize,
    pub feature_offset_in_slot: usize,
    pub tail_offset_in_slot: usize,
}

/// Compute the stamp's offset for a given feature_dim.
///
/// tail_offset = `FEATURE_OFFSET` + feature_dim * 4, rounded up to 8-byte
/// alignment for the `AtomicU64`.
#[inline]
fn compute_tail_offset(feature_dim: usize) -> usize {
    aethergraph_core::feature_slot_tail_offset(feature_dim)
}

/// Compute raw slot size (before stride-rounding by the region).
#[inline]
fn compute_slot_size(feature_dim: usize) -> usize {
    aethergraph_core::feature_slot_size(feature_dim)
}

// Two adjacent f32 lanes travel as one u64 word with the first in the low
// half: little-endian layout, like every other wire structure in this crate.
#[cfg(target_endian = "big")]
compile_error!("feature_table's packed payload words assume a little-endian target");

/// One slot as the 64-bit words it is made of. Writers, local readers and the
/// NIC race on all of them by design, so every CPU access is atomic; the
/// payload's are relaxed and the versions arbitrate whether they count.
struct Slot<'a> {
    head: &'a AtomicU64,
    /// Lane pairs. An odd `feature_dim` leaves the last word's high half zero:
    /// it is the padding that 8-aligns the tail.
    payload: &'a [AtomicU64],
    tail: &'a AtomicU64,
}

/// `lanes` as the words a slot's payload holds: `lanes.len().div_ceil(2)` of
/// them.
#[inline]
fn payload_words(lanes: &[f32]) -> impl Iterator<Item = u64> {
    let (pairs, odd) = lanes.as_chunks::<2>();
    pairs
        .iter()
        .map(|[lo, hi]| u64::from(lo.to_bits()) | (u64::from(hi.to_bits()) << 32))
        .chain(odd.iter().map(|lane| u64::from(lane.to_bits())))
}

/// Unpack a slot's payload; the inverse of [`payload_words`].
#[inline]
fn load_payload(src: &[AtomicU64], dst: &mut [f32]) {
    let (pairs, odd) = dst.as_chunks_mut::<2>();
    let odd_word = src.get(pairs.len());
    for (word, lanes) in src.iter().zip(pairs) {
        let bits = word.load(Ordering::Relaxed);
        *lanes = [
            f32::from_bits(bits as u32),
            f32::from_bits((bits >> 32) as u32),
        ];
    }
    if let ([lane], Some(word)) = (odd, odd_word) {
        *lane = f32::from_bits(word.load(Ordering::Relaxed) as u32);
    }
}

impl FeatureTable {
    /// Allocate a new feature table of exactly `node_count` slots.
    /// `feature_dim` is the number of f32 features per node.
    ///
    /// Returns `None` if `node_count == 0`, `feature_dim == 0`, or the
    /// underlying allocation fails.
    pub fn new(
        node_count: usize,
        feature_dim: usize,
        extra_hooks: Vec<Box<dyn MemoryHook>>,
    ) -> Option<Self> {
        if node_count == 0 || feature_dim == 0 {
            return None;
        }

        let tail_offset = compute_tail_offset(feature_dim);
        let slot_size = compute_slot_size(feature_dim);

        // Interleave first, then lock: the table is read by every worker,
        // so spreading pages across memory controllers beats piling them
        // on the allocating thread's node (single-node machines no-op).
        // `extra_hooks` run last, so a caller-supplied placement hook
        // (e.g. `NumaBindHook` on the NIC's node for a DMA-served table)
        // overrides the interleave.
        let mut hooks: Vec<Box<dyn MemoryHook>> = vec![
            Box::new(NumaInterleaveHook::all_nodes()),
            Box::new(MlockHook::new()),
        ];
        hooks.extend(extra_hooks);

        // Slots pack at cache-line stride, not page stride: the table
        // registers one MR and addresses slots by offset, so per-slot page
        // alignment would only round a 3096-byte dim-768 slot up to 4096 —
        // ~25% of table DRAM spent on dead padding.
        let (region, hook_failures) = SlotRegion::new(
            node_count,
            slot_size,
            NonZeroUsize::new(aethergraph_core::FEATURE_SLOT_STRIDE_ALIGN),
            hooks,
        )
        .ok()?;
        for failure in &hook_failures {
            tracing::warn!(error = %failure, "feature table memory hook failed");
        }

        Some(Self {
            region,
            node_count,
            feature_dim,
            tail_offset,
        })
    }

    /// Write features for a node:
    ///
    /// 1. head → odd (signals "writer in progress")
    /// 2. copy features
    /// 3. tail → stamp of the next even version and these features
    /// 4. head → next even
    ///
    /// # Concurrency
    /// Writers to the *same* node serialize on the head CAS below: a second
    /// writer spins until the first restores an even head. Different nodes
    /// can be written concurrently without issue.
    pub fn write_node(&self, node: usize, features: &[f32]) {
        assert_eq!(
            features.len(),
            self.feature_dim,
            "features slice length {} != feature_dim {}",
            features.len(),
            self.feature_dim
        );

        let Slot {
            head,
            payload,
            tail,
        } = self.slot(node);
        // The payload's share needs no version, so it is summed before the
        // slot is claimed: readers wait only for the copy.
        let payload_sum = feature_payload_sum(payload_words(features));

        // Step 1: head even→odd via CAS. Same-node writers serialize here:
        // while another writer holds the head odd, spin until it releases.
        // AcqRel on success: Release orders prior writes before head goes
        // odd; Acquire orders this writer after the previous one's release.
        let mut prev = head.load(Ordering::Relaxed);
        let prev = loop {
            if prev & 1 != 0 {
                std::hint::spin_loop();
                prev = head.load(Ordering::Relaxed);
                continue;
            }
            match head.compare_exchange_weak(prev, prev + 1, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(p) => break p,
                Err(actual) => prev = actual,
            }
        };
        let target = prev + 2;
        // A release RMW orders only what precedes it: nothing keeps the
        // payload stores below from becoming visible before the odd head.
        // This fence does, for CPUs (pairing with the reader's acquire
        // fence) and for DMA readers alike.
        aether_mem::dma_release_fence();

        // Step 2: copy features.
        for (word, bits) in payload.iter().zip(payload_words(features)) {
            word.store(bits, Ordering::Relaxed);
        }
        tail.store(feature_stamp(target, payload_sum), Ordering::Relaxed);

        // Steps 3 and 4: the head announces everything before it. The fence
        // extends the store's Release ordering to device readers of the slot.
        aether_mem::dma_release_fence();
        head.store(target, Ordering::Release);
    }

    /// Read features for a node into `out`. Returns `true` if the node has been
    /// written at least once, `false` if uninitialized.
    ///
    /// Local readers MUST detect writes that overlap the feature copy, and an
    /// unchanged version before it is not enough: a writer that starts after
    /// the load leaves it unchanged while it rewrites the payload under the
    /// copy. The standard fix (used by the Linux kernel seqlock) is to RE-LOAD
    /// HEAD after the data copy: the writer fences between its head→odd RMW
    /// and its payload stores, and the reader fences between its payload loads
    /// and the re-load, so a copy that read any byte of a concurrent write sees
    /// that write's odd head (or a later version) on the re-load.
    ///
    /// # RDMA reader contract
    /// A remote HCA cannot re-load the head behind its payload copy, and the
    /// bytes of one slot READ may be fetched in any order: PCIe lets the
    /// responder's reads pass each other. What arrives can therefore mix any
    /// writes that overlapped it. A remote reader takes ONE READ of the slot
    /// through the tail and accepts the row iff
    ///   - the head is even and nonzero
    ///     ([`aethergraph_core::feature_slot_published`]), and
    ///   - the tail is the stamp ([`aethergraph_core::feature_stamp`]) of that
    ///     head and the payload received.
    ///
    /// Nothing about ordering, on either side, enters into it: bytes that are
    /// not exactly some published version match their stamp only if two 64-bit
    /// sums collide.
    pub fn read_node(&self, node: usize, out: &mut [f32]) -> bool {
        assert!(
            out.len() >= self.feature_dim,
            "out slice length {} < feature_dim {}",
            out.len(),
            self.feature_dim
        );

        let Slot { head, payload, .. } = self.slot(node);

        loop {
            let h1 = head.load(Ordering::Acquire);
            if h1 == 0 {
                return false; // never written
            }
            if h1 & 1 != 0 {
                std::hint::spin_loop();
                continue; // writer in progress
            }

            load_payload(payload, &mut out[..self.feature_dim]);

            // Without this fence, ARM/RISC-V can reorder the relaxed payload
            // loads past the re-load. It pairs with the writer's fence after
            // its head→odd RMW: a copy that read any of that writer's payload
            // cannot then load the old even head.
            std::sync::atomic::fence(Ordering::Acquire);
            if head.load(Ordering::Relaxed) == h1 {
                return true;
            }
            std::hint::spin_loop();
        }
    }

    /// Feature dimension.
    pub fn feature_dim(&self) -> usize {
        self.feature_dim
    }

    /// Number of nodes this table holds.
    pub fn node_count(&self) -> usize {
        self.node_count
    }

    /// Schema for RDMA advertisement.
    pub fn schema(&self) -> FeatureSchema {
        FeatureSchema {
            node_count: self.node_count,
            feature_dim: self.feature_dim,
            slot_size: self.region.slot_size(),
            feature_offset_in_slot: FEATURE_OFFSET,
            tail_offset_in_slot: self.tail_offset,
        }
    }

    /// Base address of the table (for RDMA registration).
    pub fn base_addr(&self) -> u64 {
        self.region.base_addr() as u64
    }

    /// Total allocated size.
    pub fn total_size(&self) -> usize {
        self.region.total_size()
    }

    /// `node`'s slot.
    ///
    /// # Panics
    /// Panics if `node` is out of range.
    #[inline]
    fn slot(&self, node: usize) -> Slot<'_> {
        assert!(
            node < self.node_count,
            "node {node} out of range (node_count {})",
            self.node_count
        );
        let words = self.tail_offset / 8 + 1;
        // SAFETY: the slot is `words` initialized u64s, 8-aligned (a 64-byte
        // stride from a page-aligned base), alive as long as `self`, and
        // reached by this process only through these atomics.
        let words = unsafe {
            std::slice::from_raw_parts(self.region.slot_ptr(node) as *const AtomicU64, words)
        };
        Slot {
            head: &words[0],
            payload: &words[FEATURE_OFFSET / 8..words.len() - 1],
            tail: &words[words.len() - 1],
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn write_then_read() {
        let table = FeatureTable::new(4, 8, vec![]).unwrap();
        let features = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        table.write_node(0, &features);

        let mut out = vec![0.0f32; 8];
        assert!(table.read_node(0, &mut out));
        assert_eq!(out, features);
    }

    /// An odd lane count shares its last word with the padding before the tail.
    #[test]
    fn odd_dims_round_trip_and_leave_the_versions_alone() {
        for dim in [1usize, 3, 5, 127] {
            let table = FeatureTable::new(2, dim, vec![]).unwrap();
            let features: Vec<f32> = (0..dim).map(|i| -(i as f32) - 0.5).collect();
            table.write_node(1, &features);
            let mut out = vec![0.0f32; dim];
            assert!(table.read_node(1, &mut out), "dim {dim}");
            assert_eq!(out, features, "dim {dim}");
            let slot = table.slot(1);
            assert_eq!(slot.payload.len(), dim.div_ceil(2));
            assert_eq!(slot.head.load(Ordering::Relaxed), 2);
            let sum = feature_payload_sum(payload_words(&features));
            assert_eq!(
                slot.tail.load(Ordering::Relaxed),
                feature_stamp(2, sum),
                "dim {dim}"
            );
            assert!(!table.read_node(0, &mut out), "neighbour stays unwritten");
        }
    }

    #[test]
    fn uninitialized_returns_false() {
        let table = FeatureTable::new(4, 8, vec![]).unwrap();
        let mut out = vec![0.0f32; 8];
        assert!(!table.read_node(0, &mut out));
    }

    #[test]
    fn multiple_nodes() {
        let table = FeatureTable::new(4, 4, vec![]).unwrap();

        let f0 = vec![1.0f32, 2.0, 3.0, 4.0];
        let f1 = vec![5.0f32, 6.0, 7.0, 8.0];
        table.write_node(0, &f0);
        table.write_node(1, &f1);

        let mut out = vec![0.0f32; 4];
        assert!(table.read_node(0, &mut out));
        assert_eq!(out, f0);

        assert!(table.read_node(1, &mut out));
        assert_eq!(out, f1);
    }

    #[test]
    fn overwrite() {
        let table = FeatureTable::new(4, 4, vec![]).unwrap();

        let f1 = vec![1.0f32, 2.0, 3.0, 4.0];
        let f2 = vec![10.0f32, 20.0, 30.0, 40.0];
        table.write_node(0, &f1);
        table.write_node(0, &f2);

        let mut out = vec![0.0f32; 4];
        assert!(table.read_node(0, &mut out));
        assert_eq!(out, f2);
    }

    #[test]
    fn schema_correct() {
        let table = FeatureTable::new(100, 768, vec![]).unwrap();
        let schema = table.schema();
        assert_eq!(schema.node_count, 100);
        assert_eq!(schema.feature_dim, 768);
        assert_eq!(schema.feature_offset_in_slot, 16);
        // 768 * 4 = 3072, 16 + 3072 = 3088, aligned to 8 = 3088
        assert_eq!(schema.tail_offset_in_slot, 3088);
    }

    #[test]
    fn tail_offset_alignment() {
        // Even feature_dim (common for GNN): N is divisible by 8, no padding
        assert_eq!(compute_tail_offset(128), 16 + 128 * 4); // 528
        assert_eq!(compute_tail_offset(256), 16 + 256 * 4); // 1040
        assert_eq!(compute_tail_offset(512), 16 + 512 * 4); // 2064
        assert_eq!(compute_tail_offset(768), 16 + 768 * 4); // 3088

        // Odd feature_dim: needs padding to 8-byte align
        // feature_dim=3: after_features = 16 + 12 = 28, round to 32
        assert_eq!(compute_tail_offset(3), 32);
        // feature_dim=5: after_features = 16 + 20 = 36, round to 40
        assert_eq!(compute_tail_offset(5), 40);
    }

    #[test]
    fn common_cuh_matches_core_layout() {
        // Nothing but this test connects the device constants to the host
        // ones. Ungated on purpose: drift fails the default Linux job, not
        // only a run on a box with a GPU.
        let cuh = include_str!("gpu/kernels/common.cuh");
        let define = |name: &str| -> usize {
            let needle = format!("#define {name} ");
            cuh.lines()
                .find_map(|l| l.trim().strip_prefix(&needle))
                .unwrap_or_else(|| panic!("common.cuh must define {name}"))
                .trim()
                .parse()
                .unwrap_or_else(|_| panic!("{name} is an integer"))
        };
        assert_eq!(
            define("AETHER_FEATURE_OFFSET"),
            FEATURE_OFFSET,
            "drifted from aethergraph_core::FEATURE_SLOT_HEAD_BYTES"
        );
        assert_eq!(
            define("AETHER_QUANT_BLOCK"),
            aethergraph_core::BlockScaledI8::BLOCK,
            "drifted from aethergraph_core::BlockScaledI8::BLOCK"
        );
    }

    /// The device computes the same answers from the same file in
    /// `tests/kernels/host_exec.cpp`, so the two stamps cannot drift apart.
    #[test]
    fn stamp_matches_the_known_answers() {
        let kat = include_str!("../tests/kernels/stamp_kat.inc");
        let mut checked = 0;
        for line in kat.lines() {
            let Some(args) = line.strip_prefix("STAMP_KAT(") else {
                continue;
            };
            let args: Vec<&str> = args.trim_end_matches(')').split(", ").collect();
            let [version, dim, first, want] = args[..] else {
                panic!("four fields: {line}");
            };
            let version: u64 = version.trim_end_matches("ull").parse().unwrap();
            let dim: usize = dim.parse().unwrap();
            let first: f32 = first.trim_end_matches('f').parse().unwrap();
            let want = want.trim_start_matches("0x").trim_end_matches("ull");
            let want = u64::from_str_radix(want, 16).unwrap();
            let row: Vec<f32> = (0..dim).map(|i| first + i as f32).collect();
            let got = feature_stamp(version, feature_payload_sum(payload_words(&row)));
            assert_eq!(got, want, "{line}");
            checked += 1;
        }
        assert_eq!(checked, 12, "every line parsed");
    }

    #[test]
    fn payload_base_is_sixteen_byte_aligned() {
        // What licenses `ld.global.cs.v4.f32`: a 64-byte stride plus a
        // 16-byte head keeps every payload base 16-aligned, at every dim.
        for dim in [1usize, 3, 4, 5, 128, 768] {
            let table = FeatureTable::new(8, dim, vec![]).unwrap();
            let schema = table.schema();
            assert_eq!(schema.slot_size % 16, 0, "stride for dim {dim}");
            assert_eq!(
                schema.feature_offset_in_slot % 16,
                0,
                "offset for dim {dim}"
            );
            assert_eq!(table.base_addr() % 16, 0, "base for dim {dim}");
        }
    }

    #[test]
    fn slot_size_computation() {
        // feature_dim=4: tail_offset = 16 + 16 = 32, slot_size = 32 + 8 = 40
        assert_eq!(compute_slot_size(4), 40);
        // feature_dim=768: tail_offset = 3088, slot_size = 3096
        assert_eq!(compute_slot_size(768), 3096);
    }

    #[test]
    fn each_write_advances_the_version_and_restamps() {
        let table = FeatureTable::new(4, 4, vec![]).unwrap();
        let features = vec![1.0f32, 2.0, 3.0, 4.0];
        let sum = feature_payload_sum(payload_words(&features));

        table.write_node(0, &features);
        let Slot { head, tail, .. } = table.slot(0);
        assert_eq!(head.load(Ordering::Relaxed), 2);
        assert_eq!(tail.load(Ordering::Relaxed), feature_stamp(2, sum));

        table.write_node(0, &features);
        assert_eq!(head.load(Ordering::Relaxed), 4);
        assert_eq!(tail.load(Ordering::Relaxed), feature_stamp(4, sum));
    }
}
