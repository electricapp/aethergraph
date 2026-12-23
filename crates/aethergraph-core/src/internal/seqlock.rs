//! The feature slot: geometry, version rule and row stamp, shared by the host
//! table, the RDMA wire format, and the device readers.
//!
//! It lives here so hosts without CUDA or `libibverbs` still compile against
//! one definition. `common.cuh` mirrors it for the device; drift fails
//! `aether-stream`'s `common_cuh_matches_core_layout` and the known answers in
//! `tests/kernels/stamp_kat.inc`, which both sides compute.

/// Whether a head version belongs to a published row: some write finished
/// (nonzero) and none is under way (even).
#[must_use]
pub const fn feature_slot_published(head: u64) -> bool {
    head != 0 && head & 1 == 0
}

/// One 64-bit word's share of a row's stamp: the SplitMix64 finalizer over the
/// word keyed by its position.
///
/// Shares are summed, so lanes can add theirs in any order. The finalizer is a
/// bijection, which makes a change to one word certain to change the stamp, and
/// mixes well enough that changes to several cancel only by chance. A cheaper
/// mix does not: with a single multiply, two flipped signs cancel every time.
#[inline]
#[must_use]
pub const fn feature_stamp_word(position: u64, word: u64) -> u64 {
    stamp_mix(word ^ position.wrapping_mul(STAMP_KEY_STEP))
}

/// Distance between the keys of adjacent positions.
const STAMP_KEY_STEP: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline]
const fn stamp_mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The payload's share of a row's stamp. `words` are the row's `f32` lanes in
/// pairs, the first in the low half; an odd last lane pairs with zero.
#[inline]
#[must_use]
pub fn feature_payload_sum(words: impl Iterator<Item = u64>) -> u64 {
    // `feature_stamp_word` at positions 1, 2, …, with the key stepped rather
    // than multiplied out, which saves one of three multiplies.
    let (mut key, mut sum) = (0u64, 0u64);
    words.for_each(|word| {
        key = key.wrapping_add(STAMP_KEY_STEP);
        sum = sum.wrapping_add(stamp_mix(word ^ key));
    });
    sum
}

/// The stamp a slot's tail carries for `version` of a row whose payload sums to
/// `payload_sum`.
///
/// A reader that got the slot's bytes in any order, from any mix of writes,
/// accepts them iff the head is [published](feature_slot_published) and the
/// tail equals the stamp of that head and that payload.
#[inline]
#[must_use]
pub const fn feature_stamp(version: u64, payload_sum: u64) -> u64 {
    payload_sum.wrapping_add(feature_stamp_word(0, version))
}

/// Bytes from slot start to the feature payload: `u64` head plus 8 of pad.
///
/// The pad puts the payload on a 16-byte boundary inside a slot whose stride
/// is a multiple of 64, which is what licenses `ld.global.*.v4` in the device
/// gather — whole sectors, a quarter of the instructions.
pub const FEATURE_SLOT_HEAD_BYTES: usize = 16;

/// Byte offset from slot start to the `u64` tail, the row's stamp.
#[must_use]
pub const fn feature_slot_tail_offset(feature_dim: usize) -> usize {
    let after_features = FEATURE_SLOT_HEAD_BYTES + feature_dim * size_of::<f32>();
    after_features.next_multiple_of(8)
}

/// Compact slot size, before the table rounds the stride to a cache line.
#[must_use]
pub const fn feature_slot_size(feature_dim: usize) -> usize {
    feature_slot_tail_offset(feature_dim) + 8
}

/// Slot stride alignment. One cache line, not one page: the table registers
/// a single MR and addresses slots by offset, so page-strided slots would
/// only spend DRAM on dead padding.
pub const FEATURE_SLOT_STRIDE_ALIGN: usize = 64;

/// Distance between consecutive slots in a table or staging region. Anything
/// staging for the device gather uses this: a multiple of 64, so every slot's
/// payload base stays 16-aligned.
#[must_use]
pub const fn feature_slot_stride(feature_dim: usize) -> usize {
    feature_slot_size(feature_dim).next_multiple_of(FEATURE_SLOT_STRIDE_ALIGN)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(lo: f32, hi: f32) -> u64 {
        u64::from(lo.to_bits()) | u64::from(hi.to_bits()) << 32
    }

    /// `words` lane pairs of `lane(i)`.
    fn row(words: usize, lane: impl Fn(usize) -> f32) -> Vec<u64> {
        (0..words)
            .map(|w| pair(lane(2 * w), lane(2 * w + 1)))
            .collect()
    }

    fn stamp(version: u64, payload: &[u64]) -> u64 {
        feature_stamp(version, feature_payload_sum(payload.iter().copied()))
    }

    /// Pairs of rows whose torn mixes a weak mixer confuses: repeated values,
    /// cancelling differences, a lone word that moves.
    fn structured_pairs(words: usize, s: f32) -> [[Vec<u64>; 2]; 6] {
        [
            [row(words, |_| s), row(words, |_| s + 1.0)],
            [row(words, |_| 0.0), row(words, |_| s)],
            [row(words, |i| s + i as f32), row(words, |i| -s - i as f32)],
            [
                row(words, |_| s),
                row(words, |i| if i % 2 == 1 { -s } else { s }),
            ],
            [
                row(words, |i| s + i as f32),
                row(words, |i| s + 1.0 + i as f32),
            ],
            [
                row(words, |i| f32::from(i == 3) * s),
                row(words, |i| f32::from(i == 6) * s),
            ],
        ]
    }

    #[test]
    fn only_even_nonzero_heads_are_published() {
        assert!(feature_slot_published(2));
        assert!(!feature_slot_published(0));
        assert!(!feature_slot_published(3));
    }

    /// Every way a reader can assemble a slot out of three successive writes —
    /// head, tail and each payload word from any of them, so any delivery order
    /// at all — is either refused or is a row some write published.
    #[test]
    fn no_mix_of_three_writes_is_accepted() {
        const WORDS: usize = 5;
        let mut accepted = 0;
        for step in 1..=40 {
            for [a, b] in structured_pairs(WORDS, step as f32 * 0.25) {
                // The last write restores the first one's values, whole or in
                // part: the pattern that fools a comparison of two reads.
                let mut part = b.clone();
                part[..2].copy_from_slice(&a[..2]);
                for third in [a.clone(), part] {
                    let writes = [(2u64, &a), (4, &b), (6, &third)];
                    let tails = writes.map(|(v, p)| stamp(v, p));
                    for mix in 0..3usize.pow(WORDS as u32 + 2) {
                        let pick = |place: u32| mix / 3usize.pow(place) % 3;
                        let (head, tail) = (writes[pick(0)].0, tails[pick(1)]);
                        let got: Vec<u64> = (0..WORDS)
                            .map(|w| writes[pick(w as u32 + 2)].1[w])
                            .collect();
                        if tail == stamp(head, &got) {
                            accepted += 1;
                            assert!(
                                writes.iter().any(|&(v, p)| v == head && *p == got),
                                "accepted version {head} with a row it never had: {got:x?}"
                            );
                        }
                    }
                }
            }
        }
        assert!(accepted >= 40 * 6 * 2 * 3, "clean rows must be accepted");
    }

    /// A torn mix passes no more often than chance: over structured rows, any
    /// 16 bits of the stamp agree about once in 65536, so all 64 agree about
    /// once in 2^64.
    #[test]
    fn torn_mixes_agree_only_by_chance() {
        const WORDS: usize = 12;
        for family in 0..6 {
            let (mut mixes, mut agree) = (0u32, [0u32; 4]);
            for step in 1..=100 {
                let [old, new] = &structured_pairs(WORDS, step as f32 * 0.5)[family];
                let want = stamp(4, new);
                for keep in 1u32..1 << WORDS {
                    let torn: Vec<u64> = (0..WORDS)
                        .map(|w| if keep >> w & 1 == 1 { old[w] } else { new[w] })
                        .collect();
                    if torn == *new {
                        continue;
                    }
                    let diff = stamp(4, &torn) ^ want;
                    assert_ne!(diff, 0, "family {family}: torn row accepted");
                    mixes += 1;
                    for (k, n) in agree.iter_mut().enumerate() {
                        *n += u32::from(diff >> (16 * k) & 0xffff == 0);
                    }
                }
            }
            // About 6 expected per window over 400k mixes.
            let bound = mixes / 65536 + 25;
            assert!(
                agree.iter().all(|&n| n < bound),
                "family {family}: {agree:?} of {mixes}"
            );
        }
    }

    /// The word mix is a bijection, so a tear confined to one word never passes.
    #[test]
    fn a_single_changed_word_always_changes_the_stamp() {
        // Undo each step: x ^= x >> k by repeated shifts, x *= m by m's inverse.
        let unshift = |x: u64, k: u32| {
            let mut y = x;
            for _ in 0..64 / k {
                y = x ^ (y >> k);
            }
            y
        };
        let inverse = |m: u64| {
            (0..6).fold(m, |i, _| {
                i.wrapping_mul(2u64.wrapping_sub(m.wrapping_mul(i)))
            })
        };
        let mut word = 1u64;
        for position in 0..1000u64 {
            word = word.wrapping_mul(0xD134_2543_DE82_EF95).wrapping_add(1);
            let mut x = unshift(feature_stamp_word(position, word), 31);
            x = unshift(x.wrapping_mul(inverse(0x94D0_49BB_1331_11EB)), 27);
            x = unshift(x.wrapping_mul(inverse(0xBF58_476D_1CE4_E5B9)), 30);
            assert_eq!(x ^ position.wrapping_mul(0x9E37_79B9_7F4A_7C15), word);
        }
    }

    #[test]
    fn words_are_told_apart_by_position() {
        let (a, b) = (pair(1.0, 2.0), pair(3.0, 4.0));
        assert_ne!(stamp(2, &[a, b]), stamp(2, &[b, a]));
        assert_ne!(stamp(2, &[a]), stamp(2, &[a, 0]));
        assert_ne!(stamp(2, &[a]), stamp(4, &[a]));
        let shares = feature_stamp_word(1, a).wrapping_add(feature_stamp_word(2, b));
        assert_eq!(feature_payload_sum([a, b].into_iter()), shares);
    }

    #[test]
    fn payload_is_sixteen_byte_aligned_within_the_slot_stride() {
        // What `ld.global.cs.v4.u32` needs: a stride keeping every slot base
        // 16-aligned, and a head keeping every payload base 16-aligned in it.
        assert_eq!(FEATURE_SLOT_STRIDE_ALIGN % 16, 0);
        assert_eq!(FEATURE_SLOT_HEAD_BYTES % 16, 0);
        for dim in [1usize, 3, 4, 5, 128, 256, 768] {
            let stride = feature_slot_stride(dim);
            assert_eq!(stride % 16, 0, "stride for dim {dim}");
            assert!(stride >= feature_slot_size(dim));
        }
    }

    #[test]
    fn tail_offset_clears_the_payload_and_stays_eight_aligned() {
        for dim in [1usize, 3, 4, 5, 128, 256, 768] {
            let tail = feature_slot_tail_offset(dim);
            assert!(tail >= FEATURE_SLOT_HEAD_BYTES + dim * 4);
            assert_eq!(tail % 8, 0);
            assert_eq!(feature_slot_size(dim), tail + 8);
        }
        assert_eq!(feature_slot_tail_offset(768), 16 + 768 * 4);
        assert_eq!(feature_slot_tail_offset(3), 32);
    }
}
