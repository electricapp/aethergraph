//! Succinct integer sequence codecs backing the compressed CSR format.
//!
//! The compressed graph file (see `internal::compressed_graph`) stores the
//! two CSR arrays through these codecs:
//!
//! - [`EliasFano`] stores a monotone sequence in ~`2 + ceil(log2(u/n))`
//!   bits per element — the encoding for the offsets array, which is a
//!   prefix-sum and therefore always monotone.
//! - [`StreamVByte`] delta-encodes a sequence into a control stream plus a
//!   byte stream — the encoding for the edges array, where a step to a
//!   nearby neighbor, up or down, takes one or two bytes.
//!
//! Both are pure integer algorithms with no platform or hardware
//! dependency; they run and are tested everywhere, and decode in parallel
//! chunks. Each type also defines its own little-endian wire format
//! ([`EliasFano::write_into`] / [`EliasFano::read_from`], and the
//! [`StreamVByte`] equivalents) so the file format has exactly one
//! serializer per codec.

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::borrow::Cow;
use std::io::Write;

/// Run `work` over `tasks`, on rayon only when there is more than one.
fn run_tasks<T: Send, R: Send>(tasks: Vec<T>, work: impl Fn(T) -> R + Send + Sync) -> Vec<R> {
    if tasks.len() > 1 {
        tasks.into_par_iter().map(work).collect()
    } else {
        tasks.into_iter().map(work).collect()
    }
}

/// A run of `u64` words, native or still little-endian file bytes.
pub(crate) trait Words: Sync {
    fn count(&self) -> usize;
    fn word(&self, i: usize) -> u64;
}

impl Words for [u64] {
    fn count(&self) -> usize {
        self.len()
    }
    #[inline(always)]
    fn word(&self, i: usize) -> u64 {
        self[i]
    }
}

impl Words for [[u8; 8]] {
    fn count(&self) -> usize {
        self.len()
    }
    #[inline(always)]
    fn word(&self, i: usize) -> u64 {
        u64::from_le_bytes(self[i])
    }
}

/// Elias-Fano encoding of a monotone non-decreasing `u64` sequence.
///
/// Each value splits into `low_bits` low bits (stored verbatim, packed)
/// and the remaining high bits (stored as a unary gap sequence in a bit
/// vector). Space is close to the information-theoretic minimum for a
/// sorted set, and [`Self::get`] reconstructs any element in constant
/// time by a select over the high-bits vector.
#[derive(Debug, Clone)]
pub struct EliasFano {
    /// Number of stored elements.
    len: usize,
    /// Bits taken from the low end of each value.
    low_bits: u32,
    /// Packed low parts, `low_bits` each, little-endian bit order.
    low: Vec<u64>,
    /// High-bits unary sequence: for element i with high part h_i, a set
    /// bit sits at position `h_i + i`. Reading element i means finding the
    /// (i+1)-th set bit.
    high: Vec<u64>,
    /// Largest value stored (for `low_bits` reconstruction / bounds).
    universe: u64,
}

impl EliasFano {
    /// Encode `values`, which must be sorted non-decreasing.
    ///
    /// # Panics
    /// Panics if `values` is not sorted — the encoding is meaningless for
    /// an unsorted input and a silent wrong answer is worse than a loud
    /// failure at build time.
    pub fn encode(values: &[u64]) -> Self {
        for w in values.windows(2) {
            assert!(w[0] <= w[1], "EliasFano requires a sorted sequence");
        }
        let len = values.len();
        let universe = values.last().copied().unwrap_or(0);

        // Classic Elias-Fano low-bit count: floor(log2(u/n)), which
        // balances the low-array and high-array sizes.
        let low_bits = if len == 0 || universe < len as u64 {
            0
        } else {
            (universe / len as u64).ilog2()
        };

        let mut low = BitWriter::new();
        let high_len = len + (universe >> low_bits) as usize + 1;
        let mut high = vec![0u64; high_len.div_ceil(64)];

        let low_mask = if low_bits == 0 {
            0
        } else {
            (1u64 << low_bits) - 1
        };
        for (i, &v) in values.iter().enumerate() {
            if low_bits > 0 {
                low.push_bits(v & low_mask, low_bits);
            }
            let high_pos = (v >> low_bits) as usize + i;
            high[high_pos / 64] |= 1u64 << (high_pos % 64);
        }

        Self {
            len,
            low_bits,
            low: low.into_words(),
            high,
            universe,
        }
    }

    /// Number of encoded elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the sequence is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The largest value stored.
    pub fn universe(&self) -> u64 {
        self.universe
    }

    /// Low-bit width used by the encoding (device decoders need this).
    pub fn low_bits(&self) -> u32 {
        self.low_bits
    }

    /// Packed low parts (`low_bits` each, little-endian bit order).
    pub fn low_words(&self) -> &[u64] {
        &self.low
    }

    /// High-bits unary bitvector words.
    pub fn high_words(&self) -> &[u64] {
        &self.high
    }

    /// The `i`-th element, or `None` for `i >= len`.
    ///
    /// `select` walks the high-bits words from the start, so this is
    /// O(i/64) — fine for a probe, wrong for a full decode. Use
    /// [`Self::to_vec`], which is one linear pass, to read the sequence.
    pub fn get(&self, i: usize) -> Option<u64> {
        if i >= self.len {
            return None;
        }
        // The position of the (i+1)-th set bit minus i is the high part.
        let high_part = (self.select(i) - i) as u64;
        Some((high_part << self.low_bits) | read_low(self.low.as_slice(), self.low_bits, i))
    }

    /// Decode every element into a freshly allocated vector.
    pub fn to_vec(&self) -> Vec<u64> {
        let mut out = vec![0; self.len];
        self.decode_into(&mut out);
        out
    }

    /// Decode every element into `out`, which must hold exactly
    /// [`Self::len`] elements.
    ///
    /// # Panics
    /// Panics if `out.len() != self.len()`.
    pub fn decode_into(&self, out: &mut [u64]) {
        assert_eq!(out.len(), self.len, "decode target length");
        self.view()
            .decode_into(out)
            .expect("encode and read_from only build decodable sequences");
    }

    fn view(&self) -> EliasFanoView<'_, [u64]> {
        EliasFanoView {
            len: self.len,
            low_bits: self.low_bits,
            universe: self.universe,
            low: &self.low,
            high: &self.high,
        }
    }

    /// Total heap bytes of the two backing arrays — for reporting the
    /// achieved bits-per-element.
    pub fn heap_bytes(&self) -> usize {
        self.low.len() * 8 + self.high.len() * 8
    }

    /// Serialize into `out` as little-endian:
    /// `len u64 | universe u64 | low_bits u32 | low word count u64 |
    /// low words | high word count u64 | high words`.
    pub fn write_into(&self, out: &mut Vec<u8>) {
        self.write_to(out).expect("writing to a Vec cannot fail");
    }

    /// [`Self::write_into`] for any byte sink.
    pub(crate) fn write_to(&self, out: &mut impl Write) -> std::io::Result<()> {
        out.write_all(&(self.len as u64).to_le_bytes())?;
        out.write_all(&self.universe.to_le_bytes())?;
        out.write_all(&self.low_bits.to_le_bytes())?;
        for words in [&self.low, &self.high] {
            out.write_all(&(words.len() as u64).to_le_bytes())?;
            out.write_all(words_as_le_bytes(words))?;
        }
        Ok(())
    }

    /// Parse one serialized sequence from the front of `bytes`, returning
    /// it and the number of bytes consumed.
    ///
    /// The result upholds everything [`Self::encode`] guarantees: word
    /// counts sized for `len` and `universe`, exactly `len` set bits, and a
    /// decoded sequence that is non-decreasing and ends at `universe`. A
    /// returned value is therefore a sorted sequence bounded by
    /// [`Self::universe`], and [`Self::to_vec`] / [`Self::get`] run without
    /// further checks. One O(len) pass verifies the ordering.
    pub fn read_from(bytes: &[u8]) -> Result<(Self, usize)> {
        let (view, consumed) = EliasFanoView::read_from(bytes)?;
        view.decode_into(&mut vec![0; view.len])?;
        let owned = |words: &[[u8; 8]]| words.iter().map(|w| u64::from_le_bytes(*w)).collect();
        Ok((
            Self {
                len: view.len,
                low_bits: view.low_bits,
                low: owned(view.low),
                high: owned(view.high),
                universe: view.universe,
            },
            consumed,
        ))
    }

    /// Position of the `(rank+1)`-th set bit in `high`.
    fn select(&self, rank: usize) -> usize {
        let mut remaining = rank as i64;
        for (word_idx, &word) in self.high.iter().enumerate() {
            let ones = i64::from(word.count_ones());
            if remaining < ones {
                // The target bit is in this word: skip `remaining` set bits.
                let mut w = word;
                for _ in 0..remaining {
                    w &= w - 1; // clear lowest set bit
                }
                return word_idx * 64 + w.trailing_zeros() as usize;
            }
            remaining -= ones;
        }
        unreachable!("select rank {rank} exceeds stored ones")
    }
}

/// An Elias-Fano sequence borrowing its words, usually from file bytes.
/// Its size fields agree with its words and it holds exactly `len` set
/// bits; [`Self::decode_into`] proves the ordering.
pub(crate) struct EliasFanoView<'a, W: ?Sized> {
    len: usize,
    low_bits: u32,
    universe: u64,
    low: &'a W,
    high: &'a W,
}

impl<'a> EliasFanoView<'a, [[u8; 8]]> {
    /// Parse the record at the front of `bytes`, returning it and the
    /// number of bytes it occupies.
    pub(crate) fn read_from(bytes: &'a [u8]) -> Result<(Self, usize)> {
        let mut r = ByteReader::new(bytes);
        let len = usize::try_from(r.u64()?).context("EF len")?;
        let universe = r.u64()?;
        let low_bits = r.u32()?;
        ensure!(low_bits < 64, "EF low_bits {low_bits} out of range");
        let low = r.words().context("EF low words")?;
        let high = r.words().context("EF high words")?;

        let expect_low_words = len
            .checked_mul(low_bits as usize)
            .context("EF low array size overflows")?
            .div_ceil(64);
        ensure!(
            low.len() >= expect_low_words,
            "EF low array truncated: {} words, need {expect_low_words}",
            low.len()
        );
        let ones: usize = high
            .iter()
            .map(|w| u64::from_le_bytes(*w).count_ones() as usize)
            .sum();
        ensure!(
            ones == len,
            "EF high array has {ones} set bits for {len} elements"
        );
        Ok((
            Self {
                len,
                low_bits,
                universe,
                low,
                high,
            },
            r.consumed(),
        ))
    }
}

impl<W: Words + ?Sized> EliasFanoView<'_, W> {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Decode every element into `out`, which holds exactly `len`
    /// elements. Errors unless the sequence is non-decreasing and ends at
    /// its declared universe.
    pub(crate) fn decode_into(&self, out: &mut [u64]) -> Result<()> {
        /// High-bits words per task: at least 32K elements in an encoded
        /// sequence, whose high array is about half ones.
        const TASK_WORDS: usize = 1024;

        // Each task's first element index is the number of set bits before
        // it, so tasks decode independently into disjoint output slices.
        let mut tasks = Vec::with_capacity(self.high.count().div_ceil(TASK_WORDS));
        let mut rest = out;
        let mut start = 0;
        for first_word in (0..self.high.count()).step_by(TASK_WORDS) {
            let words = first_word..(first_word + TASK_WORDS).min(self.high.count());
            let ones: usize = words
                .clone()
                .map(|w| self.high.word(w).count_ones() as usize)
                .sum();
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(ones);
            tasks.push((words, start, head));
            rest = tail;
            start += ones;
        }
        // Each task yields its first and last value, for the seams.
        let ends: Vec<Result<Option<(u64, u64)>>> = run_tasks(tasks, |(words, start, out)| {
            self.decode_words(words, start, out)?;
            Ok(out.first().copied().zip(out.last().copied()))
        });

        let mut prev = 0;
        for end in ends {
            if let Some((first, last)) = end? {
                ensure!(
                    prev <= first,
                    "EF sequence decreases between {prev} and {first}"
                );
                prev = last;
            }
        }
        ensure!(
            prev == self.universe,
            "EF last element {prev} disagrees with universe {}",
            self.universe
        );
        Ok(())
    }

    /// Decode the elements whose set bits lie in `words`; the first of them
    /// is element `start`, and `out` holds one slot per set bit.
    fn decode_words(
        &self,
        words: std::ops::Range<usize>,
        start: usize,
        out: &mut [u64],
    ) -> Result<()> {
        // A high part past this would overflow the shift below.
        let max_high = self.universe >> self.low_bits;
        let mut prev = 0;
        let mut k = 0;
        for word_idx in words {
            let mut w = self.high.word(word_idx);
            while w != 0 {
                let i = start + k;
                let high_part = (word_idx * 64 + w.trailing_zeros() as usize - i) as u64;
                w &= w - 1;
                ensure!(
                    high_part <= max_high,
                    "EF element {i} exceeds universe {}",
                    self.universe
                );
                let v = (high_part << self.low_bits) | read_low(self.low, self.low_bits, i);
                ensure!(prev <= v, "EF sequence decreases at element {i}");
                out[k] = v;
                prev = v;
                k += 1;
            }
        }
        Ok(())
    }
}

/// Read the `low_bits`-wide low part of element `i`.
#[inline(always)]
fn read_low<W: Words + ?Sized>(low: &W, low_bits: u32, i: usize) -> u64 {
    if low_bits == 0 {
        return 0;
    }
    let bit = i * low_bits as usize;
    let (word, off) = (bit / 64, (bit % 64) as u32);
    let mask = (1u64 << low_bits) - 1;
    let value = low.word(word) >> off;
    if off + low_bits <= 64 {
        value & mask
    } else {
        (value | (low.word(word + 1) << (64 - off))) & mask
    }
}

/// View words as their little-endian serialization.
fn words_as_le_bytes(words: &[u64]) -> &[u8] {
    const {
        assert!(
            cfg!(target_endian = "little"),
            "graph files are little-endian"
        );
    };
    bytemuck::cast_slice(words)
}

/// Little-endian bit packer used to build the Elias-Fano low array.
struct BitWriter {
    words: Vec<u64>,
    bit_len: usize,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            words: Vec::new(),
            bit_len: 0,
        }
    }

    fn push_bits(&mut self, value: u64, bits: u32) {
        if bits == 0 {
            return;
        }
        let word = self.bit_len / 64;
        let off = self.bit_len % 64;
        if word >= self.words.len() {
            self.words.push(0);
        }
        self.words[word] |= value << off;
        if off + bits as usize > 64 {
            // Spilled into the next word.
            self.words.push(value >> (64 - off));
        }
        self.bit_len += bits as usize;
    }

    fn into_words(self) -> Vec<u64> {
        self.words
    }
}

/// Data bytes a full control byte (four tags) calls for.
const GROUP_BYTES: [u8; 256] = {
    let mut table = [0; 256];
    let mut tags = 0;
    while tags < 256 {
        table[tags] = (4 + (tags & 3) + ((tags >> 2) & 3) + ((tags >> 4) & 3) + (tags >> 6)) as u8;
        tags += 1;
    }
    table
};

/// Data bytes called for by control bytes whose four tags are all in use.
fn full_group_bytes(control: &[u8]) -> usize {
    control
        .iter()
        .map(|&tags| usize::from(GROUP_BYTES[usize::from(tags)]))
        .sum()
}

/// StreamVByte codec: delta-encode a `u32` sequence into a control stream
/// (2 bits per value = byte length 1–4) and a data stream (that many
/// little-endian bytes). Deltas run across the whole sequence and are
/// zigzag-coded, so a value costs by its distance from the one before it.
///
/// The control stream covers exactly `len - 1` deltas and the data stream
/// holds exactly the bytes its tags call for. Streams parsed from a file
/// borrow its bytes.
#[derive(Debug, Clone, Default)]
pub struct StreamVByte<'a> {
    /// Number of encoded values.
    len: usize,
    /// First value; deltas are relative to it (0 when empty).
    first: u32,
    /// Two control bits per delta, packed four to a byte.
    control: Cow<'a, [u8]>,
    /// Variable-length little-endian delta bytes.
    data: Cow<'a, [u8]>,
}

/// Control bytes per task: 64K deltas.
const TASK_GROUPS: usize = 1 << 14;

impl StreamVByte<'static> {
    /// Delta-encode `values`. Deltas are wrapping, so any `u32` sequence
    /// round-trips exactly through [`Self::decode`]'s wrapping running sum.
    pub fn encode_deltas(values: &[u32]) -> Self {
        let Some((&first, rest)) = values.split_first() else {
            return Self::default();
        };
        // Tag positions depend only on the delta's index, so tasks of whole
        // control bytes encode independently and concatenate.
        let deltas = TASK_GROUPS * 4;
        let tasks: Vec<_> = rest
            .chunks(deltas)
            .enumerate()
            .map(|(c, chunk)| (values[c * deltas], chunk))
            .collect();
        let parts = run_tasks(tasks, |(prev, chunk)| encode_groups(prev, chunk));
        let data_len = parts.iter().map(|(_, data)| data.len()).sum();
        let mut control = Vec::with_capacity(rest.len().div_ceil(4));
        let mut data = Vec::with_capacity(data_len);
        for (c, d) in parts {
            control.extend_from_slice(&c);
            data.extend_from_slice(&d);
        }
        Self {
            len: values.len(),
            first,
            control: Cow::Owned(control),
            data: Cow::Owned(data),
        }
    }
}

/// A wrapping difference with its sign moved to the low bit, so a small
/// step is a small number in either direction.
#[inline]
fn zigzag(delta: u32) -> u32 {
    (delta << 1) ^ (delta as i32 >> 31) as u32
}

/// Undoes [`zigzag`].
#[inline(always)]
fn unzigzag(coded: u32) -> u32 {
    (coded >> 1) ^ (coded & 1).wrapping_neg()
}

/// Control and data bytes of `values`, whose predecessor is `prev`.
fn encode_groups(mut prev: u32, values: &[u32]) -> (Vec<u8>, Vec<u8>) {
    let mut control = Vec::with_capacity(values.len().div_ceil(4));
    let mut data = Vec::with_capacity(values.len() * 4);
    for group in values.chunks(4) {
        let mut tags = 0;
        for (k, &v) in group.iter().enumerate() {
            let delta = zigzag(v.wrapping_sub(prev));
            let (nbytes, tag) = svb_len(delta);
            let end = data.len() + nbytes;
            data.extend_from_slice(&delta.to_le_bytes());
            data.truncate(end);
            tags |= tag << (k * 2);
            prev = v;
        }
        control.push(tags);
    }
    (control, data)
}

/// Decode `out.len()` deltas onto the running sum `acc`, returning the
/// final sum. `data` starts at the first delta's bytes and may extend past
/// the last one's.
fn decode_groups(control: &[u8], data: &[u8], out: &mut [u32], mut acc: u32) -> u32 {
    let mut pos = 0;
    for (&tags, group) in control.iter().zip(out.chunks_mut(4)) {
        for (k, slot) in group.iter_mut().enumerate() {
            let nbytes = usize::from((tags >> (k * 2)) & 3) + 1;
            acc = acc.wrapping_add(unzigzag(load_delta(&data[pos..], nbytes)));
            *slot = acc;
            pos += nbytes;
        }
    }
    acc
}

/// The little-endian value in the first `nbytes` (1–4) of `data`.
#[inline(always)]
fn load_delta(data: &[u8], nbytes: usize) -> u32 {
    if let Some(word) = data.first_chunk() {
        return u32::from_le_bytes(*word) & (u32::MAX >> (32 - 8 * nbytes));
    }
    let mut word = [0; 4];
    word[..nbytes].copy_from_slice(&data[..nbytes]);
    u32::from_le_bytes(word)
}

impl<'a> StreamVByte<'a> {
    /// Assemble a sequence from its streams. Errors unless `control` covers
    /// exactly `len - 1` deltas and `data` holds exactly the bytes its tags
    /// call for.
    pub fn from_parts(
        first: u32,
        control: impl Into<Cow<'a, [u8]>>,
        data: impl Into<Cow<'a, [u8]>>,
        len: usize,
    ) -> Result<Self> {
        let (control, data) = (control.into(), data.into());
        let n_deltas = len.saturating_sub(1);
        ensure!(
            control.len() == n_deltas.div_ceil(4),
            "SVB control stream is {} bytes for {n_deltas} deltas",
            control.len()
        );
        let (full, last) = control.split_at(n_deltas / 4);
        let mut need: usize = run_tasks(full.chunks(TASK_GROUPS).collect(), full_group_bytes)
            .into_iter()
            .sum();
        for k in 0..n_deltas % 4 {
            need += usize::from((last[0] >> (k * 2)) & 3) + 1;
        }
        ensure!(
            data.len() == need,
            "SVB data stream is {} bytes, control tags call for {need}",
            data.len()
        );
        Ok(Self {
            len,
            first,
            control,
            data,
        })
    }

    /// First value of the encoded sequence.
    pub fn first(&self) -> u32 {
        self.first
    }

    /// Control stream (2 bits per delta).
    pub fn control(&self) -> &[u8] {
        &self.control
    }

    /// Delta data bytes.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Number of encoded values.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the sequence is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total bytes of the control and data streams.
    pub fn heap_bytes(&self) -> usize {
        self.control.len() + self.data.len()
    }

    /// Decode the full sequence back.
    pub fn decode(&self) -> Vec<u32> {
        let mut out = vec![0; self.len];
        self.decode_into(&mut out);
        out
    }

    /// Decode the full sequence into `out`, which must hold exactly
    /// [`Self::len`] values.
    ///
    /// # Panics
    /// Panics if `out.len() != self.len()`.
    pub fn decode_into(&self, out: &mut [u32]) {
        assert_eq!(out.len(), self.len, "decode target length");
        let Some((first, rest)) = out.split_first_mut() else {
            return;
        };
        *first = self.first;

        // Summing a task's tags gives where the next task's data starts.
        let sizes = run_tasks(self.control.chunks(TASK_GROUPS).collect(), full_group_bytes);
        let mut tasks = Vec::with_capacity(sizes.len());
        let mut pos = 0;
        for ((control, out), size) in self
            .control
            .chunks(TASK_GROUPS)
            .zip(rest.chunks_mut(TASK_GROUPS * 4))
            .zip(sizes)
        {
            tasks.push((control, &self.data[pos..], out));
            pos += size;
        }
        if let [(control, data, out)] = &mut tasks[..] {
            decode_groups(control, data, out, self.first);
            return;
        }
        // Tasks decode relative to zero, then shift by the sum before them.
        let sums: Vec<u32> = tasks
            .par_iter_mut()
            .map(|(control, data, out)| decode_groups(control, data, out, 0))
            .collect();
        let mut next = self.first;
        let bases: Vec<u32> = sums
            .into_iter()
            .map(|sum| {
                let base = next;
                next = base.wrapping_add(sum);
                base
            })
            .collect();
        tasks
            .par_iter_mut()
            .zip(bases)
            .for_each(|((_, _, out), base)| {
                for v in out.iter_mut() {
                    *v = v.wrapping_add(base);
                }
            });
    }

    /// Serialize into `out` as little-endian:
    /// `len u64 | first u32 | control byte count u64 | control bytes |
    /// data byte count u64 | data bytes`.
    pub fn write_into(&self, out: &mut Vec<u8>) {
        self.write_to(out).expect("writing to a Vec cannot fail");
    }

    /// [`Self::write_into`] for any byte sink.
    pub(crate) fn write_to(&self, out: &mut impl Write) -> std::io::Result<()> {
        out.write_all(&(self.len as u64).to_le_bytes())?;
        out.write_all(&self.first.to_le_bytes())?;
        for stream in [&self.control, &self.data] {
            out.write_all(&(stream.len() as u64).to_le_bytes())?;
            out.write_all(stream)?;
        }
        Ok(())
    }

    /// Parse one serialized sequence from the front of `bytes`, returning
    /// it and the number of bytes consumed. The streams borrow `bytes` and
    /// are checked as in [`Self::from_parts`].
    pub fn read_from(bytes: &'a [u8]) -> Result<(Self, usize)> {
        let mut r = ByteReader::new(bytes);
        let len = usize::try_from(r.u64()?).context("SVB len")?;
        let first = r.u32()?;
        let control = r.sized_bytes().context("SVB control stream")?;
        let data = r.sized_bytes().context("SVB data stream")?;
        Ok((Self::from_parts(first, control, data, len)?, r.consumed()))
    }
}

/// Bounds-checked little-endian cursor for the graph file formats.
pub(crate) struct ByteReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.bytes.len())
            .with_context(|| format!("file truncated: need {n} bytes at {}", self.pos))?;
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    /// The next `N` bytes as an array.
    pub(crate) fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(*self.take(N)?.first_chunk().expect("take returns N bytes"))
    }

    pub(crate) fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    pub(crate) fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    /// A `u64` byte count, then that many bytes.
    fn sized_bytes(&mut self) -> Result<&'a [u8]> {
        let n = usize::try_from(self.u64()?).context("length prefix")?;
        self.take(n)
    }

    /// A `u64` word count, then that many little-endian words.
    fn words(&mut self) -> Result<&'a [[u8; 8]]> {
        let n = usize::try_from(self.u64()?).context("length prefix")?;
        let raw = self.take(n.checked_mul(8).context("word count overflow")?)?;
        Ok(raw.as_chunks().0)
    }

    pub(crate) fn consumed(&self) -> usize {
        self.pos
    }
}

/// Byte length (1–4) and 2-bit tag for a StreamVByte value.
#[inline]
fn svb_len(v: u32) -> (usize, u8) {
    if v < (1 << 8) {
        (1, 0)
    } else if v < (1 << 16) {
        (2, 1)
    } else if v < (1 << 24) {
        (3, 2)
    } else {
        (4, 3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elias_fano_round_trips_sorted() {
        let cases: Vec<Vec<u64>> = vec![
            vec![],
            vec![0],
            vec![5],
            vec![0, 0, 0, 0],
            vec![1, 2, 3, 4, 5],
            vec![0, 10, 20, 30, 1000],
            (0..1000).map(|i| i * 7).collect(),
            vec![0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55],
        ];
        for values in cases {
            let ef = EliasFano::encode(&values);
            assert_eq!(ef.len(), values.len());
            assert_eq!(ef.to_vec(), values, "round-trip for {values:?}");
            for (i, &v) in values.iter().enumerate() {
                assert_eq!(ef.get(i), Some(v), "get({i}) for {values:?}");
            }
            assert_eq!(ef.get(values.len()), None);
        }
    }

    #[test]
    fn elias_fano_large_universe() {
        // Sparse, large values: high universe, few elements.
        let values: Vec<u64> = vec![0, 1_000, 1_000_000, 4_000_000_000];
        let ef = EliasFano::encode(&values);
        assert_eq!(ef.to_vec(), values);
        assert_eq!(ef.universe(), 4_000_000_000);
    }

    #[test]
    fn elias_fano_beats_flat_on_dense_sorted() {
        // 4096 sorted IDs in a 65536 universe: EF should use well under
        // the 8 bytes/elem a flat u64 array would.
        let values: Vec<u64> = (0..4096u64).map(|i| i * 16).collect();
        let ef = EliasFano::encode(&values);
        let bits_per = ef.heap_bytes() as f64 * 8.0 / values.len() as f64;
        assert!(bits_per < 16.0, "EF used {bits_per:.1} bits/elem");
    }

    #[test]
    #[should_panic(expected = "sorted")]
    fn elias_fano_rejects_unsorted() {
        EliasFano::encode(&[3, 1, 2]);
    }

    #[test]
    fn streamvbyte_round_trips() {
        let cases: Vec<Vec<u32>> = vec![
            vec![],
            vec![42],
            vec![0, 1, 2, 3, 4],
            vec![0, 255, 256, 65535, 65536, 16_777_215, 16_777_216],
            (0..1000).map(|i| i * 3).collect(),
            vec![100, 100, 100, 100],
            vec![0, u32::MAX],
        ];
        for values in cases {
            let svb = StreamVByte::encode_deltas(&values);
            assert_eq!(svb.len(), values.len());
            assert_eq!(svb.decode(), values, "round-trip for {values:?}");
        }
    }

    #[test]
    fn streamvbyte_shrinks_dense_sequence() {
        // Consecutive IDs: every delta is 1, so ~1 byte per value plus
        // control — well under 4 bytes/value flat.
        let values: Vec<u32> = (0..10_000).collect();
        let svb = StreamVByte::encode_deltas(&values);
        assert!(
            svb.heap_bytes() < values.len() * 2,
            "expected < 2 bytes/value, got {}",
            svb.heap_bytes() as f64 / values.len() as f64
        );
    }

    #[test]
    fn streamvbyte_round_trips_non_monotone() {
        // Wrapping deltas make arbitrary sequences exact, large jumps
        // included.
        let cases: Vec<Vec<u32>> = vec![
            vec![5, 3],
            vec![10, 0, u32::MAX, 1, 2, 1],
            vec![u32::MAX, 0, u32::MAX],
            (0..500)
                .map(|i| (i * 2_654_435_761u64 % 4_294_967_291) as u32)
                .collect(),
        ];
        for values in cases {
            let svb = StreamVByte::encode_deltas(&values);
            assert_eq!(svb.decode(), values, "round-trip for {values:?}");
        }
    }

    #[test]
    fn streamvbyte_costs_a_step_the_same_either_way() {
        let up: Vec<u32> = (0..10_000).map(|i| i * 100).collect();
        let down: Vec<u32> = up.iter().rev().copied().collect();
        let (up, down) = (
            StreamVByte::encode_deltas(&up),
            StreamVByte::encode_deltas(&down),
        );
        assert_eq!(up.data().len(), 9_999);
        assert_eq!(down.data().len(), 9_999);
    }

    #[test]
    fn elias_fano_serialization_round_trips() {
        let cases: Vec<Vec<u64>> = vec![
            vec![],
            vec![0],
            vec![0, 0, 7, 7, 1_000_000],
            (0..2048).map(|i| i * 13).collect(),
        ];
        for values in cases {
            let ef = EliasFano::encode(&values);
            let mut buf = vec![0xAA; 3]; // leading noise the reader must skip past
            let start = buf.len();
            ef.write_into(&mut buf);
            buf.extend_from_slice(&[0xBB; 5]); // trailing bytes beyond one record
            let (back, consumed) = EliasFano::read_from(&buf[start..]).unwrap();
            assert_eq!(consumed, buf.len() - start - 5, "consumed for {values:?}");
            assert_eq!(back.to_vec(), values, "round-trip for {values:?}");
        }
    }

    #[test]
    fn streamvbyte_serialization_round_trips() {
        let values: Vec<u32> = (0..3000).map(|i| i * 3 + (i % 7)).collect();
        let svb = StreamVByte::encode_deltas(&values);
        let mut buf = Vec::new();
        svb.write_into(&mut buf);
        let (back, consumed) = StreamVByte::read_from(&buf).unwrap();
        assert_eq!(consumed, buf.len());
        assert_eq!(back.decode(), values);
    }

    #[test]
    fn serialization_rejects_corruption() {
        let ef = EliasFano::encode(&[1, 5, 9, 200]);
        let mut buf = Vec::new();
        ef.write_into(&mut buf);
        // Truncation.
        assert!(EliasFano::read_from(&buf[..buf.len() - 1]).is_err());
        // A cleared high word breaks the set-bit count invariant.
        let mut tampered = buf.clone();
        let last8 = tampered.len() - 8;
        tampered[last8..].fill(0);
        assert!(EliasFano::read_from(&tampered).is_err());

        let svb = StreamVByte::encode_deltas(&[1, 500, 9]);
        let mut buf = Vec::new();
        svb.write_into(&mut buf);
        assert!(StreamVByte::read_from(&buf[..buf.len() - 1]).is_err());
    }

    /// Serialize an EF record with the given raw parts, for crafting
    /// streams `encode` would never produce.
    fn raw_ef(len: u64, universe: u64, low_bits: u32, low: &[u64], high: &[u64]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&universe.to_le_bytes());
        out.extend_from_slice(&low_bits.to_le_bytes());
        out.extend_from_slice(&(low.len() as u64).to_le_bytes());
        for w in low {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&(high.len() as u64).to_le_bytes());
        for w in high {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    #[test]
    fn read_from_rejects_a_decreasing_sequence() {
        // Two elements in high bucket 0 with low parts 3 then 1: [3, 1].
        let low = [3u64 | (1 << 2)];
        let high = [0b11u64];
        let bytes = raw_ef(2, 3, 2, &low, &high);
        let err = EliasFano::read_from(&bytes).unwrap_err().to_string();
        assert!(err.contains("decreases"), "got: {err}");
    }

    #[test]
    fn read_from_rejects_values_past_the_universe() {
        // One element whose high part (bit 40 set) far exceeds universe 5.
        let bytes = raw_ef(1, 5, 0, &[], &[1u64 << 40]);
        let err = EliasFano::read_from(&bytes).unwrap_err().to_string();
        assert!(err.contains("exceeds universe"), "got: {err}");
        // A last element that stops short of the declared universe.
        let bytes = raw_ef(1, 5, 0, &[], &[1u64 << 2]);
        assert!(EliasFano::read_from(&bytes).is_err());
    }

    #[test]
    fn read_from_rejects_overflowing_sizes() {
        let bytes = raw_ef(u64::MAX / 2, 0, 63, &[], &[]);
        assert!(EliasFano::read_from(&bytes).is_err());
    }

    #[test]
    fn svb_len_boundaries() {
        assert_eq!(svb_len(0), (1, 0));
        assert_eq!(svb_len(255), (1, 0));
        assert_eq!(svb_len(256), (2, 1));
        assert_eq!(svb_len(65_535), (2, 1));
        assert_eq!(svb_len(65_536), (3, 2));
        assert_eq!(svb_len(16_777_215), (3, 2));
        assert_eq!(svb_len(16_777_216), (4, 3));
        assert_eq!(svb_len(u32::MAX), (4, 3));
    }
}
