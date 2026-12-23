//! K5.5 StreamVByte + Elias-Fano GPU decode and CPU oracles.
//!
//! Both encodings are sequential as stored. The upload walks the small side
//! of each — control tags, high-bits words — for the prefix that makes the
//! rest independent, so the decode spreads over the whole device: a warp per
//! 4096 StreamVByte deltas, a thread per Elias-Fano high word. Output is
//! bit-exact against the CPU codecs.
//!
//! The kernels trust their input's geometry, so the decoders take only
//! [`StreamVByteDevice`] and [`EliasFanoDeviceParts`], which can only be
//! built from the core codec types — themselves only produced by an encoder
//! or a validating `read_from`.

use aethergraph_core::{EliasFano, StreamVByte};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use std::sync::Arc;

pub(super) const KERNEL_SRC: &str = concat!(
    include_str!("../common.cuh"),
    "\n",
    include_str!("decompress.cu")
);

/// Deltas one warp decodes. Mirrors `AETHER_SVB_BLOCK` in decompress.cu.
const SVB_BLOCK: usize = 4096;
/// Control bytes per block: four 2-bit tags each.
const SVB_BLOCK_CONTROL: usize = SVB_BLOCK / 4;
/// Ceiling on both decode grids; the kernels grid-stride past it.
const MAX_DECODE_BLOCKS: u32 = 4096;

/// Data bytes the four tags in one control byte call for.
fn control_byte_len(control: u8) -> usize {
    let c = usize::from(control);
    4 + (c & 3) + ((c >> 2) & 3) + ((c >> 4) & 3) + (c >> 6)
}

/// Where each block's bytes start in the data stream.
fn svb_block_offsets(control: &[u8]) -> Vec<usize> {
    let mut at = 0;
    control
        .chunks(SVB_BLOCK_CONTROL)
        .map(|block| {
            let start = at;
            at += block.iter().map(|&c| control_byte_len(c)).sum::<usize>();
            start
        })
        .collect()
}

/// Values that precede each Elias-Fano high word: set bits before it.
fn ef_word_ranks(high: &[u64]) -> Vec<u32> {
    let mut before = 0;
    high.iter()
        .map(|word| {
            let rank = before;
            before += word.count_ones();
            rank
        })
        .collect()
}

/// Decode an aethergraph-core StreamVByte control/data pair without CUDA.
///
/// # Errors
/// The streams do not describe exactly `len` values.
pub fn cpu_streamvbyte_delta_decode(
    first: u32,
    control: &[u8],
    data: &[u8],
    len: usize,
) -> Result<Vec<u32>, Box<dyn std::error::Error + Send + Sync>> {
    Ok(StreamVByte::from_parts(first, control, data, len)?.decode())
}

/// One StreamVByte sequence resident in VRAM. Built only from a core
/// [`StreamVByte`], whose control stream covers exactly `len - 1` deltas and
/// whose data stream holds exactly the bytes those tags call for — the
/// bounds the kernel's reads rely on.
pub struct StreamVByteDevice {
    control: CudaSlice<u8>,
    data: CudaSlice<u8>,
    /// Start of each block's bytes in `data`.
    block_bytes: CudaSlice<u32>,
    blocks: usize,
    len: usize,
    first: u32,
}

impl StreamVByteDevice {
    /// Upload `svb` onto `stream`.
    pub fn upload(
        stream: &Arc<CudaStream>,
        svb: &StreamVByte,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // The kernel indexes values and data bytes with `int`.
        if i32::try_from(svb.len()).is_err() || i32::try_from(svb.data().len()).is_err() {
            return Err(format!(
                "{} values in {} data bytes exceed the kernel's i32 extents",
                svb.len(),
                svb.data().len()
            )
            .into());
        }
        let mut control = stream.alloc_zeros::<u8>(svb.control().len().max(1))?;
        if !svb.control().is_empty() {
            stream.memcpy_htod(svb.control(), &mut control)?;
        }
        let mut data = stream.alloc_zeros::<u8>(svb.data().len().max(1))?;
        if !svb.data().is_empty() {
            stream.memcpy_htod(svb.data(), &mut data)?;
        }
        // In range: every offset is below the data length checked above.
        let offsets: Vec<u32> = svb_block_offsets(svb.control())
            .into_iter()
            .map(|at| at as u32)
            .collect();
        let mut block_bytes = stream.alloc_zeros::<u32>(offsets.len().max(1))?;
        if !offsets.is_empty() {
            stream.memcpy_htod(&offsets, &mut block_bytes)?;
        }
        Ok(Self {
            control,
            data,
            block_bytes,
            blocks: offsets.len(),
            len: svb.len(),
            first: svb.first(),
        })
    }

    /// Number of encoded values.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the sequence is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Compiled StreamVByte decoder and its output buffer.
pub struct StreamVByteDecoder {
    stream: Arc<CudaStream>,
    decode_blocks: CudaFunction,
    scan_sums: CudaFunction,
    add_bases: CudaFunction,
    output: CudaSlice<u32>,
    /// One running sum per block of the longest sequence.
    block_sums: CudaSlice<u32>,
    max_len: usize,
}

impl StreamVByteDecoder {
    /// Compile the decoder and allocate its output capacity.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        max_len: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let module = super::load_unit(ctx, KERNEL_SRC)?;
        Ok(Self {
            stream: stream.clone(),
            decode_blocks: module.load_function("streamvbyte_decode_blocks")?,
            scan_sums: module.load_function("streamvbyte_scan_sums")?,
            add_bases: module.load_function("streamvbyte_add_bases")?,
            output: stream.alloc_zeros(max_len.max(1))?,
            block_sums: stream.alloc_zeros(max_len.div_ceil(SVB_BLOCK).max(1))?,
            max_len,
        })
    }

    /// Enqueue a decode of `src` into the output buffer.
    pub fn decode(&mut self, src: &StreamVByteDevice) -> Result<(), Box<dyn std::error::Error>> {
        if src.len > self.max_len {
            return Err(format!("len {} exceeds {}", src.len, self.max_len).into());
        }
        if src.len == 0 {
            return Ok(());
        }
        let deltas = i32::try_from(src.len - 1)?;
        let blocks = i32::try_from(src.blocks)?;
        let grid = super::warp_per_row(src.blocks, MAX_DECODE_BLOCKS);
        // SAFETY: signature matches streamvbyte_decode_blocks; `src` was
        // validated on upload, so the kernel's control and data reads stay
        // inside their buffers. The output holds `deltas + 1` values and
        // `block_sums` a word for each block of the longest sequence.
        unsafe {
            self.stream
                .launch_builder(&self.decode_blocks)
                .arg(&src.control)
                .arg(&src.data)
                .arg(&src.block_bytes)
                .arg(&mut self.output)
                .arg(&mut self.block_sums)
                .arg(&deltas)
                .arg(&blocks)
                .arg(&src.first)
                .launch(grid)?;
        }
        if src.blocks <= 1 {
            return Ok(());
        }
        // SAFETY: signature matches streamvbyte_scan_sums; `block_sums`
        // holds `blocks` words.
        unsafe {
            self.stream
                .launch_builder(&self.scan_sums)
                .arg(&mut self.block_sums)
                .arg(&blocks)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        // SAFETY: signature matches streamvbyte_add_bases, over the same
        // buffers and extents as the decode.
        unsafe {
            self.stream
                .launch_builder(&self.add_bases)
                .arg(&mut self.output)
                .arg(&self.block_sums)
                .arg(&deltas)
                .arg(&blocks)
                .launch(grid)?;
        }
        Ok(())
    }

    /// Decoded device output.
    pub fn output(&self) -> &CudaSlice<u32> {
        &self.output
    }
}

/// Device buffers for one Elias-Fano sequence (matches core encoder layout).
/// Built only from a core [`EliasFano`], whose low array covers `len` fields
/// of `low_bits < 64` and whose high bitmap marks exactly `len` values — the
/// bounds the kernel's reads rely on.
pub struct EliasFanoDeviceParts {
    low: CudaSlice<u64>,
    high: CudaSlice<u64>,
    /// Values before each high word.
    rank: CudaSlice<u32>,
    low_bits: u32,
    len: usize,
    /// Logical high-word count (may be less than `high.len()` padding).
    high_words: usize,
}

impl EliasFanoDeviceParts {
    /// Upload `ef` onto `stream`.
    pub fn upload(
        stream: &Arc<CudaStream>,
        ef: &EliasFano,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if i32::try_from(ef.len()).is_err() || i32::try_from(ef.high_words().len()).is_err() {
            return Err("Elias-Fano sequence exceeds the kernel's i32 extents".into());
        }

        let mut low = stream.alloc_zeros::<u64>(ef.low_words().len().max(1))?;
        let mut high = stream.alloc_zeros::<u64>(ef.high_words().len().max(1))?;
        let mut rank = stream.alloc_zeros::<u32>(ef.high_words().len().max(1))?;
        if !ef.low_words().is_empty() {
            stream.memcpy_htod(ef.low_words(), &mut low)?;
        }
        if !ef.high_words().is_empty() {
            stream.memcpy_htod(ef.high_words(), &mut high)?;
            stream.memcpy_htod(&ef_word_ranks(ef.high_words()), &mut rank)?;
        }
        Ok(Self {
            low,
            high,
            rank,
            low_bits: ef.low_bits(),
            len: ef.len(),
            high_words: ef.high_words().len(),
        })
    }

    /// Number of encoded values.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the sequence is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Compiled Elias-Fano full-sequence decoder (`to_vec` equivalent).
pub struct EliasFanoDecoder {
    stream: Arc<CudaStream>,
    func: CudaFunction,
    output: CudaSlice<u64>,
    max_len: usize,
}

impl EliasFanoDecoder {
    /// Compile the decoder (one unit with StreamVByte) and allocate output.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        max_len: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self {
            stream: stream.clone(),
            func: super::load_unit(ctx, KERNEL_SRC)?.load_function("elias_fano_decode_all")?,
            output: stream.alloc_zeros(max_len.max(1))?,
            max_len,
        })
    }

    /// Decode every value into the internal output buffer.
    pub fn decode_all(
        &mut self,
        parts: &EliasFanoDeviceParts,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if parts.len > self.max_len {
            return Err(format!("len {} exceeds {}", parts.len, self.max_len).into());
        }
        if parts.len == 0 {
            return Ok(());
        }
        const THREADS: u32 = 256;
        let blocks = u32::try_from(parts.high_words)?
            .div_ceil(THREADS)
            .clamp(1, MAX_DECODE_BLOCKS);
        let high_words = i32::try_from(parts.high_words)?;
        // SAFETY: matches elias_fano_decode_all; `parts` was validated on
        // upload, so every low-bit field and high word the kernel reads is
        // inside its buffer, and the high words mark exactly `len` values,
        // which the output holds.
        unsafe {
            self.stream
                .launch_builder(&self.func)
                .arg(&parts.low)
                .arg(&parts.high)
                .arg(&parts.rank)
                .arg(&mut self.output)
                .arg(&high_words)
                .arg(&parts.low_bits)
                .launch(LaunchConfig {
                    grid_dim: (blocks, 1, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Decoded device output.
    pub fn output(&self) -> &CudaSlice<u64> {
        &self.output
    }
}

#[cfg(test)]
mod tests {
    use super::{
        KERNEL_SRC, SVB_BLOCK, SVB_BLOCK_CONTROL, cpu_streamvbyte_delta_decode, ef_word_ranks,
        svb_block_offsets,
    };
    use aethergraph_core::{EliasFano, StreamVByte};

    #[test]
    fn block_size_matches_the_kernel() {
        assert!(KERNEL_SRC.contains(&format!("#define AETHER_SVB_BLOCK {SVB_BLOCK}\n")));
    }

    /// Decoding each block from its own offset must consume exactly the
    /// bytes before the next one.
    #[test]
    fn block_offsets_split_the_data_where_the_tags_do() {
        let values: Vec<u32> = (0..3 * SVB_BLOCK as u32 + 7)
            .scan(0u32, |acc, i| {
                *acc = acc.wrapping_add(1 << (i % 29));
                Some(*acc)
            })
            .collect();
        let svb = StreamVByte::encode_deltas(&values);
        let offsets = svb_block_offsets(svb.control());
        assert_eq!(offsets.len(), 4);
        for (block, &offset) in offsets.iter().enumerate() {
            let before = &svb.control()[..block * SVB_BLOCK_CONTROL];
            let values = before.len() * 4 + 1;
            StreamVByte::from_parts(0, before, &svb.data()[..offset], values).unwrap();
        }
        assert!(svb_block_offsets(&[]).is_empty());
    }

    #[test]
    fn word_ranks_count_the_values_before_each_word() {
        let values: Vec<u64> = (0..5000).map(|i| i * 13).collect();
        let ef = EliasFano::encode(&values);
        let ranks = ef_word_ranks(ef.high_words());
        let last = ef.high_words().last().unwrap().count_ones();
        assert_eq!(ranks[0], 0);
        assert_eq!((ranks.last().unwrap() + last) as usize, values.len());
    }

    #[test]
    fn cpu_decoder_matches_control_stream_layout() {
        assert_eq!(
            cpu_streamvbyte_delta_decode(10, &[0b0000_0100], &[1, 44, 1, 2], 4).unwrap(),
            [10, 9, 159, 160]
        );
    }

    #[test]
    fn cpu_decoder_rejects_mismatched_streams() {
        assert!(cpu_streamvbyte_delta_decode(10, &[0b0000_0100], &[1, 44, 1], 4).is_err());
        assert!(cpu_streamvbyte_delta_decode(10, &[0b0000_0100], &[1, 44, 1, 2, 9], 4).is_err());
        assert!(cpu_streamvbyte_delta_decode(10, &[], &[1], 4).is_err());
        assert!(cpu_streamvbyte_delta_decode(0, &[1], &[], 0).is_err());
    }

    #[test]
    fn elias_fano_accessors_round_trip_to_vec() {
        let values = [0u64, 1, 1, 4, 7, 10, 25];
        let ef = EliasFano::encode(&values);
        assert_eq!(ef.to_vec(), values);
        assert!(!ef.high_words().is_empty());
    }
}
