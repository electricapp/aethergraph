//! What loading and sampling a mapped graph brings into the page cache.
//!
//! A graph larger than RAM is only usable while a cold neighbor lookup costs
//! about a page, and a header-only load costs nothing that grows with the
//! graph.
#![cfg(target_os = "linux")]

use aethergraph_core::{Graph, GraphValidationMode, LoadOptions, load_graph_with, save_graph};
use memmap2::Mmap;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;

const NODES: usize = 4 << 20;
const DEGREE: usize = 2;
/// Bytes of the header and offsets array.
const EDGES_START: usize = 32 + (NODES + 1) * 8;
const MIB: usize = 1 << 20;

/// Resident bytes of the mapped file before and after `split`.
fn resident(map: &Mmap, split: usize) -> (usize, usize) {
    // SAFETY: sysconf has no preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let mut pages = vec![0u8; map.len().div_ceil(page)];
    // SAFETY: the mapping is page-aligned and `pages` holds a byte per page.
    let rc = unsafe {
        libc::mincore(
            map.as_ptr().cast_mut().cast(),
            map.len(),
            pages.as_mut_ptr().cast(),
        )
    };
    assert_eq!(rc, 0, "mincore: {}", std::io::Error::last_os_error());
    let count = |pages: &[u8]| pages.iter().filter(|&&p| p & 1 == 1).count() * page;
    let (before, after) = pages.split_at(split.div_ceil(page));
    (count(before), count(after))
}

/// Drop the file's cached pages. False where the filesystem keeps them.
fn evict(file: &File, map: &Mmap) -> bool {
    // SAFETY: fadvise on an open descriptor is a hint.
    unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    let (before, after) = resident(map, EDGES_START);
    before + after == 0
}

/// How far the device under `file` reads past what is asked for, in bytes.
fn readahead_window(file: &File) -> usize {
    use std::os::unix::fs::MetadataExt;
    let dev = file.metadata().unwrap().dev();
    let device = format!("/sys/dev/block/{}:{}", libc::major(dev), libc::minor(dev));
    // A partition's queue settings are its disk's, one directory up.
    ["queue", "../queue"]
        .iter()
        .find_map(|queue| std::fs::read_to_string(format!("{device}/{queue}/read_ahead_kb")).ok())
        .and_then(|kb| kb.trim().parse::<usize>().ok())
        .map_or(128 << 10, |kb| kb << 10)
}

fn load(path: &Path, mode: GraphValidationMode) -> Graph {
    let options = LoadOptions {
        validation: Some(mode),
        ..Default::default()
    };
    load_graph_with(path, options).unwrap()
}

#[test]
fn mapped_loads_and_lookups_read_only_what_they_need() {
    let offsets = (0..=NODES as u64).map(|i| i * DEGREE as u64).collect();
    let edges = (0..(NODES * DEGREE) as u32)
        .map(|i| i % NODES as u32)
        .collect();
    let graph = Graph::from_csr_arrays(NODES, offsets, edges, None).unwrap();
    let dir = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR"))
        .or_else(|_| tempfile::tempdir())
        .unwrap();
    let path = dir.path().join("graph.bin");
    save_graph(&graph, &path).unwrap();
    let file = File::open(&path).unwrap();
    // SAFETY: nothing writes the file while the test runs.
    let map = unsafe { Mmap::map(&file) }.unwrap();
    if !evict(&file, &map) {
        eprintln!("skipped: this filesystem does not evict cached pages");
        return;
    }

    let header_only = load(&path, GraphValidationMode::HeaderOnly);
    assert_eq!(header_only.num_nodes(), NODES);
    let (offsets, edges) = resident(&map, EDGES_START);
    println!("header-only load: {offsets} offset bytes, {edges} edge bytes");
    assert!(offsets + edges <= MIB / 4, "read {offsets} + {edges} bytes");
    drop(header_only);

    assert!(evict(&file, &map));
    let sampled = load(&path, GraphValidationMode::OffsetsOnly);
    let (offsets, edges) = resident(&map, EDGES_START);
    println!("offsets-only load: {offsets} offset bytes, {edges} edge bytes");
    assert!(offsets >= EDGES_START - MIB, "offsets left on disk");
    // Streaming the offsets may run one window past their end, no more.
    let spill = readahead_window(&file) + MIB / 4;
    assert!(edges <= spill, "load read {edges} edge bytes");

    let lookups = 16;
    for i in 0..lookups {
        let node = (i * NODES / lookups + 4096) as u32;
        assert_eq!(sampled.neighbors(node).len(), DEGREE);
        assert_eq!(sampled.neighbors(node), graph.neighbors(node));
    }
    let touched = resident(&map, EDGES_START).1 - edges;
    println!("{} edge bytes per cold lookup", touched / lookups);
    assert!(
        touched <= lookups * 64 * 1024,
        "{} bytes per cold lookup",
        touched / lookups
    );
}
