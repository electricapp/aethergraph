//! Shared by the graph file targets.

use std::path::PathBuf;

/// Write `data` as a graph file whose checksum holds, so mutations reach the
/// parsers behind it.
///
/// Each process has its own file per target: parallel jobs do not overwrite
/// each other's input.
pub fn graph_file(target: &str, data: &[u8]) -> Option<PathBuf> {
    let mut bytes = data.to_vec();
    if let Some((head, payload)) = bytes.split_first_chunk_mut::<32>() {
        let mut crc = crc32fast::Hasher::new();
        crc.update(&head[..28]);
        crc.update(payload);
        head[28..].copy_from_slice(&crc.finalize().to_le_bytes());
    }
    let name = format!("aether_fuzz_{target}.{}.bin", std::process::id());
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, bytes).ok()?;
    Some(path)
}
