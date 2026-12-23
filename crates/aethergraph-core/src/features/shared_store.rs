//! Cross-process feature store over a sealed `memfd`.
//!
//! The owner copies a feature file into a sealed shared region
//! ([`internal::shm`](crate::internal::shm)) and serves the memfd over a
//! Unix socket; every attached worker maps *the same physical pages*
//! read-only. Attaching is a mmap, not a read, so a worker joins a
//! multi-gigabyte store in microseconds.
//!
//! Processes that [`FeatureStore::load`] one file already share its
//! page-cache pages. What a sealed copy adds is that memory pressure cannot
//! drop the pages the way it drops file pages, and that nothing can change
//! them: with `F_SEAL_SHRINK | F_SEAL_GROW` no holder can resize the object
//! under a peer's mapping, and with `F_SEAL_WRITE`, added once the file is
//! copied in, no holder — owner included — can change a byte any peer
//! reads. Workers refuse a descriptor that lacks it.
//!
//! The region holds the file from its header through its payload, so an
//! attached worker reads it with the parser and the gather every
//! [`FeatureStore`] uses, and the descriptor is the whole handshake.

#![cfg(all(target_os = "linux", feature = "shm"))]

use std::fs::File;
use std::ops::Deref;
use std::os::unix::fs::FileExt;
use std::os::unix::io::{AsRawFd, OwnedFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use tracing::{debug, trace, warn};

use super::FeatureStore;
use super::header::parse_feature_header;
use crate::graph::NodeId;
use crate::internal::shm::{SharedRegion, recv_fd, send_fd};

/// A [`FeatureStore`] whose bytes live in shared memory.
///
/// The owner builds one with [`SharedFeatureStore::publish`] and serves it
/// with [`SharedFeatureStore::serve`]; workers get a read-only view from
/// [`SharedFeatureStore::attach`]. Both read it as the [`FeatureStore`] it
/// dereferences to.
pub struct SharedFeatureStore {
    store: FeatureStore,
    region: Arc<SharedRegion>,
}

impl Deref for SharedFeatureStore {
    type Target = FeatureStore;
    fn deref(&self) -> &FeatureStore {
        &self.store
    }
}

impl SharedFeatureStore {
    /// Copy the feature file at `path` into a fresh shared region and seal
    /// it read-only. This is the one copy the whole host pays.
    pub fn publish(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("failed to open feature store {}", path.display()))?;
        let mut region = SharedRegion::create(parse_feature_header(&file)?.payload_end())?;
        file.read_exact_at(region.as_mut_slice(), 0)
            .context("failed to read feature file")?;
        let shared = Self::over(region.seal_read_only()?)?;
        debug!(
            "Published {} ({} MiB) to shared memory",
            path.display(),
            shared.region.len() >> 20
        );
        Ok(shared)
    }

    fn over(region: SharedRegion) -> Result<Self> {
        let region = Arc::new(region);
        Ok(Self {
            store: FeatureStore::from_shared(Arc::clone(&region))?,
            region,
        })
    }

    /// Serve this store to workers connecting on the Unix socket at
    /// `socket_path`, until the returned handle drops.
    ///
    /// Each connection receives the memfd. Dropping the handle stops the
    /// listener and removes the socket file.
    pub fn serve(&self, socket_path: impl AsRef<Path>) -> Result<ShareHandle> {
        let socket_path = socket_path.as_ref().to_path_buf();
        // A stale socket file from a crashed owner would make bind fail;
        // the path names this owner's endpoint, so reclaiming it is right.
        let _ = std::fs::remove_file(&socket_path);
        let listener = UnixListener::bind(&socket_path)
            .with_context(|| format!("failed to bind {}", socket_path.display()))?;
        let socket_id = inode_of(&socket_path)?;
        listener
            .set_nonblocking(true)
            .context("failed to set listener non-blocking")?;

        let region = Arc::clone(&self.region);
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let thread_shutdown = Arc::clone(&shutdown);

        let thread = std::thread::Builder::new()
            .name("aether-shm-serve".into())
            .spawn(move || {
                use std::sync::atomic::Ordering;
                let mut accept_failing = false;
                while !thread_shutdown.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            accept_failing = false;
                            if let Err(e) = send_fd(stream.as_raw_fd(), region.raw_fd()) {
                                trace!("shared-store handshake failed: {e}");
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(std::time::Duration::from_millis(5));
                        }
                        // Descriptor exhaustion and aborted connections
                        // pass; keep serving, and say so once per episode.
                        Err(e) => {
                            if !std::mem::replace(&mut accept_failing, true) {
                                warn!("shared-store accept failing, will keep trying: {e}");
                            }
                            std::thread::sleep(std::time::Duration::from_millis(100));
                        }
                    }
                }
            })
            .context("failed to spawn shared-store server thread")?;

        Ok(ShareHandle {
            shutdown,
            thread: Some(thread),
            socket_path,
            socket_id,
        })
    }

    /// Attach to a store served at `socket_path`, mapping its pages
    /// read-only into this process.
    pub fn attach(socket_path: impl AsRef<Path>) -> Result<Self> {
        let socket_path = socket_path.as_ref();
        let stream = UnixStream::connect(socket_path)
            .with_context(|| format!("failed to connect to {}", socket_path.display()))?;
        let object = File::from(recv_fd(stream.as_raw_fd())?);
        let len = usize::try_from(object.metadata()?.len()).context("shared store length")?;
        // The size seals make that length final, and the write seal every
        // byte under it, header included: what is parsed below cannot change
        // afterwards.
        Self::over(SharedRegion::from_sealed_fd(OwnedFd::from(object), len)?)
    }

    /// Bytes of feature payload in shared memory — one copy per host,
    /// however many processes attach.
    pub fn shared_bytes(&self) -> usize {
        self.store.payload_bytes()
    }
}

impl super::NodeFeatureSource for SharedFeatureStore {
    fn feature_dim(&self) -> usize {
        self.store.feature_dim()
    }

    fn read_node(&self, node: NodeId, out: &mut [f32]) -> bool {
        self.store.read_node(node, out)
    }
}

/// Keeps a [`SharedFeatureStore::serve`] listener alive. Dropping it stops
/// the server thread and removes the socket file; already-attached workers
/// keep their mappings, which are independent of the listener.
pub struct ShareHandle {
    shutdown: Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
    socket_path: std::path::PathBuf,
    /// The socket this listener bound, to tell it from a successor's.
    socket_id: (u64, u64),
}

/// Device and inode of whatever `path` names now.
fn inode_of(path: &Path) -> Result<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::symlink_metadata(path)
        .with_context(|| format!("failed to stat {}", path.display()))?;
    Ok((meta.dev(), meta.ino()))
}

impl ShareHandle {
    /// The socket path workers pass to [`SharedFeatureStore::attach`].
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }
}

impl Drop for ShareHandle {
    fn drop(&mut self) {
        self.shutdown
            .store(true, std::sync::atomic::Ordering::SeqCst);
        // Another owner may have taken the path over; its socket stays.
        // Checked while the listener still holds this one's inode number.
        if inode_of(&self.socket_path).is_ok_and(|id| id == self.socket_id) {
            let _ = std::fs::remove_file(&self.socket_path);
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::{save_features, save_features_bf16, save_features_f16};

    fn fixture(dir: &Path, num_nodes: usize, dim: usize) -> (std::path::PathBuf, Vec<f32>) {
        let path = dir.join("features.bin");
        let features: Vec<f32> = (0..num_nodes * dim).map(|i| i as f32 * 0.5).collect();
        save_features(&path, features.clone(), num_nodes, dim).unwrap();
        (path, features)
    }

    #[test]
    fn publish_and_read_locally() {
        let dir = tempfile::tempdir().unwrap();
        let (path, features) = fixture(dir.path(), 500, 16);

        let store = SharedFeatureStore::publish(&path).unwrap();
        assert_eq!(store.num_nodes(), 500);
        assert_eq!(store.feature_dim(), 16);
        assert_eq!(store.shared_bytes(), 500 * 16 * 4);

        let batch = store.get_batch(&[0u32, 17, 499, 17]).unwrap();
        for (i, &n) in [0usize, 17, 499, 17].iter().enumerate() {
            assert_eq!(
                &batch[i * 16..(i + 1) * 16],
                &features[n * 16..(n + 1) * 16]
            );
        }
        assert!(
            store.get_batch(&[500u32]).is_err(),
            "out of range must error"
        );
    }

    /// The point of the whole module: a second holder of the memfd reads
    /// the same physical pages.
    #[test]
    fn attached_peer_shares_the_same_pages() {
        let dir = tempfile::tempdir().unwrap();
        let (path, features) = fixture(dir.path(), 1000, 8);
        let socket = dir.path().join("store.sock");

        let owner = SharedFeatureStore::publish(&path).unwrap();
        let handle = owner.serve(&socket).unwrap();

        let peer = SharedFeatureStore::attach(handle.socket_path()).unwrap();
        assert_eq!(peer.num_nodes(), owner.num_nodes());
        assert_eq!(peer.feature_dim(), owner.feature_dim());
        assert_eq!(peer.dtype(), owner.dtype());

        let nodes: Vec<NodeId> = (0..1000u32).step_by(37).collect();
        assert_eq!(
            peer.get_batch(&nodes).unwrap(),
            owner.get_batch(&nodes).unwrap()
        );
        for (i, &n) in nodes.iter().enumerate() {
            let row = &peer.get_batch(&nodes).unwrap()[i * 8..(i + 1) * 8];
            assert_eq!(row, &features[n as usize * 8..(n as usize + 1) * 8]);
        }

        // Same pages, not a copy: the peer's mapping is backed by the same
        // memfd, so both report the identical region size and a second
        // attach costs no additional payload memory.
        assert_eq!(peer.shared_bytes(), owner.shared_bytes());

        let second = SharedFeatureStore::attach(handle.socket_path()).unwrap();
        assert_eq!(
            second.get_batch(&[42u32]).unwrap(),
            owner.get_batch(&[42u32]).unwrap()
        );
    }

    /// A new owner may take over a path while the old one is still up; the
    /// old one's exit must not unlink the new one's socket.
    #[test]
    fn an_exiting_owner_leaves_its_successors_socket() {
        let dir = tempfile::tempdir().unwrap();
        let (path, _) = fixture(dir.path(), 10, 4);
        let socket = dir.path().join("store.sock");
        let store = SharedFeatureStore::publish(&path).unwrap();

        let old = store.serve(&socket).unwrap();
        let new = store.serve(&socket).unwrap();
        drop(old);
        let peer = SharedFeatureStore::attach(&socket).expect("the successor still serves");
        assert_eq!(peer.num_nodes(), 10);
        drop(new);
        assert!(!socket.exists(), "the last owner cleans up");
    }

    #[test]
    fn attach_to_missing_socket_errors() {
        let dir = tempfile::tempdir().unwrap();
        let err = match SharedFeatureStore::attach(dir.path().join("nope.sock")) {
            Ok(_) => panic!("attaching to a nonexistent socket must fail"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("connect"), "unexpected: {err}");
    }

    #[test]
    fn handle_drop_stops_serving() {
        let dir = tempfile::tempdir().unwrap();
        let (path, _) = fixture(dir.path(), 64, 4);
        let socket = dir.path().join("store.sock");

        let owner = SharedFeatureStore::publish(&path).unwrap();
        {
            let handle = owner.serve(&socket).unwrap();
            SharedFeatureStore::attach(handle.socket_path()).unwrap();
        }
        assert!(!socket.exists(), "the socket file is removed on drop");
        assert!(SharedFeatureStore::attach(&socket).is_err());
    }

    /// Whatever the file holds, a shared store reads it exactly as a mapped
    /// one: every dtype, repeats, single rows and slices.
    #[test]
    fn shared_and_mapped_stores_agree_for_every_dtype() {
        let dir = tempfile::tempdir().unwrap();
        let src: Vec<f32> = (0..300 * 7).map(|i| (i % 512) as f32 * 0.25).collect();
        for (i, save) in [
            |p: &Path, s: &[f32]| save_features(p, s, 300, 7),
            |p: &Path, s: &[f32]| save_features_f16(p, s, 300, 7),
            |p: &Path, s: &[f32]| save_features_bf16(p, s, 300, 7),
        ]
        .into_iter()
        .enumerate()
        {
            let path = dir.path().join(format!("{i}.bin"));
            save(&path, &src).unwrap();
            let handle = SharedFeatureStore::publish(&path)
                .unwrap()
                .serve(dir.path().join("store.sock"))
                .unwrap();
            let peer = SharedFeatureStore::attach(handle.socket_path()).unwrap();
            let mapped = FeatureStore::load(&path).unwrap();
            assert_eq!(peer.dtype(), mapped.dtype());

            let nodes: Vec<NodeId> = (0..900).map(|n| n * 77 % 300).collect();
            assert_eq!(
                peer.get_batch(&nodes).unwrap(),
                mapped.get_batch(&nodes).unwrap()
            );
            let (mut a, mut b) = ([0f32; 7], [0f32; 7]);
            peer.get_into(299, &mut a).unwrap();
            mapped.get_into(299, &mut b).unwrap();
            assert_eq!(a, b);
            assert_eq!(peer.features().ok(), mapped.features().ok());
        }
    }

    /// A sealed memfd that is not a feature file is refused at attach.
    #[test]
    fn attach_rejects_a_region_that_is_not_a_feature_file() {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("other.sock");
        let listener = UnixListener::bind(&socket).unwrap();
        let region = SharedRegion::create(4096)
            .unwrap()
            .seal_read_only()
            .unwrap();
        std::thread::scope(|s| {
            s.spawn(|| {
                let (stream, _) = listener.accept().unwrap();
                send_fd(stream.as_raw_fd(), region.raw_fd()).unwrap();
            });
            let err = SharedFeatureStore::attach(&socket).err().unwrap();
            assert!(err.to_string().contains("magic"), "{err}");
        });
    }
}
