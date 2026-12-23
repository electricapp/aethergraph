//! Write-ahead log for [`DynamicGraph`](crate::DynamicGraph) crash durability.
//!
//! Append-only log of every edge insertion. On startup, [`replay`] walks the
//! log and rebuilds the graph in memory. The log is the source of truth;
//! anything not in the log is lost on crash.
//!
//! # Durability contract
//!
//! - [`WalWriter::append_edges`] stages records in memory, spilling to the
//!   file when the buffer fills; neither is a durability point.
//! - [`WalWriter::sync`] writes what is staged and calls `fdatasync(2)`, so
//!   all preceding edges survive a process / kernel / power crash.
//! - [`Writer::commit`](crate::Writer::commit) calls `sync` once. A crash
//!   before it returns can lose any of the guard's inserts, keeping a prefix;
//!   a crash after it loses none.
//! - A guard that fails or panics calls [`WalWriter::rollback`], which cuts
//!   the file back to the last sync, spilled records included.
//!
//! # File format
//!
//! Header (16 bytes, written once at file creation):
//!
//! ```text
//! [0..8 ] magic    = b"AGWAL\0\0\0"
//! [8..12] version  = u32 LE, 1
//! [12..16] reserved = 0
//! ```
//!
//! Then 12-byte records, each an edge or a mark:
//!
//! ```text
//! [0..4 ] src      u32 LE  — u32::MAX, which no vertex can be, for a mark
//! [4..8 ] dst      u32 LE  — for a mark, this record's position (mod 2^32)
//! [8..12] crc32    u32 LE  — CRC32 of bytes [0..8] (IEEE polynomial)
//! ```
//!
//! # Torn or corrupt?
//!
//! A mark is written only when everything before it has been fsynced: first
//! thing after a sync, and on close. That settles what a bad record means:
//!
//! - With a mark somewhere after it, the record was durable once, so the
//!   file has been damaged. Replay fails with [`WalError::Corrupt`] and
//!   nothing is cut.
//! - With no mark after it, it belongs to a commit that was being written
//!   when the process died. Recovery cuts the file there.
//!
//! The one case the format cannot tell apart is damage to the very last
//! commit of a run that crashed after syncing it.
//!
//! # What is NOT in scope
//!
//! - **Checkpoints / log truncation**: the log grows unbounded today. A
//!   future checkpoint API will let callers snapshot the in-memory state
//!   and truncate everything below the checkpoint epoch.
//! - **Atomic batch semantics**: a crash mid-commit can recover a prefix.
//! - **Concurrent writers**: a `WalWriter` holds an exclusive advisory
//!   lock on the file for its lifetime, so a second open of the same path
//!   fails with [`WalError::Locked`] instead of interleaving appends.

use std::fs::{File, OpenOptions, TryLockError};
use std::io::{self, BufReader, ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub(crate) const MAGIC: [u8; 8] = *b"AGWAL\0\0\0";
pub(crate) const VERSION: u32 = 1;
pub(crate) const HEADER_LEN: u64 = 16;
pub(crate) const RECORD_LEN: usize = 12;

/// Writer/reader buffer size. Sized so a full commit interval's records
/// (65,536 edges from the ingest drivers) reach the file in one `write(2)`
/// and replay pulls the log in 1 MiB reads.
pub(crate) const BUF_CAPACITY: usize = 1 << 20;

/// `src` of a mark record. Vertex ids stop below it.
const MARK: u32 = u32::MAX;

/// Errors surfaced by WAL writes / replay. A torn tail is not an error: it
/// is reported through [`ReplayOutcome::truncate_to`].
#[derive(Debug)]
pub enum WalError {
    /// Underlying I/O failure (open, read, write, fsync).
    Io(io::Error),
    /// File exists but the magic header doesn't match — it isn't ours, or
    /// it's been overwritten by another process.
    BadMagic { found: [u8; 8] },
    /// The WAL file is exclusively locked by another `WalWriter` (in this
    /// process or another). Two writers appending to one log would
    /// silently overwrite each other, so only one may hold it open.
    Locked,
    /// The record at `offset` is damaged, and later records prove it was
    /// durable once. The file has not been changed.
    Corrupt { offset: u64 },
    /// The header names a version other than ours.
    UnknownVersion(u32),
    /// A replayed record references a vertex at or beyond the
    /// `num_vertices` the graph was opened with — the WAL was written
    /// against a larger graph than the one being recovered into.
    RecordOutOfRange {
        src: u32,
        dst: u32,
        num_vertices: u64,
    },
    /// The arena filled up before every record was replayed. Reopen
    /// with a larger arena.
    ReplayArenaFull,
}

impl std::fmt::Display for WalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "WAL io error: {e}"),
            Self::BadMagic { found } => write!(f, "WAL bad magic: {found:?}"),
            Self::Locked => write!(f, "WAL file is locked by another writer"),
            Self::Corrupt { offset } => write!(
                f,
                "WAL is damaged at byte {offset}, before records that were already durable; \
                 nothing was changed. Restore the file, or cut it at that byte to accept \
                 losing everything after it"
            ),
            Self::UnknownVersion(v) => write!(f, "WAL version {v} not supported"),
            Self::RecordOutOfRange {
                src,
                dst,
                num_vertices,
            } => write!(
                f,
                "WAL record ({src}, {dst}) exceeds num_vertices {num_vertices}; \
                 the log was written against a larger graph"
            ),
            Self::ReplayArenaFull => {
                write!(
                    f,
                    "arena filled during WAL replay; reopen with a larger arena"
                )
            }
        }
    }
}

impl std::error::Error for WalError {}

impl From<io::Error> for WalError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// One edge insertion event. The replay callback receives one of these per
/// successfully-deserialized record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdgeRecord {
    pub src: u32,
    pub dst: u32,
}

/// Append-only log writer.
#[derive(Debug)]
pub struct WalWriter {
    file: File,
    /// Records staged in userspace, flushed to the file at `BUF_CAPACITY`
    /// or by `sync`. Owned outright rather than held in a `BufWriter` so
    /// the committed prefix can be dropped in place: the ring path writes
    /// straight out of this buffer, and `BufWriter` exposes no way to
    /// discard bytes it has already handed to the kernel.
    buf: Vec<u8>,
    /// File length. The write position is always here.
    written: u64,
    /// The prefix of the file known to be on the medium.
    synced: u64,
    /// The synced prefix holds records and no mark says so yet.
    mark_due: bool,
    /// The kernel may still be writing an unconfirmed commit, so the file's
    /// length is unknown; nothing may touch it again.
    abandoned: bool,
    /// Lazily-built ring for the linked write→fdatasync group commit.
    /// `None` before first use or after ring setup failed (the portable
    /// two-syscall path serves those cases).
    #[cfg(all(target_os = "linux", feature = "io-uring"))]
    ring: Option<UringCommit>,
    /// Set once ring construction has been attempted, so a kernel
    /// without io_uring is probed exactly once.
    #[cfg(all(target_os = "linux", feature = "io-uring"))]
    ring_probed: bool,
    /// Test-only fault: bytes the file may still accept before one write
    /// fails with an injected error.
    #[cfg(test)]
    fault_after: Option<usize>,
}

/// Wrapper existing solely because `io_uring::IoUring` has no `Debug`.
#[cfg(all(target_os = "linux", feature = "io-uring"))]
struct UringCommit {
    ring: io_uring::IoUring,
}

#[cfg(all(target_os = "linux", feature = "io-uring"))]
impl std::fmt::Debug for UringCommit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UringCommit { .. }")
    }
}

impl WalWriter {
    /// Open the WAL at `path` for appending, creating it if needed.
    pub fn create_or_open(path: impl AsRef<Path>) -> Result<Self, WalError> {
        Self::open_replaying(path, |_| Ok(())).map(|(wal, _)| wal)
    }

    /// Open (or create) the WAL at `path`, replay every intact record
    /// through `apply`, cut a torn tail, and return the writer positioned
    /// for appends. Everything replayed is durable when this returns.
    ///
    /// Takes an exclusive advisory lock on the file, held until the writer
    /// is dropped, before reading anything: an opener that loses the race
    /// fails with [`WalError::Locked`] and can never cut records the lock
    /// holder is appending. An `Err` from `apply` aborts before any change.
    pub fn open_replaying<F>(
        path: impl AsRef<Path>,
        apply: F,
    ) -> Result<(Self, ReplayOutcome), WalError>
    where
        F: FnMut(EdgeRecord) -> Result<(), WalError>,
    {
        let path = path.as_ref();
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        file.try_lock().map_err(|e| match e {
            TryLockError::WouldBlock => WalError::Locked,
            TryLockError::Error(e) => WalError::Io(e),
        })?;

        let len = file.metadata()?.len();
        let outcome = if read_header(&mut file, len)? {
            replay_records(&file, len, apply)?
        } else {
            create(&mut file, path)?;
            Replayed::default()
        };
        if let Some(end) = outcome.torn_at {
            tracing::warn!(
                offset = end,
                dropped_bytes = len - end,
                "WAL ends in an unfinished commit; cutting it"
            );
            file.set_len(end)?;
        }
        let end = file.seek(SeekFrom::End(0))?;
        // Without this, a later crash could bring the torn bytes back under
        // new appends, or lose records a killed process had not synced but
        // that were just replayed.
        file.sync_data()?;
        let wal = Self {
            file,
            buf: Vec::with_capacity(BUF_CAPACITY),
            written: end,
            synced: end,
            mark_due: end > HEADER_LEN && !outcome.ends_in_mark,
            abandoned: false,
            #[cfg(all(target_os = "linux", feature = "io-uring"))]
            ring: None,
            #[cfg(all(target_os = "linux", feature = "io-uring"))]
            ring_probed: false,
            #[cfg(test)]
            fault_after: None,
        };
        Ok((wal, outcome.into()))
    }

    /// Append one edge record. The bytes stage in the in-process buffer; a
    /// later [`sync`](Self::sync) writes and fsyncs them. An `Err` stages
    /// nothing.
    pub fn append_edge(&mut self, rec: EdgeRecord) -> Result<(), WalError> {
        self.append_edges(rec.src, &[rec.dst])
    }

    /// Append one record per `(src, dst)` for `dst` in `dsts`, all or
    /// nothing: the only fallible step — spilling earlier records to make
    /// room — runs before any of these is staged, so an `Err` leaves none
    /// of them to be flushed later. A batch larger than the buffer grows it
    /// rather than spilling part of itself.
    ///
    /// # Panics
    /// Panics if `src` is `u32::MAX`, which is not a vertex id.
    pub fn append_edges(&mut self, src: u32, dsts: &[u32]) -> Result<(), WalError> {
        assert!(src != MARK, "u32::MAX is not a vertex id");
        let need = (dsts.len() + 1) * RECORD_LEN;
        if !self.buf.is_empty() && self.buf.len() + need > BUF_CAPACITY {
            self.flush_buf()?;
        }
        self.buf.reserve(need);
        self.stage_mark();
        for &dst in dsts {
            self.buf.extend_from_slice(&encode(src, dst));
        }
        Ok(())
    }

    /// Stage a mark if one is due. It is due only right after a sync, when
    /// nothing is staged or spilled, so its claim holds.
    fn stage_mark(&mut self) {
        if std::mem::take(&mut self.mark_due) {
            debug_assert_eq!(self.pending_bytes(), 0);
            let mark = encode(MARK, position(self.written));
            self.buf.extend_from_slice(&mark);
        }
    }

    /// Make the log's end provable: every record so far was synced.
    fn close_with_mark(&mut self) -> Result<(), WalError> {
        self.stage_mark();
        self.sync()?;
        self.mark_due = false;
        Ok(())
    }

    /// Hand the staged bytes to the kernel and empty the buffer, without a
    /// durability barrier.
    ///
    /// On a write error, the bytes the kernel already accepted are dropped
    /// from the buffer, so a retry resumes exactly where the file ends
    /// instead of writing that prefix twice.
    fn flush_buf(&mut self) -> Result<(), WalError> {
        let mut done = 0;
        let result = loop {
            if done == self.buf.len() {
                break Ok(());
            }
            match self.write_some(done) {
                Ok(0) => break Err(WalError::Io(ErrorKind::WriteZero.into())),
                Ok(n) => done += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => break Err(WalError::Io(e)),
            }
        };
        self.took(done);
        result
    }

    /// The file accepted the first `n` staged bytes.
    fn took(&mut self, n: usize) {
        self.buf.drain(..n);
        self.written += n as u64;
        // A batch that outgrew the buffer doesn't keep its capacity.
        self.buf.shrink_to(BUF_CAPACITY);
    }

    /// One `write(2)` of the staged bytes from `from` onward.
    fn write_some(&mut self, from: usize) -> io::Result<usize> {
        #[cfg(test)]
        if let Some(left) = self.fault_after {
            if left == 0 {
                self.fault_after = None;
                return Err(io::Error::other("injected WAL write fault"));
            }
            let end = from + left.min(self.buf.len() - from);
            let n = self.file.write(&self.buf[from..end])?;
            self.fault_after = Some(left - n);
            return Ok(n);
        }
        self.file.write(&self.buf[from..])
    }

    /// Test-only: let the file accept `bytes` more bytes, then fail the
    /// next write once.
    #[cfg(test)]
    pub(crate) fn inject_write_fault(&mut self, bytes: usize) {
        self.fault_after = Some(bytes);
    }

    /// Write the staged bytes and fsync — every record durably written
    /// before this call survives a crash. No-op if nothing has been
    /// appended since the last sync.
    ///
    /// With the `io-uring` feature on Linux, the staged bytes and the
    /// fdatasync go to the kernel as one linked SQE chain — a single
    /// `io_uring_enter` replaces the write + fdatasync syscall pair, and
    /// the link makes the kernel enforce write-before-sync ordering.
    pub fn sync(&mut self) -> Result<(), WalError> {
        if self.abandoned {
            return Err(WalError::Io(io::Error::other(
                "an earlier commit was never confirmed",
            )));
        }
        if self.pending_bytes() == 0 {
            return Ok(());
        }
        #[cfg(all(target_os = "linux", feature = "io-uring"))]
        let durable = self.sync_uring()?;
        #[cfg(not(all(target_os = "linux", feature = "io-uring")))]
        let durable = false;
        if !durable {
            self.flush_buf()?;
            self.file.sync_data()?;
        }
        self.synced = self.written;
        self.mark_due = true;
        Ok(())
    }

    /// Drop everything appended since the last [`sync`](Self::sync), staged
    /// or already in the file.
    pub fn rollback(&mut self) -> Result<(), WalError> {
        self.buf.clear();
        if self.abandoned {
            return Ok(());
        }
        if self.written != self.synced {
            self.file.set_len(self.synced)?;
            self.file.seek(SeekFrom::Start(self.synced))?;
            self.written = self.synced;
        }
        // The rolled-back bytes may have included the mark.
        self.mark_due = self.synced > HEADER_LEN;
        Ok(())
    }

    /// Bytes appended since the last successful `sync()`. Mainly for
    /// telemetry / tests.
    pub fn pending_bytes(&self) -> u64 {
        self.written - self.synced + self.buf.len() as u64
    }

    /// Group commit over io_uring. Returns `Ok(true)` when everything
    /// appended is durable, `Ok(false)` to let the portable path finish (ring
    /// unavailable, or a short write), `Err` on a real I/O failure.
    #[cfg(all(target_os = "linux", feature = "io-uring"))]
    fn sync_uring(&mut self) -> Result<bool, WalError> {
        use io_uring::{IoUring, opcode, types};
        use std::os::unix::io::AsRawFd;

        if !self.ring_probed {
            self.ring_probed = true;
            match IoUring::new(4) {
                // The write SQE below submits offset -1, which only means
                // "use and advance the file cursor" when the kernel reports
                // IORING_FEAT_RW_CUR_POS. Without it that offset is taken
                // literally and the record lands at 2^64-1, so the absence
                // of the feature has to disable the ring, not just the
                // absence of io_uring.
                Ok(ring) if ring.params().is_feature_rw_cur_pos() => {
                    self.ring = Some(UringCommit { ring })
                }
                Ok(_) => {
                    tracing::debug!(
                        "io_uring lacks IORING_FEAT_RW_CUR_POS; WAL uses write+fdatasync"
                    );
                }
                Err(e) => {
                    tracing::debug!(error = %e, "io_uring unavailable; WAL uses write+fdatasync");
                }
            }
        }
        if self.ring.is_none() {
            return Ok(false);
        }

        let len = self.buf.len();
        if len == 0 {
            // Capacity flushes already handed every record to the kernel;
            // only the durability barrier is outstanding, and a bare
            // fdatasync beats a two-SQE chain carrying a zero-length write.
            self.file.sync_data()?;
            return Ok(true);
        }
        // Raw pointer rather than a slice borrow: the SQE build below needs
        // `self.ring` mutably while the kernel reads these bytes.
        let buf_ptr = self.buf.as_ptr();
        let fd = types::Fd(self.file.as_raw_fd());
        let want = len.min(u32::MAX as usize);
        #[cfg(test)]
        let (fd, want) = match self.fault_after {
            // The kernel itself refuses this one, so the ring's own error
            // handling runs.
            Some(0) => {
                self.fault_after = None;
                (types::Fd(-1), want)
            }
            Some(left) => {
                self.fault_after = Some(left - left.min(want));
                (fd, left.min(want))
            }
            None => (fd, want),
        };
        let commit = self
            .ring
            .as_mut()
            .expect("ring presence checked immediately above");

        // Offset -1: append at the file's own cursor and advance it,
        // exactly like the write(2) the portable path would issue. A buffer
        // past u32::MAX is written short and finished by the portable path.
        let write_sqe = opcode::Write::new(fd, buf_ptr, want as u32)
            .offset(u64::MAX)
            .build()
            .flags(io_uring::squeue::Flags::IO_LINK)
            .user_data(1);
        let fsync_sqe = opcode::Fsync::new(fd)
            .flags(types::FsyncFlags::DATASYNC)
            .build()
            .user_data(2);

        {
            let mut sq = commit.ring.submission();
            // SAFETY: `buf_ptr` addresses `self.buf`, which nothing touches
            // until both CQEs are reaped below; if they can't be, the
            // buffer is leaked rather than freed under the kernel.
            let pushed = unsafe { sq.push(&write_sqe) };
            pushed.expect("empty 4-entry ring accepts the write SQE");
            // SAFETY: the fsync SQE references only the fd, which stays
            // open for the life of `self.file`.
            let pushed = unsafe { sq.push(&fsync_sqe) };
            pushed.expect("4-entry ring accepts the linked fsync SQE");
        }
        let (written, synced) = match reap_commit(&mut commit.ring) {
            Ok(results) => results,
            Err(e) => {
                // Completion can't be confirmed, so the kernel may still be
                // reading the buffer, and a later sync would reap this
                // commit's CQEs as its own. Leak both rather than free or
                // reuse them, and leave the file alone: its tail is unknown.
                self.abandoned = true;
                std::mem::forget(std::mem::take(&mut self.buf));
                std::mem::forget(self.ring.take());
                return Err(WalError::Io(e));
            }
        };

        if written < 0 {
            return Err(WalError::Io(io::Error::from_raw_os_error(-written)));
        }
        let written = written as usize;
        self.took(written);
        if written < len {
            // Rare (disk full mid-write): the linked fsync was canceled.
            // The portable path finishes the tail.
            return Ok(false);
        }
        // A canceled link (-ECANCELED) cannot happen here: the write
        // completed fully, so the chain proceeded to the fsync.
        if synced < 0 {
            return Err(WalError::Io(io::Error::from_raw_os_error(-synced)));
        }
        Ok(true)
    }
}

/// Transient `io_uring_enter` failures retried before a commit is given up.
#[cfg(all(target_os = "linux", feature = "io-uring"))]
const MAX_RING_STALLS: u32 = 10_000;

/// Submit and reap the group commit's two CQEs — `(write, fsync)` results.
///
/// A signal can end the wait with the SQEs submitted and only some CQEs
/// posted, so this loops until both are in hand, re-entering on EINTR and
/// on transient EAGAIN/EBUSY. An `Err` means completion can no longer be
/// confirmed.
#[cfg(all(target_os = "linux", feature = "io-uring"))]
fn reap_commit(ring: &mut io_uring::IoUring) -> io::Result<(i32, i32)> {
    let mut written: Option<i32> = None;
    let mut synced: Option<i32> = None;
    let mut stalls = 0u32;
    loop {
        for cqe in ring.completion() {
            match cqe.user_data() {
                1 => written = Some(cqe.result()),
                2 => synced = Some(cqe.result()),
                _ => {}
            }
        }
        if let (Some(w), Some(s)) = (written, synced) {
            return Ok((w, s));
        }
        let want = usize::from(written.is_none()) + usize::from(synced.is_none());
        match ring.submit_and_wait(want) {
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e)
                if matches!(e.raw_os_error(), Some(libc::EAGAIN | libc::EBUSY))
                    && stalls < MAX_RING_STALLS =>
            {
                stalls += 1;
                std::thread::yield_now();
            }
            Err(e) => return Err(e),
        }
    }
}

impl Drop for WalWriter {
    fn drop(&mut self) {
        if self.abandoned {
            return;
        }
        // Best effort: there is nobody to report to.
        if let Err(e) = self.sync().and_then(|()| self.close_with_mark()) {
            tracing::error!(error = %e, "WAL sync on drop failed; recent edges may be lost");
        }
    }
}

fn encode(src: u32, dst: u32) -> [u8; RECORD_LEN] {
    let mut rec = [0u8; RECORD_LEN];
    rec[0..4].copy_from_slice(&src.to_le_bytes());
    rec[4..8].copy_from_slice(&dst.to_le_bytes());
    let crc = crc32fast::hash(&rec[..8]);
    rec[8..12].copy_from_slice(&crc.to_le_bytes());
    rec
}

/// `(src, dst)` if the checksum holds.
fn decode(rec: &[u8; RECORD_LEN]) -> Option<(u32, u32)> {
    let word = |i: usize| u32::from_le_bytes([rec[i], rec[i + 1], rec[i + 2], rec[i + 3]]);
    (word(8) == crc32fast::hash(&rec[..8])).then(|| (word(0), word(4)))
}

/// Position of the record at file offset `at`, as a mark there stores it: a
/// stale mark from elsewhere on the disk doesn't match.
fn position(at: u64) -> u32 {
    ((at - HEADER_LEN) / RECORD_LEN as u64) as u32
}

fn header() -> [u8; HEADER_LEN as usize] {
    let mut header = [0u8; HEADER_LEN as usize];
    header[..8].copy_from_slice(&MAGIC);
    header[8..12].copy_from_slice(&VERSION.to_le_bytes());
    header
}

/// Read the header of a log `len` bytes long, leaving `file` just past it.
///
/// False means there is no log yet: the file is empty, or holds the start of
/// our header, torn by a crash during creation. Records only follow a synced
/// header, so there is nothing to lose. Any other short file is somebody
/// else's.
fn read_header(file: &mut File, len: u64) -> Result<bool, WalError> {
    let mut found = [0u8; HEADER_LEN as usize];
    let found = &mut found[..len.min(HEADER_LEN) as usize];
    file.read_exact(found)?;
    let whole = found.len() as u64 == HEADER_LEN;
    if header().starts_with(found) {
        return Ok(whole);
    }
    let mut magic = [0u8; 8];
    let n = found.len().min(8);
    magic[..n].copy_from_slice(&found[..n]);
    if magic != MAGIC || !whole {
        return Err(WalError::BadMagic { found: magic });
    }
    match u32::from_le_bytes([found[8], found[9], found[10], found[11]]) {
        // Only the reserved bytes differ.
        VERSION => Ok(true),
        other => Err(WalError::UnknownVersion(other)),
    }
}

/// Start a fresh log in `file`, durable before anyone appends a record.
fn create(file: &mut File, path: &Path) -> Result<(), WalError> {
    file.set_len(0)?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(&header())?;
    file.sync_data()?;
    // The new directory entry must also be durable: without an fsync of the
    // parent directory, a power loss can lose the whole file even though
    // every later sync() succeeded.
    #[cfg(unix)]
    {
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        File::open(parent)?.sync_all()?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

/// Replay every record in the WAL at `path`, invoking `apply` for each;
/// an `Err` from `apply` aborts the walk and is returned as-is. Stops
/// cleanly at end-of-file or at a torn tail — a commit that was being
/// written when the process died — and reports where it starts. Damage to
/// records that were already durable is [`WalError::Corrupt`], returned
/// after the intact records before it have been applied.
///
/// A missing file, an empty one, or one holding only the start of a header
/// is treated as "no records yet".
///
/// This reads without the writer's lock: it inspects the log as of the
/// length measured at open and ignores bytes appended afterwards. Recovery
/// that will append goes through [`WalWriter::open_replaying`].
pub fn replay<F>(path: impl AsRef<Path>, apply: F) -> Result<ReplayOutcome, WalError>
where
    F: FnMut(EdgeRecord) -> Result<(), WalError>,
{
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Replayed::default().into()),
        Err(e) => return Err(WalError::Io(e)),
    };
    let len = file.metadata()?.len();
    if read_header(&mut file, len)? {
        return replay_records(file, len, apply).map(Into::into);
    }
    Ok(ReplayOutcome {
        applied: 0,
        truncate_to: (len > 0).then_some(0),
    })
}

/// What [`replay_records`] found.
#[derive(Default)]
struct Replayed {
    applied: u64,
    torn_at: Option<u64>,
    /// The last intact record is a mark.
    ends_in_mark: bool,
}

impl From<Replayed> for ReplayOutcome {
    fn from(r: Replayed) -> Self {
        Self {
            applied: r.applied,
            truncate_to: r.torn_at,
        }
    }
}

/// Walk the records of a log `total_len` bytes long from a reader
/// positioned just past the header. Bytes past `total_len` are never read,
/// so a log growing underneath is not mistaken for a torn tail.
fn replay_records<R, F>(inner: R, total_len: u64, mut apply: F) -> Result<Replayed, WalError>
where
    R: Read,
    F: FnMut(EdgeRecord) -> Result<(), WalError>,
{
    let mut records = BufReader::with_capacity(BUF_CAPACITY, inner.take(total_len - HEADER_LEN));
    let mut out = Replayed::default();
    let mut at = HEADER_LEN;
    let mut buf = [0u8; RECORD_LEN];
    while at + RECORD_LEN as u64 <= total_len {
        match records.read_exact(&mut buf) {
            Ok(()) => {}
            // The file shrank since it was measured.
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(WalError::Io(e)),
        }
        let record = decode(&buf);
        let mark = record == Some((MARK, position(at)));
        match (record, out.torn_at) {
            (None, None) => out.torn_at = Some(at),
            (None, Some(_)) => {}
            // Past a bad record nothing is applied; the rest only tells
            // whether that record had been durable.
            (Some(_), Some(offset)) => {
                if mark {
                    return Err(WalError::Corrupt { offset });
                }
            }
            (Some((src, dst)), None) => {
                out.ends_in_mark = mark;
                if !mark {
                    apply(EdgeRecord { src, dst })?;
                    out.applied += 1;
                }
            }
        }
        at += RECORD_LEN as u64;
    }
    if at != total_len {
        // A partial record at the end.
        out.torn_at.get_or_insert(at);
    }
    Ok(out)
}

/// Summary of a `replay()` call.
#[derive(Debug, Clone, Copy)]
pub struct ReplayOutcome {
    /// Number of records successfully delivered to the apply callback.
    pub applied: u64,
    /// If `Some`, the file ends in an unfinished commit starting at this
    /// byte. [`WalWriter::open_replaying`] cuts it there.
    pub truncate_to: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_wal() -> tempfile::NamedTempFile {
        tempfile::NamedTempFile::new().unwrap()
    }

    const REC: u64 = RECORD_LEN as u64;

    fn collect(path: &Path) -> (Vec<EdgeRecord>, Result<ReplayOutcome, WalError>) {
        let mut got = Vec::new();
        let outcome = replay(path, |r| {
            got.push(r);
            Ok(())
        });
        (got, outcome)
    }

    #[test]
    fn create_writes_header_and_fsyncs() {
        let tmp = tmp_wal();
        {
            let _w = WalWriter::create_or_open(tmp.path()).unwrap();
        }
        let bytes = std::fs::read(tmp.path()).unwrap();
        assert_eq!(bytes, b"AGWAL\0\0\0\x01\0\0\0\0\0\0\0");
    }

    #[test]
    fn append_replay_round_trip() {
        let tmp = tmp_wal();
        let mut w = WalWriter::create_or_open(tmp.path()).unwrap();
        for (src, dst) in [(0u32, 1u32), (2, 3), (4, 5)] {
            w.append_edge(EdgeRecord { src, dst }).unwrap();
        }
        w.sync().unwrap();
        drop(w);

        let mut got = Vec::new();
        let out = replay(tmp.path(), |r| {
            got.push(r);
            Ok(())
        })
        .unwrap();
        assert_eq!(out.applied, 3);
        assert!(out.truncate_to.is_none());
        assert_eq!(
            got,
            vec![
                EdgeRecord { src: 0, dst: 1 },
                EdgeRecord { src: 2, dst: 3 },
                EdgeRecord { src: 4, dst: 5 },
            ]
        );
    }

    #[test]
    fn reopen_preserves_existing_records() {
        let tmp = tmp_wal();
        {
            let mut w = WalWriter::create_or_open(tmp.path()).unwrap();
            w.append_edge(EdgeRecord { src: 7, dst: 8 }).unwrap();
            w.sync().unwrap();
        }
        {
            let mut w = WalWriter::create_or_open(tmp.path()).unwrap();
            w.append_edge(EdgeRecord { src: 9, dst: 10 }).unwrap();
            w.sync().unwrap();
        }
        let mut got = Vec::new();
        replay(tmp.path(), |r| {
            got.push(r);
            Ok(())
        })
        .unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].src, 7);
        assert_eq!(got[1].src, 9);
    }

    #[test]
    fn corrupt_tail_detected_via_crc() {
        let tmp = tmp_wal();
        {
            let mut w = WalWriter::create_or_open(tmp.path()).unwrap();
            w.append_edge(EdgeRecord { src: 0, dst: 1 }).unwrap();
            w.sync().unwrap();
        }
        // Simulate a torn write: append a "record" with the wrong CRC.
        {
            let mut f = OpenOptions::new().append(true).open(tmp.path()).unwrap();
            f.write_all(&[0xAA; RECORD_LEN]).unwrap();
            f.sync_data().unwrap();
        }
        let mut got = Vec::new();
        let out = replay(tmp.path(), |r| {
            got.push(r);
            Ok(())
        })
        .unwrap();
        assert_eq!(got.len(), 1, "first (good) record applied");
        assert_eq!(
            out.truncate_to,
            Some(HEADER_LEN + 2 * REC),
            "the edge and the closing mark stay"
        );
    }

    #[test]
    fn short_torn_tail_reports_truncation() {
        let tmp = tmp_wal();
        {
            let mut w = WalWriter::create_or_open(tmp.path()).unwrap();
            w.append_edge(EdgeRecord { src: 0, dst: 1 }).unwrap();
            w.sync().unwrap();
        }
        // Simulate a torn write that flushed only part of a record.
        {
            let mut f = OpenOptions::new().append(true).open(tmp.path()).unwrap();
            f.write_all(&[0xAA; 10]).unwrap();
            f.sync_data().unwrap();
        }
        let mut got = Vec::new();
        let out = replay(tmp.path(), |r| {
            got.push(r);
            Ok(())
        })
        .unwrap();
        assert_eq!(got.len(), 1, "good record applied");
        assert_eq!(
            out.truncate_to,
            Some(HEADER_LEN + 2 * REC),
            "short tail must be reported for truncation, not ignored"
        );
    }

    #[test]
    fn bad_magic_rejected() {
        let tmp = tmp_wal();
        {
            let mut f = File::create(tmp.path()).unwrap();
            f.write_all(b"NOTAGWAL\0\0\0\0\0\0\0\0").unwrap();
        }
        match WalWriter::create_or_open(tmp.path()) {
            Err(WalError::BadMagic { .. }) => {}
            other => panic!("expected BadMagic, got {other:?}"),
        }
    }

    #[test]
    fn torn_header_is_reinitialized_by_create_or_open() {
        // A crash during initial creation can leave a header shorter than
        // HEADER_LEN. It carries no records, so create_or_open clears it
        // and writes a fresh header rather than failing.
        let tmp = tmp_wal();
        {
            let mut f = File::create(tmp.path()).unwrap();
            f.write_all(&MAGIC[..4]).unwrap(); // half the magic, no version
        }
        {
            let mut w = WalWriter::create_or_open(tmp.path()).unwrap();
            w.append_edge(EdgeRecord { src: 0, dst: 1 }).unwrap();
            w.sync().unwrap();
        }
        let bytes = std::fs::read(tmp.path()).unwrap();
        assert_eq!(&bytes[..8], &MAGIC, "header rewritten");
        // One edge and the closing mark.
        assert_eq!(bytes.len(), HEADER_LEN as usize + 2 * RECORD_LEN);

        let mut got = Vec::new();
        let out = replay(tmp.path(), |r| {
            got.push(r);
            Ok(())
        })
        .unwrap();
        assert_eq!(got.len(), 1);
        assert!(out.truncate_to.is_none());
    }

    #[test]
    fn torn_header_replay_reports_truncate_to_zero() {
        let tmp = tmp_wal();
        {
            let mut f = File::create(tmp.path()).unwrap();
            f.write_all(&MAGIC[..4]).unwrap();
        }
        let mut got = Vec::new();
        let out = replay(tmp.path(), |r| {
            got.push(r);
            Ok(())
        })
        .unwrap();
        assert!(got.is_empty(), "a torn header carries no records");
        assert_eq!(
            out.truncate_to,
            Some(0),
            "partial header must be cleared before reopening"
        );
    }

    #[test]
    fn second_open_fails_while_locked() {
        let tmp = tmp_wal();
        let w = WalWriter::create_or_open(tmp.path()).unwrap();
        match WalWriter::create_or_open(tmp.path()) {
            Err(WalError::Locked) => {}
            other => panic!("expected Locked, got {other:?}"),
        }
        // Dropping the writer releases the lock with its File.
        drop(w);
        WalWriter::create_or_open(tmp.path()).unwrap();
    }

    #[test]
    fn rollback_drops_everything_since_the_last_sync() {
        for spill in [false, true] {
            let tmp = tmp_wal();
            let mut w = WalWriter::create_or_open(tmp.path()).unwrap();
            w.append_edge(EdgeRecord { src: 0, dst: 1 }).unwrap();
            w.sync().unwrap();
            // More than the buffer holds, so part of it reaches the file.
            let n = if spill { BUF_CAPACITY / RECORD_LEN } else { 5 } as u32;
            for i in 0..=n {
                w.append_edge(EdgeRecord { src: 2, dst: i }).unwrap();
            }
            assert_eq!(w.written > w.synced, spill);
            w.rollback().unwrap();
            assert_eq!(w.pending_bytes(), 0);
            w.append_edge(EdgeRecord { src: 4, dst: 5 }).unwrap();
            w.sync().unwrap();
            drop(w);

            let (got, outcome) = collect(tmp.path());
            assert!(outcome.unwrap().truncate_to.is_none());
            let srcs: Vec<u32> = got.iter().map(|r| r.src).collect();
            assert_eq!(srcs, [0, 4]);
        }
    }

    #[test]
    fn damage_to_synced_records_is_reported_and_nothing_is_cut() {
        let tmp = tmp_wal();
        // Three commits, then a clean close.
        let mut w = WalWriter::create_or_open(tmp.path()).unwrap();
        for c in 0..3 {
            w.append_edges(c, &[10, 11]).unwrap();
            w.sync().unwrap();
        }
        drop(w);
        let good = std::fs::read(tmp.path()).unwrap();
        // The last record is the closing mark: without it no edge is lost.
        let edges_end = good.len() - RECORD_LEN;
        for at in (HEADER_LEN as usize..edges_end).step_by(5) {
            let mut bad = good.clone();
            bad[at] ^= 0x10;
            std::fs::write(tmp.path(), &bad).unwrap();
            let opened = WalWriter::open_replaying(tmp.path(), |_| Ok(()));
            let start = HEADER_LEN + (at as u64 - HEADER_LEN) / REC * REC;
            match opened {
                Err(WalError::Corrupt { offset }) => assert_eq!(offset, start),
                other => panic!("byte {at}: expected Corrupt, got {other:?}"),
            }
            assert_eq!(std::fs::read(tmp.path()).unwrap(), bad, "byte {at}");
        }
    }

    /// Damage the last edge of the closed log at `path`; is it noticed?
    fn last_edge_is_proven(path: &Path) -> bool {
        let mut bytes = std::fs::read(path).unwrap();
        let edge = bytes.len() - 2 * RECORD_LEN;
        bytes[edge] ^= 1;
        std::fs::write(path, &bytes).unwrap();
        matches!(collect(path).1, Err(WalError::Corrupt { .. }))
    }

    #[test]
    fn closing_proves_the_last_commit_after_a_rollback() {
        let tmp = tmp_wal();
        let mut w = WalWriter::create_or_open(tmp.path()).unwrap();
        w.append_edge(EdgeRecord { src: 0, dst: 1 }).unwrap();
        w.sync().unwrap();
        // This stages the mark for the first commit, then takes it back.
        w.append_edge(EdgeRecord { src: 2, dst: 3 }).unwrap();
        w.rollback().unwrap();
        drop(w);
        assert!(last_edge_is_proven(tmp.path()));
    }

    #[test]
    fn reopening_proves_the_last_commit_of_a_killed_process() {
        let tmp = tmp_wal();
        let mut w = WalWriter::create_or_open(tmp.path()).unwrap();
        w.append_edge(EdgeRecord { src: 0, dst: 1 }).unwrap();
        w.sync().unwrap();
        // Killed after the commit, before it could close the log.
        let left = std::fs::read(tmp.path()).unwrap();
        assert_eq!(left.len(), HEADER_LEN as usize + RECORD_LEN);
        drop(w);
        std::fs::write(tmp.path(), &left).unwrap();
        drop(WalWriter::create_or_open(tmp.path()).unwrap());
        assert!(last_edge_is_proven(tmp.path()));
    }

    #[test]
    fn a_commit_torn_out_of_order_is_cut_at_its_first_hole() {
        let tmp = tmp_wal();
        let mut w = WalWriter::create_or_open(tmp.path()).unwrap();
        w.append_edges(1, &[2, 3]).unwrap();
        w.sync().unwrap();
        let synced = w.synced;
        w.append_edges(4, &(0..1000).collect::<Vec<_>>()).unwrap();
        w.flush_buf().unwrap();
        let mut bytes = std::fs::read(tmp.path()).unwrap();
        // The process dies here. A later page of the commit got written, an
        // earlier one did not.
        std::mem::forget(w);
        let hole = synced as usize + 100;
        bytes[hole..hole + 4096].fill(0);
        let tmp = tmp_wal();
        std::fs::write(tmp.path(), &bytes).unwrap();

        let (got, outcome) = collect(tmp.path());
        let cut = synced + 100 / REC * REC;
        assert_eq!(outcome.unwrap().truncate_to, Some(cut));
        let (w, outcome) = WalWriter::open_replaying(tmp.path(), |_| Ok(())).unwrap();
        assert_eq!(outcome.applied, got.len() as u64);
        assert_eq!(w.synced, cut);
        assert_eq!(std::fs::metadata(tmp.path()).unwrap().len(), cut);
        // What survived the cut is durable now, and says so on close.
        drop(w);
        let (again, outcome) = collect(tmp.path());
        assert!(outcome.unwrap().truncate_to.is_none());
        assert_eq!(again, got);
        let mut bytes = std::fs::read(tmp.path()).unwrap();
        bytes[HEADER_LEN as usize] ^= 1;
        std::fs::write(tmp.path(), &bytes).unwrap();
        assert!(matches!(
            collect(tmp.path()).1,
            Err(WalError::Corrupt { .. })
        ));
    }

    #[test]
    fn a_mark_out_of_place_proves_nothing() {
        let tmp = tmp_wal();
        let mut bytes = header().to_vec();
        bytes.extend_from_slice(&encode(1, 2));
        bytes.extend_from_slice(&[0xAA; RECORD_LEN]);
        // A stale block from some other log.
        bytes.extend_from_slice(&encode(MARK, 77));
        std::fs::write(tmp.path(), &bytes).unwrap();
        let (got, outcome) = collect(tmp.path());
        assert_eq!(got.len(), 1);
        assert_eq!(outcome.unwrap().truncate_to, Some(HEADER_LEN + REC));
    }

    #[test]
    fn a_short_foreign_file_is_refused_untouched() {
        let tmp = tmp_wal();
        for foreign in [
            &b"my notes"[..],
            b"A",
            b"AGWALxyz",
            b"AGWAL\0\0\0\x09",
            b"AGWAL\0\0\0\x01\0\0\0\x07",
        ] {
            std::fs::write(tmp.path(), foreign).unwrap();
            for result in [
                WalWriter::create_or_open(tmp.path()).map(drop),
                replay(tmp.path(), |_| Ok(())).map(drop),
            ] {
                let expected = foreign == b"A";
                match result {
                    Err(WalError::BadMagic { .. }) if !expected => {}
                    Ok(()) if expected => {}
                    other => panic!("{foreign:?}: got {other:?}"),
                }
            }
            if foreign != b"A" {
                assert_eq!(std::fs::read(tmp.path()).unwrap(), foreign);
            }
        }
    }

    #[test]
    fn other_versions_are_refused() {
        let tmp = tmp_wal();
        let mut bytes = header();
        bytes[8] += 1;
        std::fs::write(tmp.path(), bytes).unwrap();
        assert!(matches!(
            WalWriter::create_or_open(tmp.path()),
            Err(WalError::UnknownVersion(v)) if v == VERSION + 1
        ));
    }

    #[test]
    fn empty_sync_is_noop() {
        let tmp = tmp_wal();
        let mut w = WalWriter::create_or_open(tmp.path()).unwrap();
        assert_eq!(w.pending_bytes(), 0);
        w.sync().unwrap();
        assert_eq!(w.pending_bytes(), 0);
    }

    /// Appending past `BUF_CAPACITY` spills to the file mid-guard. Every
    /// record must still replay exactly once and in order: the spill and
    /// the closing sync each write a disjoint slice of the buffer, so an
    /// off-by-one in either would duplicate or drop records at the seam.
    #[test]
    fn records_spanning_a_capacity_flush_replay_exactly_once() {
        let tmp = tmp_wal();
        let count = (BUF_CAPACITY / RECORD_LEN) as u32 + 1000;
        {
            let mut w = WalWriter::create_or_open(tmp.path()).unwrap();
            for i in 0..count {
                w.append_edge(EdgeRecord { src: i, dst: i + 1 }).unwrap();
            }
            // The spill is not a durability point: everything appended is
            // still counted as unsynced until sync() lands the barrier.
            assert_eq!(w.pending_bytes(), u64::from(count) * RECORD_LEN as u64);
            w.sync().unwrap();
            assert_eq!(w.pending_bytes(), 0);
        }

        let mut got = Vec::new();
        let out = replay(tmp.path(), |r| {
            got.push(r);
            Ok(())
        })
        .unwrap();
        assert!(out.truncate_to.is_none(), "no torn tail expected");
        assert_eq!(out.applied, u64::from(count));
        assert_eq!(got.len(), count as usize);
        for (i, rec) in got.iter().enumerate() {
            let i = i as u32;
            assert_eq!(*rec, EdgeRecord { src: i, dst: i + 1 }, "record {i}");
        }
    }

    /// A spill that fails part-way leaves the file holding a prefix of the
    /// staged bytes. The retry must resume after that prefix: rewriting it
    /// would misalign every later record.
    #[test]
    fn partially_failed_spill_resumes_without_duplicating_bytes() {
        let tmp = tmp_wal();
        let count = (BUF_CAPACITY / RECORD_LEN) as u32 + 100;
        {
            let mut w = WalWriter::create_or_open(tmp.path()).unwrap();
            // The first spill accepts 1000 bytes — mid-record — then fails.
            w.inject_write_fault(1000);
            let mut i = 0;
            let mut failures = 0;
            while i < count {
                match w.append_edge(EdgeRecord { src: i, dst: i + 1 }) {
                    Ok(()) => i += 1,
                    // A failed append staged nothing; retry the same record.
                    Err(_) => failures += 1,
                }
            }
            assert_eq!(failures, 1, "the injected fault fires once");
            w.sync().unwrap();
        }
        let mut got = Vec::new();
        let out = replay(tmp.path(), |r| {
            got.push(r);
            Ok(())
        })
        .unwrap();
        assert!(
            out.truncate_to.is_none(),
            "the log must stay record-aligned"
        );
        assert_eq!(got.len(), count as usize);
        for (i, rec) in got.iter().enumerate() {
            let i = i as u32;
            assert_eq!(*rec, EdgeRecord { src: i, dst: i + 1 }, "record {i}");
        }
    }

    #[test]
    fn failed_batch_append_stages_none_of_it() {
        let tmp = tmp_wal();
        let filler = (BUF_CAPACITY / RECORD_LEN) as u32 - 4;
        {
            let mut w = WalWriter::create_or_open(tmp.path()).unwrap();
            for i in 0..filler {
                w.append_edge(EdgeRecord { src: 0, dst: i }).unwrap();
            }
            w.inject_write_fault(0);
            let batch: Vec<u32> = (0..64).collect();
            assert!(w.append_edges(7, &batch).is_err());
            w.sync().unwrap();
        }
        let mut got = Vec::new();
        replay(tmp.path(), |r| {
            got.push(r);
            Ok(())
        })
        .unwrap();
        assert_eq!(got.len(), filler as usize);
        assert!(
            got.iter().all(|r| r.src == 0),
            "no record of the failed batch"
        );
    }

    /// A batch larger than the staging buffer is staged whole.
    #[test]
    fn oversized_batch_round_trips() {
        let tmp = tmp_wal();
        let dsts: Vec<u32> = (0..(BUF_CAPACITY / RECORD_LEN) as u32 * 3).collect();
        {
            let mut w = WalWriter::create_or_open(tmp.path()).unwrap();
            w.append_edge(EdgeRecord { src: 1, dst: 2 }).unwrap();
            w.append_edges(3, &dsts).unwrap();
            w.sync().unwrap();
        }
        let mut got = Vec::new();
        replay(tmp.path(), |r| {
            got.push(r);
            Ok(())
        })
        .unwrap();
        assert_eq!(got.len(), dsts.len() + 1);
        assert_eq!(got[0], EdgeRecord { src: 1, dst: 2 });
        assert!(
            got[1..]
                .iter()
                .zip(&dsts)
                .all(|(r, &d)| r.src == 3 && r.dst == d)
        );
    }
}
