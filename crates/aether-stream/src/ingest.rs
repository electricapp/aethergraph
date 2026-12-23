//! Busy-poll ingestion loop — one thread per NIC queue, pinned to a core.
//!
//! Each thread:
//! 1. Drains the COMPLETION ring → returns frames to UMEM free list
//! 2. Refills the FILL ring with free frames
//! 3. Busy-polls the RX ring (spins on empty)
//! 4. Sends received batches via crossbeam channel

use crate::umem::FrameBatch;
use crate::xdp::socket::XdpSocket;
use crossbeam_channel::{Receiver, SendTimeoutError, Sender};
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Configuration for the ingestion loop. A zero batch would spin without
/// ever moving a frame, so neither field can hold one.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct IngestConfig {
    /// Maximum number of frames to batch from the RX ring per iteration.
    pub rx_batch_size: NonZeroU32,
    /// Maximum number of frames to refill into the FILL ring per iteration.
    pub fill_batch_size: NonZeroU32,
}

impl Default for IngestConfig {
    fn default() -> Self {
        const BATCH: NonZeroU32 = NonZeroU32::new(64).unwrap();
        Self {
            rx_batch_size: BATCH,
            fill_batch_size: BATCH,
        }
    }
}

/// Run the ingestion loop for a single NIC queue.
///
/// Busy-polls until `stop` is set or a send finds the channel disconnected
/// (receiver dropped). An idle queue never sends, so a dropped receiver
/// alone does not stop it: `stop` is what ends an idle loop.
///
/// # Arguments
/// * `socket` - AF_XDP socket bound to a NIC queue
/// * `tx` - Channel for sending received batches to processing threads
/// * `config` - Batching configuration
/// * `stop` - Checked every iteration; set it to end the loop
///
/// Core pinning is done by the caller ([`spawn_ingest_threads`]) before this
/// loop starts, not here.
pub fn ingest_loop(
    socket: &mut XdpSocket,
    tx: &Sender<FrameBatch>,
    config: &IngestConfig,
    stop: &AtomicBool,
) {
    while !stop.load(Ordering::Relaxed) {
        socket.reclaim();
        socket.refill(config.fill_batch_size.get());

        // One channel operation per RX batch, not per frame: at line rate a
        // per-packet MPMC send (atomic CAS + possible futex wake each)
        // becomes the throughput ceiling before the parser does.
        let Some(mut pending) = socket.receive(config.rx_batch_size.get()) else {
            std::hint::spin_loop();
            continue;
        };

        // Bounded channel: a full queue BLOCKS this thread — that is the
        // intended backpressure (the pinned busy-poll thread parks until a
        // consumer drains) — but in slices, so a stop request still lands.
        // On the way out the batch in hand drops, returning its frames.
        loop {
            match tx.send_timeout(pending, SEND_STOP_POLL) {
                Ok(()) => break,
                Err(SendTimeoutError::Timeout(back)) if !stop.load(Ordering::Relaxed) => {
                    pending = back;
                }
                Err(_) => return,
            }
        }
    }
}

/// How long a send blocked on a full channel waits before re-checking the
/// stop flag.
const SEND_STOP_POLL: Duration = Duration::from_millis(10);

/// A running ingest pool: the batch receiver and the threads feeding it.
///
/// Dropping the pool raises the stop flag, which every thread observes
/// within one poll (idle or parked on a full channel), and joins them.
pub struct IngestPool {
    rx: Receiver<FrameBatch>,
    stop: Arc<AtomicBool>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl IngestPool {
    /// Inbound frame batches from every queue.
    pub fn receiver(&self) -> &Receiver<FrameBatch> {
        &self.rx
    }

    /// Stop and join every thread. Equivalent to dropping the pool.
    pub fn shutdown(self) {}
}

impl Drop for IngestPool {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for handle in self.handles.drain(..) {
            if handle.join().is_err() {
                tracing::error!("ingestion thread panicked");
            }
        }
    }
}

/// Spawn ingestion threads — one per socket, each pinned to a core.
///
/// On thread spawn failure the threads already spawned are stopped and
/// joined before the error returns.
pub fn spawn_ingest_threads(
    sockets: Vec<XdpSocket>,
    core_ids: &[usize],
    config: IngestConfig,
) -> std::io::Result<IngestPool> {
    let (tx, rx) = crossbeam_channel::bounded(sockets.len() * 1024);
    let mut pool = IngestPool {
        rx,
        stop: Arc::new(AtomicBool::new(false)),
        handles: Vec::with_capacity(sockets.len()),
    };

    for (i, mut socket) in sockets.into_iter().enumerate() {
        let tx = tx.clone();
        let config = config.clone();
        let stop = Arc::clone(&pool.stop);
        let core_id = core_ids.get(i).copied();

        // Dropping `pool` on an error stops and joins what spawned.
        let handle = std::thread::Builder::new()
            .name(format!("ingest-q{}", i))
            .spawn(move || {
                if let Some(id) = core_id {
                    if core_affinity::set_for_current(core_affinity::CoreId { id }) {
                        tracing::info!(core = id, queue = i, "Ingestion thread pinned to core");
                    } else {
                        tracing::warn!(
                            core = id,
                            queue = i,
                            "Ingestion thread could not be pinned"
                        );
                    }
                }

                ingest_loop(&mut socket, &tx, &config, &stop);
                tracing::info!(queue = i, "Ingestion thread exiting");
            })?;
        pool.handles.push(handle);
    }

    Ok(pool)
}

#[cfg(test)]
mod tests {
    use super::IngestConfig;

    #[test]
    fn config_refuses_a_zero_batch() {
        let zero = r#"{"rx_batch_size":0,"fill_batch_size":64}"#;
        assert!(serde_json::from_str::<IngestConfig>(zero).is_err());
        let ok = serde_json::to_string(&IngestConfig::default()).unwrap();
        assert!(serde_json::from_str::<IngestConfig>(&ok).is_ok());
    }
}
