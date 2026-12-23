//! The bounded, ordered handoff between submitters, a worker pool, and
//! consumers.
//!
//! One lock guards all of it: the queue of unclaimed work, a window of
//! claimed slots in submission order, and the reason the pipeline stopped.
//! Every blocking call waits on a condition over that state, so whatever
//! changes it — a submission, a completion, a stop — wakes exactly the
//! threads it can unblock, and results leave in submission order however
//! many workers and consumers there are. It is taken a few times per batch,
//! next to milliseconds of sampling.

use parking_lot::{Condvar, Mutex, MutexGuard};
use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

/// Why a pipeline stopped. The first cause stands; later ones describe its
/// fallout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum StopCause {
    Shutdown,
    Fault(String),
}

/// What a consumer's wait came to.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Taken<R> {
    /// The next result, and whether it was ready without waiting.
    Ready { result: R, waited: bool },
    /// The wait ran out first.
    Pending,
}

/// What a submitter's wait came to.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Offered<W> {
    Accepted,
    /// The queue stayed full for the whole wait; the work comes back.
    Full(W),
}

struct State<W, R> {
    stop: Option<StopCause>,
    /// Submitted, not yet claimed.
    queue: VecDeque<W>,
    /// One slot per claimed item, oldest first; `None` until it completes.
    claimed: VecDeque<Option<R>>,
    /// Submission number of `claimed[0]`.
    first_claimed: u64,
}

impl<W, R> State<W, R> {
    fn running(&self) -> Result<(), StopCause> {
        self.stop.clone().map_or(Ok(()), Err)
    }
}

pub(crate) struct Handoff<W, R> {
    state: Mutex<State<W, R>>,
    /// Work is queued and the window has room.
    claimable: Condvar,
    /// The queue has room.
    room: Condvar,
    /// The oldest claimed item completed.
    ready: Condvar,
    queue_limit: usize,
    window: usize,
}

impl<W, R> Handoff<W, R> {
    /// At most `queue_limit` items wait unclaimed, and at most `window` are
    /// claimed but not yet taken, so neither a fast producer nor a slow
    /// consumer can grow memory without bound.
    pub(crate) fn new(queue_limit: NonZeroUsize, window: NonZeroUsize) -> Self {
        Self {
            state: Mutex::new(State {
                stop: None,
                queue: VecDeque::new(),
                claimed: VecDeque::new(),
                first_claimed: 0,
            }),
            claimable: Condvar::new(),
            room: Condvar::new(),
            ready: Condvar::new(),
            queue_limit: queue_limit.get(),
            window: window.get(),
        }
    }

    /// Queue `work`, waiting up to `wait` (forever for `None`) for room.
    pub(crate) fn submit(&self, work: W, wait: Option<Duration>) -> Result<Offered<W>, StopCause> {
        let mut state = self.state.lock();
        let deadline = Deadline::after(wait);
        loop {
            state.running()?;
            if state.queue.len() < self.queue_limit {
                state.queue.push_back(work);
                self.claimable.notify_one();
                return Ok(Offered::Accepted);
            }
            if !deadline.wait(&self.room, &mut state) {
                return Ok(Offered::Full(work));
            }
        }
    }

    /// Claim the oldest queued item with its submission number, waiting
    /// until there is one. `None` once the pipeline stops.
    pub(crate) fn claim(&self) -> Option<(u64, W)> {
        let mut state = self.state.lock();
        loop {
            state.running().ok()?;
            if state.claimed.len() < self.window
                && let Some(work) = state.queue.pop_front()
            {
                let seq = state.first_claimed + state.claimed.len() as u64;
                state.claimed.push_back(None);
                self.room.notify_one();
                return Some((seq, work));
            }
            self.claimable.wait(&mut state);
        }
    }

    /// Fill the slot of claimed item `seq`.
    pub(crate) fn complete(&self, seq: u64, result: R) {
        let mut state = self.state.lock();
        let slot = (seq - state.first_claimed) as usize;
        state.claimed[slot] = Some(result);
        if slot == 0 {
            self.ready.notify_one();
        }
    }

    /// Take the oldest result, waiting up to `wait` (forever for `None`)
    /// for it to complete. Results still held when the pipeline stops are
    /// discarded.
    pub(crate) fn take(&self, wait: Option<Duration>) -> Result<Taken<R>, StopCause> {
        let mut state = self.state.lock();
        let deadline = Deadline::after(wait);
        let mut waited = false;
        loop {
            state.running()?;
            if let Some(result) = state.claimed.front_mut().and_then(Option::take) {
                state.claimed.pop_front();
                state.first_claimed += 1;
                self.claimable.notify_one();
                if matches!(state.claimed.front(), Some(Some(_))) {
                    // Completed while it was not yet the oldest.
                    self.ready.notify_one();
                }
                return Ok(Taken::Ready { result, waited });
            }
            if !deadline.wait(&self.ready, &mut state) {
                return Ok(Taken::Pending);
            }
            waited = true;
        }
    }

    /// Stop the pipeline and wake every waiter.
    pub(crate) fn stop(&self, cause: StopCause) {
        self.state.lock().stop.get_or_insert(cause);
        self.claimable.notify_all();
        self.room.notify_all();
        self.ready.notify_all();
    }
}

/// When a wait gives up, if ever.
struct Deadline(Option<Instant>);

impl Deadline {
    fn after(wait: Option<Duration>) -> Self {
        Self(wait.map(|wait| Instant::now() + wait))
    }

    /// Wait for a notification. `false` once the deadline has passed.
    fn wait<T>(&self, condvar: &Condvar, guard: &mut MutexGuard<'_, T>) -> bool {
        match self.0 {
            None => {
                condvar.wait(guard);
                true
            }
            Some(deadline) => {
                if Instant::now() >= deadline {
                    return false;
                }
                // Timed out or not, the caller looks at the state once more
                // before giving up, so a wakeup is never swallowed.
                condvar.wait_until(guard, deadline);
                true
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;

    fn handoff<W, R>(queue_limit: usize, window: usize) -> Handoff<W, R> {
        Handoff::new(
            NonZeroUsize::new(queue_limit).unwrap(),
            NonZeroUsize::new(window).unwrap(),
        )
    }

    fn result<R>(taken: Result<Taken<R>, StopCause>) -> R {
        match taken {
            Ok(Taken::Ready { result, .. }) => result,
            Ok(Taken::Pending) => panic!("nothing ready"),
            Err(cause) => panic!("stopped: {cause:?}"),
        }
    }

    #[test]
    fn results_leave_in_submission_order() {
        let h = handoff::<u32, u32>(8, 8);
        for i in 0..4 {
            assert_eq!(h.submit(i, None), Ok(Offered::Accepted));
        }
        let claims: Vec<(u64, u32)> = (0..4).map(|_| h.claim().unwrap()).collect();
        for &(seq, work) in claims.iter().rev() {
            h.complete(seq, work * 10);
        }
        for i in 0..4 {
            assert_eq!(result(h.take(None)), i * 10);
        }
        assert_eq!(h.take(Some(Duration::ZERO)), Ok(Taken::Pending));
    }

    /// Completing an item behind the head must not leave its consumer
    /// asleep once the head is taken by another.
    #[test]
    fn a_ready_result_never_waits_for_its_consumer() {
        for _ in 0..200 {
            let h = handoff::<u32, u32>(4, 4);
            for i in 0..2 {
                h.submit(i, None).unwrap();
            }
            let (first, second) = (h.claim().unwrap(), h.claim().unwrap());
            thread::scope(|s| {
                let consumers = [(); 2].map(|()| s.spawn(|| result(h.take(None))));
                h.complete(second.0, 1);
                thread::yield_now();
                h.complete(first.0, 0);
                let mut got = consumers.map(|c| c.join().unwrap());
                got.sort_unstable();
                assert_eq!(got, [0, 1]);
            });
        }
    }

    #[test]
    fn both_sides_are_bounded() {
        let h = handoff::<u32, u32>(3, 2);
        for i in 0..3 {
            h.submit(i, None).unwrap();
        }
        assert_eq!(h.submit(9, Some(Duration::ZERO)), Ok(Offered::Full(9)));
        // The window admits two claims, however long the head takes.
        let head = h.claim().unwrap();
        let next = h.claim().unwrap();
        thread::scope(|s| {
            let third = s.spawn(|| h.claim().unwrap());
            thread::sleep(Duration::from_millis(20));
            assert!(!third.is_finished(), "claimed past the window");
            h.complete(next.0, 1);
            thread::sleep(Duration::from_millis(20));
            assert!(!third.is_finished(), "an untaken result freed the window");
            h.complete(head.0, 0);
            assert_eq!(result(h.take(None)), 0);
            assert_eq!(third.join().unwrap(), (2, 2));
        });
    }

    #[test]
    fn the_first_stop_cause_stands() {
        let h = handoff::<u32, u32>(1, 1);
        h.stop(StopCause::Fault("lost".into()));
        h.stop(StopCause::Shutdown);
        assert_eq!(h.take(None), Err(StopCause::Fault("lost".into())));
        assert_eq!(h.submit(0, None), Err(StopCause::Fault("lost".into())));
        assert_eq!(h.claim(), None);
    }

    /// Many submitters, workers and consumers on tiny bounds: every item
    /// arrives once, each consumer sees increasing numbers, and nothing
    /// hangs.
    #[test]
    fn many_threads_lose_nothing() {
        const ITEMS: usize = 20_000;
        for (queue_limit, window) in [(1, 1), (2, 3), (16, 4)] {
            let h = Arc::new(handoff::<usize, (u64, usize)>(queue_limit, window));
            let next = AtomicUsize::new(0);
            let taken = AtomicUsize::new(0);
            let done = AtomicBool::new(false);
            let mut seen = thread::scope(|s| {
                for _ in 0..3 {
                    s.spawn(|| {
                        loop {
                            let item = next.fetch_add(1, Ordering::Relaxed);
                            if item >= ITEMS || h.submit(item, None).is_err() {
                                break;
                            }
                        }
                    });
                }
                for _ in 0..4 {
                    s.spawn(|| {
                        while let Some((seq, work)) = h.claim() {
                            h.complete(seq, (seq, work));
                        }
                    });
                }
                let consumers: Vec<_> = (0..3)
                    .map(|c| {
                        let (h, taken, done) = (&h, &taken, &done);
                        s.spawn(move || {
                            let mut got = Vec::new();
                            // One consumer polls; the others block.
                            let wait = (c == 0).then_some(Duration::from_micros(50));
                            loop {
                                match h.take(wait) {
                                    Ok(Taken::Ready { result, .. }) => {
                                        got.push(result);
                                        if taken.fetch_add(1, Ordering::Relaxed) + 1 == ITEMS {
                                            done.store(true, Ordering::Relaxed);
                                            h.stop(StopCause::Shutdown);
                                        }
                                    }
                                    Ok(Taken::Pending) => {}
                                    Err(_) => return got,
                                }
                            }
                        })
                    })
                    .collect();
                consumers
                    .into_iter()
                    .flat_map(|c| {
                        let got = c.join().unwrap();
                        assert!(got.windows(2).all(|w| w[0].0 < w[1].0), "out of order");
                        got
                    })
                    .collect::<Vec<_>>()
            });
            assert!(done.load(Ordering::Relaxed));
            seen.sort_unstable();
            assert!(seen.iter().map(|s| s.0).eq(0..ITEMS as u64));
            let mut items: Vec<usize> = seen.iter().map(|s| s.1).collect();
            items.sort_unstable();
            assert!(items.into_iter().eq(0..ITEMS));
        }
    }

    /// A stop reaches threads blocked at every point.
    #[test]
    fn stop_wakes_every_waiter() {
        for _ in 0..200 {
            let h = handoff::<u32, u32>(1, 1);
            h.submit(0, None).unwrap();
            let _held = h.claim().unwrap();
            h.submit(1, None).unwrap();
            thread::scope(|s| {
                let submitters = [(); 2].map(|()| s.spawn(|| h.submit(2, None)));
                let workers = [(); 2].map(|()| s.spawn(|| h.claim()));
                let consumers = [(); 2].map(|()| s.spawn(|| h.take(None)));
                h.stop(StopCause::Shutdown);
                for t in submitters {
                    assert_eq!(t.join().unwrap(), Err(StopCause::Shutdown));
                }
                for t in workers {
                    assert_eq!(t.join().unwrap(), None);
                }
                for t in consumers {
                    assert_eq!(t.join().unwrap(), Err(StopCause::Shutdown));
                }
            });
        }
    }
}
