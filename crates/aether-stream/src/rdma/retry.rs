//! Pacing for re-reads of contended rows.

use std::time::{Duration, Instant};

/// How long a gather keeps re-reading rows a writer holds.
const RETRY_BUDGET: Duration = Duration::from_secs(1);
const MIN_PAUSE: Duration = Duration::from_micros(10);
const MAX_PAUSE: Duration = Duration::from_millis(1);
/// Below this a sleep overshoots by more than it waits.
const SPIN_BELOW: Duration = Duration::from_micros(50);

/// Paces re-reads. A write normally finishes within one round trip, so the
/// first re-read is immediate; a writer descheduled mid-row holds it for a
/// scheduler slice, so later ones back off, and the bound is wall clock rather
/// than a count.
pub(crate) struct Backoff {
    deadline: Instant,
    pause: Duration,
}

impl Backoff {
    pub(crate) fn start() -> Self {
        Self::with_budget(RETRY_BUDGET)
    }

    fn with_budget(budget: Duration) -> Self {
        Self {
            deadline: Instant::now() + budget,
            pause: Duration::ZERO,
        }
    }

    /// Wait before the next re-read; `false` once the budget is spent.
    #[must_use]
    pub(crate) fn wait(&mut self) -> bool {
        let now = Instant::now();
        if now >= self.deadline {
            return false;
        }
        let pause = self.pause;
        self.pause = (pause * 2).clamp(MIN_PAUSE, MAX_PAUSE);
        if pause >= SPIN_BELOW {
            std::thread::sleep(pause);
        } else {
            while now.elapsed() < pause {
                std::hint::spin_loop();
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_retry_is_immediate_and_pauses_are_capped() {
        let mut b = Backoff::with_budget(Duration::from_secs(60));
        let mut seen = Vec::new();
        for _ in 0..10 {
            seen.push(b.pause);
            assert!(b.wait());
        }
        assert_eq!(seen[0], Duration::ZERO);
        assert_eq!(seen[1], MIN_PAUSE);
        assert_eq!(seen[2], MIN_PAUSE * 2);
        assert_eq!(seen[9], MAX_PAUSE);
    }

    #[test]
    fn stops_at_the_budget() {
        let start = Instant::now();
        let mut b = Backoff::with_budget(Duration::from_millis(20));
        while b.wait() {}
        let took = start.elapsed();
        assert!(took >= Duration::from_millis(20), "{took:?}");
    }
}
