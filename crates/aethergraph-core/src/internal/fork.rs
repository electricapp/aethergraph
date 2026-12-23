//! Rayon work that survives a `fork`.
//!
//! A forked child inherits the state of rayon's global pool but none of its
//! threads, so any parallel call there waits forever. [`run`] moves such
//! work onto a pool the child starts for itself.

use rayon::ThreadPool;
use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

/// How many forks separate this process from the one that called [`watch`].
static FORKS: AtomicU32 = AtomicU32::new(0);

/// The pool a forked child started, tagged with its fork count. Lock-free,
/// because a lock could be held by a thread the fork left behind.
static CHILD_POOL: AtomicPtr<ChildPool> = AtomicPtr::new(std::ptr::null_mut());

struct ChildPool {
    forks: u32,
    pool: ThreadPool,
}

/// Start noticing forks. Call once before any parallel work, typically when
/// the library is loaded.
pub fn watch() {
    extern "C" fn in_child() {
        FORKS.fetch_add(1, Ordering::Relaxed);
    }
    // SAFETY: `in_child` is async-signal-safe: it only bumps an atomic.
    unsafe { libc::pthread_atfork(None, None, Some(in_child)) };
}

/// Run `f`, whose rayon calls then use a pool that exists in this process.
///
/// # Panics
/// When a forked child cannot start threads.
pub fn run<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    match FORKS.load(Ordering::Relaxed) {
        0 => f(),
        forks => child_pool(forks).install(f),
    }
}

fn child_pool(forks: u32) -> &'static ThreadPool {
    let current = CHILD_POOL.load(Ordering::Acquire);
    // SAFETY: a non-null pointer came from `Box::leak` below and is never
    // freed.
    if let Some(child) = unsafe { current.as_ref() }
        && child.forks == forks
    {
        return &child.pool;
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .build()
        .expect("a forked process could not start its worker threads");
    // Leaked: a grandchild must not join threads that stayed in its parent.
    let ours: &'static mut ChildPool = Box::leak(Box::new(ChildPool { forks, pool }));
    let ours = std::ptr::from_mut(ours);
    // On a tie both pools work; the loser's idles.
    let _ = CHILD_POOL.compare_exchange(current, ours, Ordering::AcqRel, Ordering::Relaxed);
    // SAFETY: `ours` was leaked above, and nothing mutates it.
    unsafe { &(*ours).pool }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;
    use std::time::{Duration, Instant};

    /// Whether `child` ran in a fork and returned `true` within ten seconds.
    fn succeeds_in_a_fork(child: impl FnOnce() -> bool) -> bool {
        // SAFETY: the child runs only `child` and leaves through `_exit`,
        // never returning into the test harness.
        let pid = unsafe { libc::fork() };
        if pid == 0 {
            let ok = child();
            // SAFETY: ends the child without running the parent's atexit
            // handlers.
            unsafe { libc::_exit(i32::from(!ok)) };
        }
        assert!(pid > 0);
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut status = 0;
        loop {
            // SAFETY: `pid` is this process's child, `status` a valid
            // out-pointer.
            if unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) } == pid {
                return libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0;
            }
            if Instant::now() > deadline {
                // SAFETY: `pid` is this process's own, unreaped child.
                unsafe { libc::kill(pid, libc::SIGKILL) };
                // SAFETY: as for the call above.
                unsafe { libc::waitpid(pid, &mut status, 0) };
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn parallel_sum() -> u64 {
        (0..100_000u64).into_par_iter().sum()
    }

    /// Parallel work completes in a child and a grandchild of a process
    /// whose pool was already running.
    #[test]
    fn forked_children_get_a_working_pool() {
        watch();
        let expected = run(parallel_sum);
        let in_child = || run(parallel_sum) == expected;
        assert!(succeeds_in_a_fork(|| {
            in_child() && in_child() && succeeds_in_a_fork(in_child)
        }));
        assert_eq!(run(parallel_sum), expected);
    }
}
