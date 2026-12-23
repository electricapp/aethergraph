//! Publication of commits, and which superseded ones readers still hold.
//!
//! A pin is an `Arc` clone: readers take one under the lock, and the writer
//! learns it is gone when `Arc::get_mut` succeeds. `Arc` and `Mutex` come
//! from `crate::sync`, so the loom test compiles this very file against
//! loom's.

use crate::sync::{Arc, Mutex};

/// The newest commit. Readers clone it; only the writer replaces it.
pub(crate) struct Latest<T>(Mutex<Arc<T>>);

impl<T: Clone> Latest<T> {
    pub(crate) fn new(first: T) -> Self {
        Self(Mutex::new(Arc::new(first)))
    }

    /// The newest commit, pinned until the returned `Arc` drops.
    pub(crate) fn get(&self) -> Arc<T> {
        Arc::clone(&self.0.lock().unwrap())
    }

    /// Turn the newest commit into the next one with `edit`, under the lock.
    /// With no reader holding it the edit happens in place; otherwise it
    /// goes to a clone, and `held` keeps the superseded commit.
    pub(crate) fn publish<R>(&self, held: &mut Held<T>, edit: impl FnOnce(&mut T) -> R) -> R {
        let mut latest = self.0.lock().unwrap();
        // Clones are only made under this lock, so uniqueness is stable.
        if let Some(own) = Arc::get_mut(&mut latest) {
            return edit(own);
        }
        let mut next = T::clone(&latest);
        let out = edit(&mut next);
        held.0.push(std::mem::replace(&mut *latest, Arc::new(next)));
        out
    }
}

/// Superseded commits a reader still held when they were replaced, oldest
/// first. Writer-only.
pub(crate) struct Held<T>(Vec<Arc<T>>);

impl<T> Held<T> {
    pub(crate) fn new() -> Self {
        Self(Vec::new())
    }

    /// The oldest superseded commit a reader can still reach.
    ///
    /// `get_mut` succeeds only for the last owner and synchronizes with
    /// every earlier owner's drop, so all reads through a commit released
    /// here happen before anything the caller does next.
    pub(crate) fn oldest(&mut self) -> Option<&T> {
        self.0.retain_mut(|c| Arc::get_mut(c).is_none());
        self.0.first().map(|c| &**c)
    }
}
