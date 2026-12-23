//! Zeroed anonymous mappings backing [`SlotRegion`](crate::SlotRegion).

use crate::ring::RingBuilderError;
use std::ptr::NonNull;

/// Minimum regular page size (4 KiB).
pub(crate) const PAGE_SIZE: usize = 4096;

/// The one huge-page size this module asks for.
#[cfg(all(target_os = "linux", not(miri)))]
const HUGE_PAGE_SIZE: usize = 2 << 20;

/// Base of a [`Mapping`], shareable across threads.
#[derive(Clone, Copy)]
struct SyncPtr(NonNull<u8>);

// SAFETY: names memory a `Mapping` owns exclusively, valid until its drop;
// whoever stores data there synchronizes access to it.
unsafe impl Send for SyncPtr {}
// SAFETY: same as Send.
unsafe impl Sync for SyncPtr {}

/// The OS page size, floored at [`PAGE_SIZE`] so DMA alignment is never
/// weaker than 4 KiB.
pub(crate) fn runtime_page_size() -> usize {
    // SAFETY: sysconf with a valid name has no preconditions and no side effects.
    let raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(raw).map_or(PAGE_SIZE, |page| page.max(PAGE_SIZE))
}

/// What backs a mapping, and so how its pages are faulted in.
#[derive(Clone, Copy)]
enum Pages {
    Regular,
    /// From the hugetlb pool.
    #[cfg(all(target_os = "linux", not(miri)))]
    Huge,
}

/// A zeroed, page-aligned, read-write private mapping; unmapped on drop.
pub(crate) struct Mapping {
    base: SyncPtr,
    /// A multiple of the page size, so the whole mapping can be handed to
    /// `mbind` and `munmap`.
    len: usize,
    pages: Pages,
}

impl Mapping {
    /// `bytes` rounded up to 2 MiB pages from the hugetlb pool, or `None`
    /// when it cannot reserve them.
    #[cfg(all(target_os = "linux", not(miri)))]
    pub(crate) fn huge(bytes: usize) -> Option<Self> {
        let len = bytes.checked_next_multiple_of(HUGE_PAGE_SIZE)?;
        // The size is explicit because the system default may be 512 MiB or
        // 1 GiB, and `len` must be a multiple of the size actually used.
        let base = map_anonymous(len, libc::MAP_HUGETLB | libc::MAP_HUGE_2MB)?;
        Some(Self {
            base,
            len,
            pages: Pages::Huge,
        })
    }

    #[cfg(not(all(target_os = "linux", not(miri))))]
    pub(crate) fn huge(_bytes: usize) -> Option<Self> {
        None
    }

    /// `bytes` rounded up to regular pages, with transparent huge pages
    /// requested where the kernel offers them.
    pub(crate) fn regular(bytes: usize) -> Result<Self, RingBuilderError> {
        let len = bytes
            .checked_next_multiple_of(runtime_page_size())
            .ok_or(RingBuilderError::SizeOverflow)?;
        let base = map_anonymous(len, 0).ok_or(RingBuilderError::AllocationFailed)?;
        #[cfg(all(target_os = "linux", not(miri)))]
        if len >= HUGE_PAGE_SIZE {
            // SAFETY: a hint over the mapping just created; refusal is fine.
            unsafe { libc::madvise(base.0.as_ptr().cast(), len, libc::MADV_HUGEPAGE) };
        }
        Ok(Self {
            base,
            len,
            pages: Pages::Regular,
        })
    }

    pub(crate) fn as_ptr(&self) -> *mut u8 {
        self.base.0.as_ptr()
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Whether hugetlb pages back the mapping.
    pub(crate) fn is_huge(&self) -> bool {
        !matches!(self.pages, Pages::Regular)
    }

    /// Fault in every page. Returns false when the kernel cannot supply one;
    /// touching the mapping then raises SIGBUS, so it must be abandoned.
    /// Regular pages always succeed.
    ///
    /// `parallel` spreads the work over threads. Without a memory policy on
    /// the mapping, the thread that touches a page picks its NUMA node, so
    /// callers pass true only once a policy governs placement.
    pub(crate) fn populate(&self, parallel: bool) -> bool {
        match self.pages {
            Pages::Regular => self.all_pages(runtime_page_size(), parallel, |page| {
                // SAFETY: `page` starts a page of this mapping, which nothing
                // else references yet.
                unsafe { page.write_volatile(0) };
                true
            }),
            #[cfg(all(target_os = "linux", not(miri)))]
            Pages::Huge => {
                use std::os::fd::AsRawFd;
                // The pool or a cgroup limit can refuse a page at fault time.
                // Letting the kernel do the write turns that SIGBUS into
                // EFAULT.
                let Ok(zero) = std::fs::File::open("/dev/zero") else {
                    return false;
                };
                self.all_pages(HUGE_PAGE_SIZE, parallel, |page| {
                    // SAFETY: a one-byte read into a page of this mapping,
                    // which nothing else references yet.
                    unsafe { libc::read(zero.as_raw_fd(), page.cast(), 1) == 1 }
                })
            }
        }
    }

    /// Whether `touch` succeeds on the first byte of every `page_size` page.
    fn all_pages(
        &self,
        page_size: usize,
        parallel: bool,
        touch: impl Fn(*mut u8) -> bool + Sync + Send,
    ) -> bool {
        let base = self.base;
        let touch_page = move |i: usize| {
            // Capture the whole `SyncPtr`, not its non-`Sync` field.
            let base = base;
            // SAFETY: `i * page_size < len`, inside the mapping.
            touch(unsafe { base.0.as_ptr().add(i * page_size) })
        };
        let pages = self.len / page_size;
        #[cfg(feature = "parallel-prefault")]
        if parallel {
            use rayon::prelude::*;
            return (0..pages).into_par_iter().all(touch_page);
        }
        #[cfg(not(feature = "parallel-prefault"))]
        let _ = parallel;
        (0..pages).all(touch_page)
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: unmaps exactly what `map_anonymous` returned; the owner is
        // going away, so nothing uses it afterwards.
        let ret = unsafe { libc::munmap(self.base.0.as_ptr().cast(), self.len) };
        debug_assert_eq!(ret, 0, "munmap: {}", std::io::Error::last_os_error());
    }
}

/// Map `len` zeroed bytes, private and unpopulated, with `extra` flags.
fn map_anonymous(len: usize, extra: libc::c_int) -> Option<SyncPtr> {
    // SAFETY: a new anonymous mapping at an address the kernel chooses; it
    // aliases nothing.
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | extra,
            -1,
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        return None;
    }
    NonNull::new(ptr.cast()).map(SyncPtr)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn regular_mapping_is_whole_zeroed_pages() {
        for parallel in [false, true] {
            let map = Mapping::regular(3 * PAGE_SIZE + 1).unwrap();
            assert!(map.populate(parallel));
            assert!(map.len() > 3 * PAGE_SIZE);
            assert_eq!(map.len() % runtime_page_size(), 0);
            assert_eq!(map.as_ptr() as usize % runtime_page_size(), 0);
            // SAFETY: the mapping spans `len` initialized bytes.
            let bytes = unsafe { std::slice::from_raw_parts(map.as_ptr(), map.len()) };
            assert!(bytes.iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn unmappable_sizes_are_errors() {
        assert!(matches!(
            Mapping::regular(usize::MAX),
            Err(RingBuilderError::SizeOverflow)
        ));
        assert!(matches!(
            Mapping::regular(usize::MAX / 2),
            Err(RingBuilderError::AllocationFailed)
        ));
    }

    /// Whatever this host's hugetlb pool and cgroup limits allow, a mapping
    /// that populates is writable throughout, one that cannot says so
    /// instead of raising SIGBUS, and both unmap cleanly.
    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn huge_mapping_populates_or_reports() {
        let Some(map) = Mapping::huge(HUGE_PAGE_SIZE + 1) else {
            println!("no 2 MiB hugetlb pages reserved; skipping");
            return;
        };
        assert_eq!(map.len(), 2 * HUGE_PAGE_SIZE);
        if map.populate(true) {
            // SAFETY: the last byte of the mapping.
            let last = unsafe { map.as_ptr().add(map.len() - 1) };
            // SAFETY: populated, and nothing else references it.
            unsafe { last.write(1) };
            println!("populated from the hugetlb pool");
        } else {
            println!("huge pages reserved but refused at fault time");
        }
    }
}
