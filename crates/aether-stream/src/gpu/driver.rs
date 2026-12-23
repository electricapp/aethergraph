//! Shared plumbing for raw driver calls: status conversion, context
//! currency, and mapped pinned host memory.

use std::io;
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::Arc;

use cudarc::driver::{CudaContext, result, sys};

/// A driver status as an `io::Result` naming the call.
pub(crate) fn check(res: sys::CUresult, what: &str) -> io::Result<()> {
    res.result()
        .map_err(|e| io::Error::other(format!("{what} failed: {e}")))
}

/// Make `ctx` current on the calling thread. Raw driver calls act on the
/// current context, and a call from Python can arrive on any thread.
pub(crate) fn bind(ctx: &CudaContext) -> io::Result<()> {
    ctx.bind_to_thread()
        .map_err(|e| io::Error::other(format!("binding the CUDA context: {e}")))
}

/// Restores the calling thread's current CUDA context when dropped.
///
/// The current context is what frameworks report as the thread's current
/// device (`cudaSetDevice` is `cuCtxSetCurrent`), and every cudarc call
/// binds its own. An entry point that runs on a caller's thread holds one of
/// these so the caller's device survives the call.
#[must_use = "the caller's context is restored when this drops"]
pub(crate) struct CallerContext {
    /// Null when the thread had no current context.
    previous: sys::CUcontext,
    /// Currency is per thread.
    _thread_bound: PhantomData<*const ()>,
}

impl CallerContext {
    pub(crate) fn save() -> Self {
        // Before `cuInit` the query fails; the thread has no context then.
        let previous = result::ctx::get_current().ok().flatten();
        Self {
            previous: previous.unwrap_or(std::ptr::null_mut()),
            _thread_bound: PhantomData,
        }
    }
}

impl Drop for CallerContext {
    fn drop(&mut self) {
        // SAFETY: `previous` was current on this thread when saved, or is
        // null, which leaves the thread with no current context.
        if let Err(e) = unsafe { result::ctx::set_current(self.previous) } {
            tracing::warn!(error = %e, "restoring the caller's CUDA context failed");
        }
    }
}

/// Zeroed, page-aligned host memory pinned and mapped into the device's
/// address space, for control words both sides access directly.
///
/// The owner must have joined every kernel using it before it drops.
pub(crate) struct MappedHost {
    ctx: Arc<CudaContext>,
    host: NonNull<u8>,
    device: sys::CUdeviceptr,
}

// SAFETY: a plain allocation owned by this handle; what is stored in it, and
// how both sides synchronize on it, is the owner's concern.
unsafe impl Send for MappedHost {}
// SAFETY: as above; `&self` only hands out addresses.
unsafe impl Sync for MappedHost {}

impl MappedHost {
    pub(crate) fn zeroed(ctx: &Arc<CudaContext>, bytes: usize) -> io::Result<Self> {
        bind(ctx)?;
        // SAFETY: a fresh allocation of `bytes`, zeroed below before use.
        let raw = unsafe {
            result::malloc_host(
                bytes,
                sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE,
            )
        }
        .map_err(|e| io::Error::other(format!("cuMemHostAlloc failed: {e}")))?;
        let host = NonNull::new(raw.cast::<u8>())
            .ok_or_else(|| io::Error::other("cuMemHostAlloc returned null"))?;
        // Owned from here on, so an error below frees it.
        let mut this = Self {
            ctx: ctx.clone(),
            host,
            device: 0,
        };
        // SAFETY: `host` is valid for `bytes` writes.
        unsafe { host.as_ptr().write_bytes(0, bytes) };
        // SAFETY: `raw` came from cuMemHostAlloc with DEVICEMAP on the
        // context bound above; `device` is a valid out-pointer.
        let res = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut this.device, raw, 0) };
        check(res, "cuMemHostGetDevicePointer")?;
        Ok(this)
    }

    pub(crate) fn host(&self) -> NonNull<u8> {
        self.host
    }

    pub(crate) fn device(&self) -> sys::CUdeviceptr {
        self.device
    }
}

impl Drop for MappedHost {
    fn drop(&mut self) {
        if let Err(e) = bind(&self.ctx) {
            tracing::warn!(error = %e, "mapped host memory: free without its context");
        }
        // SAFETY: `host` came from malloc_host and is freed once, here.
        if let Err(e) = unsafe { result::free_host(self.host.as_ptr().cast()) } {
            tracing::warn!(error = %e, "cuMemFreeHost failed");
        }
    }
}
