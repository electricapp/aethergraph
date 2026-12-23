//! CUDA host memory registration hook.
//!
//! Registers ring buffer memory with CUDA for zero-copy DMA transfers
//! via `cuMemHostRegister_v2`. This avoids pageable-to-pinned staging
//! copies, cutting memcpy latency roughly in half.

use crate::{HookError, MemoryHook};
use cudarc::driver::{CudaContext, DriverError, sys};
use std::sync::Arc;

/// Registers memory with CUDA for zero-copy DMA transfers, mapped for direct
/// GPU access from every context.
///
/// Registration acts on the calling thread's current context, and a ring is
/// built and dropped on whatever thread owns it, so the hook carries the
/// context and binds it for both.
pub struct CudaRegHook {
    ctx: Arc<CudaContext>,
}

impl CudaRegHook {
    pub fn new(ctx: Arc<CudaContext>) -> Self {
        Self { ctx }
    }
}

impl MemoryHook for CudaRegHook {
    fn on_alloc(&self, ptr: *mut u8, size: usize) -> Result<(), HookError> {
        let flags = sys::CU_MEMHOSTREGISTER_DEVICEMAP | sys::CU_MEMHOSTREGISTER_PORTABLE;
        let registered = self.ctx.bind_to_thread().and_then(|()| {
            // SAFETY: ptr is valid for `size` bytes (caller invariant); the
            // driver reports a range it cannot pin rather than touching it.
            unsafe { sys::cuMemHostRegister_v2(ptr.cast(), size, flags) }.result()
        });
        registered.map_err(|DriverError(code)| {
            #[cfg(feature = "tracing")]
            tracing::warn!(
                error_code = code as i32,
                size,
                "CUDA host registration failed — falling back to pageable transfers (~2x memcpy latency)"
            );
            HookError::with_code("cuMemHostRegister_v2 failed", code as i32)
        })
    }

    fn on_dealloc(&self, ptr: *mut u8, _size: usize) {
        let unregistered = self.ctx.bind_to_thread().and_then(|()| {
            // SAFETY: ptr is the range registered in `on_alloc`.
            unsafe { sys::cuMemHostUnregister(ptr.cast()) }.result()
        });
        if let Err(_e) = unregistered {
            #[cfg(feature = "tracing")]
            tracing::warn!(error = %_e, "CUDA host memory unregister failed; pages stay pinned");
        }
    }
}
