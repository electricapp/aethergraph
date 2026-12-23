//! GPU-side infrastructure for GPUDirect RDMA feature gathering.
//!
//! Device kernels live under [`kernels`] (KERNELS.md Tier A). Orchestration
//! primitives that drive the GPU without writing kernels: [`uvm`], [`vmm`],
//! [`ipc`], `gdrcopy`. [`pool`] composes those into the gather allocation,
//! and [`staging`] into the read-through tier in front of the remote table.

pub mod buffer;
pub(crate) mod driver;
#[cfg(feature = "gdrcopy")]
pub mod gdrcopy;
pub mod ipc;
pub mod kernels;
pub mod pool;
pub mod staging;
pub mod uvm;
pub mod vmm;

pub use kernels::SeqlockValidator;
pub use pool::{FeaturePool, PoolReader, PoolRows};
pub use staging::StagingTier;
