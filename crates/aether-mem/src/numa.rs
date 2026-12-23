//! NUMA memory-policy helpers built directly on the kernel syscall ABI.
//!
//! No libnuma dependency: the nodemask handling is a few lines and the
//! syscall interface is stable. Every call here is fail-soft in the same
//! way `mlock` is — a refused policy call (seccomp, old kernel) leaves
//! the allocation working with default placement.
//!
//! Placement calls issue the syscall even on single-node machines, where
//! it trivially succeeds: the cost is one syscall per allocation and it
//! keeps the code path exercised everywhere.

use crate::HookError;

/// Words in a nodemask. 16 × 64 bits = 1024 nodes, comfortably above any
/// machine this code will meet, and passing the full fixed-size mask
/// sidesteps the kernel's maxnode rounding quirks.
#[cfg(target_os = "linux")]
const NODE_MASK_WORDS: usize = 16;

// Memory-policy modes and flags, from the kernel UAPI
// (include/uapi/linux/mempolicy.h). Defined locally: the values are
// stable kernel ABI.
#[cfg(target_os = "linux")]
const MPOL_PREFERRED: libc::c_int = 1;
#[cfg(target_os = "linux")]
const MPOL_BIND: libc::c_int = 2;
#[cfg(target_os = "linux")]
const MPOL_INTERLEAVE: libc::c_int = 3;
#[cfg(target_os = "linux")]
const MPOL_F_NODE: libc::c_ulong = 1 << 0;
#[cfg(target_os = "linux")]
const MPOL_F_ADDR: libc::c_ulong = 1 << 1;
#[cfg(target_os = "linux")]
const MPOL_MF_MOVE: libc::c_uint = 1 << 1;

/// Number of NUMA nodes with memory, cached after the first call.
/// Returns 1 when the topology cannot be read (including non-Linux).
pub fn num_nodes() -> usize {
    static NODES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *NODES.get_or_init(|| node_ids("has_memory").len().max(1))
}

/// IDs of online NUMA nodes, `[0]` when the topology cannot be read.
pub fn nodes_online() -> Vec<u32> {
    or_node_zero(node_ids("online"))
}

/// IDs of nodes with both CPUs and memory, `[0]` when the topology cannot
/// be read: where data the host reads belongs.
///
/// A node with memory but no CPUs is a device's — GPU memory on a coherent
/// link, a CXL expander — and takes only data placed there on purpose.
pub fn placement_nodes() -> Vec<u32> {
    or_node_zero(intersect(node_ids("has_cpu"), &node_ids("has_memory")))
}

fn or_node_zero(nodes: Vec<u32>) -> Vec<u32> {
    if nodes.is_empty() { vec![0] } else { nodes }
}

fn intersect(mut ids: Vec<u32>, other: &[u32]) -> Vec<u32> {
    ids.retain(|id| other.contains(id));
    ids
}

/// The ID list in `/sys/devices/system/node/<file>`, empty when it cannot
/// be read (including non-Linux).
fn node_ids(file: &str) -> Vec<u32> {
    std::fs::read_to_string(format!("/sys/devices/system/node/{file}"))
        .map(|list| parse_id_list(&list))
        .unwrap_or_default()
}

/// NUMA node owning `cpu`, if the topology exposes it.
pub fn node_of_cpu(cpu: usize) -> Option<u32> {
    nodes_online()
        .into_iter()
        .find(|&node| cores_on_node(node).contains(&cpu))
}

/// CPU IDs on `node`, empty when the topology cannot be read.
pub fn cores_on_node(node: u32) -> Vec<usize> {
    node_ids(&format!("node{node}/cpulist"))
        .into_iter()
        .map(|cpu| cpu as usize)
        .collect()
}

/// CPU IDs on `node` that this thread's affinity mask allows.
pub fn allowed_cores_on_node(node: u32) -> Vec<usize> {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: an all-zero cpu_set_t is the documented empty mask.
        let mut allowed: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: pid 0 is the calling thread; `allowed` is a valid
        // out-pointer of exactly the size passed. On failure it stays empty.
        unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut allowed) };
        let mut cores = cores_on_node(node);
        cores.retain(|&cpu| {
            // SAFETY: `allowed` is a live cpu_set_t and `cpu` is in range.
            cpu < libc::CPU_SETSIZE as usize && unsafe { libc::CPU_ISSET(cpu, &allowed) }
        });
        cores
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = node;
        Vec::new()
    }
}

/// Parse a sysfs ID list ("0-3,8-11,16") into the expanded IDs.
///
/// Malformed segments are skipped rather than failing the whole list —
/// a partially readable topology beats none.
fn parse_id_list(s: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        match part.split_once('-') {
            Some((lo, hi)) => {
                if let (Ok(lo), Ok(hi)) = (lo.parse::<u32>(), hi.parse::<u32>())
                    && lo <= hi
                {
                    out.extend(lo..=hi);
                }
            }
            None => {
                if let Ok(v) = part.parse::<u32>() {
                    out.push(v);
                }
            }
        }
    }
    out
}

/// Bind `len` bytes at `ptr` to `node` and nowhere else, migrating
/// already-faulted pages.
///
/// Success means the policy is in place. The kernel moves what it can and
/// does not report pages it left behind; [`region_node`] tells.
pub fn bind_region(ptr: *mut u8, len: usize, node: u32) -> Result<(), HookError> {
    #[cfg(target_os = "linux")]
    {
        mbind_region(ptr, len, MPOL_BIND, &[node])
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptr, len, node);
        Err(HookError::new("NUMA policy not supported on this platform"))
    }
}

/// Place `len` bytes at `ptr` on `node`, or on others once it is full,
/// migrating already-faulted pages as [`bind_region`] does.
pub fn prefer_region(ptr: *mut u8, len: usize, node: u32) -> Result<(), HookError> {
    #[cfg(target_os = "linux")]
    {
        mbind_region(ptr, len, MPOL_PREFERRED, &[node])
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptr, len, node);
        Err(HookError::new("NUMA policy not supported on this platform"))
    }
}

/// Interleave `len` bytes at `ptr` page-round-robin across `nodes`,
/// migrating already-faulted pages as [`bind_region`] does.
pub fn interleave_region(ptr: *mut u8, len: usize, nodes: &[u32]) -> Result<(), HookError> {
    #[cfg(target_os = "linux")]
    {
        mbind_region(ptr, len, MPOL_INTERLEAVE, nodes)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptr, len, nodes);
        Err(HookError::new("NUMA policy not supported on this platform"))
    }
}

/// Prefer `node` for this thread's future page faults.
///
/// `MPOL_PREFERRED` rather than `MPOL_BIND`: a worker that outgrows its
/// node's free memory should spill to a remote node, not OOM.
pub fn prefer_current_thread(node: u32) -> Result<(), HookError> {
    #[cfg(target_os = "linux")]
    {
        set_thread_policy(MPOL_PREFERRED, &nodemask(&[node]))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = node;
        Err(HookError::new("NUMA policy not supported on this platform"))
    }
}

/// Restores the memory policy its thread had before
/// [`interleave_current_thread`]. Stays on that thread: it is not `Send`.
#[must_use = "dropping the guard ends the interleaving"]
pub struct ThreadPolicyGuard {
    #[cfg(target_os = "linux")]
    mode: libc::c_int,
    #[cfg(target_os = "linux")]
    mask: [libc::c_ulong; NODE_MASK_WORDS],
    _not_send: std::marker::PhantomData<*const ()>,
}

/// Interleave this thread's future page faults across [`placement_nodes`]
/// until the guard drops. `None` leaves the policy alone: there is one such
/// node, or the kernel refused.
pub fn interleave_current_thread() -> Option<ThreadPolicyGuard> {
    #[cfg(target_os = "linux")]
    {
        let nodes = placement_nodes();
        if nodes.len() < 2 {
            return None;
        }
        let mut saved = ThreadPolicyGuard {
            mode: 0,
            mask: [0; NODE_MASK_WORDS],
            _not_send: std::marker::PhantomData,
        };
        // SAFETY: both out-pointers are valid for the sizes passed; a null
        // address with flags 0 asks for the calling thread's policy.
        let ret = unsafe {
            libc::syscall(
                libc::SYS_get_mempolicy,
                &raw mut saved.mode,
                saved.mask.as_mut_ptr(),
                (NODE_MASK_WORDS * 64) as libc::c_ulong,
                std::ptr::null_mut::<libc::c_void>(),
                0 as libc::c_ulong,
            )
        };
        let applied = syscall_result(ret, "get_mempolicy")
            .and_then(|()| set_thread_policy(MPOL_INTERLEAVE, &nodemask(&nodes)));
        if applied.is_err() {
            // Nothing changed, so there is nothing to restore.
            std::mem::forget(saved);
            return None;
        }
        Some(saved)
    }
    #[cfg(not(target_os = "linux"))]
    None
}

#[cfg(target_os = "linux")]
impl Drop for ThreadPolicyGuard {
    fn drop(&mut self) {
        let _ = set_thread_policy(self.mode, &self.mask);
    }
}

#[cfg(target_os = "linux")]
fn set_thread_policy(
    mode: libc::c_int,
    mask: &[libc::c_ulong; NODE_MASK_WORDS],
) -> Result<(), HookError> {
    // SAFETY: the mask array outlives the call; set_mempolicy reads
    // `maxnode` bits from it and touches nothing else.
    let ret = unsafe {
        libc::syscall(
            libc::SYS_set_mempolicy,
            mode,
            mask.as_ptr(),
            (NODE_MASK_WORDS * 64) as libc::c_ulong,
        )
    };
    syscall_result(ret, "set_mempolicy")
}

/// Confine this thread to the CPUs of `node` it was already allowed, and
/// prefer `node` for its pages.
///
/// Memory policy alone only decides where a thread's pages land; without
/// pinning, the scheduler is free to migrate the thread to another socket
/// and every access it makes turns into a remote one.
///
/// Only ever narrows the affinity mask, so a `taskset` or launcher binding
/// holds; a node with no allowed CPU is an error and changes nothing. `Ok`
/// means pinned: a refused memory preference is not an error, because first
/// touch from a pinned thread is node-local anyway.
pub fn pin_current_thread(node: u32) -> Result<(), HookError> {
    #[cfg(target_os = "linux")]
    {
        let cores = allowed_cores_on_node(node);
        if cores.is_empty() {
            return Err(HookError::new("no CPU of the node is allowed"));
        }
        // SAFETY: an all-zero cpu_set_t is the documented empty mask.
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        for cpu in cores {
            // SAFETY: `set` is a live cpu_set_t; allowed cores are below
            // CPU_SETSIZE.
            unsafe { libc::CPU_SET(cpu, &mut set) };
        }
        // SAFETY: pid 0 is the calling thread; `set` outlives the call and
        // the kernel reads exactly `size_of::<cpu_set_t>()` bytes from it.
        let ret =
            unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) };
        syscall_result(ret.into(), "sched_setaffinity")?;
        let _ = prefer_current_thread(node);
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = node;
        Err(HookError::new("NUMA policy not supported on this platform"))
    }
}

/// Node currently backing the page at `ptr`, if the kernel exposes it.
/// The page must have been touched; unfaulted addresses report nothing
/// useful.
pub fn region_node(ptr: *const u8) -> Option<u32> {
    #[cfg(target_os = "linux")]
    {
        let mut node: libc::c_int = -1;
        // SAFETY: `node` is a valid out-pointer; MPOL_F_NODE | MPOL_F_ADDR
        // asks for the node of the page at `ptr` and writes only `node`.
        let ret = unsafe {
            libc::syscall(
                libc::SYS_get_mempolicy,
                &mut node as *mut libc::c_int,
                std::ptr::null_mut::<libc::c_ulong>(),
                0 as libc::c_ulong,
                ptr as *mut libc::c_void,
                MPOL_F_NODE | MPOL_F_ADDR,
            )
        };
        if ret == 0 && node >= 0 {
            Some(node as u32)
        } else {
            None
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = ptr;
        None
    }
}

#[cfg(target_os = "linux")]
fn nodemask(nodes: &[u32]) -> [libc::c_ulong; NODE_MASK_WORDS] {
    let mut mask = [0 as libc::c_ulong; NODE_MASK_WORDS];
    for &node in nodes {
        let idx = node as usize / 64;
        if idx < NODE_MASK_WORDS {
            mask[idx] |= 1 << (node as usize % 64);
        }
    }
    mask
}

#[cfg(target_os = "linux")]
fn mbind_region(
    ptr: *mut u8,
    len: usize,
    mode: libc::c_int,
    nodes: &[u32],
) -> Result<(), HookError> {
    let mask = nodemask(nodes);
    // SAFETY: `ptr..ptr+len` is a mapping owned by the caller; the mask
    // array outlives the call. mbind changes only the region's memory
    // policy (plus page placement under MPOL_MF_MOVE) — it never
    // invalidates the mapping.
    let ret = unsafe {
        libc::syscall(
            libc::SYS_mbind,
            ptr as *mut libc::c_void,
            len as libc::c_ulong,
            mode,
            mask.as_ptr(),
            (NODE_MASK_WORDS * 64) as libc::c_ulong,
            MPOL_MF_MOVE,
        )
    };
    syscall_result(ret, "mbind")
}

#[cfg(target_os = "linux")]
fn syscall_result(ret: libc::c_long, name: &str) -> Result<(), HookError> {
    if ret == 0 {
        Ok(())
    } else {
        let errno = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        #[cfg(feature = "tracing")]
        tracing::warn!(errno, "{name} failed (non-fatal)");
        Err(HookError::with_code(format!("{name} failed"), errno))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn id_list_parsing() {
        assert_eq!(parse_id_list("0"), vec![0]);
        assert_eq!(parse_id_list("0-3"), vec![0, 1, 2, 3]);
        assert_eq!(parse_id_list("0-2,8,10-11"), vec![0, 1, 2, 8, 10, 11]);
        assert_eq!(parse_id_list(""), Vec::<u32>::new());
        // Malformed segments are skipped, valid ones kept.
        assert_eq!(parse_id_list("x,3-1,5"), vec![5]);
    }

    #[test]
    fn device_memory_nodes_take_no_host_data() {
        // Two CPU sockets; GPU memory on node 2; node 3 has CPUs only.
        let has_cpu = parse_id_list("0-1,3\n");
        let has_memory = parse_id_list("0-2\n");
        assert_eq!(intersect(has_cpu, &has_memory), [0, 1]);
        assert_eq!(or_node_zero(Vec::new()), [0]);
    }

    #[test]
    fn topology_queries_never_panic() {
        assert!(num_nodes() >= 1);
        assert!(!nodes_online().is_empty());
        assert!(!placement_nodes().is_empty());
        let _ = node_of_cpu(0);
        let _ = cores_on_node(0);
    }

    /// Exercises the affinity + policy syscalls on node 0, which is online
    /// everywhere. A single-node CI machine still runs the whole path —
    /// the only thing it cannot show is a *choice* between nodes — and the
    /// thread must be left running on that node's cores afterwards.
    #[cfg(target_os = "linux")]
    #[test]
    fn pin_current_thread_confines_to_the_node_cores() {
        let cores = cores_on_node(0);
        if cores.is_empty() {
            println!("no cpulist for node 0; skipping");
            return;
        }
        match pin_current_thread(0) {
            Ok(()) => {
                // SAFETY: an all-zero cpu_set_t is a valid empty mask that
                // sched_getaffinity overwrites.
                let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
                // SAFETY: pid 0 is this thread; the kernel writes at most
                // `size_of::<cpu_set_t>()` bytes into `set`.
                let ret = unsafe {
                    libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set)
                };
                assert_eq!(ret, 0, "sched_getaffinity failed after a successful pin");
                // Every CPU left in the mask must belong to node 0.
                for cpu in 0..libc::CPU_SETSIZE as usize {
                    // SAFETY: `set` is live and `cpu` is within CPU_SETSIZE.
                    if unsafe { libc::CPU_ISSET(cpu, &set) } {
                        assert!(
                            cores.contains(&cpu),
                            "cpu {cpu} is set but is not on node 0"
                        );
                    }
                }
            }
            Err(e) => println!("pin unavailable here ({e}); skipping"),
        }
    }

    /// A launcher that bound the thread to one CPU keeps that binding.
    #[cfg(target_os = "linux")]
    #[test]
    fn pin_current_thread_never_widens_the_affinity_mask() {
        let Some(&cpu) = allowed_cores_on_node(0).first() else {
            println!("no allowed cpu on node 0; skipping");
            return;
        };
        // Its own thread, so the narrowed mask ends with the test.
        std::thread::spawn(move || {
            // SAFETY: an all-zero cpu_set_t is the documented empty mask.
            let mut one: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            // SAFETY: `one` is live and an allowed cpu is below CPU_SETSIZE.
            unsafe { libc::CPU_SET(cpu, &mut one) };
            // SAFETY: pid 0 is this thread; `one` outlives the call.
            let ret =
                unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &one) };
            assert_eq!(ret, 0);
            pin_current_thread(0).unwrap();
            assert_eq!(allowed_cores_on_node(0), [cpu]);
        })
        .join()
        .unwrap();
    }

    /// The guard ends the interleaving on this thread, whichever way the
    /// scope is left.
    #[cfg(target_os = "linux")]
    #[test]
    fn thread_policy_guard_restores_the_previous_policy() {
        let mode = || {
            let mut mode: libc::c_int = -1;
            // SAFETY: `mode` is a valid out-pointer; the null mask and
            // address ask only for this thread's policy mode.
            let ret = unsafe {
                libc::syscall(
                    libc::SYS_get_mempolicy,
                    &raw mut mode,
                    std::ptr::null_mut::<libc::c_ulong>(),
                    0 as libc::c_ulong,
                    std::ptr::null_mut::<libc::c_void>(),
                    0 as libc::c_ulong,
                )
            };
            (ret == 0).then_some(mode)
        };
        let before = mode();
        match interleave_current_thread() {
            Some(guard) => {
                assert_eq!(mode(), Some(MPOL_INTERLEAVE));
                drop(guard);
            }
            None => println!("one placement node, or policy refused"),
        }
        assert_eq!(mode(), before);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn bind_and_query_own_page() {
        // Bind a touched page to node 0 (always online) and read its
        // placement back. On a single-node machine this exercises the
        // full syscall path with a trivially satisfiable policy.
        let mut page = vec![0u8; 4096];
        page[0] = 1;
        match bind_region(page.as_mut_ptr(), page.len(), 0) {
            Ok(()) => {
                // Placement query is best-effort; when it answers, the
                // page must be where the bind put it.
                if let Some(node) = region_node(page.as_ptr()) {
                    assert_eq!(node, 0);
                }
            }
            Err(e) => println!("mbind unavailable here ({e}); skipping"),
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn thread_preference_accepts_node_zero() {
        match prefer_current_thread(0) {
            Ok(()) => {}
            Err(e) => println!("set_mempolicy unavailable here ({e}); skipping"),
        }
    }
}
