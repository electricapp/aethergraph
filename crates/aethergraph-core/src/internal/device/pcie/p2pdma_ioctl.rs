//! K3.1 userspace client for `/dev/aether_p2pdma`.
//!
//! Talks to the out-of-tree module in `modules/aether_p2pdma/`. Pure layout
//! tests run everywhere; the ioctl path is Linux-only and returns
//! [`std::io::ErrorKind::Unsupported`] when the device node is missing.

use super::{P2pdmaPath, P2pdmaPolicy};
use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::path::Path;

const AETHER_P2PDMA_BDF_LEN: usize = 32;
const AETHER_P2PDMA_IOCTL_MAGIC: u8 = 0xAE;
const AETHER_P2PDMA_VALIDATE_NR: u8 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
struct AetherP2pdmaReq {
    producer_bdf: [u8; AETHER_P2PDMA_BDF_LEN],
    consumer_bdf: [u8; AETHER_P2PDMA_BDF_LEN],
    dmabuf_fd: i32,
    reserved: u32,
}

/// What the module observed. It applies no policy of its own.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AetherP2pdmaResp {
    /// `pci_p2pdma_distance()`; negative when the topology rules peers out.
    distance: i32,
    iommu_mapped: u8,
    acs_redirected: u8,
    _pad: [u8; 2],
    peer_bus_addr: u64,
    peer_bus_len: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AetherP2pdmaIoctl {
    req: AetherP2pdmaReq,
    resp: AetherP2pdmaResp,
}

/// `AETHER_P2PDMA_VALIDATE`: `_IOWR(0xAE, 2, struct aether_p2pdma_ioctl)`.
const AETHER_P2PDMA_VALIDATE: u32 = (3 << 30)
    | ((size_of::<AetherP2pdmaIoctl>() as u32) << 16)
    | ((AETHER_P2PDMA_IOCTL_MAGIC as u32) << 8)
    | AETHER_P2PDMA_VALIDATE_NR as u32;

// The layout in modules/aether_p2pdma/aether_p2pdma.h.
const _: () = {
    assert!(size_of::<AetherP2pdmaIoctl>() == 96);
    assert!(std::mem::offset_of!(AetherP2pdmaIoctl, resp) == 72);
    assert!(std::mem::offset_of!(AetherP2pdmaResp, peer_bus_addr) == 8);
    assert!(AETHER_P2PDMA_VALIDATE == 0xc060_ae02);
};

fn encode_bdf(bdf: &str) -> io::Result<[u8; AETHER_P2PDMA_BDF_LEN]> {
    let c = CString::new(bdf).map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let bytes = c.as_bytes_with_nul();
    if bytes.len() > AETHER_P2PDMA_BDF_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "PCI BDF string too long",
        ));
    }
    let mut out = [0u8; AETHER_P2PDMA_BDF_LEN];
    out[..bytes.len()].copy_from_slice(bytes);
    Ok(out)
}

/// Outcome of a live `/dev/aether_p2pdma` validate ioctl.
#[derive(Debug)]
pub struct P2pdmaValidateResult {
    pub path: P2pdmaPath,
    /// The producer's memory as the consumer addresses it; present exactly
    /// when `path` is [`P2pdmaPath::Ok`].
    pub mapping: Option<P2pdmaMapping>,
}

impl P2pdmaValidateResult {
    fn new(resp: &AetherP2pdmaResp, policy: P2pdmaPolicy, device: File) -> Self {
        let path = policy.classify(
            u32::try_from(resp.distance).ok(),
            resp.iommu_mapped != 0,
            resp.acs_redirected != 0,
        );
        let mapping = matches!(path, P2pdmaPath::Ok { .. }).then_some(P2pdmaMapping {
            bus_addr: resp.peer_bus_addr,
            len: resp.peer_bus_len,
            _device: device,
        });
        Self { path, mapping }
    }
}

/// A dma-buf mapped for the consumer device. The bus address is good only
/// while this lives: dropping it closes the descriptor the kernel ties the
/// mapping to.
#[derive(Debug)]
pub struct P2pdmaMapping {
    bus_addr: u64,
    len: u64,
    _device: File,
}

impl P2pdmaMapping {
    /// Bus address the consumer uses to reach the producer's memory.
    pub fn bus_addr(&self) -> u64 {
        self.bus_addr
    }

    /// Bytes addressable contiguously from [`Self::bus_addr`], which may be
    /// fewer than the dma-buf holds.
    pub fn contiguous_len(&self) -> u64 {
        self.len
    }
}

/// Open the misc device and validate a producer→consumer peer-DMA path.
///
/// `dmabuf_fd` must remain open across the ioctl. `producer_bdf` /
/// `consumer_bdf` accept `BB:DD.F` or `DDDD:BB:DD.F`.
pub fn validate_p2pdma_path(
    device: &Path,
    producer_bdf: &str,
    consumer_bdf: &str,
    dmabuf_fd: i32,
    policy: P2pdmaPolicy,
) -> io::Result<P2pdmaValidateResult> {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (device, producer_bdf, consumer_bdf, dmabuf_fd, policy);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "aether_p2pdma ioctl is Linux-only",
        ))
    }

    #[cfg(target_os = "linux")]
    {
        if !device.exists() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "{} missing — load modules/aether_p2pdma.ko",
                    device.display()
                ),
            ));
        }
        let file = OpenOptions::new().read(true).write(true).open(device)?;
        let mut msg = AetherP2pdmaIoctl {
            req: AetherP2pdmaReq {
                producer_bdf: encode_bdf(producer_bdf)?,
                consumer_bdf: encode_bdf(consumer_bdf)?,
                dmabuf_fd,
                reserved: 0,
            },
            resp: AetherP2pdmaResp::default(),
        };

        // SAFETY: msg is a plain POD matching the kernel UAPI; fd is open.
        let rc = unsafe {
            libc::ioctl(
                file.as_raw_fd(),
                AETHER_P2PDMA_VALIDATE as _,
                &mut msg as *mut _,
            )
        };
        if rc < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(P2pdmaValidateResult::new(&msg.resp, policy, file))
    }
}

/// Convenience: validate against `/dev/aether_p2pdma`.
pub fn validate_p2pdma_path_default(
    producer_bdf: &str,
    consumer_bdf: &str,
    dmabuf_fd: i32,
    policy: P2pdmaPolicy,
) -> io::Result<P2pdmaValidateResult> {
    validate_p2pdma_path(
        Path::new("/dev/aether_p2pdma"),
        producer_bdf,
        consumer_bdf,
        dmabuf_fd,
        policy,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only an acceptable path yields an address, whatever the module put in
    /// the response.
    #[test]
    fn a_mapping_accompanies_only_an_acceptable_path() {
        let policy = P2pdmaPolicy {
            maximum_distance: 2,
            require_iommu: true,
        };
        let validate = |distance, iommu_mapped, acs_redirected| {
            let resp = AetherP2pdmaResp {
                distance,
                iommu_mapped,
                acs_redirected,
                peer_bus_addr: 0xdead_0000,
                peer_bus_len: 4096,
                ..Default::default()
            };
            let device = File::open("/dev/null").unwrap();
            let result = P2pdmaValidateResult::new(&resp, policy, device);
            let mapped = result.mapping.map(|m| (m.bus_addr(), m.contiguous_len()));
            (result.path, mapped)
        };
        assert_eq!(
            validate(1, 1, 0),
            (P2pdmaPath::Ok { distance: 1 }, Some((0xdead_0000, 4096)))
        );
        for (resp, path) in [
            ((-1, 1, 0), P2pdmaPath::Unsupported),
            ((1, 0, 0), P2pdmaPath::NoIommu),
            ((1, 1, 1), P2pdmaPath::AcsRedirected),
            (
                (3, 1, 0),
                P2pdmaPath::TooFar {
                    distance: 3,
                    maximum: 2,
                },
            ),
        ] {
            assert_eq!(validate(resp.0, resp.1, resp.2), (path, None));
        }
    }

    #[test]
    fn bdf_encoder_rejects_interior_nul() {
        assert!(encode_bdf("00:01.0").is_ok());
        assert!(encode_bdf("00:01.0\0x").is_err());
    }
}
