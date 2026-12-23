/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
#ifndef _UAPI_AETHER_P2PDMA_H
#define _UAPI_AETHER_P2PDMA_H

#include <linux/types.h>
#include <linux/ioctl.h>

#define AETHER_P2PDMA_BDF_LEN 32

/* Userspace → kernel request. `reserved` must be zero. */
struct aether_p2pdma_req {
	char producer_bdf[AETHER_P2PDMA_BDF_LEN];
	char consumer_bdf[AETHER_P2PDMA_BDF_LEN];
	__s32 dmabuf_fd;
	__u32 reserved;
};

/*
 * Kernel → userspace facts about the path. The module applies no policy:
 * P2pdmaPolicy::classify in Rust decides whether the path is acceptable.
 *
 * With a non-negative distance the dma-buf is mapped for the consumer, and
 * the address stays valid until this file descriptor is closed.
 */
struct aether_p2pdma_resp {
	__s32 distance; /* pci_p2pdma_distance(); negative: unsupported */
	__u8 iommu_mapped; /* the consumer sits behind an IOMMU */
	__u8 acs_redirected; /* a bridge below the common one redirects peers */
	__u8 _pad[2];
	__u64 peer_bus_addr;
	__u64 peer_bus_len; /* bytes contiguous from peer_bus_addr */
};

struct aether_p2pdma_ioctl {
	struct aether_p2pdma_req req;
	struct aether_p2pdma_resp resp;
};

#define AETHER_P2PDMA_IOCTL_MAGIC 0xAE
/* One mapping per open file: a second call fails with EBUSY. */
#define AETHER_P2PDMA_VALIDATE \
	_IOWR(AETHER_P2PDMA_IOCTL_MAGIC, 2, struct aether_p2pdma_ioctl)

#endif /* _UAPI_AETHER_P2PDMA_H */
