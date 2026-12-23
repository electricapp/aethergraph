/* SPDX-License-Identifier: GPL-2.0-only */
/*
 * aether_p2pdma — K3.1 out-of-tree peer-DMA validator (KERNELS.md).
 *
 * Reports the facts of a producer → consumer peer path and, where the
 * topology allows it, maps the producer's dma-buf for the consumer. The
 * mapping lives as long as the file descriptor.
 *
 * Build:
 *   make -C /lib/modules/$(uname -r)/build M=$(pwd) modules
 * Load:
 *   sudo insmod aether_p2pdma.ko
 * Device node:
 *   /dev/aether_p2pdma
 */

#include <linux/device.h>
#include <linux/dma-buf.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/miscdevice.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci-p2pdma.h>
#include <linux/pci.h>
#include <linux/scatterlist.h>
#include <linux/slab.h>
#include <linux/string.h>
#include <linux/uaccess.h>
#include <linux/version.h>

#include "aether_p2pdma.h"

MODULE_LICENSE("GPL");
MODULE_AUTHOR("AetherGraph");
MODULE_DESCRIPTION("AetherGraph K3.1 p2pdma path validator");
MODULE_VERSION("0.2");
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 13, 0)
MODULE_IMPORT_NS("DMA_BUF");
#else
MODULE_IMPORT_NS(DMA_BUF);
#endif

#if LINUX_VERSION_CODE < KERNEL_VERSION(6, 2, 0)
/* Before 6.2 the plain calls take the reservation lock themselves. */
#define dma_buf_map_attachment_unlocked dma_buf_map_attachment
#define dma_buf_unmap_attachment_unlocked dma_buf_unmap_attachment
#endif

/* The one mapping an open file holds; all NULL until it does. */
struct aether_p2pdma_ctx {
	struct mutex lock;
	struct pci_dev *consumer;
	struct dma_buf *dmabuf;
	struct dma_buf_attachment *attach;
	struct sg_table *sgt;
};

static int aether_p2pdma_parse_bdf(const char *s, struct pci_dev **out)
{
	unsigned int domain = 0, bus = 0, slot = 0, func = 0;
	int n;

	if (!s || !s[0])
		return -EINVAL;

	n = sscanf(s, "%x:%x:%x.%x", &domain, &bus, &slot, &func);
	if (n != 4) {
		domain = 0;
		n = sscanf(s, "%x:%x.%x", &bus, &slot, &func);
		if (n != 3)
			return -EINVAL;
	}

	*out = pci_get_domain_bus_and_slot(domain, bus, PCI_DEVFN(slot, func));
	return *out ? 0 : -ENODEV;
}

/* Whether `bridge` sends peer requests or completions upstream. */
static bool aether_p2pdma_redirects(struct pci_dev *bridge)
{
	int pos = pci_find_ext_capability(bridge, PCI_EXT_CAP_ID_ACS);
	u16 ctrl;

	if (!pos || pci_read_config_word(bridge, pos + PCI_ACS_CTRL, &ctrl))
		return false;
	return ctrl & (PCI_ACS_RR | PCI_ACS_CR | PCI_ACS_EC);
}

/* Whether any bridge above `dev` and below `top` redirects. */
static bool aether_p2pdma_path_redirects(struct pci_dev *dev,
					 struct pci_dev *top)
{
	struct pci_dev *b;

	for (b = pci_upstream_bridge(dev); b && b != top;
	     b = pci_upstream_bridge(b))
		if (aether_p2pdma_redirects(b))
			return true;
	return false;
}

/*
 * ACS matters on the ports between the devices and their first common
 * bridge. The endpoints say nothing: pci_acs_enabled() is true for every
 * single-function one. Devices with no common bridge route through the
 * host bridge whatever ACS says.
 */
static bool aether_p2pdma_acs_redirected(struct pci_dev *producer,
					 struct pci_dev *consumer)
{
	struct pci_dev *a, *b;

	for (a = pci_upstream_bridge(producer); a; a = pci_upstream_bridge(a))
		for (b = pci_upstream_bridge(consumer); b;
		     b = pci_upstream_bridge(b))
			if (a == b)
				return aether_p2pdma_path_redirects(producer,
								    a) ||
				       aether_p2pdma_path_redirects(consumer,
								    a);
	return false;
}

/* Map `fd` for `consumer` into `ctx`, taking references to both. */
static int aether_p2pdma_map(struct aether_p2pdma_ctx *ctx, int fd,
			     struct pci_dev *consumer)
{
	struct dma_buf *dmabuf;
	struct dma_buf_attachment *attach;
	struct sg_table *sgt;
	int err;

	dmabuf = dma_buf_get(fd);
	if (IS_ERR(dmabuf))
		return PTR_ERR(dmabuf);

	attach = dma_buf_attach(dmabuf, &consumer->dev);
	if (IS_ERR(attach)) {
		err = PTR_ERR(attach);
		goto put;
	}

	sgt = dma_buf_map_attachment_unlocked(attach, DMA_BIDIRECTIONAL);
	if (IS_ERR(sgt)) {
		err = PTR_ERR(sgt);
		goto detach;
	}

	ctx->consumer = pci_dev_get(consumer);
	ctx->dmabuf = dmabuf;
	ctx->attach = attach;
	ctx->sgt = sgt;
	return 0;

detach:
	dma_buf_detach(dmabuf, attach);
put:
	dma_buf_put(dmabuf);
	return err;
}

/* Address of the mapping, and how far it runs without a gap. */
static void aether_p2pdma_first_span(struct sg_table *sgt, __u64 *addr,
				     __u64 *len)
{
	struct scatterlist *sg;
	int i;

	*addr = sg_dma_address(sgt->sgl);
	*len = 0;
	for_each_sgtable_dma_sg(sgt, sg, i) {
		if (sg_dma_address(sg) != *addr + *len)
			break;
		*len += sg_dma_len(sg);
	}
}

static long aether_p2pdma_ioctl(struct file *file, unsigned int cmd,
				unsigned long arg)
{
	struct aether_p2pdma_ctx *ctx = file->private_data;
	struct aether_p2pdma_ioctl msg;
	struct pci_dev *producer = NULL, *consumer = NULL;
	int err;

	if (cmd != AETHER_P2PDMA_VALIDATE)
		return -ENOTTY;
	if (copy_from_user(&msg, (void __user *)arg, sizeof(msg)))
		return -EFAULT;
	if (msg.req.reserved)
		return -EINVAL;

	msg.req.producer_bdf[sizeof(msg.req.producer_bdf) - 1] = '\0';
	msg.req.consumer_bdf[sizeof(msg.req.consumer_bdf) - 1] = '\0';
	memset(&msg.resp, 0, sizeof(msg.resp));

	mutex_lock(&ctx->lock);
	if (ctx->sgt) {
		err = -EBUSY;
		goto out;
	}
	err = aether_p2pdma_parse_bdf(msg.req.producer_bdf, &producer);
	if (err)
		goto out;
	err = aether_p2pdma_parse_bdf(msg.req.consumer_bdf, &consumer);
	if (err)
		goto out;

	msg.resp.distance = pci_p2pdma_distance(producer, &consumer->dev, true);
	msg.resp.iommu_mapped = device_iommu_mapped(&consumer->dev);
	msg.resp.acs_redirected =
		aether_p2pdma_acs_redirected(producer, consumer);

	if (msg.resp.distance >= 0) {
		err = aether_p2pdma_map(ctx, msg.req.dmabuf_fd, consumer);
		if (err)
			goto out;
		aether_p2pdma_first_span(ctx->sgt, &msg.resp.peer_bus_addr,
					 &msg.resp.peer_bus_len);
	}

	if (copy_to_user((void __user *)arg, &msg, sizeof(msg)))
		err = -EFAULT;
out:
	mutex_unlock(&ctx->lock);
	pci_dev_put(consumer);
	pci_dev_put(producer);
	return err;
}

static int aether_p2pdma_open(struct inode *inode, struct file *file)
{
	struct aether_p2pdma_ctx *ctx = kzalloc(sizeof(*ctx), GFP_KERNEL);

	if (!ctx)
		return -ENOMEM;
	mutex_init(&ctx->lock);
	file->private_data = ctx;
	return 0;
}

static int aether_p2pdma_release(struct inode *inode, struct file *file)
{
	struct aether_p2pdma_ctx *ctx = file->private_data;

	if (ctx->sgt) {
		dma_buf_unmap_attachment_unlocked(ctx->attach, ctx->sgt,
						  DMA_BIDIRECTIONAL);
		dma_buf_detach(ctx->dmabuf, ctx->attach);
		dma_buf_put(ctx->dmabuf);
		pci_dev_put(ctx->consumer);
	}
	mutex_destroy(&ctx->lock);
	kfree(ctx);
	return 0;
}

static const struct file_operations aether_p2pdma_fops = {
	.owner = THIS_MODULE,
	.open = aether_p2pdma_open,
	.release = aether_p2pdma_release,
	.unlocked_ioctl = aether_p2pdma_ioctl,
	.compat_ioctl = compat_ptr_ioctl,
};

static struct miscdevice aether_p2pdma_dev = {
	.minor = MISC_DYNAMIC_MINOR,
	.name = "aether_p2pdma",
	.fops = &aether_p2pdma_fops,
	.mode = 0600,
};

module_misc_device(aether_p2pdma_dev);
