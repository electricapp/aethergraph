/* Pin the installed <infiniband/verbs.h> layouts to the numbers the
 * hand-written #[repr(C)] mirrors in src/rdma/ffi.rs and efa_ffi.rs are pinned
 * to (`pin_layout!` there), so drift on either side fails the build instead of
 * corrupting memory. Constants need no entry here: build.rs generates an
 * assertion for each one from the Rust source.
 *
 * Sizes are `==` where libibverbs or a provider reads or writes the whole
 * struct through our pointer. `ibv_port_attr` may only be smaller: the library
 * writes it, and a header older than its last field is shorter. */

#include <infiniband/verbs.h>
#include <stddef.h>

#define SIZE(T, n) _Static_assert(sizeof(struct T) == (n), "sizeof(" #T ")")
#define OFF(T, f, n) _Static_assert(offsetof(struct T, f) == (n), #T "." #f)

/* Handles we read fields off. */
OFF(ibv_qp, qp_num, 52);
OFF(ibv_mr, lkey, 36);
OFF(ibv_mr, rkey, 40);
OFF(ibv_comp_channel, fd, 8);

/* Work requests. */
SIZE(ibv_sge, 16);
OFF(ibv_sge, addr, 0);
OFF(ibv_sge, length, 8);
OFF(ibv_sge, lkey, 12);
SIZE(ibv_send_wr, 128);
OFF(ibv_send_wr, wr_id, 0);
OFF(ibv_send_wr, next, 8);
OFF(ibv_send_wr, sg_list, 16);
OFF(ibv_send_wr, num_sge, 24);
OFF(ibv_send_wr, opcode, 28);
OFF(ibv_send_wr, send_flags, 32);
OFF(ibv_send_wr, imm_data, 36);
OFF(ibv_send_wr, wr.rdma.remote_addr, 40);
OFF(ibv_send_wr, wr.rdma.rkey, 48);
OFF(ibv_send_wr, wr.atomic.remote_addr, 40);
OFF(ibv_send_wr, wr.atomic.compare_add, 48);
OFF(ibv_send_wr, wr.atomic.swap, 56);
OFF(ibv_send_wr, wr.atomic.rkey, 64);
SIZE(ibv_recv_wr, 32);
OFF(ibv_recv_wr, next, 8);
OFF(ibv_recv_wr, sg_list, 16);
OFF(ibv_recv_wr, num_sge, 24);

/* Completions. */
SIZE(ibv_wc, 48);
OFF(ibv_wc, wr_id, 0);
OFF(ibv_wc, status, 8);
OFF(ibv_wc, opcode, 12);
OFF(ibv_wc, vendor_err, 16);
OFF(ibv_wc, byte_len, 20);
OFF(ibv_wc, imm_data, 24);
OFF(ibv_wc, qp_num, 28);

/* QP and SRQ creation. */
SIZE(ibv_qp_cap, 20);
OFF(ibv_qp_cap, max_recv_wr, 4);
OFF(ibv_qp_cap, max_inline_data, 16);
SIZE(ibv_qp_init_attr, 64);
OFF(ibv_qp_init_attr, send_cq, 8);
OFF(ibv_qp_init_attr, recv_cq, 16);
OFF(ibv_qp_init_attr, srq, 24);
OFF(ibv_qp_init_attr, cap, 32);
OFF(ibv_qp_init_attr, qp_type, 52);
OFF(ibv_qp_init_attr, sq_sig_all, 56);
SIZE(ibv_srq_init_attr, 24);
OFF(ibv_srq_init_attr, attr.max_wr, 8);
OFF(ibv_srq_init_attr, attr.max_sge, 12);

/* QP transitions and addressing. */
SIZE(ibv_global_route, 24);
OFF(ibv_global_route, dgid, 0);
OFF(ibv_global_route, sgid_index, 20);
OFF(ibv_global_route, hop_limit, 21);
OFF(ibv_global_route, traffic_class, 22);
_Static_assert(_Alignof(union ibv_gid) == 8, "alignof(ibv_gid)");
SIZE(ibv_ah_attr, 32);
OFF(ibv_ah_attr, dlid, 24);
OFF(ibv_ah_attr, sl, 26);
OFF(ibv_ah_attr, is_global, 29);
OFF(ibv_ah_attr, port_num, 30);
SIZE(ibv_qp_attr, 144);
OFF(ibv_qp_attr, path_mtu, 8);
OFF(ibv_qp_attr, qkey, 16);
OFF(ibv_qp_attr, rq_psn, 20);
OFF(ibv_qp_attr, sq_psn, 24);
OFF(ibv_qp_attr, dest_qp_num, 28);
OFF(ibv_qp_attr, qp_access_flags, 32);
OFF(ibv_qp_attr, ah_attr, 56);
OFF(ibv_qp_attr, pkey_index, 120);
OFF(ibv_qp_attr, max_rd_atomic, 126);
OFF(ibv_qp_attr, max_dest_rd_atomic, 127);
OFF(ibv_qp_attr, min_rnr_timer, 128);
OFF(ibv_qp_attr, port_num, 129);
OFF(ibv_qp_attr, timeout, 130);
OFF(ibv_qp_attr, retry_cnt, 131);
OFF(ibv_qp_attr, rnr_retry, 132);

/* Port query. */
_Static_assert(sizeof(struct ibv_port_attr) <= 56, "sizeof(ibv_port_attr)");
OFF(ibv_port_attr, active_mtu, 8);
OFF(ibv_port_attr, lid, 34);
OFF(ibv_port_attr, link_layer, 46);

#ifdef AETHER_EFA_SHIM
#include <infiniband/efadv.h>

SIZE(ibv_qp_init_attr_ex, 136);
OFF(ibv_qp_init_attr_ex, send_cq, 8);
OFF(ibv_qp_init_attr_ex, recv_cq, 16);
OFF(ibv_qp_init_attr_ex, cap, 32);
OFF(ibv_qp_init_attr_ex, qp_type, 52);
OFF(ibv_qp_init_attr_ex, comp_mask, 60);
OFF(ibv_qp_init_attr_ex, pd, 64);
OFF(ibv_qp_init_attr_ex, send_ops_flags, 128);
SIZE(ibv_cq_init_attr_ex, 56);
OFF(ibv_cq_init_attr_ex, cqe, 0);
OFF(ibv_cq_init_attr_ex, wc_flags, 32);
SIZE(efadv_qp_init_attr, 16);
OFF(efadv_qp_init_attr, driver_qp_type, 8);
SIZE(efadv_device_attr, 32);
OFF(efadv_device_attr, max_sq_wr, 8);
OFF(efadv_device_attr, device_caps, 24);
SIZE(efadv_ah_attr, 16);
OFF(efadv_ah_attr, ahn, 8);
#endif
