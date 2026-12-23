// K4.1 sched_ext BPF scheduler — SQPOLL holds its CPU, gather runs by the NIC.
//
// Built with feature `sched_ext_bpf` (clang -target bpf -g). Freestanding:
// the kernel types it touches are declared locally with
// preserve_access_index, so libbpf relocates them against the running
// kernel's BTF and no vmlinux.h is needed at build time.
//
// Implements SchedExtPolicy::decision_for:
//   - SQPOLL → the published CPU, with a slice that never expires
//   - gather → an idle CPU on the NIC's node, else like everything else
//   - the rest → an idle CPU if there is one, else the global DSQ, which the
//     core consumes on its own, so no ops.dispatch is needed
//
// A task that can run on one CPU only goes to that CPU's queue, and may
// interrupt SQPOLL there: left waiting, it would trip the watchdog, which
// ejects the scheduler. So would a task left out of every DSQ.
//
// TODO(HARDWARE): load on a rooted VM; verify SQPOLL run-queue continuity.

#define SEC(NAME) __attribute__((section(NAME), used))
#define __uint(name, val) int (*name)[val]
#define __ksym __attribute__((section(".ksyms")))
#define __weak __attribute__((weak))

typedef int s32;
typedef unsigned int u32;
typedef unsigned long long u64;

// Kernel constants (include/linux/sched/ext.h).
#define SCX_DSQ_FLAG_BUILTIN (1ULL << 63)
#define SCX_DSQ_GLOBAL (SCX_DSQ_FLAG_BUILTIN | 1)
#define SCX_DSQ_LOCAL (SCX_DSQ_FLAG_BUILTIN | 2)
#define SCX_SLICE_DFL (20ULL * 1000 * 1000)
#define SCX_SLICE_INF (~0ULL)
#define SCX_ENQ_PREEMPT (1ULL << 32)

#define ROLE_SQPOLL 1
#define ROLE_GATHER 2

#define MAX_NIC_CPUS 256

struct cpumask {
	unsigned long bits[1];
} __attribute__((preserve_access_index));

struct task_struct {
	int pid;
	int nr_cpus_allowed;
	const struct cpumask *cpus_ptr;
} __attribute__((preserve_access_index));

// Enqueue kfunc: renamed from scx_bpf_dispatch in 6.13. Both are weak so
// the object loads on either side of the rename; the verifier prunes the
// branch whose symbol did not resolve.
extern void scx_bpf_dsq_insert(struct task_struct *p, u64 dsq_id, u64 slice,
			       u64 enq_flags) __ksym __weak;
extern void scx_bpf_dispatch(struct task_struct *p, u64 dsq_id, u64 slice,
			     u64 enq_flags) __ksym __weak;

extern s32 scx_bpf_select_cpu_dfl(struct task_struct *p, s32 prev_cpu,
				  u64 wake_flags, _Bool *is_idle) __ksym;
extern _Bool scx_bpf_test_and_clear_cpu_idle(s32 cpu) __ksym;
extern s32 scx_bpf_task_cpu(const struct task_struct *p) __ksym;
extern _Bool bpf_cpumask_test_cpu(u32 cpu, const struct cpumask *mask) __ksym;

static void *(*bpf_map_lookup_elem)(void *map, const void *key) = (void *)1;

/* Maps hold CPU numbers + 1: array slots start zeroed and CPU 0 is a real
 * CPU, so 0 means unpublished. */

/* CPUs of the NIC's node, packed from slot 0; the first 0 ends the list. */
struct {
	__uint(type, 1); /* BPF_MAP_TYPE_ARRAY */
	__uint(max_entries, MAX_NIC_CPUS);
	__uint(key_size, sizeof(u32));
	__uint(value_size, sizeof(u32));
} nic_numa_cpus SEC(".maps");

/* The CPU SQPOLL holds. */
struct {
	__uint(type, 1);
	__uint(max_entries, 1);
	__uint(key_size, sizeof(u32));
	__uint(value_size, sizeof(u32));
} sqpoll_cpu SEC(".maps");

/* Task role: 0=other, 1=sqpoll, 2=gather — set from userspace, keyed by pid. */
struct {
	__uint(type, 2); /* BPF_MAP_TYPE_HASH */
	__uint(max_entries, 4096);
	__uint(key_size, sizeof(u32));
	__uint(value_size, sizeof(u32));
} task_role SEC(".maps");

static __attribute__((always_inline)) u32 role_of(struct task_struct *p)
{
	u32 pid = (u32)p->pid;
	u32 *role = bpf_map_lookup_elem(&task_role, &pid);
	return role ? *role : 0;
}

static __attribute__((always_inline)) void insert(struct task_struct *p, u64 dsq,
						   u64 slice, u64 enq_flags)
{
	if (scx_bpf_dsq_insert)
		scx_bpf_dsq_insert(p, dsq, slice, enq_flags);
	else
		scx_bpf_dispatch(p, dsq, slice, enq_flags);
}

/* The published SQPOLL CPU, or -1. */
static __attribute__((always_inline)) s32 sqpoll_home(void)
{
	u32 key = 0;
	u32 *cpu = bpf_map_lookup_elem(&sqpoll_cpu, &key);

	return cpu ? (s32)*cpu - 1 : -1;
}

/* Claim an idle CPU on the NIC's node that `p` may run on, or -1. */
static __attribute__((always_inline)) s32 idle_nic_cpu(struct task_struct *p)
{
	for (u32 i = 0; i < MAX_NIC_CPUS; i++) {
		u32 key = i;
		u32 *slot = bpf_map_lookup_elem(&nic_numa_cpus, &key);
		s32 cpu = slot ? (s32)*slot - 1 : -1;

		if (cpu < 0)
			break;
		if (bpf_cpumask_test_cpu(cpu, p->cpus_ptr) &&
		    scx_bpf_test_and_clear_cpu_idle(cpu))
			return cpu;
	}
	return -1;
}

// struct_ops programs take their arguments as a u64 array.

SEC("struct_ops/aether_select_cpu")
int aether_select_cpu(u64 *ctx)
{
	struct task_struct *p = (struct task_struct *)ctx[0];
	s32 prev_cpu = (s32)ctx[1];
	u64 wake_flags = ctx[2];
	u32 role = role_of(p);
	_Bool idle = 0;
	s32 cpu;

	if (role == ROLE_SQPOLL) {
		cpu = sqpoll_home();
		if (cpu >= 0 && bpf_cpumask_test_cpu(cpu, p->cpus_ptr))
			return cpu;
		return prev_cpu;
	}

	if (role == ROLE_GATHER) {
		cpu = idle_nic_cpu(p);
		if (cpu >= 0) {
			insert(p, SCX_DSQ_LOCAL, SCX_SLICE_DFL, 0);
			return cpu;
		}
	}

	/* Inserting here puts the task on the returned CPU's queue and wakes
	 * it. With no idle CPU, enqueue takes over. */
	cpu = scx_bpf_select_cpu_dfl(p, prev_cpu, wake_flags, &idle);
	if (idle)
		insert(p, SCX_DSQ_LOCAL, SCX_SLICE_DFL, 0);
	return cpu;
}

SEC("struct_ops/aether_enqueue")
int aether_enqueue(u64 *ctx)
{
	struct task_struct *p = (struct task_struct *)ctx[0];
	u64 enq_flags = ctx[1];

	if (role_of(p) == ROLE_SQPOLL) {
		insert(p, SCX_DSQ_LOCAL, SCX_SLICE_INF, enq_flags);
	} else if (p->nr_cpus_allowed == 1) {
		if (scx_bpf_task_cpu(p) == sqpoll_home())
			enq_flags |= SCX_ENQ_PREEMPT;
		insert(p, SCX_DSQ_LOCAL, SCX_SLICE_DFL, enq_flags);
	} else {
		insert(p, SCX_DSQ_GLOBAL, SCX_SLICE_DFL, enq_flags);
	}
	return 0;
}

/* Local subset of the kernel's struct sched_ext_ops: libbpf matches members
 * by name against kernel BTF and leaves the rest zeroed. */
struct sched_ext_ops {
	int (*select_cpu)(struct task_struct *p, int prev_cpu, u64 wake_flags);
	void (*enqueue)(struct task_struct *p, u64 enq_flags);
	char name[128];
};

SEC(".struct_ops.link")
struct sched_ext_ops aether_ops = {
	.select_cpu = (void *)aether_select_cpu,
	.enqueue = (void *)aether_enqueue,
	.name = "aether",
};

char _license[] SEC("license") = "Dual BSD/GPL";
