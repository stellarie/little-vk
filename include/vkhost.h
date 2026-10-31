/* Small Vulkan compute host for little-infer benchmarks.
 *
 * One queue, push descriptors, no validation layers. Every call that can fail
 * returns 0 on success and a negative code on failure; vkh_last_error() holds
 * the text. Timing helpers live in C so Python call overhead stays out of the
 * launch-cost numbers.
 */
#ifndef LITTLE_VKHOST_H
#define LITTLE_VKHOST_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define VKH_API __declspec(dllexport)
#else
#define VKH_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vkh_ctx vkh_ctx;
typedef struct vkh_buf vkh_buf;
typedef struct vkh_pipe vkh_pipe;
typedef struct vkh_cmd vkh_cmd;

#define VKH_MAX_BUFS 12
#define VKH_MAX_PUSH 128

typedef struct vkh_info {
    char name[256];
    uint32_t api_version;
    uint32_t driver_version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t subgroup_size;
    uint32_t min_subgroup_size;
    uint32_t max_subgroup_size;
    uint32_t max_shared_mem;
    uint32_t max_wg_invocations;
    uint32_t min_storage_offset_align;
    uint32_t timestamp_valid_bits;
    uint32_t queue_family;
    uint32_t queue_family_count;
    uint32_t has_int_dot;
    uint32_t dot4_accelerated;
    uint32_t has_fp16;
    uint32_t has_int8;
    uint32_t has_coopmat;
    uint32_t coopmat_count;
    uint32_t shader_engines;
    uint32_t shader_arrays_per_engine;
    uint32_t cu_per_array;
    uint32_t simd_per_cu;
    uint32_t wave_per_simd;
    uint32_t active_cu;
    uint64_t heap_device_local;
    uint64_t heap_host;
    uint64_t max_alloc;
    double timestamp_period_ns;
} vkh_info;

VKH_API const char *vkh_last_error(void);

/* device_index < 0 picks the first discrete GPU.
 * queue_mode 0: dedicated compute family if present, else any compute family.
 * queue_mode 1: first family with compute (usually graphics + compute).
 * layers_off non-zero disables implicit layers (OBS, Steam, fossilize). */
VKH_API vkh_ctx *vkh_create(int device_index, int queue_mode, int layers_off);
VKH_API void vkh_destroy(vkh_ctx *ctx);
VKH_API int vkh_get_info(vkh_ctx *ctx, vkh_info *out);
/* Writes up to max entries of M,N,K,AType,BType,CType,ResultType,Scope. */
VKH_API int vkh_get_coopmat(vkh_ctx *ctx, uint32_t *out, int max_entries);

/* host_visible 0: device-local storage buffer. 1: host-visible, coherent, mapped. */
VKH_API vkh_buf *vkh_buf_create(vkh_ctx *ctx, uint64_t bytes, int host_visible);
VKH_API void vkh_buf_destroy(vkh_ctx *ctx, vkh_buf *buf);
VKH_API uint64_t vkh_buf_size(const vkh_buf *buf);
VKH_API void *vkh_buf_map(vkh_buf *buf);
VKH_API int vkh_buf_write(vkh_ctx *ctx, vkh_buf *buf, uint64_t off, const void *src, uint64_t bytes);
VKH_API int vkh_buf_read(vkh_ctx *ctx, vkh_buf *buf, uint64_t off, void *dst, uint64_t bytes);
VKH_API int vkh_buf_fill(vkh_ctx *ctx, vkh_buf *buf, uint64_t off, uint64_t bytes, uint32_t value);

/* spv is a SPIR-V binary. Bindings 0..n_bufs-1 are storage buffers.
 * required_subgroup 0 keeps the driver default. Else it must be a power of two
 * inside the device subgroup size range, or creation fails with an error. */
VKH_API vkh_pipe *vkh_pipe_create(vkh_ctx *ctx, const void *spv, size_t spv_bytes, int n_bufs,
                                  int push_bytes, int required_subgroup);
VKH_API void vkh_pipe_destroy(vkh_ctx *ctx, vkh_pipe *pipe);

VKH_API vkh_cmd *vkh_cmd_create(vkh_ctx *ctx);
VKH_API void vkh_cmd_destroy(vkh_ctx *ctx, vkh_cmd *cmd);
/* simultaneous non-zero lets the same recording be queued again while pending. */
VKH_API int vkh_cmd_begin(vkh_cmd *cmd, int simultaneous);
/* offsets may be NULL (all zero). bufs holds pipe n_bufs pointers. */
VKH_API int vkh_cmd_dispatch(vkh_cmd *cmd, vkh_pipe *pipe, vkh_buf *const *bufs,
                             const uint64_t *offsets, const void *push, uint32_t gx, uint32_t gy,
                             uint32_t gz);
/* Records count identical dispatches, with a barrier after each when barrier != 0. */
VKH_API int vkh_cmd_dispatch_n(vkh_cmd *cmd, vkh_pipe *pipe, vkh_buf *const *bufs,
                               const uint64_t *offsets, const void *push, uint32_t gx,
                               uint32_t gy, uint32_t gz, int count, int barrier);
VKH_API int vkh_cmd_barrier(vkh_cmd *cmd);
/* Copies bytes from a device buffer to a host-visible buffer, with barriers on both sides. */
VKH_API int vkh_cmd_copy_to_host(vkh_cmd *cmd, vkh_buf *src, uint64_t src_off, vkh_buf *dst,
                                 uint64_t dst_off, uint64_t bytes);
VKH_API int vkh_cmd_end(vkh_cmd *cmd);
VKH_API int vkh_cmd_dispatch_count(const vkh_cmd *cmd);

/* wait 0 queues without a fence. Call vkh_wait_idle later. */
VKH_API int vkh_cmd_submit(vkh_ctx *ctx, vkh_cmd *cmd, int wait);
VKH_API int vkh_wait_idle(vkh_ctx *ctx);
/* GPU time of the last completed run of cmd, from begin and end timestamps. */
VKH_API double vkh_cmd_gpu_us(vkh_ctx *ctx, vkh_cmd *cmd);

/* Launch-cost loops.
 * mode 0: submit iters times, one wait at the end (pipelined).
 * mode 1: submit and wait each time.
 * mode 2: submit, wait, then copy readback bytes from rb (host-visible buffer).
 * per_iter_us receives one wall time per iteration when non-NULL (modes 1, 2).
 * Returns total wall seconds in *wall_s and process CPU seconds in *cpu_s. */
VKH_API int vkh_bench_submit(vkh_ctx *ctx, vkh_cmd *cmd, int iters, int mode, vkh_buf *rb,
                             uint64_t readback_bytes, double *per_iter_us, double *wall_s,
                             double *cpu_s);
/* Submit a list of commands: one submit per command. sync_each waits after each. */
VKH_API int vkh_bench_submit_list(vkh_ctx *ctx, vkh_cmd *const *cmds, int n_cmds, int repeats,
                                  int sync_each, double *wall_s, double *cpu_s);

VKH_API double vkh_now_s(void);
VKH_API double vkh_process_cpu_s(void);

#ifdef __cplusplus
}
#endif

#endif
