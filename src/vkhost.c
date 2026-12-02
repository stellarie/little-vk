#include "vkhost.h"
#include "platform.h"

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static _Thread_local char g_err[512];

static void set_err(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_err, sizeof g_err, fmt, ap);
    va_end(ap);
}

const char *vkh_last_error(void) { return g_err; }

/* Device functions load through vkGetDeviceProcAddr so calls skip the loader
 * trampoline. The trampoline would add cost to every launch we measure. */
#define INSTANCE_FNS(X)                                                                     \
    X(vkDestroyInstance)                                                                    \
    X(vkEnumeratePhysicalDevices)                                                           \
    X(vkGetPhysicalDeviceProperties2)                                                       \
    X(vkGetPhysicalDeviceFeatures2)                                                         \
    X(vkGetPhysicalDeviceMemoryProperties)                                                  \
    X(vkGetPhysicalDeviceQueueFamilyProperties)                                             \
    X(vkEnumerateDeviceExtensionProperties)                                                 \
    X(vkCreateDevice)                                                                       \
    X(vkGetDeviceProcAddr)

#define DEVICE_FNS(X)                                                                       \
    X(vkDestroyDevice)                                                                      \
    X(vkGetDeviceQueue)                                                                     \
    X(vkCreateBuffer)                                                                       \
    X(vkDestroyBuffer)                                                                      \
    X(vkGetBufferMemoryRequirements)                                                        \
    X(vkAllocateMemory)                                                                     \
    X(vkFreeMemory)                                                                         \
    X(vkBindBufferMemory)                                                                   \
    X(vkMapMemory)                                                                          \
    X(vkCreateShaderModule)                                                                 \
    X(vkDestroyShaderModule)                                                                \
    X(vkCreateDescriptorSetLayout)                                                          \
    X(vkDestroyDescriptorSetLayout)                                                         \
    X(vkCreatePipelineLayout)                                                               \
    X(vkDestroyPipelineLayout)                                                              \
    X(vkCreatePipelineCache)                                                                \
    X(vkDestroyPipelineCache)                                                               \
    X(vkCreateComputePipelines)                                                             \
    X(vkDestroyPipeline)                                                                    \
    X(vkCreateCommandPool)                                                                  \
    X(vkDestroyCommandPool)                                                                 \
    X(vkAllocateCommandBuffers)                                                             \
    X(vkFreeCommandBuffers)                                                                 \
    X(vkBeginCommandBuffer)                                                                 \
    X(vkEndCommandBuffer)                                                                   \
    X(vkResetCommandBuffer)                                                                 \
    X(vkCmdBindPipeline)                                                                    \
    X(vkCmdPushConstants)                                                                   \
    X(vkCmdDispatch)                                                                        \
    X(vkCmdPipelineBarrier)                                                                 \
    X(vkCmdCopyBuffer)                                                                      \
    X(vkCmdFillBuffer)                                                                      \
    X(vkCmdResetQueryPool)                                                                  \
    X(vkCmdWriteTimestamp)                                                                  \
    X(vkCreateQueryPool)                                                                    \
    X(vkDestroyQueryPool)                                                                   \
    X(vkGetQueryPoolResults)                                                                \
    X(vkQueueSubmit)                                                                        \
    X(vkQueueWaitIdle)                                                                      \
    X(vkCreateFence)                                                                        \
    X(vkDestroyFence)                                                                       \
    X(vkWaitForFences)                                                                      \
    X(vkResetFences)                                                                        \
    X(vkCmdPushDescriptorSetKHR)                                                            \
    X(vkDeviceWaitIdle)

struct vkh_buf {
    VkBuffer buf;
    VkDeviceMemory mem;
    uint64_t size;
    void *map;
    int host;
};

struct vkh_pipe {
    VkShaderModule mod;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline p;
    int n_bufs;
    int push_bytes;
};

struct vkh_ctx {
    void *lib;
    PFN_vkGetInstanceProcAddr gipa;
    PFN_vkCreateInstance create_instance;
    PFN_vkEnumerateInstanceExtensionProperties enum_inst_ext;
    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;
    VkPhysicalDeviceMemoryProperties mem;
    VkCommandPool pool;
    VkPipelineCache pcache;
    VkCommandBuffer xfer_cb;
    VkFence fence;
    vkh_buf *staging;
    vkh_info info;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR coop_fn;
    uint32_t ts_bits;
    int sg_control;
#define X(n) PFN_##n n;
    INSTANCE_FNS(X)
    DEVICE_FNS(X)
#undef X
};

struct vkh_cmd {
    vkh_ctx *ctx;
    VkCommandBuffer cb;
    VkQueryPool qp;
    vkh_pipe *bound;
    int ndisp;
    int recording;
    int has_ts;
};

#define VK_CHECK(call, what)                                                                \
    do {                                                                                    \
        VkResult r_ = (call);                                                               \
        if (r_ != VK_SUCCESS) {                                                             \
            set_err("%s failed: VkResult %d", what, (int)r_);                               \
            return -1;                                                                      \
        }                                                                                   \
    } while (0)

static int has_ext(const VkExtensionProperties *p, uint32_t n, const char *name)
{
    for (uint32_t i = 0; i < n; i++)
        if (strcmp(p[i].extensionName, name) == 0) return 1;
    return 0;
}

static void destroy_ctx_partial(vkh_ctx *c);

vkh_ctx *vkh_create(int device_index, int queue_mode, int layers_off)
{
    vkh_ctx *c = calloc(1, sizeof *c);
    if (!c) {
        set_err("out of memory");
        return NULL;
    }
    if (layers_off) {
        vkh_os_setenv("VK_LOADER_LAYERS_DISABLE", "~implicit~");
        vkh_os_setenv("DISABLE_VULKAN_OBS_CAPTURE", "1");
    }
    char open_err[512];
    c->lib = vkh_os_vulkan_open(open_err, sizeof open_err);
    if (!c->lib) {
        set_err("%s", open_err);
        free(c);
        return NULL;
    }
    *(void **)&c->gipa = vkh_os_vulkan_sym(c->lib, "vkGetInstanceProcAddr");
    if (!c->gipa) {
        set_err("vkGetInstanceProcAddr missing");
        destroy_ctx_partial(c);
        return NULL;
    }
    *(void **)&c->create_instance = (void *)c->gipa(NULL, "vkCreateInstance");
    *(void **)&c->enum_inst_ext = (void *)c->gipa(NULL, "vkEnumerateInstanceExtensionProperties");

    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "little-vk";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    if (c->create_instance(&ici, NULL, &c->inst) != VK_SUCCESS) {
        set_err("vkCreateInstance failed");
        destroy_ctx_partial(c);
        return NULL;
    }
#define X(n) *(void **)&c->n = (void *)c->gipa(c->inst, #n);
    INSTANCE_FNS(X)
#undef X
    *(void **)&c->coop_fn =
        (void *)c->gipa(c->inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");

    uint32_t ndev = 0;
    c->vkEnumeratePhysicalDevices(c->inst, &ndev, NULL);
    if (ndev == 0) {
        set_err("no Vulkan devices");
        destroy_ctx_partial(c);
        return NULL;
    }
    VkPhysicalDevice *devs = calloc(ndev, sizeof *devs);
    c->vkEnumeratePhysicalDevices(c->inst, &ndev, devs);
    int pick = -1;
    if (device_index >= 0 && (uint32_t)device_index < ndev) {
        pick = device_index;
    } else {
        for (uint32_t i = 0; i < ndev; i++) {
            VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            c->vkGetPhysicalDeviceProperties2(devs[i], &p2);
            if (p2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                pick = (int)i;
                break;
            }
        }
        if (pick < 0) pick = 0;
    }
    c->phys = devs[pick];
    free(devs);

    uint32_t next = 0;
    c->vkEnumerateDeviceExtensionProperties(c->phys, NULL, &next, NULL);
    VkExtensionProperties *exts = calloc(next ? next : 1, sizeof *exts);
    c->vkEnumerateDeviceExtensionProperties(c->phys, NULL, &next, exts);
    int has_push = has_ext(exts, next, "VK_KHR_push_descriptor");
    int has_amd = has_ext(exts, next, "VK_AMD_shader_core_properties");
    int has_amd2 = has_ext(exts, next, "VK_AMD_shader_core_properties2");
    free(exts);
    if (!has_push) {
        set_err("VK_KHR_push_descriptor missing");
        destroy_ctx_partial(c);
        return NULL;
    }

    VkPhysicalDeviceVulkan11Properties p11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
    VkPhysicalDeviceVulkan13Properties p13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceShaderCorePropertiesAMD pamd = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD};
    VkPhysicalDeviceShaderCoreProperties2AMD pamd2 = {
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD};
    p11.pNext = &p13;
    void **tail = &p13.pNext;
    if (has_amd) {
        *tail = &pamd;
        tail = &pamd.pNext;
    }
    if (has_amd2) {
        *tail = &pamd2;
        tail = &pamd2.pNext;
    }
    VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &p11;
    c->vkGetPhysicalDeviceProperties2(c->phys, &p2);

    VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.pNext = &f11;
    f11.pNext = &f12;
    f12.pNext = &f13;
    c->vkGetPhysicalDeviceFeatures2(c->phys, &f2);
    if (!f12.shaderFloat16 || !f12.shaderInt8 || !f11.storageBuffer16BitAccess ||
        !f12.storageBuffer8BitAccess || !f13.shaderIntegerDotProduct) {
        set_err("device lacks fp16, int8, 16/8-bit storage, or integer dot product");
        destroy_ctx_partial(c);
        return NULL;
    }

    c->vkGetPhysicalDeviceMemoryProperties(c->phys, &c->mem);

    uint32_t nq = 0;
    c->vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &nq, NULL);
    VkQueueFamilyProperties *qf = calloc(nq, sizeof *qf);
    c->vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &nq, qf);
    int qpick = -1;
    if (queue_mode == 0) {
        for (uint32_t i = 0; i < nq; i++)
            if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                qpick = (int)i;
                break;
            }
    }
    if (qpick < 0) {
        for (uint32_t i = 0; i < nq; i++)
            if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                qpick = (int)i;
                break;
            }
    }
    if (qpick < 0) {
        free(qf);
        set_err("no compute queue");
        destroy_ctx_partial(c);
        return NULL;
    }
    c->qfam = (uint32_t)qpick;
    c->ts_bits = qf[qpick].timestampValidBits;
    free(qf);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = c->qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkPhysicalDeviceVulkan11Features e11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features e12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features e13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    e11.storageBuffer16BitAccess = VK_TRUE;
    e11.uniformAndStorageBuffer16BitAccess = f11.uniformAndStorageBuffer16BitAccess;
    e12.shaderFloat16 = VK_TRUE;
    e12.shaderInt8 = VK_TRUE;
    e12.storageBuffer8BitAccess = VK_TRUE;
    e12.uniformAndStorageBuffer8BitAccess = f12.uniformAndStorageBuffer8BitAccess;
    e12.shaderSubgroupExtendedTypes = f12.shaderSubgroupExtendedTypes;
    e13.shaderIntegerDotProduct = VK_TRUE;
    e13.subgroupSizeControl = f13.subgroupSizeControl;
    e13.computeFullSubgroups = f13.computeFullSubgroups;
    VkPhysicalDeviceFeatures2 ef = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    ef.features.shaderInt16 = f2.features.shaderInt16;
    ef.features.shaderInt64 = f2.features.shaderInt64;
    ef.pNext = &e11;
    e11.pNext = &e12;
    e12.pNext = &e13;

    const char *dev_exts[] = {"VK_KHR_push_descriptor"};
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &ef;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = dev_exts;
    if (c->vkCreateDevice(c->phys, &dci, NULL, &c->dev) != VK_SUCCESS) {
        set_err("vkCreateDevice failed");
        destroy_ctx_partial(c);
        return NULL;
    }
#define X(n) *(void **)&c->n = (void *)c->vkGetDeviceProcAddr(c->dev, #n);
    DEVICE_FNS(X)
#undef X
    c->vkGetDeviceQueue(c->dev, c->qfam, 0, &c->queue);

    VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = c->qfam;
    if (c->vkCreateCommandPool(c->dev, &cpi, NULL, &c->pool) != VK_SUCCESS) {
        set_err("vkCreateCommandPool failed");
        destroy_ctx_partial(c);
        return NULL;
    }
    VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = c->pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    if (c->vkAllocateCommandBuffers(c->dev, &cai, &c->xfer_cb) != VK_SUCCESS) {
        set_err("vkAllocateCommandBuffers failed");
        destroy_ctx_partial(c);
        return NULL;
    }
    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (c->vkCreateFence(c->dev, &fci, NULL, &c->fence) != VK_SUCCESS) {
        set_err("vkCreateFence failed");
        destroy_ctx_partial(c);
        return NULL;
    }
    VkPipelineCacheCreateInfo pci = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    if (c->vkCreatePipelineCache(c->dev, &pci, NULL, &c->pcache) != VK_SUCCESS) {
        set_err("vkCreatePipelineCache failed");
        destroy_ctx_partial(c);
        return NULL;
    }

    vkh_info *in = &c->info;
    snprintf(in->name, sizeof in->name, "%s", p2.properties.deviceName);
    in->api_version = p2.properties.apiVersion;
    in->driver_version = p2.properties.driverVersion;
    in->vendor_id = p2.properties.vendorID;
    in->device_id = p2.properties.deviceID;
    in->subgroup_size = p11.subgroupSize;
    in->min_subgroup_size = p13.minSubgroupSize;
    in->max_subgroup_size = p13.maxSubgroupSize;
    in->max_shared_mem = p2.properties.limits.maxComputeSharedMemorySize;
    in->max_wg_invocations = p2.properties.limits.maxComputeWorkGroupInvocations;
    in->min_storage_offset_align = (uint32_t)p2.properties.limits.minStorageBufferOffsetAlignment;
    in->timestamp_valid_bits = c->ts_bits;
    in->timestamp_period_ns = (double)p2.properties.limits.timestampPeriod;
    in->queue_family = c->qfam;
    in->queue_family_count = nq;
    c->sg_control = f13.subgroupSizeControl && (p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
    in->has_int_dot = f13.shaderIntegerDotProduct;
    in->dot4_accelerated = p13.integerDotProduct4x8BitPackedSignedAccelerated;
    in->has_fp16 = f12.shaderFloat16;
    in->has_int8 = f12.shaderInt8;
    in->max_alloc = p11.maxMemoryAllocationSize;
    if (has_amd) {
        in->shader_engines = pamd.shaderEngineCount;
        in->shader_arrays_per_engine = pamd.shaderArraysPerEngineCount;
        in->cu_per_array = pamd.computeUnitsPerShaderArray;
        in->simd_per_cu = pamd.simdPerComputeUnit;
        in->wave_per_simd = pamd.wavefrontsPerSimd;
    }
    if (has_amd2) in->active_cu = pamd2.activeComputeUnitCount;
    for (uint32_t i = 0; i < c->mem.memoryHeapCount; i++) {
        if (c->mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            if (c->mem.memoryHeaps[i].size > in->heap_device_local)
                in->heap_device_local = c->mem.memoryHeaps[i].size;
        } else if (c->mem.memoryHeaps[i].size > in->heap_host) {
            in->heap_host = c->mem.memoryHeaps[i].size;
        }
    }
    if (c->coop_fn) {
        uint32_t cnt = 0;
        if (c->coop_fn(c->phys, &cnt, NULL) == VK_SUCCESS) {
            in->has_coopmat = cnt > 0;
            in->coopmat_count = cnt;
        }
    }
    return c;
}

static void destroy_ctx_partial(vkh_ctx *c)
{
    if (!c) return;
    if (c->dev) {
        if (c->vkDeviceWaitIdle) c->vkDeviceWaitIdle(c->dev);
        if (c->staging) vkh_buf_destroy(c, c->staging);
        if (c->pcache) c->vkDestroyPipelineCache(c->dev, c->pcache, NULL);
        if (c->fence) c->vkDestroyFence(c->dev, c->fence, NULL);
        if (c->pool) c->vkDestroyCommandPool(c->dev, c->pool, NULL);
        c->vkDestroyDevice(c->dev, NULL);
    }
    if (c->inst && c->vkDestroyInstance) c->vkDestroyInstance(c->inst, NULL);
    if (c->lib) vkh_os_vulkan_close(c->lib);
    free(c);
}

void vkh_destroy(vkh_ctx *ctx) { destroy_ctx_partial(ctx); }

int vkh_get_info(vkh_ctx *ctx, vkh_info *out)
{
    *out = ctx->info;
    return 0;
}

int vkh_get_coopmat(vkh_ctx *ctx, uint32_t *out, int max_entries)
{
    if (!ctx->coop_fn) return 0;
    uint32_t cnt = 0;
    ctx->coop_fn(ctx->phys, &cnt, NULL);
    VkCooperativeMatrixPropertiesKHR *p = calloc(cnt ? cnt : 1, sizeof *p);
    for (uint32_t i = 0; i < cnt; i++) p[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    ctx->coop_fn(ctx->phys, &cnt, p);
    int n = 0;
    for (uint32_t i = 0; i < cnt && n < max_entries; i++, n++) {
        out[n * 8 + 0] = p[i].MSize;
        out[n * 8 + 1] = p[i].NSize;
        out[n * 8 + 2] = p[i].KSize;
        out[n * 8 + 3] = (uint32_t)p[i].AType;
        out[n * 8 + 4] = (uint32_t)p[i].BType;
        out[n * 8 + 5] = (uint32_t)p[i].CType;
        out[n * 8 + 6] = (uint32_t)p[i].ResultType;
        out[n * 8 + 7] = (uint32_t)p[i].scope;
    }
    free(p);
    return n;
}

static int find_mem_type(vkh_ctx *c, uint32_t bits, VkMemoryPropertyFlags want,
                         VkMemoryPropertyFlags avoid)
{
    for (uint32_t i = 0; i < c->mem.memoryTypeCount; i++) {
        VkMemoryPropertyFlags f = c->mem.memoryTypes[i].propertyFlags;
        if ((bits & (1u << i)) && (f & want) == want && !(f & avoid)) return (int)i;
    }
    return -1;
}

vkh_buf *vkh_buf_create(vkh_ctx *c, uint64_t bytes, int host_visible)
{
    vkh_buf *b = calloc(1, sizeof *b);
    if (!b) return NULL;
    b->size = bytes;
    b->host = host_visible;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = bytes ? bytes : 4;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (c->vkCreateBuffer(c->dev, &bi, NULL, &b->buf) != VK_SUCCESS) {
        set_err("vkCreateBuffer(%llu) failed", (unsigned long long)bytes);
        free(b);
        return NULL;
    }
    VkMemoryRequirements mr;
    c->vkGetBufferMemoryRequirements(c->dev, b->buf, &mr);
    int mt;
    if (host_visible) {
        VkMemoryPropertyFlags need = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        mt = find_mem_type(c, mr.memoryTypeBits, need | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt < 0) mt = find_mem_type(c, mr.memoryTypeBits, need, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt < 0) mt = find_mem_type(c, mr.memoryTypeBits, need, 0);
    } else {
        mt = find_mem_type(c, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        if (mt < 0) mt = find_mem_type(c, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    }
    if (mt < 0) {
        set_err("no memory type for buffer");
        c->vkDestroyBuffer(c->dev, b->buf, NULL);
        free(b);
        return NULL;
    }
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = (uint32_t)mt;
    if (c->vkAllocateMemory(c->dev, &mai, NULL, &b->mem) != VK_SUCCESS) {
        set_err("vkAllocateMemory(%llu) failed", (unsigned long long)mr.size);
        c->vkDestroyBuffer(c->dev, b->buf, NULL);
        free(b);
        return NULL;
    }
    if (c->vkBindBufferMemory(c->dev, b->buf, b->mem, 0) != VK_SUCCESS) {
        set_err("vkBindBufferMemory failed");
        c->vkFreeMemory(c->dev, b->mem, NULL);
        c->vkDestroyBuffer(c->dev, b->buf, NULL);
        free(b);
        return NULL;
    }
    if (host_visible) {
        if (c->vkMapMemory(c->dev, b->mem, 0, VK_WHOLE_SIZE, 0, &b->map) != VK_SUCCESS) {
            set_err("vkMapMemory failed");
            c->vkFreeMemory(c->dev, b->mem, NULL);
            c->vkDestroyBuffer(c->dev, b->buf, NULL);
            free(b);
            return NULL;
        }
    }
    return b;
}

void vkh_buf_destroy(vkh_ctx *c, vkh_buf *b)
{
    if (!b) return;
    c->vkDestroyBuffer(c->dev, b->buf, NULL);
    c->vkFreeMemory(c->dev, b->mem, NULL);
    free(b);
}

uint64_t vkh_buf_size(const vkh_buf *b) { return b->size; }
void *vkh_buf_map(vkh_buf *b) { return b->map; }

static int ensure_staging(vkh_ctx *c, uint64_t bytes)
{
    if (c->staging && c->staging->size >= bytes) return 0;
    uint64_t want = bytes < (4u << 20) ? (4u << 20) : bytes;
    if (c->staging) {
        vkh_buf_destroy(c, c->staging);
        c->staging = NULL;
    }
    c->staging = vkh_buf_create(c, want, 1);
    return c->staging ? 0 : -1;
}

static int run_xfer(vkh_ctx *c, int dir_to_device, vkh_buf *dst_or_src, uint64_t off, uint64_t bytes)
{
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(c->vkResetCommandBuffer(c->xfer_cb, 0), "reset xfer");
    VK_CHECK(c->vkBeginCommandBuffer(c->xfer_cb, &bi), "begin xfer");
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    c->vkCmdPipelineBarrier(c->xfer_cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 1, &mb, 0, NULL, 0, NULL);
    VkBufferCopy rg = {0, off, bytes};
    if (dir_to_device) {
        rg.srcOffset = 0;
        rg.dstOffset = off;
        c->vkCmdCopyBuffer(c->xfer_cb, c->staging->buf, dst_or_src->buf, 1, &rg);
    } else {
        rg.srcOffset = off;
        rg.dstOffset = 0;
        c->vkCmdCopyBuffer(c->xfer_cb, dst_or_src->buf, c->staging->buf, 1, &rg);
    }
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                       VK_ACCESS_HOST_READ_BIT;
    c->vkCmdPipelineBarrier(c->xfer_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                            NULL, 0, NULL);
    VK_CHECK(c->vkEndCommandBuffer(c->xfer_cb), "end xfer");
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &c->xfer_cb;
    VK_CHECK(c->vkQueueSubmit(c->queue, 1, &si, c->fence), "submit xfer");
    VK_CHECK(c->vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, UINT64_MAX), "wait xfer");
    VK_CHECK(c->vkResetFences(c->dev, 1, &c->fence), "reset fence");
    return 0;
}

#define XFER_CHUNK (256ull << 20)

int vkh_buf_write(vkh_ctx *c, vkh_buf *b, uint64_t off, const void *src, uint64_t bytes)
{
    if (off > b->size || bytes > b->size - off) {
        set_err("write past end");
        return -1;
    }
    if (b->host) {
        memcpy((char *)b->map + off, src, bytes);
        return 0;
    }
    uint64_t done = 0;
    while (done < bytes) {
        uint64_t n = bytes - done;
        if (n > XFER_CHUNK) n = XFER_CHUNK;
        if (ensure_staging(c, n)) return -1;
        memcpy(c->staging->map, (const char *)src + done, n);
        if (run_xfer(c, 1, b, off + done, n)) return -1;
        done += n;
    }
    return 0;
}

int vkh_buf_read(vkh_ctx *c, vkh_buf *b, uint64_t off, void *dst, uint64_t bytes)
{
    if (off > b->size || bytes > b->size - off) {
        set_err("read past end");
        return -1;
    }
    if (b->host) {
        memcpy(dst, (char *)b->map + off, bytes);
        return 0;
    }
    uint64_t done = 0;
    while (done < bytes) {
        uint64_t n = bytes - done;
        if (n > XFER_CHUNK) n = XFER_CHUNK;
        if (ensure_staging(c, n)) return -1;
        if (run_xfer(c, 0, b, off + done, n)) return -1;
        memcpy((char *)dst + done, c->staging->map, n);
        done += n;
    }
    return 0;
}

int vkh_buf_fill(vkh_ctx *c, vkh_buf *b, uint64_t off, uint64_t bytes, uint32_t value)
{
    if (off > b->size || bytes > b->size - off) {
        set_err("fill past end");
        return -1;
    }
    if ((off & 3u) || (bytes & 3u)) {
        set_err("fill offset and size must be 4-byte aligned");
        return -1;
    }
    if (bytes == 0) return 0;
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(c->vkResetCommandBuffer(c->xfer_cb, 0), "reset xfer");
    VK_CHECK(c->vkBeginCommandBuffer(c->xfer_cb, &bi), "begin xfer");
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    c->vkCmdPipelineBarrier(c->xfer_cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 1, &mb, 0, NULL, 0, NULL);
    c->vkCmdFillBuffer(c->xfer_cb, b->buf, off, bytes, value);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
    c->vkCmdPipelineBarrier(c->xfer_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                            NULL, 0, NULL);
    VK_CHECK(c->vkEndCommandBuffer(c->xfer_cb), "end xfer");
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &c->xfer_cb;
    VK_CHECK(c->vkQueueSubmit(c->queue, 1, &si, c->fence), "submit fill");
    VK_CHECK(c->vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, UINT64_MAX), "wait fill");
    VK_CHECK(c->vkResetFences(c->dev, 1, &c->fence), "reset fence");
    return 0;
}

vkh_pipe *vkh_pipe_create(vkh_ctx *c, const void *spv, size_t spv_bytes, int n_bufs, int push_bytes,
                          int required_subgroup)
{
    if (n_bufs < 0 || n_bufs > VKH_MAX_BUFS || push_bytes < 0 || push_bytes > VKH_MAX_PUSH) {
        set_err("bad pipeline binding counts");
        return NULL;
    }
    if (required_subgroup) {
        uint32_t rs = (uint32_t)required_subgroup;
        if (required_subgroup < 0 || (rs & (rs - 1)) != 0) {
            set_err("required subgroup size %d is not a power of two", required_subgroup);
            return NULL;
        }
        if (!c->sg_control) {
            set_err("device cannot set the compute subgroup size");
            return NULL;
        }
        if (rs < c->info.min_subgroup_size || rs > c->info.max_subgroup_size) {
            set_err("required subgroup size %u outside device range %u..%u", rs, c->info.min_subgroup_size,
                    c->info.max_subgroup_size);
            return NULL;
        }
    }
    vkh_pipe *p = calloc(1, sizeof *p);
    if (!p) {
        set_err("out of memory");
        return NULL;
    }
    p->n_bufs = n_bufs;
    p->push_bytes = push_bytes;
    VkShaderModuleCreateInfo smi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = spv_bytes;
    smi.pCode = (const uint32_t *)spv;
    if (c->vkCreateShaderModule(c->dev, &smi, NULL, &p->mod) != VK_SUCCESS) {
        set_err("vkCreateShaderModule failed");
        free(p);
        return NULL;
    }
    VkDescriptorSetLayoutBinding bind[VKH_MAX_BUFS];
    for (int i = 0; i < n_bufs; i++) {
        memset(&bind[i], 0, sizeof bind[i]);
        bind[i].binding = (uint32_t)i;
        bind[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bind[i].descriptorCount = 1;
        bind[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    dli.bindingCount = (uint32_t)n_bufs;
    dli.pBindings = bind;
    if (c->vkCreateDescriptorSetLayout(c->dev, &dli, NULL, &p->dsl) != VK_SUCCESS) {
        set_err("vkCreateDescriptorSetLayout failed");
        vkh_pipe_destroy(c, p);
        return NULL;
    }
    VkPushConstantRange pcr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)push_bytes};
    VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p->dsl;
    pli.pushConstantRangeCount = push_bytes ? 1 : 0;
    pli.pPushConstantRanges = &pcr;
    if (c->vkCreatePipelineLayout(c->dev, &pli, NULL, &p->pl) != VK_SUCCESS) {
        set_err("vkCreatePipelineLayout failed");
        vkh_pipe_destroy(c, p);
        return NULL;
    }
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    rss.requiredSubgroupSize = (uint32_t)required_subgroup;
    VkComputePipelineCreateInfo cpi = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = p->mod;
    cpi.stage.pName = "main";
    if (required_subgroup) cpi.stage.pNext = &rss;
    cpi.layout = p->pl;
    VkResult r = c->vkCreateComputePipelines(c->dev, c->pcache, 1, &cpi, NULL, &p->p);
    if (r != VK_SUCCESS) {
        set_err("vkCreateComputePipelines failed: %d", (int)r);
        vkh_pipe_destroy(c, p);
        return NULL;
    }
    return p;
}

void vkh_pipe_destroy(vkh_ctx *c, vkh_pipe *p)
{
    if (!p) return;
    if (p->p) c->vkDestroyPipeline(c->dev, p->p, NULL);
    if (p->pl) c->vkDestroyPipelineLayout(c->dev, p->pl, NULL);
    if (p->dsl) c->vkDestroyDescriptorSetLayout(c->dev, p->dsl, NULL);
    if (p->mod) c->vkDestroyShaderModule(c->dev, p->mod, NULL);
    free(p);
}

vkh_cmd *vkh_cmd_create(vkh_ctx *c)
{
    vkh_cmd *m = calloc(1, sizeof *m);
    if (!m) {
        set_err("out of memory");
        return NULL;
    }
    m->ctx = c;
    VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = c->pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    if (c->vkAllocateCommandBuffers(c->dev, &cai, &m->cb) != VK_SUCCESS) {
        set_err("vkAllocateCommandBuffers failed");
        free(m);
        return NULL;
    }
    VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = 2;
    if (c->vkCreateQueryPool(c->dev, &qi, NULL, &m->qp) != VK_SUCCESS) {
        set_err("vkCreateQueryPool failed");
        c->vkFreeCommandBuffers(c->dev, c->pool, 1, &m->cb);
        free(m);
        return NULL;
    }
    return m;
}

void vkh_cmd_destroy(vkh_ctx *c, vkh_cmd *m)
{
    if (!m) return;
    c->vkFreeCommandBuffers(c->dev, c->pool, 1, &m->cb);
    c->vkDestroyQueryPool(c->dev, m->qp, NULL);
    free(m);
}

int vkh_cmd_begin(vkh_cmd *m, int simultaneous)
{
    vkh_ctx *c = m->ctx;
    VK_CHECK(c->vkResetCommandBuffer(m->cb, 0), "reset cmd");
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = simultaneous ? VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT : 0;
    VK_CHECK(c->vkBeginCommandBuffer(m->cb, &bi), "begin cmd");
    m->has_ts = (!simultaneous && c->ts_bits != 0);
    if (m->has_ts) {
        c->vkCmdResetQueryPool(m->cb, m->qp, 0, 2);
        c->vkCmdWriteTimestamp(m->cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, m->qp, 0);
    }
    m->bound = NULL;
    m->ndisp = 0;
    m->recording = 1;
    return 0;
}

static int push_and_bind(vkh_cmd *m, vkh_pipe *p, vkh_buf *const *bufs, const uint64_t *offsets,
                         const void *push)
{
    vkh_ctx *c = m->ctx;
    if (!m->recording) {
        set_err("cmd not recording");
        return -1;
    }
    if (m->bound != p) {
        c->vkCmdBindPipeline(m->cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->p);
        m->bound = p;
    }
    VkDescriptorBufferInfo bi[VKH_MAX_BUFS];
    VkWriteDescriptorSet w[VKH_MAX_BUFS];
    for (int i = 0; i < p->n_bufs; i++) {
        uint64_t off = offsets ? offsets[i] : 0;
        if (off >= bufs[i]->size) {
            set_err("binding %d offset %llu >= buffer size %llu", i, (unsigned long long)off,
                    (unsigned long long)bufs[i]->size);
            return -1;
        }
        bi[i].buffer = bufs[i]->buf;
        bi[i].offset = off;
        bi[i].range = bufs[i]->size - off;
        memset(&w[i], 0, sizeof w[i]);
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstBinding = (uint32_t)i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[i].pBufferInfo = &bi[i];
    }
    if (p->n_bufs)
        c->vkCmdPushDescriptorSetKHR(m->cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, (uint32_t)p->n_bufs, w);
    if (p->push_bytes)
        c->vkCmdPushConstants(m->cb, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)p->push_bytes, push);
    return 0;
}

int vkh_cmd_dispatch(vkh_cmd *m, vkh_pipe *p, vkh_buf *const *bufs, const uint64_t *offsets,
                     const void *push, uint32_t gx, uint32_t gy, uint32_t gz)
{
    if (push_and_bind(m, p, bufs, offsets, push)) return -1;
    m->ctx->vkCmdDispatch(m->cb, gx, gy, gz);
    m->ndisp++;
    return 0;
}

int vkh_cmd_barrier(vkh_cmd *m)
{
    vkh_ctx *c = m->ctx;
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    c->vkCmdPipelineBarrier(m->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, 1, &mb, 0, NULL, 0, NULL);
    return 0;
}

int vkh_cmd_copy_to_host(vkh_cmd *m, vkh_buf *src, uint64_t so, vkh_buf *dst, uint64_t dof,
                         uint64_t bytes)
{
    vkh_ctx *c = m->ctx;
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    c->vkCmdPipelineBarrier(m->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                            &mb, 0, NULL, 0, NULL);
    VkBufferCopy rg = {so, dof, bytes};
    c->vkCmdCopyBuffer(m->cb, src->buf, dst->buf, 1, &rg);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    c->vkCmdPipelineBarrier(m->cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                            NULL, 0, NULL);
    return 0;
}

VKH_API int vkh_cmd_copy_buf(vkh_cmd *m, vkh_buf *src, uint64_t so, vkh_buf *dst, uint64_t dof,
                             uint64_t bytes)
{
    if (!m->recording) {
        set_err("cmd not recording");
        return -1;
    }
    if (so > src->size || bytes > src->size - so || dof > dst->size || bytes > dst->size - dof) {
        set_err("copy_buf past end");
        return -1;
    }
    if (bytes == 0) return 0;
    VkBufferCopy rg = {so, dof, bytes};
    m->ctx->vkCmdCopyBuffer(m->cb, src->buf, dst->buf, 1, &rg);
    return 0;
}

VKH_API int vkh_cmd_fill_buf(vkh_cmd *m, vkh_buf *dst, uint64_t off, uint64_t bytes, uint32_t value)
{
    if (!m->recording) {
        set_err("cmd not recording");
        return -1;
    }
    if (off > dst->size || bytes > dst->size - off) {
        set_err("fill_buf past end");
        return -1;
    }
    if ((off & 3u) || (bytes & 3u)) {
        set_err("fill_buf offset and size must be 4-byte aligned");
        return -1;
    }
    if (bytes == 0) return 0;
    m->ctx->vkCmdFillBuffer(m->cb, dst->buf, off, bytes, value);
    return 0;
}

VKH_API int vkh_cmd_transfer_barrier(vkh_cmd *m, int after)
{
    if (!m->recording) {
        set_err("cmd not recording");
        return -1;
    }
    vkh_ctx *c = m->ctx;
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    if (!after) {
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        c->vkCmdPipelineBarrier(m->cb,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    } else {
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
        c->vkCmdPipelineBarrier(m->cb,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                                    VK_PIPELINE_STAGE_HOST_BIT,
                                0, 1, &mb, 0, NULL, 0, NULL);
    }
    return 0;
}

int vkh_cmd_dispatch_n(vkh_cmd *m, vkh_pipe *p, vkh_buf *const *bufs, const uint64_t *offsets,
                       const void *push, uint32_t gx, uint32_t gy, uint32_t gz, int count, int barrier)
{
    if (push_and_bind(m, p, bufs, offsets, push)) return -1;
    for (int i = 0; i < count; i++) {
        m->ctx->vkCmdDispatch(m->cb, gx, gy, gz);
        m->ndisp++;
        if (barrier) vkh_cmd_barrier(m);
    }
    return 0;
}

int vkh_cmd_end(vkh_cmd *m)
{
    vkh_ctx *c = m->ctx;
    if (m->has_ts) c->vkCmdWriteTimestamp(m->cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m->qp, 1);
    VK_CHECK(c->vkEndCommandBuffer(m->cb), "end cmd");
    m->recording = 0;
    return 0;
}

int vkh_cmd_dispatch_count(const vkh_cmd *m) { return m->ndisp; }

int vkh_cmd_submit(vkh_ctx *c, vkh_cmd *m, int wait)
{
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &m->cb;
    if (!wait) {
        VK_CHECK(c->vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE), "submit");
        return 0;
    }
    VK_CHECK(c->vkQueueSubmit(c->queue, 1, &si, c->fence), "submit");
    VK_CHECK(c->vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, UINT64_MAX), "wait fence");
    VK_CHECK(c->vkResetFences(c->dev, 1, &c->fence), "reset fence");
    return 0;
}

int vkh_wait_idle(vkh_ctx *c)
{
    VK_CHECK(c->vkQueueWaitIdle(c->queue), "queue wait idle");
    return 0;
}

double vkh_cmd_gpu_us(vkh_ctx *c, vkh_cmd *m)
{
    if (!m->has_ts) {
        set_err("timestamps unavailable for this command buffer");
        return -1.0;
    }
    uint64_t ts[2] = {0, 0};
    VkResult r = c->vkGetQueryPoolResults(c->dev, m->qp, 0, 2, sizeof ts, ts, 8,
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (r != VK_SUCCESS) {
        set_err("vkGetQueryPoolResults failed: %d", (int)r);
        return -1.0;
    }
    if (c->ts_bits && c->ts_bits < 64) {
        uint64_t mask = (1ull << c->ts_bits) - 1;
        ts[0] &= mask;
        ts[1] &= mask;
        if (ts[1] < ts[0]) ts[1] += mask + 1;
    }
    return (double)(ts[1] - ts[0]) * c->info.timestamp_period_ns * 1e-3;
}

int vkh_bench_submit(vkh_ctx *c, vkh_cmd *m, int iters, int mode, vkh_buf *rb, uint64_t readback_bytes,
                     double *per_iter_us, double *wall_s, double *cpu_s)
{
    if (iters <= 0) {
        *wall_s = 0.0;
        *cpu_s = 0.0;
        return 0;
    }
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &m->cb;
    char *sink = NULL;
    if (mode == 2 && rb && readback_bytes) sink = malloc(readback_bytes);
    volatile char guard = 0;
    double c0 = vkh_process_cpu_s();
    double t0 = vkh_now_s();
    if (mode == 0) {
        for (int i = 0; i < iters; i++) {
            VkFence f = (i == iters - 1) ? c->fence : VK_NULL_HANDLE;
            VK_CHECK(c->vkQueueSubmit(c->queue, 1, &si, f), "submit");
        }
        VK_CHECK(c->vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, UINT64_MAX), "wait fence");
        VK_CHECK(c->vkResetFences(c->dev, 1, &c->fence), "reset fence");
    } else {
        for (int i = 0; i < iters; i++) {
            double ti = vkh_now_s();
            VK_CHECK(c->vkQueueSubmit(c->queue, 1, &si, c->fence), "submit");
            VK_CHECK(c->vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, UINT64_MAX), "wait fence");
            VK_CHECK(c->vkResetFences(c->dev, 1, &c->fence), "reset fence");
            if (sink) {
                memcpy(sink, rb->map, readback_bytes);
                guard ^= sink[0];
            }
            if (per_iter_us) per_iter_us[i] = (vkh_now_s() - ti) * 1e6;
        }
    }
    *wall_s = vkh_now_s() - t0;
    *cpu_s = vkh_process_cpu_s() - c0;
    free(sink);
    (void)guard;
    return 0;
}

int vkh_bench_submit_list(vkh_ctx *c, vkh_cmd *const *cmds, int n_cmds, int repeats, int sync_each,
                          double *wall_s, double *cpu_s)
{
    double c0 = vkh_process_cpu_s();
    double t0 = vkh_now_s();
    for (int r = 0; r < repeats; r++) {
        for (int i = 0; i < n_cmds; i++) {
            VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmds[i]->cb;
            int last = (r == repeats - 1) && (i == n_cmds - 1);
            if (sync_each || last) {
                VK_CHECK(c->vkQueueSubmit(c->queue, 1, &si, c->fence), "submit");
                VK_CHECK(c->vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, UINT64_MAX), "wait fence");
                VK_CHECK(c->vkResetFences(c->dev, 1, &c->fence), "reset fence");
            } else {
                VK_CHECK(c->vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE), "submit");
            }
        }
    }
    *wall_s = vkh_now_s() - t0;
    *cpu_s = vkh_process_cpu_s() - c0;
    return 0;
}
