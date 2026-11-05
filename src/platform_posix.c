#define _GNU_SOURCE
#include "platform.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

void *vkh_os_vulkan_open(char *err, size_t err_bytes)
{
    void *lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) snprintf(err, err_bytes, "libvulkan.so.1 not found: %s", dlerror());
    return lib;
}

void *vkh_os_vulkan_sym(void *lib, const char *name) { return dlsym(lib, name); }

void vkh_os_vulkan_close(void *lib) { dlclose(lib); }

void vkh_os_setenv(const char *name, const char *value) { setenv(name, value, 1); }

double vkh_now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Process time, not thread time: driver submit threads count as launch cost. */
double vkh_process_cpu_s(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) != 0) return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
