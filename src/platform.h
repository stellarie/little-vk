/* Operating-system services for the host. platform_posix.c and
 * platform_win32.c implement this header; CMake builds exactly one. */
#ifndef LITTLE_VKHOST_PLATFORM_H
#define LITTLE_VKHOST_PLATFORM_H

#include <stddef.h>

#include "vkhost.h"

/* Opens the system Vulkan loader. Returns NULL on failure and writes the
 * reason to err. */
void *vkh_os_vulkan_open(char *err, size_t err_bytes);
void *vkh_os_vulkan_sym(void *lib, const char *name);
void vkh_os_vulkan_close(void *lib);

void vkh_os_setenv(const char *name, const char *value);

/* vkh_now_s and vkh_process_cpu_s, declared in vkhost.h, are defined by the
 * platform module. */

#endif
