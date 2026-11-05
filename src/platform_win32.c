#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <stdio.h>

#include "platform.h"

void *vkh_os_vulkan_open(char *err, size_t err_bytes)
{
    HMODULE lib = LoadLibraryA("vulkan-1.dll");
    if (!lib) snprintf(err, err_bytes, "vulkan-1.dll not found");
    return (void *)lib;
}

void *vkh_os_vulkan_sym(void *lib, const char *name)
{
    return (void *)GetProcAddress((HMODULE)lib, name);
}

void vkh_os_vulkan_close(void *lib) { FreeLibrary((HMODULE)lib); }

void vkh_os_setenv(const char *name, const char *value) { SetEnvironmentVariableA(name, value); }

double vkh_now_s(void)
{
    static LARGE_INTEGER freq;
    LARGE_INTEGER t;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart;
}

/* GetProcessTimes only moves once per scheduler tick (15.6 ms), too coarse for
 * per-submit costs. Process cycle time is exact. Cycles count at the invariant
 * TSC rate, which is calibrated once against the wall clock. */
static double tsc_per_s(void)
{
    static double rate;
    if (rate == 0.0) {
        ULONG64 c0, c1;
        HANDLE th = GetCurrentThread();
        QueryThreadCycleTime(th, &c0);
        double t0 = vkh_now_s();
        while (vkh_now_s() - t0 < 0.05) {
        }
        QueryThreadCycleTime(th, &c1);
        rate = (double)(c1 - c0) / (vkh_now_s() - t0);
    }
    return rate;
}

double vkh_process_cpu_s(void)
{
    ULONG64 cyc = 0;
    double rate = tsc_per_s();
    if (!QueryProcessCycleTime(GetCurrentProcess(), &cyc)) return 0.0;
    return (double)cyc / rate;
}
