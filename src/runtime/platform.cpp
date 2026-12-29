#include "runtime/platform.hpp"
#include <windows.h>
#include <cstring>

#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace ep {

namespace {
PlatformInfo g_platform{};
bool g_detected = false;

void query_cpuid(std::uint32_t leaf, std::uint32_t subleaf, std::uint32_t regs[4]) {
#if defined(_MSC_VER)
  int out[4]{};
  __cpuidex(out, static_cast<int>(leaf), static_cast<int>(subleaf));
  for (int i = 0; i < 4; ++i) regs[i] = static_cast<std::uint32_t>(out[i]);
#else
  __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
}

std::uint64_t query_xcr0() {
#if defined(_MSC_VER)
  return _xgetbv(0);
#else
  std::uint32_t lo = 0, hi = 0;
  __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  return (static_cast<std::uint64_t>(hi) << 32) | lo;
#endif
}

bool contains_ci(const char* haystack, const char* needle) {
  if (!haystack || !needle) return false;
  std::size_t nlen = std::strlen(needle);
  for (const char* p = haystack; *p; ++p) {
    std::size_t i = 0;
    while (i < nlen && p[i]) {
      char a = p[i];
      char b = needle[i];
      if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
      if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
      if (a != b) break;
      ++i;
    }
    if (i == nlen) return true;
  }
  return false;
}

void detect_gpu(PlatformInfo& info) {
  DISPLAY_DEVICEA dd{};
  dd.cb = sizeof(dd);
  for (DWORD idx = 0; EnumDisplayDevicesA(nullptr, idx, &dd, 0); ++idx) {
    bool primary = (dd.StateFlags & DISPLAY_DEVICE_PRIMARY_DEVICE) != 0;
    bool active = (dd.StateFlags & DISPLAY_DEVICE_ATTACHED_TO_DESKTOP) != 0;
    // A secondary adapter cannot identify an unknown primary display.
    if (!active || !primary) continue;

    GpuVendor vendor = GpuVendor::Unknown;
    if (contains_ci(dd.DeviceID, "VEN_10DE") || contains_ci(dd.DeviceString, "NVIDIA")) {
      vendor = GpuVendor::Nvidia;
    } else if (contains_ci(dd.DeviceID, "VEN_1002") || contains_ci(dd.DeviceString, "AMD") ||
               contains_ci(dd.DeviceString, "Radeon")) {
      vendor = GpuVendor::Amd;
    } else if (contains_ci(dd.DeviceID, "VEN_8086") || contains_ci(dd.DeviceString, "Intel")) {
      vendor = GpuVendor::Intel;
    }

    if (vendor != GpuVendor::Unknown) {
      info.gpu_vendor = vendor;
      std::strncpy(info.gpu_name, dd.DeviceString, sizeof(info.gpu_name) - 1);
      info.gpu_name[sizeof(info.gpu_name) - 1] = '\0';
    }
    break;
  }
}
} // namespace

void detect_platform() {
  if (g_detected) return;
  g_detected = true;

  // Wine detection
  if (HMODULE ntdll = GetModuleHandleA("ntdll.dll")) {
    using WineVerFn = const char* (CDECL*)();
    if (auto raw = reinterpret_cast<void*>(GetProcAddress(ntdll, "wine_get_version"))) {
      auto fn = reinterpret_cast<WineVerFn>(raw);
      g_platform.is_wine = true;
      const char* ver = fn();
      if (ver) {
        std::strncpy(g_platform.wine_version, ver, sizeof(g_platform.wine_version) - 1);
      }
    }
  }

  // CPU count & RAM
  SYSTEM_INFO si{};
  GetSystemInfo(&si);
  g_platform.logical_cores = si.dwNumberOfProcessors ? si.dwNumberOfProcessors : 1;

  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof(ms);
  if (GlobalMemoryStatusEx(&ms)) {
    g_platform.total_ram_mib = ms.ullTotalPhys / (1024ULL * 1024ULL);
    g_platform.avail_ram_mib = ms.ullAvailPhys / (1024ULL * 1024ULL);
  }

  // CPUID + OSXSAVE feature detection
  std::uint32_t regs[4]{};
  query_cpuid(0, 0, regs);
  std::uint32_t max_leaf = regs[0];
  if (max_leaf >= 1) {
    query_cpuid(1, 0, regs);
    g_platform.cpu.sse2 = (regs[3] & (1u << 26)) != 0;
    g_platform.cpu.cmpxchg16b = (regs[2] & (1u << 13)) != 0;
    g_platform.cpu.sse41 = (regs[2] & (1u << 19)) != 0;
    g_platform.cpu.aes = (regs[2] & (1u << 25)) != 0;
    bool osxsave = (regs[2] & (1u << 27)) != 0;
    bool avx_hw = (regs[2] & (1u << 28)) != 0;
    bool fma_hw = (regs[2] & (1u << 12)) != 0;
    bool os_avx = false;
    if (osxsave && avx_hw) {
      std::uint64_t xcr0 = query_xcr0();
      os_avx = (xcr0 & 0x6ULL) == 0x6ULL;
    }
    g_platform.cpu.avx = os_avx;
    g_platform.cpu.fma = os_avx && fma_hw;

    if (max_leaf >= 7) {
      query_cpuid(7, 0, regs);
      g_platform.cpu.avx2 = os_avx && ((regs[1] & (1u << 5)) != 0);
      g_platform.cpu.erms = (regs[1] & (1u << 9)) != 0;
    }
  }

  detect_gpu(g_platform);
}

const PlatformInfo& platform() { return g_platform; }

} // namespace ep
