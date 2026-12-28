#pragma once
#include <cstdint>

namespace ep {

enum class GpuVendor : std::uint8_t {
  Unknown = 0,
  Nvidia,
  Amd,
  Intel,
};

struct CpuFeatures {
  bool sse2 = false;
  bool sse41 = false;
  bool aes = false;
  bool avx = false;
  bool avx2 = false;
  bool fma = false;
  bool erms = false;
  bool cmpxchg16b = false;
};

struct PlatformInfo {
  bool is_wine = false;
  std::uint32_t logical_cores = 1;
  std::uint64_t total_ram_mib = 0;
  std::uint64_t avail_ram_mib = 0;
  CpuFeatures cpu{};
  GpuVendor gpu_vendor = GpuVendor::Unknown;
  char gpu_name[128]{};
  char wine_version[64]{};
};

void detect_platform();
const PlatformInfo& platform();

} // namespace ep
