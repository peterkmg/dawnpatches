#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace ep {

enum class Fidelity : std::uint8_t {
  Lossless = 0,
  Tradeoff,
};

enum class PlatformScope : std::uint8_t {
  Universal = 0,
  WineOnly,
  WindowsOnly,
};

enum class GpuScope : std::uint8_t {
  Any = 0,
  NvidiaVerified,
};

enum class IniSection : std::uint8_t {
  General = 0,
  Optional,
  Platform,
  Diagnostics,
};

struct CpuReq {
  bool sse41 = false;
  bool aes = false;
  bool avx = false;
  bool avx2 = false;
  bool fma = false;
  bool erms = false;
  bool cmpxchg16b = false;
};

struct PatchMeta {
  const char* key = "";
  const char* subsystem = "";
  const char* summary = "";
  IniSection section = IniSection::General;
  Fidelity fidelity = Fidelity::Lossless;
  PlatformScope platform = PlatformScope::Universal;
  GpuScope gpu = GpuScope::Any;
  CpuReq cpu_req{};
  bool default_auto_on = true;
};

// Return values for set(bool enable):
//   1  = active
//   0  = inactive (disabled or incompatible)
//  -1  = deferred (engine state not initialized yet; retry on next poll)
struct Patch {
  PatchMeta meta;
  int (*set)(bool enable) = nullptr;
  void (*poll_config)() = nullptr;
  void (*report_stats)(FILE* out) = nullptr;
  bool active = false;
  bool draining = false;
  int last_asked = 0;  // 0 = never, 1 = off, 2 = on
};

const char* section_name(IniSection s);
bool register_patch(Patch* patch);
std::size_t patch_count();
Patch* patch_at(std::size_t idx);
Patch* find_patch(const char* key);

// Check OS / CPU / GPU eligibility independently of INI.
bool is_patch_eligible(const PatchMeta& meta, const char** reason_out = nullptr);

// Apply all configured patches according to EnginePatches.ini.
void apply_all_patches();

// Roll back all active patches (for tests / clean shutdown).
void disable_all_patches();

// Write machine-readable runtime status file (only when LiveReload or diagnostics active).
void write_state_file(std::uint32_t expected_hash);

} // namespace ep
