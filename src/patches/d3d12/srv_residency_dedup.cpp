#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <cstring>

namespace ep::patches {

namespace {
// Wildcarded frame-slot offsets ([rbp-0x64/-0x60] on GOG vs [rbp-0x60/-0x58] on Steam)
constexpr std::string_view kPatTail =
    "0F BA EB 1F 41 89 1C 24 4C 8D 35 ?? ?? ?? ?? 45 33 E4 8B 45 ?? 48 8B 7D ?? 0F B6 4C 24 48";
constexpr std::string_view kPatEpilogue =
    "44 8B 45 ?? 41 BA C0 00 00 00 48 8B 5D ?? 0F B6 7C 24 48";

AtomicPatch8 g_patch{};
bool g_prepared = false;

bool prepare() {
  if (g_prepared) return g_patch.block_addr != 0;
  g_prepared = true;

  std::uintptr_t p = find_unique("D3D12SRVResidencyDedup", kPatTail);
  if (!p) return false;

  std::uint8_t rbp_cache_off = *reinterpret_cast<const std::uint8_t*>(p + 24); // [rbp+off] in `48 8B 7D xx`
  std::uintptr_t lea_at = p + 8; // 7-byte dead lea r14, [rip+...]
  std::uintptr_t target = find_unique_in(lea_at + 0xb0, 0x50, kPatEpilogue);
  if (!target || *reinterpret_cast<const std::uint8_t*>(target + 13) != rbp_cache_off) {
    log_msg("D3D12SRVResidencyDedup", "loop increment epilogue mismatch");
    return false;
  }

  std::int32_t rel = static_cast<std::int32_t>(target - (lea_at + 5));
  std::uint8_t rep[7] = {0xE9, 0, 0, 0, 0, 0x90, 0x90};
  std::memcpy(rep + 1, &rel, 4);
  if (!prepare_inline8(lea_at, rep, g_patch)) {
    log_msg("D3D12SRVResidencyDedup", "prepare_inline8 failed");
    return false;
  }
  return true;
}

int set_srv_residency_dedup(bool enable) {
  if (!prepare()) return 0;
  if (enable) return apply_patch8("D3D12SRVResidencyDedup", g_patch) ? 1 : 0;
  return restore_patch8("D3D12SRVResidencyDedup", g_patch) ? 0 : 1;
}

Patch g_srv_dedup_patch{
    PatchMeta{
        .key = "D3D12SRVResidencyDedup",
        .subsystem = "d3d12",
        .summary = "Skip duplicate UpdateResidency call in BuildSRVTable for state-tracked SRVs",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_srv_residency_dedup,
    nullptr,
    nullptr,
};

} // namespace

void register_srv_residency_dedup() { register_patch(&g_srv_dedup_patch); }

} // namespace ep::patches
