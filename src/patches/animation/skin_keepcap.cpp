// SkinKeepCapacity: keep pooled ReferenceToLocal TArray capacity across differing bone counts
// instead of reallocating every frame when capacity > new count.

#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <cstdint>

namespace ep::patches {

namespace {

constexpr const char* kTag = "SkinKeepCapacity";

constexpr std::string_view kPatGog =
    "3B C2 0F 84 85 00 00 00 85 D2 0F 88 ?? ?? ?? ?? 41 83 67 08 00 41 39 57 0C 74 08 49 8B CF E8";
constexpr std::string_view kPatSteam =
    "3B C2 0F 84 88 00 00 00 85 D2 0F 88 ?? ?? ?? ?? 41 83 66 08 00 41 39 56 0C 74 08 49 8B CE E8";
constexpr std::string_view kResizeHead =
    "48 89 5C 24 08 57 48 83 EC 30 48 63 DA 48 8B F9 85 D2 74 6A 48 8B 0D ?? ?? ?? ?? 4C 8B CB 49 C1 E1 06";

int g_ready = 0;
AtomicPatch8 g_patch_jge{};

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t p = 0;
  std::uintptr_t hits[2]{};
  if (find_all(kPatGog, hits, 2) == 1) {
    p = hits[0];
  } else if (find_all(kPatSteam, hits, 2) == 1) {
    p = hits[0];
  }
  if (!p) {
    log_msg(kTag, "site pattern not found uniquely");
    return false;
  }
  if (!match_bytes(rel32_target(p + 0x1f), kResizeHead)) {
    log_msg(kTag, "resize helper prologue mismatch");
    return false;
  }

  constexpr std::uint8_t kJge[1] = {0x7d};
  if (!prepare_inline8(p + 0x19, kJge, g_patch_jge)) return false;

  g_ready = 1;
  log_msg(kTag, "ready site=%p", reinterpret_cast<void*>(p + 0x19));
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) return apply_patch8(kTag, g_patch_jge) ? 1 : 0;
  restore_patch8(kTag, g_patch_jge);
  return 0;
}

Patch g_patch{
    PatchMeta{
        .key = "SkinKeepCapacity",
        .subsystem = "Animation",
        .summary = "Retain pooled ReferenceToLocal TArray capacity instead of shrinking and reallocating",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_enabled,
    nullptr,
    nullptr,
};

} // namespace

void register_skin_keepcap() { register_patch(&g_patch); }

} // namespace ep::patches
