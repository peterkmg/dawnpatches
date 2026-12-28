// WorkerSpinShort: idle UE task workers poll for new work for 1 round (configurable) instead of 53
// before parking on their wake event, freeing CPU cores during idle micro-gaps.

#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <cstdint>

namespace ep::patches {

namespace {

constexpr const char* kTag = "WorkerSpinShort";

constexpr std::string_view kPat =
    "F3 90 0F 31 48 C1 E2 20 48 0B C2 49 2B C3 49 3B C2 72 ED 44 03 CF 41 83 F9 35 7C 9A";

int g_ready = 0;
std::uintptr_t g_site = 0;
AtomicPatch8 g_patch_rounds{};

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t p = find_unique(kTag, kPat);
  if (!p) return false;

  g_site = p + 25;
  int r = config_int("WorkerSpinShort", "Rounds", 1);
  if (r < 1) r = 1;
  if (r > 0x35) r = 0x35;
  std::uint8_t byte[1] = {static_cast<std::uint8_t>(r)};
  if (!prepare_inline8(g_site, byte, g_patch_rounds)) return false;

  g_ready = 1;
  log_msg(kTag, "ready site=%p rounds=%d (engine 53)", reinterpret_cast<void*>(g_site), r);
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) return apply_patch8(kTag, g_patch_rounds) ? 1 : 0;
  restore_patch8(kTag, g_patch_rounds);
  return 0;
}

Patch g_patch{
    PatchMeta{
        .key = "WorkerSpinShort",
        .subsystem = "Scheduling",
        .summary = "Reduce idle UE worker park-spin polling from 53 rounds to 1 round",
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

void register_worker_spin() { register_patch(&g_patch); }

} // namespace ep::patches
