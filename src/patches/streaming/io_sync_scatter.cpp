// IoStoreSyncScatter: run FFileIoStore::ScatterBlock synchronously on the dedicated IoDispatcher
// thread instead of fanning out 4 concurrent decompression jobs onto Background Workers.
// Eliminates worker runq saturation and L3 thrashing during traversal streaming bursts while
// executing UE's exact native synchronous ScatterBlock + FinalizeCompressedBlock path.

#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <cstdint>

namespace ep::patches {

namespace {

constexpr const char* kTag = "IoStoreSyncScatter";

constexpr std::string_view kPatSyncScatter =
    "44 39 35 ?? ?? ?? ?? 75 56 4C 39 73 10 75 19 48 8D 8B";

int g_ready = 0;
AtomicPatch8 g_patch_jne{};

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t p = find_unique(kTag, kPatSyncScatter);
  if (!p) return false;

  std::uintptr_t cvar_addr = rel32_target(p + 3);
  if ((cvar_addr & 3u) != 0) {
    log_msg(kTag, "cvar addr unaligned");
    return false;
  }

  std::uintptr_t jne_addr = p + 7;
  if (!match_bytes(jne_addr + 2 + 0x56, "45 33 C0 48 8B D3 49 8B CC E8")) {
    log_msg(kTag, "sync scatter target mismatch at %p", reinterpret_cast<void*>(jne_addr + 2 + 0x56));
    return false;
  }

  constexpr std::uint8_t kJmpShort[1] = {0xEB};
  if (!prepare_inline8(jne_addr, kJmpShort, g_patch_jne)) return false;

  g_ready = 1;
  log_msg(kTag, "ready jne=%p cvar=%p", reinterpret_cast<void*>(jne_addr), reinterpret_cast<void*>(cvar_addr));
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) return apply_patch8(kTag, g_patch_jne) ? 1 : 0;
  restore_patch8(kTag, g_patch_jne);
  return 0;
}

Patch g_patch{
    PatchMeta{
        .key = "IoStoreSyncScatter",
        .subsystem = "Streaming",
        .summary = "Run IoStore ScatterBlock synchronously on IoDispatcher thread to prevent worker/L3 contention",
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

void register_io_sync_scatter() { register_patch(&g_patch); }

} // namespace ep::patches
