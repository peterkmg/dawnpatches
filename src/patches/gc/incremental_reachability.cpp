#include "runtime/build_profile.hpp"
#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <algorithm>
#include <cstdint>

namespace ep::patches {

namespace {
// Wildcarded rel32 branch target in kPatAllow2 so both GOG 1.2.1 and Steam 1.2.1 match cleanly.
constexpr std::string_view kPatAllow1 =
    "40 84 ED 75 08 39 3D ?? ?? ?? ?? 75 4B 40 8A D7 E8";
// GOG inline cold split: cmp [GAllowIncReach], 0; je <skip>; xor bl, bl; jmp ...
constexpr std::string_view kPatAllow2Inline =
    "83 3D ?? ?? ?? ?? 00 0F 84 ?? ?? ?? ?? 32 DB E9";
// Steam cold split: cmp [GAllowIncReach], 0; jne <cold: xor bl, bl; jmp next_ip>
constexpr std::string_view kPatAllow2Cold =
    "83 3D ?? ?? ?? ?? 00 0F 85 ?? ?? ?? ?? 48 8D 8C 24";
constexpr std::string_view kPatLimit =
    "48 8B 00 F3 0F 10 05 ?? ?? ?? ?? 48 89 01 8B 05 ?? ?? ?? ?? 2B 05";
// PerformGarbageCollectionAndCleanupActors: TryCollectGarbage, success branch,
// CleanupActors callback, UWorld::StaticClass and ForEachObjectOfClass.
constexpr std::string_view kPatCleanup =
    "E8 ?? ?? ?? ?? 84 C0 74 ?? 48 8D 44 24 58 48 89 44 24 38 "
    "48 8D 05 ?? ?? ?? ?? 48 89 44 24 30 E8 ?? ?? ?? ?? "
    "83 64 24 20 00 48 8D 54 24 30 41 B9 10 00 00 00 41 B0 01 48 8B C8 E8 ?? ?? ?? ?? "
    "83 A3 C8 0E 00 00 00 C6 83 CC 0E 00 00 00";

AtomicPatch8 g_patch_cleanup{};
AtomicPatch8 g_patch1{};
AtomicPatch8 g_patch2{};
volatile LONG* g_allow = nullptr;
volatile float* g_limit = nullptr;
LONG g_orig_allow = 0;
float g_orig_limit = 0.0f;
bool g_prepared = false;

bool prepare() {
  if (g_prepared) return g_allow != nullptr;
  g_prepared = true;

  std::uintptr_t p1 = find_unique("GCIncrementalReachability", kPatAllow1);
  std::uintptr_t pl = find_unique("GCIncrementalReachability", kPatLimit);
  std::uintptr_t cleanup = find_unique("GCIncrementalReachability", kPatCleanup);
  if (!p1 || !pl || !cleanup) return false;

  const auto callback = rel32_target(cleanup + 0x16);
  const auto world_class = rel32_target(cleanup + 0x20);
  const auto each = rel32_target(cleanup + 0x3B);
  if (rel32_target(cleanup + 1) + 0xB4 != p1 ||
      !in_text(callback) || !in_text(callback + 7) || !match_bytes(callback, "48 8B 0A E9") ||
      !in_text(rel32_target(callback + 4)) || !in_text(world_class) ||
      !in_text(each) || !in_text(each + 0x32B) ||
      !match_bytes(each + 0x3F, "45 8A F0 44 89 4C 24 40") ||
      !match_bytes(each + 0x2E4, "8B 47 08 41 85 C6 75 4C") ||
      !match_bytes(each + 0x31F, "80 3D ?? ?? ?? ?? 00 0F 85")) {
    log_msg("GCIncrementalReachability", "unexpected world cleanup calls");
    return false;
  }

  std::uintptr_t a1 = rel32_target(p1 + 7);
  std::uintptr_t lim = rel32_target(pl + 7);
  if ((a1 & 3u) != 0 || (lim & 3u) != 0) {
    log_msg("GCIncrementalReachability", "global alignment check failed");
    return false;
  }

  float cur_lim = *reinterpret_cast<const float*>(lim);
  if (!(cur_lim > 0.0f && cur_lim <= 1.0f)) {
    log_msg("GCIncrementalReachability", "unexpected initial time limit");
    return false;
  }

  // Locate second GAllowIncrementalReachability branch (inline on GOG, PGO cold-split on Steam)
  std::uintptr_t p2 = 0;
  bool cold_variant = false;
  std::uintptr_t cand = 0;
  if (find_all(kPatAllow2Inline, &cand, 1) == 1 && rel32_target(cand + 2) + 1 == a1) {
    p2 = cand;
    cold_variant = false;
  } else {
    // Search within +0x400 of PAT_LIMIT for the Steam cold-split jne -> (xor bl, bl; jmp next)
    std::uintptr_t c2 = find_unique_in(pl, 0x400, kPatAllow2Cold);
    if (c2 && rel32_target(c2 + 2) + 1 == a1) {
      std::uintptr_t cold_target = rel32_target(c2 + 9);
      if (match_bytes(cold_target, "32 DB E9") && rel32_target(cold_target + 3) == c2 + 13) {
        p2 = c2;
        cold_variant = true;
      }
    }
  }
  if (!p2) {
    log_msg("GCIncrementalReachability", "second allow branch not found");
    return false;
  }

  // Patch only the opcode byte (75 -> EB) so the write stays within a single aligned 8-byte atomic block
  // even when the 2-byte `75 4B` instruction straddles a 16-byte boundary (as on Steam 1.2.1).
  constexpr std::uint8_t kRep1[1] = {0xEB};
  bool ok2 = false;
  if (!cold_variant) {
    constexpr std::uint8_t kNop6[6] = {0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
    ok2 = prepare_inline8(p2 + 7, kNop6, g_patch2);
  } else {
    // Replace `0F 85 <rel32>` (jne cold) with `90 E9 <rel32>` (nop; jmp cold)
    constexpr std::uint8_t kNopJmp[2] = {0x90, 0xE9};
    ok2 = prepare_inline8(p2 + 7, kNopJmp, g_patch2);
  }
  // A suspended mark leaves garbage worlds visible to the iterator's read barrier.
  // Add RF_MirroredGarbage to RF_ClassDefaultObject before it can retain them.
  constexpr std::uint8_t kExcludeGarbage[] = {0x40};
  if (!ok2 || !prepare_inline8(p1 + 11, kRep1, g_patch1) ||
      !prepare_inline8(cleanup + 0x33, kExcludeGarbage, g_patch_cleanup)) {
    log_msg("GCIncrementalReachability", "patch preparation failed");
    return false;
  }

  g_allow = reinterpret_cast<volatile LONG*>(a1);
  g_limit = reinterpret_cast<volatile float*>(lim);
  g_orig_allow = *g_allow;
  g_orig_limit = cur_lim;
  return true;
}

int set_gc_incremental_reachability(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    double ms = std::clamp(config_double("GCIncrementalReachability", "TimeLimitMs", 1.5), 0.5, 10.0);
    PatchTransaction tx;
    if (!tx.apply("GCIncrementalReachability", g_patch_cleanup)) return 0;
    *g_limit = static_cast<float>(ms * 0.001);
    InterlockedExchange(g_allow, 1);
    if (!tx.apply("GCIncrementalReachability", g_patch2) || !tx.apply("GCIncrementalReachability", g_patch1)) {
      InterlockedExchange(g_allow, g_orig_allow);
      *g_limit = g_orig_limit;
      return 0;
    }
    tx.commit();
    return 1;
  }
  bool ok1 = restore_patch8("GCIncrementalReachability", g_patch1);
  bool ok2 = restore_patch8("GCIncrementalReachability", g_patch2);
  InterlockedExchange(g_allow, g_orig_allow);
  *g_limit = g_orig_limit;
  if (!ok1 || !ok2) return 1;
  return restore_patch8("GCIncrementalReachability", g_patch_cleanup) ? 0 : 1;
}

Patch g_gc_inc_patch{
    PatchMeta{
        .key = "GCIncrementalReachability",
        .subsystem = "gc",
        .summary = "Time-slice GC reachability across frames via compiled TObjectPtr GC barriers",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_on = true,
    },
    set_gc_incremental_reachability,
    nullptr,
    nullptr,
};

} // namespace

void register_gc_incremental_reachability() { register_patch(&g_gc_inc_patch); }

} // namespace ep::patches
