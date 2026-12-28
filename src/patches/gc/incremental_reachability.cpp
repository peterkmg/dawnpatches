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

AtomicPatch8 g_patch1{};
AtomicPatch8 g_patch2{};
volatile LONG* g_allow = nullptr;
volatile float* g_limit = nullptr;
LONG g_orig_allow = 0;
float g_orig_limit = 0.0f;
bool g_prepared = false;

bool prepare() {
  if (g_prepared) return g_patch1.block_addr != 0;
  g_prepared = true;

  std::uintptr_t p1 = find_unique("GCIncrementalReachability", kPatAllow1);
  std::uintptr_t pl = find_unique("GCIncrementalReachability", kPatLimit);
  if (!p1 || !pl) return false;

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
  if (!prepare_inline8(p1 + 11, kRep1, g_patch1) || !ok2) {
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
    *g_limit = static_cast<float>(ms * 0.001);
    InterlockedExchange(g_allow, 1);
    PatchTransaction tx;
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
  return (ok1 && ok2) ? 0 : 1;
}

Patch g_gc_inc_patch{
    PatchMeta{
        .key = "GCIncrementalReachability",
        .subsystem = "gc",
        .summary = "Time-slice GC reachability across frames via compiled TObjectPtr GC barriers",
        .section = IniSection::Optional,
        .fidelity = Fidelity::Tradeoff,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = false,
    },
    set_gc_incremental_reachability,
    nullptr,
    nullptr,
};

} // namespace

void register_gc_incremental_reachability() { register_patch(&g_gc_inc_patch); }

} // namespace ep::patches
