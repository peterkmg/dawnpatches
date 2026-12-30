#include "engine/level_gc.hpp"
#include "runtime/build_profile.hpp"
#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <algorithm>
#include <cstdint>
#include <cstring>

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

constexpr auto kTag = "GCIncrementalReachability";
AtomicPatch8 g_retirement{};
const std::uint8_t* g_elimination = nullptr;
const ue::ObjectChunks* g_objects = nullptr;
ue::StreamingEngine** g_engine = nullptr;
void** g_package_class = nullptr;
ue::RetiredPackage* (*g_get_package)(void*) = nullptr;
ue::TArray<void*>* (*g_delegate)() = nullptr;
void (*g_broadcast)(void*, ue::RetiredPackage*) = nullptr;
void (*g_trash)(ue::RetiredPackage*) = nullptr;

// The original call is the inlined CleanupReferences' GetPackage. The stock
// cold path also rejoins here, having already retired names and cleared actors.
ue::RetiredPackage* retire_packages(void* level, const ue::TSparseArrayRaw* packages) {
  // This callback runs on the game thread. Count actual FName changes.
  static unsigned renamed = 0, skipped = 0;
  if (*g_elimination && *g_allow && packages->data && packages->num_allocated > 0 &&
      packages->num_allocated <= packages->max_allocated &&
      packages->alloc_flags.num_bits == packages->num_allocated &&
      packages->alloc_flags.max_bits >= packages->num_allocated &&
      (packages->num_allocated <= 128 || packages->alloc_flags.secondary_data)) {
    const auto* slots = static_cast<const ue::PackageSlot*>(packages->data);
    const auto* bits = packages->alloc_flags.words();
    for (int i = 0; i < packages->num_allocated; ++i) {
      if (!(bits[i / 32] & (1u << (i % 32)))) continue;
      auto* package = slots[i].package;
      const auto* item = package ? g_objects->lookup(package->object) : nullptr;
      if (!item || !*g_package_class || package->object.object_class != *g_package_class) {
        if (verbose_logging()) log_verbose(kTag, "invalid package slot %d skipped=%u", i, ++skipped);
        continue;
      }

      const auto internal = item->flags;
      const auto old_name = package->object.name;
      const bool verbose = verbose_logging();
      LARGE_INTEGER start{}, end{}, frequency{};
      int bindings = 0;
      if (ue::can_retire(*package, internal, *g_engine)) {
        if (verbose) QueryPerformanceCounter(&start);
        auto* delegate = g_delegate();
        bindings = delegate->num;
        g_broadcast(delegate, package);
        g_trash(package);
        if (verbose) QueryPerformanceCounter(&end);
      }
      if (verbose) {
        (old_name != package->object.name ? renamed : skipped)++;
        QueryPerformanceFrequency(&frequency);
        log_verbose(kTag, "package=%p index=%d name=%llx->%llx rf=%x internal=%x pkg=%x "
                    "bindings=%d renamed=%u skipped=%u us=%.3f",
                    static_cast<void*>(package), package->object.index, old_name, package->object.name,
                    package->object.flags, internal, package->package_flags, bindings, renamed, skipped,
                    (end.QuadPart - start.QuadPart) * 1e6 / frequency.QuadPart);
      }
    }
  }
  return g_get_package(level);
}

// FNV-1a over the full CL 276474 instruction ranges, including every displacement.
bool matches_code(std::uintptr_t address, std::size_t length, std::uint64_t expected) {
  if (!in_text(address) || !in_text(address + length - 1)) return false;
  std::uint64_t hash = 14695981039346656037ull;
  for (std::size_t i = 0; i < length; ++i)
    hash = (hash ^ reinterpret_cast<const std::uint8_t*>(address)[i]) * 1099511628211ull;
  return hash == expected;
}

bool prepare_retirement() {
  const auto& image = target_image();
  const bool gog = image.build == BuildId::Gog_1_2_1;
  if (!gog && image.build != BuildId::Steam_1_2_1) return false;
  const auto entry = image.base + (gog ? 0x17066f8 : 0x18162d4);
  const auto gate = entry + (gog ? 0x11a : 0x152);
  if (!matches_code(entry, gog ? 0x172 : 0x1aa, gog ? 0xdc12b60bd4be882eull : 0x1570596c350b2375ull) ||
      !match_bytes(gate - 12, "48 8D 55 90 48 8B C8 E8 ?? ?? ?? ?? 44 38 3D ?? ?? ?? ?? 0F 84 ?? ?? ?? ?? 48 8B CF E8"))
    return false;

  const auto cold = rel32_target(gate + 9);
  const auto callback = rel32_target(gate - 0x46);
  if (!matches_code(cold, 0x101, gog ? 0x5baeff4a11b4a594ull : 0x3e4516ef77853106ull) ||
      !in_text(callback) || !in_text(callback + 7) || !match_bytes(callback, "48 8B 12 E9")) return false;

  const auto mark = rel32_target(callback + 4);
  const auto getter = rel32_target(cold + 0xd1);
  const auto broadcast = rel32_target(cold + 0xdc);
  const auto trash = rel32_target(cold + 0xe4);
  const auto call = gate + 0x10;
  const auto original = rel32_target(call + 1);
  if (!matches_code(mark, 0xc4, gog ? 0x93ae544606b9bff9ull : 0x5becf89be0d37848ull) ||
      !matches_code(getter, 0x59, gog ? 0x4c2e2bd03d02993full : 0x5b2c8cc50154ba4bull) ||
      !matches_code(broadcast, 0x91, gog ? 0xc4c14bf005d7f4d3ull : 0x44f497054f4940edull) ||
      !matches_code(trash, 0x98, gog ? 0xf7fe25351b9b1e86ull : 0xd02473846ae1d543ull) ||
      !matches_code(original, 0x35, gog ? 0x1e1c36564f0192fcull : 0xba91fcc7deb8d0d0ull)) return false;

  const auto engine = rel32_target(entry + 0x4b);
  const auto elimination = rel32_target(gate + 3);
  const auto objects = rel32_target(mark + 0x9e);
  const auto static_class = rel32_target(trash + 0x28);
  if (!in_data(engine) || !in_data(elimination) || !in_data(objects) ||
      rel32_target(mark + 0x8a) != objects + offsetof(ue::ObjectChunks, count) ||
      !in_text(static_class) || !in_text(static_class + 0x14) ||
      !match_bytes(static_class, "48 83 EC 78 48 8B 05 ?? ?? ?? ?? 48 85 C0 74 05 48 83 C4 78 C3") ||
      !in_data(rel32_target(static_class + 7))) return false;

  g_engine = reinterpret_cast<decltype(g_engine)>(engine);
  g_elimination = reinterpret_cast<decltype(g_elimination)>(elimination);
  g_objects = reinterpret_cast<decltype(g_objects)>(objects);
  g_package_class = reinterpret_cast<void**>(rel32_target(static_class + 7));
  g_get_package = reinterpret_cast<decltype(g_get_package)>(original);
  g_delegate = reinterpret_cast<decltype(g_delegate)>(getter);
  g_broadcast = reinterpret_cast<decltype(g_broadcast)>(broadcast);
  g_trash = reinterpret_cast<decltype(g_trash)>(trash);

  // RCX is InLevel. Tail-jump with RDX = &Packages, reusing the call's
  // shadow space and return address. Preserve Steam's straddling low byte.
  constexpr std::uint8_t stub[] = {0x48, 0x8d, 0x55, 0xb0, 0x48, 0xb8,
                               0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xe0};
  const auto size = (original & 0xff) + sizeof(stub);
  auto* page = NearCodeSlab::reserve_rw(kTag, call, size);
  if (!page) return false;
  auto* cave = page + (original & 0xff);
  const auto target = &retire_packages;
  std::memcpy(cave, stub, sizeof(stub));
  std::memcpy(cave + 6, &target, sizeof(target));
  return NearCodeSlab::seal_rx(page, size) && prepare_call_redirect(call + 1, cave, g_retirement) &&
         g_retirement.width == 8;
}

bool prepare() {
  if (g_prepared) return g_allow != nullptr;
  g_prepared = true;

  std::uintptr_t p1 = find_unique(kTag, kPatAllow1);
  std::uintptr_t pl = find_unique(kTag, kPatLimit);
  std::uintptr_t cleanup = find_unique(kTag, kPatCleanup);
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
    log_msg(kTag, "unexpected world cleanup calls");
    return false;
  }

  std::uintptr_t a1 = rel32_target(p1 + 7);
  std::uintptr_t lim = rel32_target(pl + 7);
  if ((a1 & 3u) != 0 || (lim & 3u) != 0) {
    log_msg(kTag, "global alignment check failed");
    return false;
  }

  float cur_lim = *reinterpret_cast<const float*>(lim);
  if (!(cur_lim > 0.0f && cur_lim <= 1.0f)) {
    log_msg(kTag, "unexpected initial time limit");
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
    log_msg(kTag, "second allow branch not found");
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
  if (!ok2 || !prepare_retirement() || !prepare_inline8(p1 + 11, kRep1, g_patch1) ||
      !prepare_inline8(cleanup + 0x33, kExcludeGarbage, g_patch_cleanup)) {
    log_msg(kTag, "patch preparation failed");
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
    // Steam's opcode and low displacement byte lie outside the CAS block.
    if (!g_retirement.installed && target_image().build == BuildId::Steam_1_2_1 &&
        !match_bytes(g_retirement.block_addr - 2, "E8 E9")) {
      log_msg(kTag, "unexpected retirement call");
      return 0;
    }
    double ms = std::clamp(config_double(kTag, "TimeLimitMs", 1.5), 0.5, 10.0);
    PatchTransaction tx;
    if (!tx.apply(kTag, g_patch_cleanup) || !tx.apply(kTag, g_retirement)) return 0;
    *g_limit = static_cast<float>(ms * 0.001);
    InterlockedExchange(g_allow, 1);
    if (!tx.apply(kTag, g_patch2) || !tx.apply(kTag, g_patch1)) {
      InterlockedExchange(g_allow, g_orig_allow);
      *g_limit = g_orig_limit;
      return 0;
    }
    tx.commit();
    return 1;
  }
  bool ok1 = restore_patch8(kTag, g_patch1);
  bool ok2 = restore_patch8(kTag, g_patch2);
  InterlockedExchange(g_allow, g_orig_allow);
  *g_limit = g_orig_limit;
  if (!ok1 || !ok2) return 1;
  if (!restore_patch8(kTag, g_retirement)) return 1;
  return restore_patch8(kTag, g_patch_cleanup) ? 0 : 1;
}

Patch g_gc_inc_patch{
    PatchMeta{
        .key = kTag,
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
