// NanitePersistentCull: single-pass persistent-threads Nanite hierarchy and cluster culling.
// Replaces UE's 8-level sequential NodeCull_0..7 + ClusterCull barrier chain (~40 GPU compute
// barriers/frame) with UE's built-in single-pass PersistentNodeAndClusterCull kernel, with
// race-free persistent-buffer null gating for live toggling.

#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <atomic>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "NanitePersistentCull";

constexpr std::string_view kPatCreateRes =
    "48 8B 05 ?? ?? ?? ?? 0F 10 44 24 58 F2 0F 11 8D 38 01 00 00 0F 11 85 28 01 00 00 "
    "C7 85 30 01 00 00 19 01 01 00 44 39 68 04 74 49";

constexpr std::string_view kPatAddPass =
    "8B 48 64 48 8B 05 ?? ?? ?? ?? 89 8D AC 00 00 00 44 39 60 04 74 37 44 88 6C 24 40";

constexpr std::string_view kPatGroupCnt =
    "83 FF 02 0F 85 FF 01 00 00 8B 3D ?? ?? ?? ?? 4D 8B 76 08";

int g_ready = 0;
AtomicPatch8 g_patch_create{};
AtomicPatch8 g_patch_add{};
volatile std::uint32_t* g_rhi_groups = nullptr;
std::uint32_t g_orig_groups = 0;
std::atomic<std::uint32_t> g_want_groups{0};
std::atomic<bool> g_active{false};

bool write_rel32(std::uint8_t* at, std::uintptr_t next_ip, std::uintptr_t target) {
  if (!fits_rel32(next_ip, target)) return false;
  auto d = static_cast<std::int32_t>(static_cast<std::int64_t>(target) - static_cast<std::int64_t>(next_ip));
  std::memcpy(at, &d, 4);
  return true;
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t p_create = find_unique(kTag, kPatCreateRes);
  std::uintptr_t p_add = find_unique(kTag, kPatAddPass);
  std::uintptr_t p_grp = find_unique(kTag, kPatGroupCnt);
  if (!p_create || !p_add || !p_grp) return false;

  std::uintptr_t cvar_create = rel32_target(p_create + 3);
  std::uintptr_t cvar_add = rel32_target(p_add + 6);
  if (cvar_create != cvar_add) {
    log_msg(kTag, "CVar PTC data pointer mismatch (%p vs %p): disabled",
            reinterpret_cast<void*>(cvar_create), reinterpret_cast<void*>(cvar_add));
    return false;
  }

  std::uintptr_t je_target = p_create + 43 + 0x49;
  if (!match_bytes(je_target, "48 8B 0D ?? ?? ?? ?? 4C 89 2D")) {
    log_msg(kTag, "CreateCullResources persistent-buffer release pattern mismatch");
    return false;
  }
  std::uintptr_t pbuf_addr = rel32_target(je_target + 3);
  if (rel32_target(je_target + 10) != pbuf_addr) {
    log_msg(kTag, "CreateCullResources persistent-buffer store mismatch");
    return false;
  }

  std::uintptr_t grp_addr = rel32_target(p_grp + 11);
  if ((grp_addr & 3u) != 0) {
    log_msg(kTag, "GRHIPersistentThreadGroupCount unaligned");
    return false;
  }

  std::uintptr_t cmp_create = p_create + 37;
  std::uintptr_t cmp_add = p_add + 16;

  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, cmp_add, 64);
  if (!cave) return false;

  auto cva = reinterpret_cast<std::uintptr_t>(cave);
  std::uintptr_t cont_ptc = cmp_add + 6;
  std::uintptr_t cont_multi = cmp_add + 6 + 0x37;

  // cmp qword ptr [rip + pbuf_addr], 0 ; jne cont_ptc
  // cmp dword ptr [rax + 4], r12d      ; je  cont_multi ; jmp cont_ptc
  std::uint8_t* w = cave;
  *w++ = 0x48; *w++ = 0x83; *w++ = 0x3d;
  if (!write_rel32(w, cva + 8, pbuf_addr)) return false;
  w += 4;
  *w++ = 0x00;

  *w++ = 0x0f; *w++ = 0x85;
  if (!write_rel32(w, cva + 14, cont_ptc)) return false;
  w += 4;

  *w++ = 0x44; *w++ = 0x39; *w++ = 0x60; *w++ = 0x04;
  *w++ = 0x0f; *w++ = 0x84;
  if (!write_rel32(w, cva + 24, cont_multi)) return false;
  w += 4;

  *w++ = 0xe9;
  if (!write_rel32(w, cva + 29, cont_ptc)) return false;
  w += 4;

  if (!NearCodeSlab::seal_rx(cave, static_cast<std::size_t>(w - cave))) return false;

  // test rax, rax ; nop  (rax is non-null CVar data ptr -> ZF=0 -> je not taken)
  constexpr std::uint8_t kCreateBytes[4] = {0x48, 0x85, 0xc0, 0x90};
  if (!prepare_inline8(cmp_create, kCreateBytes, g_patch_create)) return false;

  if (!fits_rel32(cmp_add + 5, cva)) return false;
  auto d_entry = static_cast<std::int32_t>(static_cast<std::int64_t>(cva) - static_cast<std::int64_t>(cmp_add + 5));
  std::uint8_t add_bytes[6]{0xe9, 0, 0, 0, 0, 0x90};
  std::memcpy(add_bytes + 1, &d_entry, 4);
  if (!prepare_inline8(cmp_add, add_bytes, g_patch_add)) return false;

  g_rhi_groups = reinterpret_cast<volatile std::uint32_t*>(grp_addr);
  g_orig_groups = *g_rhi_groups;
  g_ready = 1;
  log_msg(kTag, "ready create=%p add=%p pbuf=%p groups=%p(%u)",
          reinterpret_cast<void*>(cmp_create), reinterpret_cast<void*>(cmp_add),
          reinterpret_cast<void*>(pbuf_addr), reinterpret_cast<void*>(grp_addr), g_orig_groups);
  return true;
}

void apply_groups() {
  if (!g_rhi_groups || !g_active.load(std::memory_order_relaxed)) return;
  std::uint32_t cur = *g_rhi_groups;
  if (g_orig_groups == 0 && cur > 0) g_orig_groups = cur;
  std::uint32_t want = g_want_groups.load(std::memory_order_relaxed);
  if (want >= 64 && want <= 4096) {
    if (cur != want) *g_rhi_groups = want;
  } else if (g_orig_groups > 0 && cur != g_orig_groups) {
    *g_rhi_groups = g_orig_groups;
  }
}

void poll_config() {
  int tg = config_int("NanitePersistentCull", "ThreadGroups", 0);
  g_want_groups.store((tg >= 64 && tg <= 4096) ? static_cast<std::uint32_t>(tg) : 0u, std::memory_order_relaxed);
  apply_groups();
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    g_active.store(true, std::memory_order_relaxed);
    apply_groups();
    PatchTransaction tx;
    if (!tx.apply(kTag, g_patch_add) || !tx.apply(kTag, g_patch_create)) {
      g_active.store(false, std::memory_order_relaxed);
      if (g_rhi_groups && g_orig_groups > 0) *g_rhi_groups = g_orig_groups;
      return 0;
    }
    tx.commit();
    return 1;
  }
  g_active.store(false, std::memory_order_relaxed);
  restore_patch8(kTag, g_patch_create);
  restore_patch8(kTag, g_patch_add);
  if (g_rhi_groups && g_orig_groups > 0) *g_rhi_groups = g_orig_groups;
  return 0;
}

void report_stats(FILE* f) {
  if (g_ready <= 0) return;
  std::fprintf(f, "[NanitePersistentCull]\nActive=%d\nThreadGroups=%u\nOrigGroups=%u\n",
               g_active.load(std::memory_order_relaxed) ? 1 : 0,
               g_rhi_groups ? *g_rhi_groups : 0u, g_orig_groups);
}

Patch g_patch{
    PatchMeta{
        .key = "NanitePersistentCull",
        .subsystem = "Nanite",
        .summary = "Single-pass persistent-threads Nanite hierarchy and cluster culling",
        .section = IniSection::Platform,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::NvidiaVerified,
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_enabled,
    poll_config,
    report_stats,
};

} // namespace

void register_nanite_persistent_cull() { register_patch(&g_patch); }

} // namespace ep::patches
