#include "engine/d3d12_gc_gdf.hpp"
#include "runtime/build_profile.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ep::patches {

namespace {
constexpr std::string_view kPatCons =
    "4D 85 F6 0F 84 ?? ?? ?? ?? BA 18 00 00 00 49 8B CE E8 ?? ?? ?? ?? 48 8B F0 83 38 00 74 55 48 8B 03 48 63 4B 08";
constexpr std::string_view kPatLoop =
    "4C 8B 6C 24 50 41 BC 02 00 00 00 45 33 C0 49 8D 5D 30 49 8D BD 58 03 00 00";
constexpr std::string_view kPatGrow =
    "4C 63 7B 08 41 8D 47 01 89 43 08 3B 43 0C 76 0B 41 8B D7 48 8B CB E8 ?? ?? ?? ?? 48 8B 03 33 D2";
constexpr std::string_view kPatCallSd =
    "48 8D 55 88 48 89 75 90 49 8B CE E8 ?? ?? ?? ?? 48 8D 45 A8 48 89 75 98";
constexpr std::string_view kHeadPsr =
    "40 55 53 57 41 55 41 56 41 57 48 8D 6C 24 98 48 81 EC 68 01 00 00";
constexpr std::string_view kHeadGrow =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 57";
constexpr std::string_view kHeadLock =
    "48 83 EC 38 0F BC 41 10 4C 8B C1";

using IntArray = ue::TArray<std::int32_t>;
using GrowFn = void (*)(IntArray*, std::int32_t);
using PsrFn = void (*)(ue::FDistanceFieldSceneDataRaw*, void*, void*, float);

// Exact resident-mip snapshot: eliminates any hash/checksum collision possibility without clamping.
// Each asset entry encodes 0 for invalid, or (resident_mips + 1) in [1..255] for valid [0..254].
// Exceptional asset counts (> 65536) or out-of-range mip counts fail closed to stock behavior.
constexpr std::int32_t kMaxTrackedAssets = 65536;
struct MipSnapshot {
  std::int32_t asset_count = -1;
  std::uint8_t* mips = nullptr;
  std::int32_t cap = 0;

  bool reserve(std::int32_t n) {
    if (n <= cap) return true;
    auto* p = static_cast<std::uint8_t*>(std::realloc(mips, static_cast<std::size_t>(n)));
    if (!p) return false;
    mips = p;
    cap = n;
    return true;
  }

  void copy_from(const MipSnapshot& o) {
    if (o.asset_count < 0) {
      asset_count = -1;
      return;
    }
    if (!reserve(o.asset_count)) {
      asset_count = -1;
      return;
    }
    asset_count = o.asset_count;
    if (asset_count > 0) std::memcpy(mips, o.mips, static_cast<std::size_t>(asset_count));
  }

  bool equals(const MipSnapshot& o) const {
    return asset_count >= 0 && asset_count == o.asset_count &&
           (asset_count == 0 || std::memcmp(mips, o.mips, static_cast<std::size_t>(asset_count)) == 0);
  }
};

constexpr std::size_t kMaxLists = 8;
struct ListState {
  IntArray* list = nullptr;
  MipSnapshot last[6];
  bool deferred[6]{};
};

enum class Mode : std::int32_t { Off = 0, On = 1, Flush = 2 };

SRWLOCK g_lifecycle_lock = SRWLOCK_INIT;
GrowFn g_grow = nullptr;
PsrFn g_psr = nullptr;
ue::FDistanceFieldSceneDataRaw* volatile g_sd = nullptr;
std::atomic<std::uint32_t> g_psr_seq{0};
std::uint32_t g_seen_seq = 0;
bool g_fresh = false;
std::atomic<std::int32_t> g_mode{static_cast<std::int32_t>(Mode::Off)};

ListState g_states[kMaxLists]{};
MipSnapshot g_cur_snap{};
bool g_cur_snap_valid = false;
std::uint32_t g_copy[6]{};

std::atomic<std::int64_t> g_passed{0};
std::atomic<std::int64_t> g_deferred{0};
std::atomic<std::int64_t> g_injected{0};

AtomicPatch8 g_patch_cons{};
AtomicPatch8 g_patch_loop{};
AtomicPatch8 g_patch_call{};
bool g_prepared = false;

void capture_current_snapshot() {
  if (g_cur_snap_valid) return;
  const auto* s = g_sd;
  if (!s || !s->assets || s->asset_count < 0 || s->asset_count > kMaxTrackedAssets) {
    g_cur_snap.asset_count = -1;
    g_cur_snap_valid = true;
    return;
  }
  const std::int32_t n = s->asset_count;
  if (!g_cur_snap.reserve(n)) {
    g_cur_snap.asset_count = -1;
    g_cur_snap_valid = true;
    return;
  }
  const std::uint32_t* bits = s->valid_bits();
  for (std::int32_t i = 0; i < n; ++i) {
    if ((bits[i >> 5] >> (i & 31)) & 1u) {
      std::int32_t rm = s->assets[i].resident_mips;
      if (rm < 0 || rm > 254) {
        g_cur_snap.asset_count = -1;
        g_cur_snap_valid = true;
        return;
      }
      g_cur_snap.mips[i] = static_cast<std::uint8_t>(rm + 1);
    } else {
      g_cur_snap.mips[i] = 0u;
    }
  }
  g_cur_snap.asset_count = n;
  g_cur_snap_valid = true;
}

int slot_of(IntArray* list, bool create) {
  for (std::size_t i = 0; i < kMaxLists; ++i) {
    if (g_states[i].list == list) return static_cast<int>(i);
  }
  if (!create) return -1;
  for (std::size_t i = 0; i < kMaxLists; ++i) {
    if (!g_states[i].list) {
      g_states[i].list = list;
      for (int c = 0; c < 6; ++c) {
        g_states[i].last[c].asset_count = -1;
        g_states[i].deferred[c] = false;
      }
      return static_cast<int>(i);
    }
  }
  return -1;
}

void add_unique(IntArray* a, std::int32_t c) {
  for (std::int32_t i = 0; i < a->num; ++i) {
    if (a->data[i] == c) return;
  }
  std::int32_t n = a->num;
  a->num = n + 1;
  if (static_cast<std::uint32_t>(n + 1) > static_cast<std::uint32_t>(a->max)) {
    g_grow(a, n);
  }
  a->data[n] = c;
}

void hook_psr(ue::FDistanceFieldSceneDataRaw* s, void* a1, void* a2, float a3) {
  g_sd = s;
  g_psr_seq.fetch_add(1, std::memory_order_release);
  g_psr(s, a1, a2, a3);
}

extern "C" std::uint32_t* ep_gdf_filter(std::uint32_t* p, IntArray* list) {
  if (g_mode.load(std::memory_order_acquire) != static_cast<std::int32_t>(Mode::On) || !g_fresh) return p;
  int k = slot_of(list, true);
  if (k < 0) return p;

  std::memcpy(g_copy, p, sizeof(g_copy));
  for (int c = 0; c < 6; ++c) {
    if (!g_copy[c]) continue;
    capture_current_snapshot();
    if (g_cur_snap.asset_count >= 0 && g_cur_snap.equals(g_states[k].last[c])) {
      g_copy[c] = 0;
      g_states[k].deferred[c] = true;
      g_deferred.fetch_add(1, std::memory_order_relaxed);
    } else {
      g_states[k].last[c].copy_from(g_cur_snap);
      g_states[k].deferred[c] = false;
      g_passed.fetch_add(1, std::memory_order_relaxed);
    }
  }
  return g_copy;
}

extern "C" void ep_gdf_inject(std::byte* vs) {
  auto m = static_cast<Mode>(g_mode.load(std::memory_order_acquire));
  if (m == Mode::Off) return;

  std::uint32_t seq = g_psr_seq.load(std::memory_order_acquire);
  g_fresh = (seq != g_seen_seq) && (g_sd != nullptr);
  g_seen_seq = seq;
  g_cur_snap_valid = false;

  bool any = false;
  for (std::size_t k = 0; k < kMaxLists; ++k) {
    IntArray* l = g_states[k].list;
    auto* lb = reinterpret_cast<std::byte*>(l);
    if (!l || (lb != vs + 0x30 && lb != vs + 0x40)) {
      if (l) {
        for (int c = 0; c < 6; ++c) any = any || g_states[k].deferred[c];
      }
      continue;
    }
    bool need = false;
    for (int c = 0; c < 6; ++c) need = need || g_states[k].deferred[c];
    if (!need) continue;

    bool flush_all = (m == Mode::Flush) || !g_fresh;
    if (!flush_all) capture_current_snapshot();
    for (int c = 0; c < 6; ++c) {
      if (g_states[k].deferred[c] &&
          (flush_all || g_cur_snap.asset_count < 0 || !g_cur_snap.equals(g_states[k].last[c]))) {
        add_unique(l, c);
        if (flush_all) {
          g_states[k].last[c].asset_count = -1;
        } else {
          g_states[k].last[c].copy_from(g_cur_snap);
        }
        g_states[k].deferred[c] = false;
        g_injected.fetch_add(1, std::memory_order_relaxed);
      }
    }
    for (int c = 0; c < 6; ++c) any = any || g_states[k].deferred[c];
  }

  if (m == Mode::Flush && !any) {
    AcquireSRWLockExclusive(&g_lifecycle_lock);
    std::int32_t expected = static_cast<std::int32_t>(Mode::Flush);
    if (g_mode.compare_exchange_strong(expected, static_cast<std::int32_t>(Mode::Off), std::memory_order_acq_rel)) {
      restore_patch8("GdfPendingDefer", g_patch_cons);
      restore_patch8("GdfPendingDefer", g_patch_loop);
      restore_patch8("GdfPendingDefer", g_patch_call);
    }
    ReleaseSRWLockExclusive(&g_lifecycle_lock);
  }
}

std::uint8_t* emit_abs_call(std::uint8_t* q, const void* fn) {
  q[0] = 0x48;
  q[1] = 0xB8;
  std::memcpy(q + 2, &fn, 8);
  q[10] = 0xFF;
  q[11] = 0xD0;
  return q + 12;
}

std::uint8_t* emit_jmp(std::uint8_t* q, std::uintptr_t to) {
  std::int32_t r = static_cast<std::int32_t>(
      static_cast<std::int64_t>(to) - static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(q + 5)));
  q[0] = 0xE9;
  std::memcpy(q + 1, &r, 4);
  return q + 5;
}

bool prepare() {
  if (g_prepared) return g_patch_cons.block_addr != 0;
  g_prepared = true;

  std::uintptr_t c = find_unique("GdfPendingDefer", kPatCons);
  std::uintptr_t l = find_unique("GdfPendingDefer", kPatLoop);
  std::uintptr_t s = find_unique("GdfPendingDefer", kPatCallSd);
  if (!c || !l || !s) return false;

  std::uintptr_t g = c + 0x4f;
  if (!match_bytes(g, kPatGrow)) {
    log_msg("GdfPendingDefer", "AddUnique sequence mismatch");
    return false;
  }

  std::uintptr_t lock = rel32_target(c + 18);
  std::uintptr_t gr = rel32_target(g + 23);
  std::uintptr_t ps = rel32_target(s + 12);
  if (!match_bytes(lock, kHeadLock) || !match_bytes(gr, kHeadGrow) || !match_bytes(ps, kHeadPsr)) {
    log_msg("GdfPendingDefer", "callee prologues mismatch");
    return false;
  }
  if (c < l || c > l + 0x100) {
    log_msg("GdfPendingDefer", "ring loop head and consumer layout mismatch");
    return false;
  }

  std::uintptr_t site_a = c + 22; // mov rsi, rax ; cmp dword [rax], 0
  std::uintptr_t site_b = l + 5;  // mov r12d, 2
  std::uintptr_t call_disp = s + 12;

  std::uint8_t* cv = NearCodeSlab::reserve_rw("GdfPendingDefer", c, 0x140);
  if (!cv) return false;

  g_grow = reinterpret_cast<GrowFn>(gr);
  g_psr = reinterpret_cast<PsrFn>(ps);

  // Cave A: filter readback flags
  std::uint8_t* q = cv;
  constexpr std::uint8_t a1[] = {0x48, 0x8B, 0xC8, 0x48, 0x8B, 0xD3}; // mov rcx, rax; mov rdx, rbx
  std::memcpy(q, a1, sizeof(a1));
  q += sizeof(a1);
  q = emit_abs_call(q, reinterpret_cast<const void*>(&ep_gdf_filter));
  constexpr std::uint8_t a2[] = {0x48, 0x8B, 0xF0, 0x83, 0x38, 0x00}; // mov rsi, rax; cmp dword [rax], 0
  std::memcpy(q, a2, sizeof(a2));
  q += sizeof(a2);
  q = emit_jmp(q, c + 28);

  // Cave B: ring loop head inject
  std::uint8_t* cb = cv + 0x40;
  q = cb;
  constexpr std::uint8_t b1[] = {
      0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53,
      0x48, 0x81, 0xEC, 0x88, 0x00, 0x00, 0x00,
      0xF3, 0x0F, 0x7F, 0x44, 0x24, 0x20, 0xF3, 0x0F, 0x7F, 0x4C, 0x24, 0x30,
      0xF3, 0x0F, 0x7F, 0x54, 0x24, 0x40, 0xF3, 0x0F, 0x7F, 0x5C, 0x24, 0x50,
      0xF3, 0x0F, 0x7F, 0x64, 0x24, 0x60, 0xF3, 0x0F, 0x7F, 0x6C, 0x24, 0x70,
      0x49, 0x8B, 0xCD, // mov rcx, r13
  };
  std::memcpy(q, b1, sizeof(b1));
  q += sizeof(b1);
  q = emit_abs_call(q, reinterpret_cast<const void*>(&ep_gdf_inject));
  constexpr std::uint8_t b2[] = {
      0xF3, 0x0F, 0x6F, 0x44, 0x24, 0x20, 0xF3, 0x0F, 0x6F, 0x4C, 0x24, 0x30,
      0xF3, 0x0F, 0x6F, 0x54, 0x24, 0x40, 0xF3, 0x0F, 0x6F, 0x5C, 0x24, 0x50,
      0xF3, 0x0F, 0x6F, 0x64, 0x24, 0x60, 0xF3, 0x0F, 0x6F, 0x6C, 0x24, 0x70,
      0x48, 0x81, 0xC4, 0x88, 0x00, 0x00, 0x00,
      0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59, 0x58,
      0x41, 0xBC, 0x02, 0x00, 0x00, 0x00, // mov r12d, 2
  };
  std::memcpy(q, b2, sizeof(b2));
  q += sizeof(b2);
  q = emit_jmp(q, site_b + 6);

  // Relay C: ProcessStreamingRequestsFromGPU call redirect
  std::uint8_t* cs = cv + 0x100;
  const void* fn_psr = reinterpret_cast<const void*>(&hook_psr);
  cs[0] = 0xFF;
  cs[1] = 0x25;
  std::memset(cs + 2, 0, 4);
  std::memcpy(cs + 6, &fn_psr, 8);

  if (!NearCodeSlab::seal_rx(cv, 0x140)) return false;

  if (!prepare_jmp5(site_a, cv, g_patch_cons) ||
      !prepare_jmp5(site_b, cb, g_patch_loop) ||
      !prepare_call_redirect(call_disp, cs, g_patch_call)) {
    log_msg("GdfPendingDefer", "patch alignment check failed");
    return false;
  }
  return true;
}

int set_gdf_pending_defer(bool enable) {
  if (!prepare()) return 0;
  AcquireSRWLockExclusive(&g_lifecycle_lock);
  if (enable) {
    g_mode.store(static_cast<std::int32_t>(Mode::On), std::memory_order_release);
    PatchTransaction tx;
    if (!tx.apply("GdfPendingDefer", g_patch_call) ||
        !tx.apply("GdfPendingDefer", g_patch_loop) ||
        !tx.apply("GdfPendingDefer", g_patch_cons)) {
      g_mode.store(static_cast<std::int32_t>(Mode::Off), std::memory_order_release);
      ReleaseSRWLockExclusive(&g_lifecycle_lock);
      return 0;
    }
    tx.commit();
    ReleaseSRWLockExclusive(&g_lifecycle_lock);
    return 1;
  }

  // Offline mapped fixture has no running RenderThread: restore immediately for exact rollback check.
  if (target_image().is_mapped_fixture) {
    g_mode.store(static_cast<std::int32_t>(Mode::Off), std::memory_order_release);
    bool ok1 = restore_patch8("GdfPendingDefer", g_patch_cons);
    bool ok2 = restore_patch8("GdfPendingDefer", g_patch_loop);
    bool ok3 = restore_patch8("GdfPendingDefer", g_patch_call);
    ReleaseSRWLockExclusive(&g_lifecycle_lock);
    return (ok1 && ok2 && ok3) ? 0 : 1;
  }

  auto cur = static_cast<Mode>(g_mode.load(std::memory_order_acquire));
  if (cur == Mode::Off) {
    ReleaseSRWLockExclusive(&g_lifecycle_lock);
    return 0;
  }
  if (cur == Mode::On) {
    g_mode.store(static_cast<std::int32_t>(Mode::Flush), std::memory_order_release);
    log_msg("GdfPendingDefer", "draining deferred clipmaps (passed=%lld deferred=%lld injected=%lld)",
            static_cast<long long>(g_passed.load(std::memory_order_relaxed)),
            static_cast<long long>(g_deferred.load(std::memory_order_relaxed)),
            static_cast<long long>(g_injected.load(std::memory_order_relaxed)));
  }
  ReleaseSRWLockExclusive(&g_lifecycle_lock);
  return -1;
}

Patch g_gdf_patch{
    PatchMeta{
        .key = "GdfPendingDefer",
        .subsystem = "gdf",
        .summary = "Exact resident-mip snapshot comparison to skip redundant GDF pending-streaming clipmap recomposes",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_gdf_pending_defer,
    nullptr,
    nullptr,
};

} // namespace

void register_gdf_pending_defer() { register_patch(&g_gdf_patch); }

} // namespace ep::patches
