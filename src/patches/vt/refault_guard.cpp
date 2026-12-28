// VTRefaultGuard: adaptive refault-guarded eviction for Virtual Texture physical page pools.
// Breaks the 60 < 256 feedback-period false-eviction ping-pong loop when a VT pool's visible
// working set slightly exceeds capacity, without slowing eviction of genuinely off-screen tiles.
// Placed in [Optional] (default off) because blocking a refaulting tile causes it to sample its
// resident coarser mip parent until a genuinely cold (>ProtectFrames) LRU slot is available.

#include "engine/vt_streaming.hpp"
#include "runtime/build_profile.hpp"
#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "VTRefaultGuard";

constexpr std::uint32_t kSets = 1024;
constexpr std::uint32_t kWays = 4;
constexpr std::uint32_t kDefaultProtect = 300;
constexpr std::uint32_t kDefaultWindow = 600;
constexpr std::uint32_t kMaxProtect = 1200;
constexpr std::uint32_t kMaxWindow = 3600;

constexpr std::string_view kPatSubmitAlloc =
    "83 7B 70 00 0F 86 ?? ?? ?? ?? 48 8B 83 80 00 00 00 48 8B 75 90 0F B7 08 "
    "48 8B 83 88 00 00 00 44 8B 06 8B 14 88 8B 4D 84 8B 45 AC C1 EA 04 39 4C 24 5C "
    "41 0F 42 C4 03 D0 41 3B D0 0F 83 ?? ?? ?? ?? 8B 45 80 4C";

struct GhostEntry {
  std::uint64_t pool;
  std::uint64_t key;
  std::uint32_t evict_frame;
  std::uint32_t pad;
};

struct RefaultStats {
  std::atomic<std::uint64_t> checks{0};
  std::atomic<std::uint64_t> locked_allow{0};
  std::atomic<std::uint64_t> empty_allow{0};
  std::atomic<std::uint64_t> stock_reject{0};
  std::atomic<std::uint64_t> refault_hits{0};
  std::atomic<std::uint64_t> refault_blocks{0};
  std::atomic<std::uint64_t> refault_allow_old{0};
  std::atomic<std::uint64_t> new_allocs{0};
  std::atomic<std::uint64_t> warm_evicts{0};
  std::atomic<std::uint64_t> cold_evicts{0};
  std::atomic<std::uint64_t> bad_bounds{0};
};

inline void st_inc(std::atomic<std::uint64_t>& c) { c.fetch_add(1, std::memory_order_relaxed); }

SRWLOCK g_lock = SRWLOCK_INIT;
GhostEntry g_ghost[kSets][kWays]{};
RefaultStats g_stats{};
std::atomic<bool> g_stats_on{false};
std::atomic<std::uint32_t> g_protect_frames{kDefaultProtect};
std::atomic<std::uint32_t> g_ghost_window{kDefaultWindow};

int g_ready = 0;
AtomicPatch8 g_patch_cmp{};

inline std::uint32_t set_index(std::uint64_t pool, std::uint64_t key) {
  std::uint64_t x = (pool * 0x9e3779b97f4a7c15ULL) ^ key;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return static_cast<std::uint32_t>(x & (kSets - 1));
}

void ghost_insert(std::uint64_t pool, std::uint64_t key, std::uint32_t frame, std::uint32_t window) {
  GhostEntry* ways = g_ghost[set_index(pool, key)];
  std::uint32_t pick = 0;
  std::uint32_t oldest_age = 0;
  for (std::uint32_t i = 0; i < kWays; ++i) {
    if (ways[i].pool == pool && ways[i].key == key) {
      ways[i].evict_frame = frame;
      return;
    }
    if (ways[i].pool == 0) {
      pick = i;
      oldest_age = UINT32_MAX;
      continue;
    }
    std::uint32_t age = frame - ways[i].evict_frame;
    if (age > window && oldest_age < UINT32_MAX) {
      pick = i;
      oldest_age = UINT32_MAX - 1;
      continue;
    }
    if (age >= oldest_age) {
      oldest_age = age;
      pick = i;
    }
  }
  ways[pick] = {pool, key, frame, 0};
}

GhostEntry* ghost_find(std::uint64_t pool, std::uint64_t key, std::uint32_t frame, std::uint32_t window) {
  GhostEntry* ways = g_ghost[set_index(pool, key)];
  for (std::uint32_t i = 0; i < kWays; ++i) {
    if (ways[i].pool == pool && ways[i].key == key) {
      if ((frame - ways[i].evict_frame) <= window) return &ways[i];
      ways[i].pool = 0;
      return nullptr;
    }
  }
  return nullptr;
}

void zero_stats() {
  g_stats.checks.store(0, std::memory_order_relaxed);
  g_stats.locked_allow.store(0, std::memory_order_relaxed);
  g_stats.empty_allow.store(0, std::memory_order_relaxed);
  g_stats.stock_reject.store(0, std::memory_order_relaxed);
  g_stats.refault_hits.store(0, std::memory_order_relaxed);
  g_stats.refault_blocks.store(0, std::memory_order_relaxed);
  g_stats.refault_allow_old.store(0, std::memory_order_relaxed);
  g_stats.new_allocs.store(0, std::memory_order_relaxed);
  g_stats.warm_evicts.store(0, std::memory_order_relaxed);
  g_stats.cold_evicts.store(0, std::memory_order_relaxed);
  g_stats.bad_bounds.store(0, std::memory_order_relaxed);
}

void reset_state() {
  AcquireSRWLockExclusive(&g_lock);
  std::memset(g_ghost, 0, sizeof(g_ghost));
  zero_stats();
  ReleaseSRWLockExclusive(&g_lock);
}

std::uint32_t vt_refault_eval(const ue::FVtPhysicalSpaceView* phys_space, std::uint32_t frame,
                              std::uint32_t page_frame, std::uint32_t stock_threshold, std::uint64_t req_key) {
  const bool rec = g_stats_on.load(std::memory_order_relaxed);
  if (rec) st_inc(g_stats.checks);

  if (stock_threshold == 0) {
    if (rec) st_inc(g_stats.locked_allow);
    return 0;
  }
  if (frame <= page_frame || (frame - page_frame) <= stock_threshold) {
    if (rec) st_inc(g_stats.stock_reject);
    return stock_threshold;
  }
  if (!phys_space || static_cast<std::uint32_t>(req_key) == 0) {
    if (rec) st_inc(g_stats.bad_bounds);
    return stock_threshold;
  }

  const std::uint16_t* heap = phys_space->free_heap;
  const std::uint64_t* pages = phys_space->pages_data;
  std::int32_t pages_num = phys_space->pages_num;
  if (!heap || !pages || pages_num <= 0 || static_cast<std::int32_t>(heap[0]) >= pages_num) {
    if (rec) st_inc(g_stats.bad_bounds);
    return stock_threshold;
  }

  std::uint64_t victim_key = pages[heap[0]];
  if (static_cast<std::uint32_t>(victim_key) == 0) {
    if (rec) st_inc(g_stats.empty_allow);
    return stock_threshold;
  }

  std::uint32_t protect = g_protect_frames.load(std::memory_order_relaxed);
  if (protect <= stock_threshold) {
    if (rec) st_inc(g_stats.new_allocs);
    return stock_threshold;
  }
  std::uint32_t window = g_ghost_window.load(std::memory_order_relaxed);
  std::uint32_t victim_age = frame - page_frame;
  auto pool_id = reinterpret_cast<std::uint64_t>(phys_space);

  AcquireSRWLockExclusive(&g_lock);
  GhostEntry* hit = ghost_find(pool_id, req_key, frame, window);
  if (hit) {
    if (rec) st_inc(g_stats.refault_hits);
    if (victim_age <= protect) {
      hit->evict_frame = frame;
      if (rec) st_inc(g_stats.refault_blocks);
      ReleaseSRWLockExclusive(&g_lock);
      std::uint32_t eff = protect;
      if (page_frame > UINT32_MAX - eff) eff = UINT32_MAX - page_frame;
      return eff;
    }
    hit->pool = 0;
    if (rec) st_inc(g_stats.refault_allow_old);
    ReleaseSRWLockExclusive(&g_lock);
    return stock_threshold;
  }

  if (rec) st_inc(g_stats.new_allocs);
  if (victim_age <= protect) {
    ghost_insert(pool_id, victim_key, frame, window);
    if (rec) st_inc(g_stats.warm_evicts);
  } else if (rec) {
    st_inc(g_stats.cold_evicts);
  }
  ReleaseSRWLockExclusive(&g_lock);
  return stock_threshold;
}

constexpr std::uint8_t kCaveStub[] = {
    0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53, 0x44, 0x8b, 0x55, 0x80, 0x41, 0x81,
    0xe2, 0xff, 0xff, 0xff, 0x00, 0x44, 0x89, 0xf1, 0x83, 0xe1, 0x0f, 0xc1, 0xe1, 0x18, 0x41, 0x09,
    0xca, 0x44, 0x89, 0xf9, 0x83, 0xe1, 0x0f, 0xc1, 0xe1, 0x1c, 0x41, 0x09, 0xca, 0x49, 0xc1, 0xe2,
    0x20, 0x8b, 0x8c, 0x24, 0x90, 0x00, 0x00, 0x00, 0x49, 0x09, 0xca, 0x48, 0x83, 0xec, 0x30, 0x4c,
    0x89, 0x54, 0x24, 0x20, 0x41, 0x89, 0xc1, 0x44, 0x87, 0xc2, 0x48, 0x89, 0xd9, 0x48, 0xb8, 0x88,
    0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0xff, 0xd0, 0x48, 0x83, 0xc4, 0x30, 0x41, 0x5b, 0x41,
    0x5a, 0x41, 0x59, 0x41, 0x58, 0x5a, 0x59, 0x01, 0xc2, 0x44, 0x39, 0xc2, 0xe9, 0x44, 0x33, 0x22,
    0x11, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
};

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t h = find_unique(kTag, kPatSubmitAlloc);
  if (!h) return false;

  std::uintptr_t jae_site = h + 0x3b;
  std::uintptr_t alloc_call = h + 0x6c;
  if (!match_bytes(jae_site, "0F 83") || !match_bytes(alloc_call, "E8")) {
    log_msg(kTag, "SubmitRequests jae/Alloc call layout mismatch");
    return false;
  }

  std::uintptr_t alloc_fn = rel32_target(alloc_call + 1);
  if (!in_text(alloc_fn) ||
      !match_bytes(alloc_fn, "48 89 5C 24 10 4C 89 4C 24 20 55 56 57 41 54") ||
      !match_bytes(alloc_fn + 0x29, "0F B7 28 48 8B 81 90 00 00 00 44 0F B7 C5")) {
    log_msg(kTag, "FTexturePagePool::Alloc prologue or Pages+0x90 mismatch");
    return false;
  }

  // Verify the 5-byte `add edx, eax; cmp edx, r8d` site at h + 0x36.
  std::uintptr_t jmp_site = h + 0x36;
  if (!match_bytes(jmp_site, "03 D0 41 3B D0")) {
    log_msg(kTag, "unexpected add/cmp bytes at %p", reinterpret_cast<void*>(jmp_site));
    return false;
  }

  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, jmp_site, sizeof(kCaveStub));
  if (!cave) return false;
  std::memcpy(cave, kCaveStub, sizeof(kCaveStub));

  auto fn_addr = reinterpret_cast<std::uintptr_t>(&vt_refault_eval);
  std::memcpy(cave + 0x4f, &fn_addr, 8);

  auto exit_next = reinterpret_cast<std::uintptr_t>(cave + 0x71);
  if (!fits_rel32(exit_next, jae_site)) return false;
  auto exit_rel = static_cast<std::int32_t>(static_cast<std::int64_t>(jae_site) - static_cast<std::int64_t>(exit_next));
  std::memcpy(cave + 0x6d, &exit_rel, 4);

  if (!NearCodeSlab::seal_rx(cave, sizeof(kCaveStub))) return false;
  if (!prepare_jmp5(jmp_site, cave, g_patch_cmp)) return false;

  g_ready = 1;
  log_msg(kTag, "ready site=%p alloc=%p", reinterpret_cast<void*>(jmp_site), reinterpret_cast<void*>(alloc_fn));
  return true;
}

void poll_config() {
  bool on = config_int("VTRefaultGuard", "Stats", 0) != 0;
  if (on != g_stats_on.load(std::memory_order_relaxed)) {
    if (on) {
      AcquireSRWLockExclusive(&g_lock);
      zero_stats();
      ReleaseSRWLockExclusive(&g_lock);
    }
    g_stats_on.store(on, std::memory_order_relaxed);
  }
  int protect = config_int("VTRefaultGuard", "ProtectFrames", static_cast<int>(kDefaultProtect));
  int window = config_int("VTRefaultGuard", "GhostWindow", static_cast<int>(kDefaultWindow));
  if (protect < 0) protect = 0;
  if (protect > static_cast<int>(kMaxProtect)) protect = static_cast<int>(kMaxProtect);
  if (window < 60) window = 60;
  if (window > static_cast<int>(kMaxWindow)) window = static_cast<int>(kMaxWindow);
  g_protect_frames.store(static_cast<std::uint32_t>(protect), std::memory_order_relaxed);
  g_ghost_window.store(static_cast<std::uint32_t>(window), std::memory_order_relaxed);
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  reset_state();
  if (enable) return apply_patch8(kTag, g_patch_cmp) ? 1 : 0;
  restore_patch8(kTag, g_patch_cmp);
  return 0;
}

void report_stats(FILE* f) {
  if (g_ready <= 0) return;
  std::fprintf(f, "[VTRefaultGuard]\nProtectFrames=%u\nGhostWindow=%u\n",
               g_protect_frames.load(std::memory_order_relaxed),
               g_ghost_window.load(std::memory_order_relaxed));
  if (!g_stats_on.load(std::memory_order_relaxed)) return;
  std::fprintf(f,
               "Checks=%llu\nLockedAllow=%llu\nEmptyAllow=%llu\nStockReject=%llu\n"
               "RefaultHits=%llu\nRefaultBlocks=%llu\nRefaultAllowOld=%llu\n"
               "NewAllocs=%llu\nWarmEvicts=%llu\nColdEvicts=%llu\nBadBounds=%llu\n",
               static_cast<unsigned long long>(g_stats.checks.load(std::memory_order_relaxed)),
               static_cast<unsigned long long>(g_stats.locked_allow.load(std::memory_order_relaxed)),
               static_cast<unsigned long long>(g_stats.empty_allow.load(std::memory_order_relaxed)),
               static_cast<unsigned long long>(g_stats.stock_reject.load(std::memory_order_relaxed)),
               static_cast<unsigned long long>(g_stats.refault_hits.load(std::memory_order_relaxed)),
               static_cast<unsigned long long>(g_stats.refault_blocks.load(std::memory_order_relaxed)),
               static_cast<unsigned long long>(g_stats.refault_allow_old.load(std::memory_order_relaxed)),
               static_cast<unsigned long long>(g_stats.new_allocs.load(std::memory_order_relaxed)),
               static_cast<unsigned long long>(g_stats.warm_evicts.load(std::memory_order_relaxed)),
               static_cast<unsigned long long>(g_stats.cold_evicts.load(std::memory_order_relaxed)),
               static_cast<unsigned long long>(g_stats.bad_bounds.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = "VTRefaultGuard",
        .subsystem = "VirtualTexture",
        .summary = "Adaptive refault-guarded VT page eviction to stop standing VT pool thrashing",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_enabled,
    poll_config,
    report_stats,
};

} // namespace

void register_vt_refault_guard() { register_patch(&g_patch); }

} // namespace ep::patches
