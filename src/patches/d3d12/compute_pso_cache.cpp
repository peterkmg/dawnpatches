#include "engine/d3d12_gc_gdf.hpp"
#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace ep::patches {

namespace {
// Wildcarded rel32 displacements so both GOG 1.2.1 and Steam 1.2.1 match uniquely.
constexpr std::string_view kPatHead =
    "48 8B C4 48 89 58 08 48 89 68 10 48 89 70 18 48 89 78 20 41 56 48 83 EC 20 "
    "45 33 F6 48 8B F1 44 39 35 ?? ?? ?? ?? 0F 84 E5 00 00 00 "
    "44 38 35 ?? ?? ?? ?? 0F 84 D8 00 00 00 48 85 C9 0F 84 CF 00 00 00 "
    "48 8B 3D ?? ?? ?? ?? 48 8D 6F 08 48 8B CD FF 15 ?? ?? ?? ?? "
    "48 8B C6 41 8D 5E 01 48 C1 E8 20 44 6B C0 17 8B 47 28 44 03 C6 3B 47 54 74 3C "
    "48 8B 57 60 48 8D 47 58 8B 4F 68 48 85 D2 48 0F 44 D0 2B CB 41 8B C0 48 23 C8 "
    "8B 04 8A 83 F8 FF 74 1A 48 8B 57 20 48 63 C8 48 C1 E1 05 48 39 34";

constexpr std::string_view kPatTail =
    "11 74 0E 8B 44 11 18 83 F8 FF 75 EA 49 8B CE EB 03 48 03 CA 48 8D 41 08 48 F7 D9 "
    "48 8B CD 48 1B D2 48 23 D0 0F 84 ?? ?? ?? ?? 33 C0 F0 44 0F B0 72 0C 40 8A F8 "
    "FF 15 ?? ?? ?? ?? 40 F6 C7 06 74 13 40 80 E7 04 BB 03 00 00 00 40 F6 DF 1B C0 "
    "23 D8 83 C3 02 8B C3 48 8B 5C 24 30 48 8B 6C 24 38 48 8B 74 24 40 48 8B 7C 24 48 "
    "48 83 C4 20 41 5E C3 33 C0 EB E1";

constexpr std::string_view kPatMiss = "FF 15 ?? ?? ?? ?? BB 03 00 00 00 E9 ?? ?? ?? ??";

constexpr std::uint32_t kPsoSets = 8192u;
constexpr std::uint64_t kPsoKeyMask = 0x0000FFFFFFFFFFFFULL;

struct alignas(16) PsoSlot {
  std::atomic<std::uint32_t> seq{0}; // even = stable, odd = writer active
  std::atomic<std::uint32_t> map_num{0};
  std::atomic<std::uint64_t> key_res{0}; // bits 0..47: shader ptr, bits 48..50: result (2, 3, 5)
};

struct PsoSet {
  PsoSlot ways[2];
};

PsoSet g_sets[kPsoSets]{};
AtomicPatch8 g_patch{};
bool g_prepared = false;

const volatile std::int32_t* g_precache_en = nullptr;
const volatile std::uint8_t* g_rhi_precache = nullptr;
const ue::FPrecacheComputePipelineCacheRaw* const volatile* g_compute_cache = nullptr;
std::uint32_t (*g_fallback_fn)(const void*) = nullptr;

std::atomic<const ue::FPrecacheComputePipelineCacheRaw*> g_latched_cache{nullptr};
std::atomic<bool> g_bad_state{false};

std::atomic<bool> g_cfg_validate{false};
std::atomic<bool> g_cfg_stats{false};
std::atomic<std::int64_t> g_st_calls{0};
std::atomic<std::int64_t> g_st_hits{0};
std::atomic<std::int64_t> g_st_misses{0};
std::atomic<std::int64_t> g_st_active{0};
std::atomic<std::int64_t> g_st_fallbacks{0};
std::atomic<std::int64_t> g_st_validated{0};
std::atomic<std::int64_t> g_st_mismatches{0};

inline void stat_inc(std::atomic<std::int64_t>& counter) {
  if (g_cfg_stats.load(std::memory_order_relaxed) || g_cfg_validate.load(std::memory_order_relaxed)) {
    counter.fetch_add(1, std::memory_order_relaxed);
  }
}

inline std::uint32_t hash_set(std::uint64_t key, std::uint32_t& evict_way) {
  std::uint64_t h = (key >> 4) * 11400714819323198485ULL;
  evict_way = static_cast<std::uint32_t>(h >> 48) & 1u;
  return static_cast<std::uint32_t>(h >> 51) & (kPsoSets - 1u);
}

void store_slot(PsoSet& set, std::uint32_t evict_way, std::uint64_t key, std::uint32_t res, std::uint32_t map_num) {
  int pick = -1;
  for (int w = 0; w < 2; ++w) {
    std::uint32_t s1 = set.ways[w].seq.load(std::memory_order_acquire);
    if ((s1 & 1u) == 0 && (set.ways[w].key_res.load(std::memory_order_relaxed) & kPsoKeyMask) == key) {
      pick = w;
      break;
    }
  }
  if (pick < 0) {
    for (int w = 0; w < 2; ++w) {
      std::uint64_t kr = set.ways[w].key_res.load(std::memory_order_relaxed);
      if (kr == 0 || (kr >> 48) == 3u) {
        pick = w;
        break;
      }
    }
    if (pick < 0) pick = static_cast<int>(evict_way);
  }

  PsoSlot& s = set.ways[pick];
  std::uint32_t s1 = s.seq.load(std::memory_order_relaxed);
  if (s1 & 1u) return;
  if (!s.seq.compare_exchange_strong(s1, s1 + 1u, std::memory_order_acquire, std::memory_order_relaxed)) {
    return;
  }
  s.map_num.store(map_num, std::memory_order_relaxed);
  s.key_res.store(key | (static_cast<std::uint64_t>(res) << 48), std::memory_order_relaxed);
  s.seq.store(s1 + 2u, std::memory_order_release);
}

extern "C" __attribute__((noinline)) std::uint32_t ep_check_compute_pso_cache(const void* shader) {
  stat_inc(g_st_calls);
  if (*g_precache_en == 0 || *g_rhi_precache == 0 || shader == nullptr) return 0u;
  if (g_bad_state.load(std::memory_order_relaxed)) {
    stat_inc(g_st_fallbacks);
    return g_fallback_fn(shader);
  }

  const auto* cache = *g_compute_cache;
  std::uint64_t key = reinterpret_cast<std::uintptr_t>(shader);
  if (!cache || (key & ~kPsoKeyMask) != 0) {
    stat_inc(g_st_fallbacks);
    return g_fallback_fn(shader);
  }

  const auto* latched = g_latched_cache.load(std::memory_order_acquire);
  if (!latched) {
    const ue::FPrecacheComputePipelineCacheRaw* expected = nullptr;
    if (g_latched_cache.compare_exchange_strong(expected, cache, std::memory_order_release, std::memory_order_acquire)) {
      latched = cache;
    } else {
      latched = expected;
    }
  }
  if (latched != cache) {
    stat_inc(g_st_fallbacks);
    return g_fallback_fn(shader);
  }

  // Volatile read of append-only cache header fields
  const auto* free_ptr = reinterpret_cast<const volatile std::uint32_t*>(&cache->num_free_indices);
  const auto* num_ptr = reinterpret_cast<const volatile std::uint32_t*>(&cache->elements_num);
  if (*free_ptr != 0) {
    stat_inc(g_st_fallbacks);
    return g_fallback_fn(shader);
  }

  std::uint32_t map_num = *num_ptr;
  std::uint32_t evict_way = 0;
  PsoSet& set = g_sets[hash_set(key, evict_way)];

  for (int w = 0; w < 2; ++w) {
    PsoSlot& s = set.ways[w];
    std::uint32_t s1 = s.seq.load(std::memory_order_acquire);
    if (s1 & 1u) continue;
    std::uint64_t kr = s.key_res.load(std::memory_order_relaxed);
    std::uint32_t mn = s.map_num.load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    if (s.seq.load(std::memory_order_relaxed) != s1) continue;
    if ((kr & kPsoKeyMask) != key) continue;
    std::uint32_t res = static_cast<std::uint32_t>(kr >> 48);
    if (res == 2u || res == 5u || (res == 3u && mn == map_num)) {
      stat_inc(g_st_hits);
      if (g_cfg_validate.load(std::memory_order_relaxed)) {
        std::uint32_t ref = g_fallback_fn(shader);
        g_st_validated.fetch_add(1, std::memory_order_relaxed);
        if (ref != res) {
          g_st_mismatches.fetch_add(1, std::memory_order_relaxed);
          if (!g_bad_state.exchange(true, std::memory_order_relaxed)) {
            log_msg("ComputePsoCacheFast", "validation mismatch shader=%p cached=%u native=%u: cache disabled",
                    shader, res, ref);
          }
          return ref;
        }
      }
      return res;
    }
  }

  stat_inc(g_st_misses);
  std::uint32_t mn_before = *num_ptr;
  std::uint32_t res = g_fallback_fn(shader);
  if (res == 1u) {
    stat_inc(g_st_active);
    return res;
  }
  if (res == 2u || res == 5u) {
    if (*free_ptr == 0) store_slot(set, evict_way, key, res, mn_before);
  } else if (res == 3u) {
    if (*num_ptr == mn_before && *free_ptr == 0) store_slot(set, evict_way, key, res, mn_before);
  }
  return res;
}

bool prepare() {
  if (g_prepared) return g_patch.block_addr != 0;
  g_prepared = true;

  std::uintptr_t p = find_unique("ComputePsoCacheFast", kPatHead);
  if (!p) return false;
  if (!match_bytes(p + 160, kPatTail)) {
    log_msg("ComputePsoCacheFast", "lookup tail mismatch: disabled");
    return false;
  }
  std::uintptr_t missed = rel32_target(p + 198);
  if (!match_bytes(missed, kPatMiss) || rel32_target(missed + 12) != p + 0xf4) {
    log_msg("ComputePsoCacheFast", "missed branch mismatch: disabled");
    return false;
  }

  std::uintptr_t site = p + 31; // single 7-byte `cmp [rip+g_precache_en], r14d`
  std::uintptr_t en = rel32_target(p + 34);
  std::uintptr_t rhi = rel32_target(p + 47);
  std::uintptr_t cc = rel32_target(p + 69);
  std::uintptr_t epilogue = p + 0xf6;
  std::uintptr_t resume = site + 7;

  std::uint8_t* cave = NearCodeSlab::reserve_rw("ComputePsoCacheFast", site, 0x60);
  if (!cave) return false;

  std::uint8_t* c_entry = cave;
  std::uint8_t* c_orig = cave + 0x20;

  std::uintptr_t entry_end = reinterpret_cast<std::uintptr_t>(c_entry) + 0x14;
  std::uintptr_t orig_en_next = reinterpret_cast<std::uintptr_t>(c_orig) + 0x26;
  std::uintptr_t orig_res_next = reinterpret_cast<std::uintptr_t>(c_orig) + 0x2b;
  if (!fits_rel32(entry_end, epilogue) || !fits_rel32(orig_en_next, en) || !fits_rel32(orig_res_next, resume)) {
    return false;
  }

  std::uint8_t entry_code[0x14] = {
      0x48, 0x89, 0xF1,                         // mov rcx, rsi
      0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0,       // mov rax, ep_check_compute_pso_cache
      0xFF, 0xD0,                               // call rax
      0xE9, 0, 0, 0, 0,                         // jmp epilogue
  };
  void* fn = reinterpret_cast<void*>(&ep_check_compute_pso_cache);
  std::int32_t d_epi = static_cast<std::int32_t>(static_cast<std::int64_t>(epilogue) - static_cast<std::int64_t>(entry_end));
  std::memcpy(entry_code + 5, &fn, 8);
  std::memcpy(entry_code + 0x10, &d_epi, 4);
  std::memcpy(c_entry, entry_code, sizeof(entry_code));

  std::memcpy(c_orig, reinterpret_cast<const void*>(p), 31);
  c_orig[31] = 0x44;
  c_orig[32] = 0x39;
  c_orig[33] = 0x35;
  std::int32_t d_en = static_cast<std::int32_t>(static_cast<std::int64_t>(en) - static_cast<std::int64_t>(orig_en_next));
  std::memcpy(c_orig + 34, &d_en, 4);
  c_orig[38] = 0xE9;
  std::int32_t d_res = static_cast<std::int32_t>(static_cast<std::int64_t>(resume) - static_cast<std::int64_t>(orig_res_next));
  std::memcpy(c_orig + 39, &d_res, 4);

  if (!NearCodeSlab::seal_rx(cave, 0x60)) return false;

  g_precache_en = reinterpret_cast<const volatile std::int32_t*>(en);
  g_rhi_precache = reinterpret_cast<const volatile std::uint8_t*>(rhi);
  g_compute_cache = reinterpret_cast<const ue::FPrecacheComputePipelineCacheRaw* const volatile*>(cc);
  g_fallback_fn = reinterpret_cast<std::uint32_t (*)(const void*)>(c_orig);

  if (!prepare_jmp5(site, c_entry, g_patch)) {
    log_msg("ComputePsoCacheFast", "patch site crosses qword boundary");
    return false;
  }
  return true;
}

void poll_pso() {
  g_cfg_validate.store(config_int("ComputePsoCacheFast", "ValidateHits", 0) != 0, std::memory_order_relaxed);
  g_cfg_stats.store(config_int("ComputePsoCacheFast", "Stats", 0) != 0, std::memory_order_relaxed);
}

void report_pso(FILE* f) {
  if (!g_cfg_stats.load(std::memory_order_relaxed) && !g_cfg_validate.load(std::memory_order_relaxed)) return;
  std::fprintf(f, "[ComputePsoCacheFast]\nCalls=%lld\nHits=%lld\nMisses=%lld\nActive=%lld\nFallbacks=%lld\nValidated=%lld\nMismatches=%lld\n",
               static_cast<long long>(g_st_calls.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_hits.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_misses.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_active.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_fallbacks.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_validated.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_mismatches.load(std::memory_order_relaxed)));
}

int set_compute_pso_cache(bool enable) {
  if (!prepare()) return 0;
  if (enable) return apply_patch8("ComputePsoCacheFast", g_patch) ? 1 : 0;
  return restore_patch8("ComputePsoCacheFast", g_patch) ? 0 : 1;
}

Patch g_pso_patch{
    PatchMeta{
        .key = "ComputePsoCacheFast",
        .subsystem = "d3d12",
        .summary = "Lock-free properly-hashed mirror cache for compute PSO precache lookups",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_compute_pso_cache,
    poll_pso,
    report_pso,
};

} // namespace

void register_compute_pso_cache() { register_patch(&g_pso_patch); }

} // namespace ep::patches
