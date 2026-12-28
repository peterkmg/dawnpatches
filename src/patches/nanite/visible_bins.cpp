// NaniteVisibleBins: topology-cached inverted Bin -> PersistentIndex Nanite visibility culling.
// Eliminates empty GPU ExecuteIndirect dispatches across main-view and VSM Nanite raster/shading bins
// while replacing the per-frame ~25,000-primitive pointer-chasing scan with a cached inverted CSR table
// plus last-hit shortcut and stack tested-invisible bitset.

#include "engine/nanite.hpp"
#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <emmintrin.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "NaniteVisibleBins";

constexpr std::string_view kPatBeginVis =
    "48 8b c4 55 41 56 41 57 48 81 ec 90 00 00 00 f6 81 a1 01 00 00 01 4d 8b f1 4d 8b f8 48 8b e9 "
    "0f 84 ?? ?? ?? ?? 41 83 79 08 00 0f 84 ?? ?? ?? ?? 83 3d ?? ?? ?? ?? 00 0f 84 ?? ?? ?? ??";
constexpr std::string_view kPatTaskBody =
    "40 53 48 83 ec 20 4c 8b 81 c0 00 00 00 48 8b d9 48 8b 91 b8 00 00 00 48 8b 89 b0 00 00 00 "
    "e8 ?? ?? ?? ?? 48 8b 8b a8 00 00 00 48 8b 93 b0 00 00 00 48 81 c1 28 01 00 00 e8";
constexpr std::string_view kPatIntersectSite =
    "4c 8d 34 c8 48 3b f5 74 24 90 4d 8d 46 18 49 8b d6 48 8b ce e8 ?? ?? ?? ?? 44 0f b6 e0 84 c0 75 4a 48 81 c6 00 02";
constexpr std::string_view kPatCustomDepthSite =
    "45 33 ed e8 ?? ?? ?? ?? 84 c0 74 34 80 7e 38 00 74 2e 45 84 e4 74 29 48 8b 06 4c 8d 84 24 d8 00 00 00 "
    "45 33 c9 48 8d 54 24 20 8b 88 58 01 00 00 89 8c 24 d8 00 00 00 48 8d 4d 38 e8";
constexpr std::string_view kPatShouldCdSite =
    "48 8b 4f 08 48 85 c9 74 0d e8 ?? ?? ?? ?? 84 c0 74 04 c6 43 40 01";
constexpr std::string_view kPatVsmPostInit =
    "4c 8b dc 55 49 8d ab 48 fe ff ff 48 81 ec b0 02 00 00 48 8b 05 ?? ?? ?? ?? 48 33 c4 "
    "48 89 85 70 01 00 00 48 8b 05 ?? ?? ?? ?? 48 89 4c 24 58 83 78 04 00 0f 84";
constexpr std::string_view kPatNaniteApply =
    "48 89 54 24 10 48 89 4c 24 08 53 55 56 57 41 54 41 55 41 56 41 57 48 81 ec e8 00 00 00 "
    "48 8b c1 48 89 4c 24 58 4c 8b f1 33 ed b9 50 00 00 00 89";
constexpr std::string_view kPatRemoveBins =
    "4c 8b dc 53 48 83 ec 40 48 8b 41 08 48 8b d9 f6 40 54 02 0f 84 e8 01 00 00 48 8b 81 48 01 00 00 "
    "49 89 6b 08 33 ed 49 89 73 10 49 89 7b 18 4d 89";
constexpr std::string_view kPatRefreshBins =
    "48 89 6c 24 20 41 56 48 83 ec 20 48 8b e9 48 8b 49 08 e8 ?? ?? ?? ?? 0f b6 95 71 01 00 00 "
    "44 0f b6 f0 c0 ea 05 80 e2 01 3a c2 0f 84 8a 00 00 00";

constexpr std::size_t kOffVisPrimRefs = 0x128;
constexpr std::size_t kOffVisCalledBegin = 0x1a1;
constexpr std::size_t kOffSsrSceneRenderer = 0x40;
constexpr std::size_t kOffSsrScene = 0x48;
constexpr std::size_t kOffSsrVisQuery = 0x60;
constexpr std::size_t kOffSrAllocator = 0x90;
constexpr std::size_t kStrideConvexVolume = 0x200;
constexpr std::size_t kOffVolumePlanesNum = 0xd0;
constexpr std::size_t kOffVolumePlanesMax = 0xd4;
constexpr std::size_t kOffVolumePermMax = 0x1f4;
constexpr std::size_t kStridePrimBounds = 0x48;
constexpr std::size_t kOffBoundsExtent = 0x18;

constexpr std::uint8_t kFlagCastDynamicShadow = 0x01;
constexpr std::uint8_t kFlagIsNaniteMesh = 0x08;
constexpr std::uint8_t kQFlagCullRaster = 0x02;
constexpr std::uint8_t kQFlagCullShading = 0x04;

using IntersectBoxFn = std::uint8_t (*)(const void* volume, const void* origin, const void* extent);
using SupportsCustomDepthFn = std::uint8_t (*)();
using ShouldRenderCustomDepthFn = std::uint8_t (*)(const void* proxy);
using AddCustomDepthFn = void (*)(void* tset, std::int32_t* out_id, const std::int32_t* val, void* already);
using BeginVisQueryFn = void* (*)(void* vis, void* alloc, void* scene, const void* view_list,
                                  const void* raster_p, const void* shading_p, const void* prereq_task);
using VsmPostInitFn = void (*)(void* self);
using NaniteApplyFn = void (*)(void* ctx, void* scene);
using NaniteRemoveBinsFn = void (*)(void* psi);
using NaniteRefreshBinsFn = void (*)(void* psi);

struct ConvexVolumeView {
  const void* data;
  std::int32_t num;
  std::int32_t pad;
};

struct NaniteBinCache {
  bool valid = false;
  std::int32_t epoch = 0;
  const ue::FSceneNaniteView* scene = nullptr;
  std::uint32_t rb_count = 0;
  std::uint32_t sb_count = 0;
  std::uint32_t num_reg = 0;

  std::uint32_t num_nanite = 0;
  std::uint32_t cap_nanite = 0;
  std::int32_t* prim_pid = nullptr;
  std::uint32_t* prim_rb_off = nullptr;
  std::uint32_t* prim_sb_off = nullptr;

  std::uint32_t num_prim_rbs = 0;
  std::uint32_t cap_prim_rbs = 0;
  std::uint16_t* prim_rbs = nullptr;

  std::uint32_t num_prim_sbs = 0;
  std::uint32_t cap_prim_sbs = 0;
  std::uint16_t* prim_sbs = nullptr;

  std::uint32_t num_cd = 0;
  std::uint32_t cap_cd = 0;
  std::uint32_t* cd_slots = nullptr;

  std::uint32_t cap_rb = 0;
  std::uint8_t* vsm_rb = nullptr;
  std::uint32_t* rb_off = nullptr;
  std::uint32_t* rb_last_hit = nullptr;
  std::uint32_t cap_rb_slots = 0;
  std::uint32_t* rb_slots = nullptr;

  std::uint32_t cap_sb = 0;
  std::uint32_t* sb_off = nullptr;
  std::uint32_t* sb_last_hit = nullptr;
  std::uint32_t cap_sb_slots = 0;
  std::uint32_t* sb_slots = nullptr;
};

SRWLOCK g_cache_lock = SRWLOCK_INIT;
NaniteBinCache g_cache{};
std::atomic<std::int32_t> g_nanite_epoch{1};

AtomicPatch8 g_patch_task{}, g_patch_begin{}, g_patch_vsm{};
AtomicPatch8 g_patch_apply{}, g_patch_remove{}, g_patch_refresh{};
int g_ready = 0;
std::atomic<std::int32_t> g_in_flight{0};

struct InFlightGuard {
  InFlightGuard() { g_in_flight.fetch_add(1, std::memory_order_acquire); }
  ~InFlightGuard() { g_in_flight.fetch_sub(1, std::memory_order_release); }
};

IntersectBoxFn g_fn_intersect_box = nullptr;
SupportsCustomDepthFn g_fn_supports_cd = nullptr;
ShouldRenderCustomDepthFn g_fn_should_cd = nullptr;
AddCustomDepthFn g_fn_add_cd = nullptr;
BeginVisQueryFn g_fn_begin_vis = nullptr;
VsmPostInitFn g_fn_orig_vsm = nullptr;
NaniteApplyFn g_fn_orig_apply = nullptr;
NaniteRemoveBinsFn g_fn_orig_remove = nullptr;
NaniteRefreshBinsFn g_fn_orig_refresh = nullptr;
bool g_inline_cd_ok = false;

std::atomic<bool> g_cfg_stats{false};
std::atomic<bool> g_cfg_vsm_filter{true};
std::atomic<bool> g_cfg_validate{false};

std::atomic<std::int64_t> g_st_main_calls{0}, g_st_main_rb_tot{0}, g_st_main_rb_vis{0}, g_st_main_sb_tot{0}, g_st_main_sb_vis{0};
std::atomic<std::int64_t> g_st_vsm_calls{0}, g_st_vsm_rb_tot{0}, g_st_vsm_rb_vis{0};
std::atomic<std::int64_t> g_st_prims{0}, g_st_nanite_prims{0}, g_st_box_tests{0}, g_st_fallbacks{0};
std::atomic<std::int64_t> g_st_cache_rebuilds{0}, g_st_cache_hits{0}, g_st_mismatches{0};

inline std::uint32_t translate_bin(std::uint16_t bin, std::uint32_t num_reg) {
  return (bin < num_reg) ? static_cast<std::uint32_t>(bin)
                         : (static_cast<std::uint32_t>(static_cast<std::uint16_t>(~bin)) + num_reg);
}

void mark_all_visible(std::uint8_t* rb_vis, std::uint32_t rb_count, std::uint8_t* sb_vis, std::uint32_t sb_count) {
  if (rb_vis && rb_count) std::memset(rb_vis, 1, rb_count);
  if (sb_vis && sb_count) std::memset(sb_vis, 1, sb_count);
  g_st_fallbacks.fetch_add(1, std::memory_order_relaxed);
}

void hook_nanite_apply(void* ctx, void* scene) {
  bool has_base_pass = ctx && *reinterpret_cast<const std::int32_t*>(static_cast<const std::uint8_t*>(ctx) + 0x08) > 0;
  g_fn_orig_apply(ctx, scene);
  if (has_base_pass) g_nanite_epoch.fetch_add(1, std::memory_order_acq_rel);
}

void hook_remove_bins(void* psi_ptr) {
  bool is_nanite = false;
  if (psi_ptr) {
    auto* psi = static_cast<const ue::FPrimitiveSceneInfoNanite*>(psi_ptr);
    is_nanite = psi->proxy && ((psi->proxy[0x54] & 0x02u) != 0);
  }
  g_fn_orig_remove(psi_ptr);
  if (is_nanite) g_nanite_epoch.fetch_add(1, std::memory_order_acq_rel);
}

void hook_refresh_bins(void* psi) {
  g_fn_orig_refresh(psi);
  g_nanite_epoch.fetch_add(1, std::memory_order_acq_rel);
}

bool ensure_buf(void** ptr, std::uint32_t* cap, std::uint32_t need, std::size_t elem_sz) {
  if (need <= *cap) return true;
  std::uint32_t ncap = *cap ? *cap : 64u;
  while (ncap < need) {
    if (ncap > 0x40000000u) return false;
    ncap <<= 1;
  }
  void* p = std::realloc(*ptr, static_cast<std::size_t>(ncap) * elem_sz);
  if (!p) return false;
  *ptr = p;
  *cap = ncap;
  return true;
}

bool rebuild_cache_locked(NaniteBinCache* c, const ue::FSceneNaniteView* scene,
                          void* const* prims, const std::uint8_t* flags, std::int32_t num_prims,
                          const std::int32_t* p2i, std::int32_t p2i_num,
                          std::uint32_t rb_count, std::uint32_t sb_count, std::uint32_t num_reg,
                          std::int32_t target_epoch) {
  c->valid = false;
  if (rb_count > 65535u || sb_count > 65535u) return false;

  if (!ensure_buf(reinterpret_cast<void**>(&c->vsm_rb), &c->cap_rb, rb_count + 1u, sizeof(std::uint8_t))) return false;
  auto* rb_off = static_cast<std::uint32_t*>(std::realloc(c->rb_off, static_cast<std::size_t>(rb_count + 1u) * sizeof(std::uint32_t)));
  auto* rb_last = static_cast<std::uint32_t*>(std::realloc(c->rb_last_hit, static_cast<std::size_t>(rb_count + 1u) * sizeof(std::uint32_t)));
  if (!rb_off || !rb_last) {
    if (rb_off) c->rb_off = rb_off;
    if (rb_last) c->rb_last_hit = rb_last;
    return false;
  }
  c->rb_off = rb_off;
  c->rb_last_hit = rb_last;

  if (!ensure_buf(reinterpret_cast<void**>(&c->sb_off), &c->cap_sb, sb_count + 1u, sizeof(std::uint32_t))) return false;
  auto* sb_last = static_cast<std::uint32_t*>(std::realloc(c->sb_last_hit, static_cast<std::size_t>(c->cap_sb) * sizeof(std::uint32_t)));
  if (!sb_last) return false;
  c->sb_last_hit = sb_last;

  std::memset(c->vsm_rb, 0, rb_count);
  std::memset(c->rb_off, 0, static_cast<std::size_t>(rb_count + 1u) * sizeof(std::uint32_t));
  std::memset(c->sb_off, 0, static_cast<std::size_t>(sb_count + 1u) * sizeof(std::uint32_t));
  std::memset(c->rb_last_hit, 0, static_cast<std::size_t>(rb_count + 1u) * sizeof(std::uint32_t));
  std::memset(c->sb_last_hit, 0, static_cast<std::size_t>(sb_count + 1u) * sizeof(std::uint32_t));

  std::uint32_t n_nanite = 0, n_prbs = 0, n_psbs = 0, n_cd = 0;

  const __m128i v_nanite = _mm_set1_epi8(static_cast<char>(kFlagIsNaniteMesh));
  std::int32_t i = 0;
  while (i < num_prims) {
    std::int32_t batch_idx[16];
    std::int32_t bn = 0;
    while (i + 16 <= num_prims && bn == 0) {
      __m128i vf = _mm_loadu_si128(reinterpret_cast<const __m128i*>(flags + i));
      int m = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(vf, v_nanite), v_nanite));
      if (m) {
        do {
          int bit = __builtin_ctz(static_cast<unsigned>(m));
          m &= m - 1;
          std::int32_t idx = i + bit;
          auto* psi = static_cast<const std::uint8_t*>(prims[idx]);
          if (psi) {
            _mm_prefetch(reinterpret_cast<const char*>(psi), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(psi + offsetof(ue::FPrimitiveSceneInfoNanite, rb_data)), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(psi + offsetof(ue::FPrimitiveSceneInfoNanite, scene)), _MM_HINT_T0);
            batch_idx[bn++] = idx;
          }
        } while (m);
      }
      i += 16;
    }
    if (bn == 0) {
      for (; i < num_prims && bn < 16; ++i) {
        if ((flags[i] & kFlagIsNaniteMesh) == 0) continue;
        auto* psi = static_cast<const std::uint8_t*>(prims[i]);
        if (psi) {
          _mm_prefetch(reinterpret_cast<const char*>(psi), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(psi + offsetof(ue::FPrimitiveSceneInfoNanite, rb_data)), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(psi + offsetof(ue::FPrimitiveSceneInfoNanite, scene)), _MM_HINT_T0);
          batch_idx[bn++] = i;
        }
      }
    }
    if (bn == 0) break;

    for (std::int32_t r = 0; r < bn; ++r) {
      std::int32_t idx = batch_idx[r];
      auto* psi = static_cast<const ue::FPrimitiveSceneInfoNanite*>(prims[idx]);
      if (!psi->proxy || psi->scene != scene) continue;
      std::int32_t pid = psi->persistent_index;
      if (pid < 0 || pid >= p2i_num || p2i[pid] != idx) return false;

      const std::uint8_t* rb_arr = psi->rb_data;
      std::int32_t rb_len = rb_arr ? psi->rb_num : 0;
      const std::uint8_t* sb_arr = psi->sb_data;
      std::int32_t sb_len = sb_arr ? psi->sb_num : 0;
      if (rb_len < 0) rb_len = 0;
      if (sb_len < 0) sb_len = 0;

      bool is_cd = g_inline_cd_ok ? ((psi->proxy[0x58] & 0x10u) != 0) : (g_fn_should_cd(psi->proxy) != 0);
      if (rb_len == 0 && sb_len == 0 && !is_cd) continue;

      if (n_nanite + 2u > c->cap_nanite) {
        std::uint32_t new_cap = c->cap_nanite ? c->cap_nanite * 2u : 1024u;
        while (new_cap < n_nanite + 2u) new_cap *= 2u;
        auto* npid = static_cast<std::int32_t*>(std::realloc(c->prim_pid, static_cast<std::size_t>(new_cap) * sizeof(std::int32_t)));
        auto* nrbo = static_cast<std::uint32_t*>(std::realloc(c->prim_rb_off, static_cast<std::size_t>(new_cap) * sizeof(std::uint32_t)));
        auto* nsbo = static_cast<std::uint32_t*>(std::realloc(c->prim_sb_off, static_cast<std::size_t>(new_cap) * sizeof(std::uint32_t)));
        if (!npid || !nrbo || !nsbo) {
          if (npid) c->prim_pid = npid;
          if (nrbo) c->prim_rb_off = nrbo;
          if (nsbo) c->prim_sb_off = nsbo;
          return false;
        }
        c->prim_pid = npid;
        c->prim_rb_off = nrbo;
        c->prim_sb_off = nsbo;
        c->cap_nanite = new_cap;
      }

      std::uint32_t slot = n_nanite++;
      c->prim_pid[slot] = pid;
      c->prim_rb_off[slot] = n_prbs;
      c->prim_sb_off[slot] = n_psbs;

      if (is_cd) {
        if (!ensure_buf(reinterpret_cast<void**>(&c->cd_slots), &c->cap_cd, n_cd + 1u, sizeof(std::uint32_t))) return false;
        c->cd_slots[n_cd++] = slot;
      }

      bool cast_shadow = (flags[idx] & kFlagCastDynamicShadow) != 0;
      if (rb_len > 0) {
        if (!ensure_buf(reinterpret_cast<void**>(&c->prim_rbs), &c->cap_prim_rbs,
                        n_prbs + static_cast<std::uint32_t>(rb_len), sizeof(std::uint16_t))) {
          return false;
        }
        std::uint32_t base_r = n_prbs;
        for (std::int32_t k = 0; k < rb_len; ++k) {
          std::uint16_t raw = *reinterpret_cast<const std::uint16_t*>(rb_arr + static_cast<std::size_t>(k) * 8u + 4u);
          if (raw == 0xffffu) continue;
          std::uint32_t b = translate_bin(raw, num_reg);
          if (b >= rb_count) continue;
          bool dup = false;
          for (std::uint32_t j = base_r; j < n_prbs; ++j) {
            if (c->prim_rbs[j] == static_cast<std::uint16_t>(b)) { dup = true; break; }
          }
          if (dup) continue;
          c->prim_rbs[n_prbs++] = static_cast<std::uint16_t>(b);
          c->rb_off[b + 1u]++;
          if (cast_shadow) c->vsm_rb[b] = 1;
        }
      }
      if (sb_len > 0) {
        if (!ensure_buf(reinterpret_cast<void**>(&c->prim_sbs), &c->cap_prim_sbs,
                        n_psbs + static_cast<std::uint32_t>(sb_len), sizeof(std::uint16_t))) {
          return false;
        }
        std::uint32_t base_s = n_psbs;
        for (std::int32_t k = 0; k < sb_len; ++k) {
          std::uint16_t b = *reinterpret_cast<const std::uint16_t*>(sb_arr + static_cast<std::size_t>(k) * 8u + 4u);
          if (b >= sb_count) continue;
          bool dup = false;
          for (std::uint32_t j = base_s; j < n_psbs; ++j) {
            if (c->prim_sbs[j] == b) { dup = true; break; }
          }
          if (dup) continue;
          c->prim_sbs[n_psbs++] = b;
          c->sb_off[b + 1u]++;
        }
      }
    }
  }

  if (n_nanite + 1u > c->cap_nanite) {
    std::uint32_t new_cap = c->cap_nanite ? c->cap_nanite * 2u : 1024u;
    auto* npid = static_cast<std::int32_t*>(std::realloc(c->prim_pid, static_cast<std::size_t>(new_cap) * sizeof(std::int32_t)));
    auto* nrbo = static_cast<std::uint32_t*>(std::realloc(c->prim_rb_off, static_cast<std::size_t>(new_cap) * sizeof(std::uint32_t)));
    auto* nsbo = static_cast<std::uint32_t*>(std::realloc(c->prim_sb_off, static_cast<std::size_t>(new_cap) * sizeof(std::uint32_t)));
    if (!npid || !nrbo || !nsbo) {
      if (npid) c->prim_pid = npid;
      if (nrbo) c->prim_rb_off = nrbo;
      if (nsbo) c->prim_sb_off = nsbo;
      return false;
    }
    c->prim_pid = npid;
    c->prim_rb_off = nrbo;
    c->prim_sb_off = nsbo;
    c->cap_nanite = new_cap;
  }
  c->prim_rb_off[n_nanite] = n_prbs;
  c->prim_sb_off[n_nanite] = n_psbs;

  for (std::uint32_t b = 1; b <= rb_count; ++b) c->rb_off[b] += c->rb_off[b - 1u];
  for (std::uint32_t b = 1; b <= sb_count; ++b) c->sb_off[b] += c->sb_off[b - 1u];

  if (!ensure_buf(reinterpret_cast<void**>(&c->rb_slots), &c->cap_rb_slots, c->rb_off[rb_count] + 1u, sizeof(std::uint32_t))) return false;
  if (!ensure_buf(reinterpret_cast<void**>(&c->sb_slots), &c->cap_sb_slots, c->sb_off[sb_count] + 1u, sizeof(std::uint32_t))) return false;

  std::memcpy(c->rb_last_hit, c->rb_off, static_cast<std::size_t>(rb_count) * sizeof(std::uint32_t));
  std::memcpy(c->sb_last_hit, c->sb_off, static_cast<std::size_t>(sb_count) * sizeof(std::uint32_t));

  for (std::uint32_t s = 0; s < n_nanite; ++s) {
    for (std::uint32_t j = c->prim_rb_off[s]; j < c->prim_rb_off[s + 1u]; ++j) {
      c->rb_slots[c->rb_last_hit[c->prim_rbs[j]]++] = s;
    }
    for (std::uint32_t j = c->prim_sb_off[s]; j < c->prim_sb_off[s + 1u]; ++j) {
      c->sb_slots[c->sb_last_hit[c->prim_sbs[j]]++] = s;
    }
  }
  std::memset(c->rb_last_hit, 0, static_cast<std::size_t>(rb_count) * sizeof(std::uint32_t));
  std::memset(c->sb_last_hit, 0, static_cast<std::size_t>(sb_count) * sizeof(std::uint32_t));

  c->num_nanite = n_nanite;
  c->num_prim_rbs = n_prbs;
  c->num_prim_sbs = n_psbs;
  c->num_cd = n_cd;
  c->scene = scene;
  c->rb_count = rb_count;
  c->sb_count = sb_count;
  c->num_reg = num_reg;
  c->epoch = target_epoch;
  c->valid = true;
  g_st_cache_rebuilds.fetch_add(1, std::memory_order_relaxed);
  return true;
}

inline bool test_slot_visible(const NaniteBinCache* c, std::uint32_t slot,
                              const std::int32_t* p2i, std::int32_t p2i_num,
                              void* const* const* bounds_chunks, std::int32_t num_bounds,
                              const std::uint8_t* views_data, std::int32_t views_num,
                              std::int32_t* out_prim_idx, std::int64_t* loc_box) {
  std::int32_t pid = c->prim_pid[slot];
  if (static_cast<std::uint32_t>(pid) >= static_cast<std::uint32_t>(p2i_num)) return false;
  std::int32_t prim_idx = p2i[pid];
  if (static_cast<std::uint32_t>(prim_idx) >= static_cast<std::uint32_t>(num_bounds)) return false;
  const auto* chunk = *reinterpret_cast<const std::uint8_t* const*>(bounds_chunks[prim_idx >> 10]);
  if (!chunk) return false;
  const std::uint8_t* bounds = chunk + static_cast<std::size_t>(prim_idx & 1023) * kStridePrimBounds;
  for (std::int32_t v = 0; v < views_num; ++v) {
    (*loc_box)++;
    if (g_fn_intersect_box(views_data + static_cast<std::size_t>(v) * kStrideConvexVolume,
                           bounds, bounds + kOffBoundsExtent)) {
      if (out_prim_idx) *out_prim_idx = prim_idx;
      return true;
    }
  }
  return false;
}

inline void mark_slot_bins(const NaniteBinCache* c, std::uint32_t slot,
                           std::uint8_t* rb_vis, bool cull_rb,
                           std::uint8_t* sb_vis, bool cull_sb) {
  if (cull_rb) {
    for (std::uint32_t j = c->prim_rb_off[slot]; j < c->prim_rb_off[slot + 1u]; ++j) {
      rb_vis[c->prim_rbs[j]] = 1;
    }
  }
  if (cull_sb) {
    for (std::uint32_t j = c->prim_sb_off[slot]; j < c->prim_sb_off[slot + 1u]; ++j) {
      sb_vis[c->prim_sbs[j]] = 1;
    }
  }
}

void perform_uncached_ref(const ue::FSceneNaniteView* scene,
                          void* const* prims, const std::uint8_t* flags, std::int32_t num_prims,
                          void* const* const* bounds_chunks, std::int32_t num_bounds,
                          const std::uint8_t* views_data, std::int32_t views_num,
                          bool is_vsm_shadow, bool cull_rb, bool cull_sb,
                          std::uint32_t rb_count, std::uint32_t sb_count, std::uint32_t num_reg,
                          std::uint8_t* rb_vis, std::uint8_t* sb_vis,
                          std::int32_t* cd_out, std::int32_t* cd_num_out, std::int32_t cd_cap) {
  std::int32_t cd_n = 0;
  if (is_vsm_shadow) {
    if (cull_sb && sb_count) std::memset(sb_vis, 1, sb_count);
    if (cull_rb && rb_count) {
      for (std::int32_t i = 0; i < num_prims; ++i) {
        if ((flags[i] & (kFlagIsNaniteMesh | kFlagCastDynamicShadow)) !=
            (kFlagIsNaniteMesh | kFlagCastDynamicShadow)) {
          continue;
        }
        auto* psi = static_cast<const ue::FPrimitiveSceneInfoNanite*>(prims[i]);
        if (!psi || !psi->proxy) continue;
        const std::uint8_t* rb_arr = psi->rb_data;
        std::int32_t rb_len = rb_arr ? psi->rb_num : 0;
        for (std::int32_t k = 0; k < rb_len; ++k) {
          std::uint16_t bin = *reinterpret_cast<const std::uint16_t*>(rb_arr + static_cast<std::size_t>(k) * 8u + 4u);
          if (bin == 0xffffu) continue;
          std::uint32_t idx = translate_bin(bin, num_reg);
          if (idx < rb_count) rb_vis[idx] = 1;
        }
      }
    }
    if (cd_num_out) *cd_num_out = 0;
    return;
  }

  const bool supports_cd = g_fn_supports_cd() != 0;
  for (std::int32_t i = 0; i < num_prims; ++i) {
    if ((flags[i] & kFlagIsNaniteMesh) == 0) continue;
    auto* psi = static_cast<const ue::FPrimitiveSceneInfoNanite*>(prims[i]);
    if (!psi || !psi->proxy || psi->scene != scene) continue;
    std::int32_t prim_idx = psi->packed_index;
    if (prim_idx < 0 || prim_idx >= num_bounds) continue;

    const std::uint8_t* rb_arr = cull_rb ? psi->rb_data : nullptr;
    std::int32_t rb_len = rb_arr ? psi->rb_num : 0;
    const std::uint8_t* sb_arr = cull_sb ? psi->sb_data : nullptr;
    std::int32_t sb_len = sb_arr ? psi->sb_num : 0;

    bool is_cd = false;
    if (supports_cd) is_cd = g_inline_cd_ok ? ((psi->proxy[0x58] & 0x10u) != 0) : (g_fn_should_cd(psi->proxy) != 0);
    bool need = is_cd;
    if (!need && rb_len > 0) {
      for (std::int32_t k = 0; k < rb_len; ++k) {
        std::uint16_t bin = *reinterpret_cast<const std::uint16_t*>(rb_arr + static_cast<std::size_t>(k) * 8u + 4u);
        if (bin == 0xffffu) continue;
        std::uint32_t idx = translate_bin(bin, num_reg);
        if (idx < rb_count && rb_vis[idx] == 0) { need = true; break; }
      }
    }
    if (!need && sb_len > 0) {
      for (std::int32_t k = 0; k < sb_len; ++k) {
        std::uint16_t bin = *reinterpret_cast<const std::uint16_t*>(sb_arr + static_cast<std::size_t>(k) * 8u + 4u);
        if (bin < sb_count && sb_vis[bin] == 0) { need = true; break; }
      }
    }
    if (!need) continue;

    const auto* chunk = *reinterpret_cast<const std::uint8_t* const*>(bounds_chunks[prim_idx >> 10]);
    if (!chunk) continue;
    const std::uint8_t* bounds = chunk + static_cast<std::size_t>(prim_idx & 1023) * kStridePrimBounds;
    bool visible = false;
    for (std::int32_t v = 0; v < views_num; ++v) {
      if (g_fn_intersect_box(views_data + static_cast<std::size_t>(v) * kStrideConvexVolume,
                             bounds, bounds + kOffBoundsExtent)) {
        visible = true;
        break;
      }
    }
    if (!visible) continue;

    for (std::int32_t k = 0; k < rb_len; ++k) {
      std::uint16_t bin = *reinterpret_cast<const std::uint16_t*>(rb_arr + static_cast<std::size_t>(k) * 8u + 4u);
      if (bin == 0xffffu) continue;
      std::uint32_t idx = translate_bin(bin, num_reg);
      if (idx < rb_count) rb_vis[idx] = 1;
    }
    for (std::int32_t k = 0; k < sb_len; ++k) {
      std::uint16_t bin = *reinterpret_cast<const std::uint16_t*>(sb_arr + static_cast<std::size_t>(k) * 8u + 4u);
      if (bin < sb_count) sb_vis[bin] = 1;
    }
    if (is_cd && cd_out && cd_n < cd_cap) cd_out[cd_n++] = prim_idx;
  }
  if (cd_num_out) *cd_num_out = cd_n;
}

int cmp_i32(const void* a, const void* b) {
  auto x = *static_cast<const std::int32_t*>(a);
  auto y = *static_cast<const std::int32_t*>(b);
  return (x > y) - (x < y);
}

void hook_perform_visibility(void* prim_refs, void* query_ptr) {
  InFlightGuard guard;
  auto* q = static_cast<ue::FNaniteVisibilityQueryView*>(query_ptr);
  if (!prim_refs || !q) return;

  std::uint8_t* rb_vis = q->rb_vis_data;
  std::int32_t rb_num = q->rb_vis_num;
  std::uint32_t rb_count = q->rb_count;
  std::uint8_t* sb_vis = q->sb_vis_data;
  std::int32_t sb_num = q->sb_vis_num;
  std::uint32_t sb_count = q->sb_count;
  std::uint32_t num_reg = q->num_regular_bins;
  std::uint8_t qflags = q->flags;
  const std::uint8_t* views_data = q->views_data;
  std::int32_t views_num = q->views_num;

  if (static_cast<std::uint32_t>(rb_num) < rb_count || static_cast<std::uint32_t>(sb_num) < sb_count ||
      (rb_count && !rb_vis) || (sb_count && !sb_vis) ||
      !views_data || views_num <= 0 || views_num > 64) {
    mark_all_visible(rb_vis, static_cast<std::uint32_t>(rb_num) < rb_count ? static_cast<std::uint32_t>(rb_num) : rb_count,
                     sb_vis, static_cast<std::uint32_t>(sb_num) < sb_count ? static_cast<std::uint32_t>(sb_num) : sb_count);
    return;
  }

  auto* vis = static_cast<std::uint8_t*>(prim_refs) - kOffVisPrimRefs;
  auto* scene = reinterpret_cast<const ue::FSceneNaniteView*>(vis - offsetof(ue::FSceneNaniteView, nanite_visibility));

  void* const* prims = scene->primitives_data;
  std::int32_t num_prims = scene->primitives_num;
  const std::uint8_t* flags = scene->flags_data;
  std::int32_t num_flags = scene->flags_num;
  void* const* const* bounds_chunks = scene->bounds_chunks;
  std::int32_t bounds_chunks_num = scene->bounds_chunks_num;
  std::int32_t num_bounds = scene->bounds_num;
  const std::int32_t* p2i = scene->p2i_data;
  std::int32_t p2i_num = scene->p2i_num;

  if (num_prims < 0 || num_prims > 0x200000 ||
      num_prims != num_flags || num_prims != num_bounds ||
      (num_prims > 0 && (!prims || !flags || !bounds_chunks || !p2i || p2i_num <= 0 ||
                         ((num_prims + 1023) >> 10) > bounds_chunks_num))) {
    mark_all_visible(rb_vis, rb_count, sb_vis, sb_count);
    return;
  }

  const bool cull_rb = (qflags & kQFlagCullRaster) != 0;
  const bool cull_sb = (qflags & kQFlagCullShading) != 0;
  const bool is_vsm_shadow =
      (views_num == 1 && *reinterpret_cast<const std::int32_t*>(views_data + kOffVolumePlanesNum) == 0);
  const bool do_stats = g_cfg_stats.load(std::memory_order_relaxed);
  const bool do_validate = g_cfg_validate.load(std::memory_order_relaxed);

  std::uint8_t* val_rb = nullptr;
  std::uint8_t* val_sb = nullptr;
  std::int32_t cached_cd[256]{}, ref_cd[256]{};
  std::int32_t cached_cd_n = 0, ref_cd_n = 0;
  if (do_validate) {
    if (rb_count) {
      val_rb = static_cast<std::uint8_t*>(std::malloc(rb_count));
      if (val_rb) std::memcpy(val_rb, rb_vis, rb_count);
    }
    if (sb_count) {
      val_sb = static_cast<std::uint8_t*>(std::malloc(sb_count));
      if (val_sb) std::memcpy(val_sb, sb_vis, sb_count);
    }
  }

  std::int32_t cur_epoch = g_nanite_epoch.load(std::memory_order_acquire);
  AcquireSRWLockShared(&g_cache_lock);
  bool cache_ok = g_cache.valid && g_cache.epoch == cur_epoch &&
                  g_cache.scene == scene && g_cache.rb_count == rb_count &&
                  g_cache.sb_count == sb_count && g_cache.num_reg == num_reg;
  if (!cache_ok) {
    ReleaseSRWLockShared(&g_cache_lock);
    AcquireSRWLockExclusive(&g_cache_lock);
    cur_epoch = g_nanite_epoch.load(std::memory_order_acquire);
    cache_ok = g_cache.valid && g_cache.epoch == cur_epoch &&
               g_cache.scene == scene && g_cache.rb_count == rb_count &&
               g_cache.sb_count == sb_count && g_cache.num_reg == num_reg;
    if (!cache_ok) {
      cache_ok = rebuild_cache_locked(&g_cache, scene, prims, flags, num_prims,
                                      p2i, p2i_num, rb_count, sb_count, num_reg, cur_epoch);
    }
    ReleaseSRWLockExclusive(&g_cache_lock);
    AcquireSRWLockShared(&g_cache_lock);
    cache_ok = g_cache.valid && g_cache.scene == scene &&
               g_cache.rb_count == rb_count && g_cache.sb_count == sb_count &&
               g_cache.num_reg == num_reg;
  }

  if (!cache_ok) {
    ReleaseSRWLockShared(&g_cache_lock);
    std::int32_t dummy_cd_n = 0;
    perform_uncached_ref(scene, prims, flags, num_prims, bounds_chunks, num_bounds,
                         views_data, views_num, is_vsm_shadow, cull_rb, cull_sb,
                         rb_count, sb_count, num_reg, rb_vis, sb_vis,
                         cached_cd, &dummy_cd_n, 256);
    if (!is_vsm_shadow && dummy_cd_n > 0) {
      for (std::int32_t k = 0; k < dummy_cd_n; ++k) {
        std::int32_t out_id = 0;
        g_fn_add_cd(q->custom_depth_set, &out_id, &cached_cd[k], nullptr);
      }
    }
    g_st_fallbacks.fetch_add(1, std::memory_order_relaxed);
    std::free(val_rb);
    std::free(val_sb);
    return;
  }

  g_st_cache_hits.fetch_add(1, std::memory_order_relaxed);
  std::int64_t loc_box = 0;
  std::uint32_t loc_nanite = g_cache.num_nanite;

  if (is_vsm_shadow) {
    if (cull_sb && sb_count) std::memset(sb_vis, 1, sb_count);
    if (cull_rb && rb_count) {
      const std::uint8_t* vsm = g_cache.vsm_rb;
      for (std::uint32_t b = 0; b < rb_count; ++b) {
        if (vsm[b]) rb_vis[b] = 1;
      }
    }
  } else {
    const bool supports_cd = g_fn_supports_cd() != 0;
    std::uint64_t stack_bits[1024];
    std::uint32_t n_words = (loc_nanite + 63u) >> 6;
    std::uint64_t* tested_out =
        (n_words <= 1024u) ? stack_bits : static_cast<std::uint64_t*>(std::calloc(n_words, sizeof(std::uint64_t)));
    if (tested_out == stack_bits && n_words > 0) std::memset(stack_bits, 0, static_cast<std::size_t>(n_words) * sizeof(std::uint64_t));

    if (supports_cd && g_cache.num_cd > 0) {
      for (std::uint32_t k = 0; k < g_cache.num_cd; ++k) {
        std::uint32_t slot = g_cache.cd_slots[k];
        std::int32_t prim_idx = -1;
        if (test_slot_visible(&g_cache, slot, p2i, p2i_num, bounds_chunks, num_bounds,
                              views_data, views_num, &prim_idx, &loc_box)) {
          mark_slot_bins(&g_cache, slot, rb_vis, cull_rb, sb_vis, cull_sb);
          std::int32_t out_id = 0;
          g_fn_add_cd(q->custom_depth_set, &out_id, &prim_idx, nullptr);
          if (do_validate && cached_cd_n < 256) cached_cd[cached_cd_n++] = prim_idx;
        } else if (tested_out) {
          tested_out[slot >> 6] |= (1ull << (slot & 63u));
        }
      }
    }

    if (cull_rb && rb_count > 0) {
      for (std::uint32_t b = 0; b < rb_count; ++b) {
        if (rb_vis[b]) continue;
        std::uint32_t off0 = g_cache.rb_off[b];
        std::uint32_t off1 = g_cache.rb_off[b + 1u];
        std::uint32_t len = off1 - off0;
        if (len == 0) continue;

        std::uint32_t last = __atomic_load_n(&g_cache.rb_last_hit[b], __ATOMIC_RELAXED);
        if (last >= len) last = 0;
        std::uint32_t hit_slot = g_cache.rb_slots[off0 + last];
        if (!tested_out || !(tested_out[hit_slot >> 6] & (1ull << (hit_slot & 63u)))) {
          if (test_slot_visible(&g_cache, hit_slot, p2i, p2i_num, bounds_chunks, num_bounds,
                                views_data, views_num, nullptr, &loc_box)) {
            mark_slot_bins(&g_cache, hit_slot, rb_vis, cull_rb, sb_vis, cull_sb);
            continue;
          }
          if (tested_out) tested_out[hit_slot >> 6] |= (1ull << (hit_slot & 63u));
        }

        for (std::uint32_t k = 0; k < len; ++k) {
          if (k == last) continue;
          std::uint32_t slot = g_cache.rb_slots[off0 + k];
          if (tested_out && (tested_out[slot >> 6] & (1ull << (slot & 63u)))) continue;
          if (test_slot_visible(&g_cache, slot, p2i, p2i_num, bounds_chunks, num_bounds,
                                views_data, views_num, nullptr, &loc_box)) {
            __atomic_store_n(&g_cache.rb_last_hit[b], k, __ATOMIC_RELAXED);
            mark_slot_bins(&g_cache, slot, rb_vis, cull_rb, sb_vis, cull_sb);
            break;
          }
          if (tested_out) tested_out[slot >> 6] |= (1ull << (slot & 63u));
        }
      }
    }

    if (cull_sb && sb_count > 0) {
      for (std::uint32_t b = 0; b < sb_count; ++b) {
        if (sb_vis[b]) continue;
        std::uint32_t off0 = g_cache.sb_off[b];
        std::uint32_t off1 = g_cache.sb_off[b + 1u];
        std::uint32_t len = off1 - off0;
        if (len == 0) continue;

        std::uint32_t last = __atomic_load_n(&g_cache.sb_last_hit[b], __ATOMIC_RELAXED);
        if (last >= len) last = 0;
        std::uint32_t hit_slot = g_cache.sb_slots[off0 + last];
        if (!tested_out || !(tested_out[hit_slot >> 6] & (1ull << (hit_slot & 63u)))) {
          if (test_slot_visible(&g_cache, hit_slot, p2i, p2i_num, bounds_chunks, num_bounds,
                                views_data, views_num, nullptr, &loc_box)) {
            mark_slot_bins(&g_cache, hit_slot, rb_vis, cull_rb, sb_vis, cull_sb);
            continue;
          }
          if (tested_out) tested_out[hit_slot >> 6] |= (1ull << (hit_slot & 63u));
        }

        for (std::uint32_t k = 0; k < len; ++k) {
          if (k == last) continue;
          std::uint32_t slot = g_cache.sb_slots[off0 + k];
          if (tested_out && (tested_out[slot >> 6] & (1ull << (slot & 63u)))) continue;
          if (test_slot_visible(&g_cache, slot, p2i, p2i_num, bounds_chunks, num_bounds,
                                views_data, views_num, nullptr, &loc_box)) {
            __atomic_store_n(&g_cache.sb_last_hit[b], k, __ATOMIC_RELAXED);
            mark_slot_bins(&g_cache, slot, rb_vis, cull_rb, sb_vis, cull_sb);
            break;
          }
          if (tested_out) tested_out[slot >> 6] |= (1ull << (slot & 63u));
        }
      }
    }

    if (tested_out && tested_out != stack_bits) std::free(tested_out);
  }

  ReleaseSRWLockShared(&g_cache_lock);

  if (do_validate && (!rb_count || val_rb) && (!sb_count || val_sb)) {
    perform_uncached_ref(scene, prims, flags, num_prims, bounds_chunks, num_bounds,
                         views_data, views_num, is_vsm_shadow, cull_rb, cull_sb,
                         rb_count, sb_count, num_reg, val_rb, val_sb,
                         ref_cd, &ref_cd_n, 256);
    bool rb_bad = rb_count && std::memcmp(rb_vis, val_rb, rb_count) != 0;
    bool sb_bad = sb_count && std::memcmp(sb_vis, val_sb, sb_count) != 0;
    bool cd_bad = false;
    if (!is_vsm_shadow) {
      if (cached_cd_n != ref_cd_n) {
        cd_bad = true;
      } else if (cached_cd_n > 0) {
        std::qsort(cached_cd, static_cast<std::size_t>(cached_cd_n), sizeof(std::int32_t), cmp_i32);
        std::qsort(ref_cd, static_cast<std::size_t>(ref_cd_n), sizeof(std::int32_t), cmp_i32);
        if (std::memcmp(cached_cd, ref_cd, static_cast<std::size_t>(cached_cd_n) * sizeof(std::int32_t)) != 0) {
          cd_bad = true;
        }
      }
    }
    if (rb_bad || sb_bad || cd_bad) {
      auto m = g_st_mismatches.fetch_add(1, std::memory_order_relaxed) + 1;
      if (m <= 16) {
        log_msg(kTag, "CACHE MISMATCH #%lld vsm=%d rb=%d sb=%d cd=%d",
                static_cast<long long>(m), is_vsm_shadow ? 1 : 0, rb_bad ? 1 : 0, sb_bad ? 1 : 0, cd_bad ? 1 : 0);
      }
      if (rb_bad) std::memcpy(rb_vis, val_rb, rb_count);
      if (sb_bad) std::memcpy(sb_vis, val_sb, sb_count);
    }
  }
  std::free(val_rb);
  std::free(val_sb);

  if (do_stats) {
    if (is_vsm_shadow) {
      std::int64_t vis_rb = 0;
      for (std::uint32_t b = 0; b < rb_count; ++b) vis_rb += (rb_vis[b] != 0);
      g_st_vsm_calls.fetch_add(1, std::memory_order_relaxed);
      g_st_vsm_rb_tot.fetch_add(rb_count, std::memory_order_relaxed);
      g_st_vsm_rb_vis.fetch_add(vis_rb, std::memory_order_relaxed);
    } else {
      std::int64_t vis_rb = 0, vis_sb = 0;
      for (std::uint32_t b = 0; b < rb_count; ++b) vis_rb += (rb_vis[b] != 0);
      for (std::uint32_t b = 0; b < sb_count; ++b) vis_sb += (sb_vis[b] != 0);
      g_st_main_calls.fetch_add(1, std::memory_order_relaxed);
      g_st_main_rb_tot.fetch_add(rb_count, std::memory_order_relaxed);
      g_st_main_rb_vis.fetch_add(vis_rb, std::memory_order_relaxed);
      g_st_main_sb_tot.fetch_add(sb_count, std::memory_order_relaxed);
      g_st_main_sb_vis.fetch_add(vis_sb, std::memory_order_relaxed);
      g_st_box_tests.fetch_add(loc_box, std::memory_order_relaxed);
    }
    g_st_prims.fetch_add(num_prims, std::memory_order_relaxed);
    g_st_nanite_prims.fetch_add(loc_nanite, std::memory_order_relaxed);
  }
}

void hook_vsm_post_init(void* self_ptr) {
  InFlightGuard guard;
  g_fn_orig_vsm(self_ptr);
  if (!g_cfg_vsm_filter.load(std::memory_order_relaxed) || !self_ptr) return;

  auto* self = static_cast<std::uint8_t*>(self_ptr);
  if (*reinterpret_cast<void* const*>(self + kOffSsrVisQuery) != nullptr) return;

  auto* scene = *reinterpret_cast<ue::FSceneNaniteView**>(self + kOffSsrScene);
  auto* sr = *reinterpret_cast<std::uint8_t**>(self + kOffSsrSceneRenderer);
  if (!scene || !sr) return;

  std::uint8_t* vis = scene->nanite_visibility;
  if ((vis[kOffVisCalledBegin] & 1u) == 0) return;

  alignas(16) std::uint8_t empty_vol[kStrideConvexVolume]{};
  *reinterpret_cast<std::uint32_t*>(empty_vol + kOffVolumePlanesMax) = 6;
  *reinterpret_cast<std::uint32_t*>(empty_vol + kOffVolumePermMax) = 8;

  ConvexVolumeView view_list{empty_vol, 1, 0};
  void* null_prereq = nullptr;
  void* q = g_fn_begin_vis(vis, sr + kOffSrAllocator, scene, &view_list,
                           scene->raster_pipelines, scene->shading_pipelines, &null_prereq);
  *reinterpret_cast<void**>(self + kOffSsrVisQuery) = q;
}

void emit_absjump(std::uint8_t* p, const void* to) {
  p[0] = 0xff;
  p[1] = 0x25;
  std::memset(p + 2, 0, 4);
  std::memcpy(p + 6, &to, 8);
}

bool make_detour(std::uintptr_t site, std::size_t steal_len, const void* hook_fn,
                 std::uint8_t* cave_slot, void** out_tramp, AtomicPatch8& out_patch) {
  if (steal_len < 5 || steal_len > 12) return false;
  emit_absjump(cave_slot, hook_fn);
  std::memcpy(cave_slot + 16, reinterpret_cast<const void*>(site), steal_len);
  emit_absjump(cave_slot + 16 + steal_len, reinterpret_cast<const void*>(site + steal_len));

  auto cave_addr = reinterpret_cast<std::uintptr_t>(cave_slot);
  if (!fits_rel32(site + 5, cave_addr)) return false;
  auto d32 = static_cast<std::int32_t>(static_cast<std::int64_t>(cave_addr) - static_cast<std::int64_t>(site + 5));
  std::uint8_t bytes[12]{};
  bytes[0] = 0xe9;
  std::memcpy(bytes + 1, &d32, 4);
  for (std::size_t k = 5; k < steal_len; ++k) bytes[k] = 0x90;

  *out_tramp = cave_slot + 16;
  return prepare_inline8(site, std::span<const std::uint8_t>(bytes, steal_len > 8 ? 8 : steal_len), out_patch);
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t a_begin = find_unique(kTag, kPatBeginVis);
  std::uintptr_t a_task = find_unique(kTag, kPatTaskBody);
  std::uintptr_t a_isect = find_unique(kTag, kPatIntersectSite);
  std::uintptr_t a_cd = find_unique(kTag, kPatCustomDepthSite);
  std::uintptr_t a_scd = find_unique(kTag, kPatShouldCdSite);
  std::uintptr_t a_vsm = find_unique(kTag, kPatVsmPostInit);
  std::uintptr_t a_apply = find_unique(kTag, kPatNaniteApply);
  std::uintptr_t a_rem = find_unique(kTag, kPatRemoveBins);
  std::uintptr_t a_ref = find_unique(kTag, kPatRefreshBins);
  if (!a_begin || !a_task || !a_isect || !a_cd || !a_scd || !a_vsm || !a_apply || !a_rem || !a_ref) return false;

  std::uintptr_t b_site = a_begin + 0x30;
  std::uintptr_t t_site = a_task + 0x38;
  if (!match_bytes(b_site, "83 3d ?? ?? ?? ?? 00 0f 84")) {
    log_msg(kTag, "unexpected BeginVisibilityQuery cmp/je bytes");
    return false;
  }

  std::uintptr_t perf_fn = rel32_target(t_site + 1);
  if (a_isect < perf_fn || a_isect - perf_fn > 0x300 || a_cd < perf_fn || a_cd - perf_fn > 0x500) {
    log_msg(kTag, "PerformNaniteVisibility inner anchors out of range");
    return false;
  }

  // Verify VSM PostInitDynamicShadowsSetup calls BeginVisibilityQuery (scan within +0x380..+0x3e0 for Steam resilience)
  bool vsm_call_ok = false;
  for (std::size_t off = 0x380; off <= 0x3e0; ++off) {
    if (*reinterpret_cast<const std::uint8_t*>(a_vsm + off) == 0xe8 && rel32_target(a_vsm + off + 1) == a_begin) {
      vsm_call_ok = true;
      break;
    }
  }
  if (!vsm_call_ok ||
      !match_bytes(a_isect + 20, "e8") || !match_bytes(a_cd + 3, "e8") ||
      !match_bytes(a_cd + 59, "e8") || !match_bytes(a_scd + 9, "e8")) {
    log_msg(kTag, "derived call site byte check failed");
    return false;
  }

  g_fn_begin_vis = reinterpret_cast<BeginVisQueryFn>(a_begin);
  g_fn_intersect_box = reinterpret_cast<IntersectBoxFn>(rel32_target(a_isect + 21));
  g_fn_supports_cd = reinterpret_cast<SupportsCustomDepthFn>(rel32_target(a_cd + 4));
  g_fn_add_cd = reinterpret_cast<AddCustomDepthFn>(rel32_target(a_cd + 60));
  g_fn_should_cd = reinterpret_cast<ShouldRenderCustomDepthFn>(rel32_target(a_scd + 10));

  if (!match_bytes(a_ref + 0x12, "e8") ||
      rel32_target(a_ref + 0x13) != reinterpret_cast<std::uintptr_t>(g_fn_should_cd)) {
    log_msg(kTag, "RefreshNaniteRasterBins cross-check failed");
    return false;
  }

  auto scd = reinterpret_cast<std::uintptr_t>(g_fn_should_cd);
  g_inline_cd_ok = match_bytes(scd, "40 53 48 83 ec 20 48 8b d9 e8 ?? ?? ?? ?? 32 d2 84 c0 74 08 f6 43 58 10") &&
                   rel32_target(scd + 10) == reinterpret_cast<std::uintptr_t>(g_fn_supports_cd);

  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, a_vsm, 512);
  if (!cave) return false;

  // Task call trampoline at cave+0x100 so rel32 from t_site always reaches our hook
  emit_absjump(cave + 0x100, reinterpret_cast<const void*>(&hook_perform_visibility));

  void *tr_vsm = nullptr, *tr_apply = nullptr, *tr_rem = nullptr, *tr_ref = nullptr;
  if (!make_detour(a_vsm, 11, reinterpret_cast<const void*>(&hook_vsm_post_init), cave + 0x00, &tr_vsm, g_patch_vsm) ||
      !make_detour(a_apply, 5, reinterpret_cast<const void*>(&hook_nanite_apply), cave + 0x40, &tr_apply, g_patch_apply) ||
      !make_detour(a_rem, 8, reinterpret_cast<const void*>(&hook_remove_bins), cave + 0x80, &tr_rem, g_patch_remove) ||
      !make_detour(a_ref, 5, reinterpret_cast<const void*>(&hook_refresh_bins), cave + 0xc0, &tr_ref, g_patch_refresh)) {
    log_msg(kTag, "detour build failed");
    return false;
  }
  if (!NearCodeSlab::seal_rx(cave, 512)) return false;

  if (!prepare_call_redirect(t_site + 1, cave + 0x100, g_patch_task)) {
    log_msg(kTag, "task call redirect failed");
    return false;
  }

  constexpr std::uint8_t kSkipZero[7] = {0xeb, 0x0b, 0x90, 0x90, 0x90, 0x90, 0x90};
  if (!prepare_inline8(b_site, kSkipZero, g_patch_begin)) {
    log_msg(kTag, "BeginVisibilityQuery skip patch failed");
    return false;
  }

  g_fn_orig_vsm = reinterpret_cast<VsmPostInitFn>(tr_vsm);
  g_fn_orig_apply = reinterpret_cast<NaniteApplyFn>(tr_apply);
  g_fn_orig_remove = reinterpret_cast<NaniteRemoveBinsFn>(tr_rem);
  g_fn_orig_refresh = reinterpret_cast<NaniteRefreshBinsFn>(tr_ref);

  g_ready = 1;
  log_msg(kTag, "ready begin=%p task=%p vsm=%p inline_cd=%d",
          reinterpret_cast<void*>(a_begin), reinterpret_cast<void*>(t_site),
          reinterpret_cast<void*>(a_vsm), g_inline_cd_ok ? 1 : 0);
  return true;
}

void poll_config() {
  g_cfg_stats.store(config_int("NaniteVisibleBins", "Stats", 0) != 0, std::memory_order_relaxed);
  g_cfg_vsm_filter.store(config_int("NaniteVisibleBins", "VsmFilter", 1) != 0, std::memory_order_relaxed);
  g_cfg_validate.store(config_int("NaniteVisibleBins", "ValidateCache", 0) != 0, std::memory_order_relaxed);
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    g_nanite_epoch.fetch_add(1, std::memory_order_acq_rel);
    PatchTransaction tx;
    if (!tx.apply(kTag, g_patch_apply) || !tx.apply(kTag, g_patch_remove) ||
        !tx.apply(kTag, g_patch_refresh) || !tx.apply(kTag, g_patch_task) ||
        !tx.apply(kTag, g_patch_begin) || !tx.apply(kTag, g_patch_vsm)) {
      return 0;
    }
    tx.commit();
    return 1;
  }
  if (!restore_patch8(kTag, g_patch_vsm) || !restore_patch8(kTag, g_patch_begin)) {
    return -1;
  }
  for (int i = 0; i < 50 && g_in_flight.load(std::memory_order_acquire) != 0; ++i) Sleep(1);
  if (g_in_flight.load(std::memory_order_acquire) != 0) {
    // Keep downstream hooks intact while visibility workers are still active; retry next poll.
    log_msg(kTag, "deferring hook teardown while %d worker(s) remain in flight",
            g_in_flight.load(std::memory_order_acquire));
    return -1;
  }
  bool ok = restore_patch8(kTag, g_patch_task);
  ok = restore_patch8(kTag, g_patch_refresh) && ok;
  ok = restore_patch8(kTag, g_patch_remove) && ok;
  ok = restore_patch8(kTag, g_patch_apply) && ok;
  g_nanite_epoch.fetch_add(1, std::memory_order_acq_rel);
  return ok ? 0 : 1;
}

void report_stats(FILE* f) {
  if (!g_cfg_stats.load(std::memory_order_relaxed)) return;
  std::fprintf(f,
               "[NaniteVisibleBins]\nMainCalls=%lld\nMainTotalRb=%lld\nMainVisRb=%lld\n"
               "MainTotalSb=%lld\nMainVisSb=%lld\nVsmCalls=%lld\nVsmTotalRb=%lld\nVsmVisRb=%lld\n"
               "Prims=%lld\nNanitePrims=%lld\nBoxTests=%lld\nFallbacks=%lld\n"
               "CacheRebuilds=%lld\nCacheHits=%lld\nMismatches=%lld\n",
               static_cast<long long>(g_st_main_calls.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_main_rb_tot.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_main_rb_vis.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_main_sb_tot.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_main_sb_vis.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_vsm_calls.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_vsm_rb_tot.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_vsm_rb_vis.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_prims.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_nanite_prims.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_box_tests.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_fallbacks.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_cache_rebuilds.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_cache_hits.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_mismatches.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = "NaniteVisibleBins",
        .subsystem = "Nanite",
        .summary = "Topology-cached Nanite raster/shading bin visibility culling for main view and VSM",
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

void register_nanite_visible_bins() { register_patch(&g_patch); }

} // namespace ep::patches
