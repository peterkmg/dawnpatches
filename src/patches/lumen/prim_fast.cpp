// LumenPrimFast: O(1) dirty-tracked triangle-inequality safety-margin cache plus branchless SSE2
// miss scan for FLumenSurfaceCacheUpdatePrimitivesTask::AnyThreadTask.

#include "runtime/build_profile.hpp"
#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <emmintrin.h>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "LumenPrimFast";

constexpr std::string_view kPatLumenPrimTask =
    "4c 8b dc 57 41 54 41 56 48 81 ec e0 00 00 00 4c 63 71 6c 48 8b f9 48 8b 41 20 "
    "8b 51 70 41 03 d6 44 8b 40 08 41 3b d0 44 0f 4c c2 4d 63 e0 4d 3b f4 0f 8d";
constexpr std::string_view kPatLumenPrimGrow =
    "8d 43 01 89 47 08 3b 47 0c 76 0a 8b d3 48 8b cf e8 ?? ?? ?? ?? 48 8b 0f "
    "48 8b 84 24 00 01 00 00 48 89 04 d9 eb 2a 41 83 7c 2a 1c 00 7c 22 48 63 77 18 "
    "8d 46 01 89 47 18 3b 47 1c 76 0b 8b d6 48 8d 4f 10 e8";
constexpr std::string_view kPatUpdPrims =
    "4c 8b dc 45 88 43 18 49 89 53 10 49 89 4b 08 55 53 56 57 41 57 49 8d 6b b9 "
    "48 81 ec e0 00 00 00 44 8b 0d ?? ?? ?? ?? 41 bf 01 00 00 00 8b 81 b8";
constexpr std::string_view kPatUpdCbCall =
    "4c 8b 4f 08 4c 8d 87 98 00 00 00 49 8b d4 88 87 d8 0d 00 00 49 8b cd "
    "e8 ?? ?? ?? ?? 48 8b 05 ?? ?? ?? ?? 83";

constexpr int kNumSlots = 128;
constexpr int kMaxViews = 4;

using PrimTaskFn = void (*)(std::uint8_t* task);
using GrowArrFn = void (*)(void* arr, std::int32_t old_num);
using UpdPrimsFn = void (*)(void* scene, void* origins, std::uint8_t ortho, float detail,
                            float max_dist, void* vf, std::uint8_t add_translucent);
using UpdCbFn = void (*)(void* gb, void* temps, void* vf, void* scene);

struct MeshCardsAdd {
  std::int32_t idx;
  float dist_sq;
};

struct PrimMarginSlot {
  SRWLOCK lock;
  std::atomic<bool> valid;
  std::uintptr_t pg_arr;
  std::uintptr_t pg_data;
  std::int32_t pg_num;
  std::int32_t pg_bits;
  std::int32_t start;
  std::int32_t count;
  std::uint32_t mxcsr;
  std::int32_t nv;
  std::uint8_t scalars[28];
  double origins[kMaxViews][3];
  double safe_radius;
};

PrimMarginSlot g_slots[kNumSlots]{};
AtomicPatch8 g_patch_task{}, g_patch_up{}, g_patch_cb{};

PrimTaskFn g_orig_prim_task = nullptr;
GrowArrFn g_fn_grow_adds = nullptr, g_fn_grow_removes = nullptr;
UpdPrimsFn g_orig_upd_prims = nullptr;
UpdCbFn g_orig_upd_cb = nullptr;
const std::int32_t* g_prims_per_task = nullptr;

std::uint8_t* g_rt_last_scene = nullptr;
std::uintptr_t g_rt_last_pg_data = 0;
std::int32_t g_rt_last_pg_num = 0, g_rt_last_pg_bits = 0, g_rt_last_per_task = 0;

std::atomic<bool> g_validate_hits{false};
std::atomic<bool> g_bad{false};
std::atomic<std::int64_t> g_st_hits_exact{0}, g_st_hits_margin{0}, g_st_misses{0}, g_st_nonempty{0};
int g_ready = 0;

inline std::int32_t rd_i32(const void* p) { std::int32_t v = 0; std::memcpy(&v, p, 4); return v; }
inline std::uintptr_t rd_ptr(const void* p) { std::uintptr_t v = 0; std::memcpy(&v, p, 8); return v; }

void absjump(std::uint8_t* p, const void* to) {
  p[0] = 0xff; p[1] = 0x25; std::memset(p + 2, 0, 4); std::memcpy(p + 6, &to, 8);
}

void invalidate_all() {
  for (auto& s : g_slots) s.valid.store(false, std::memory_order_release);
}

void invalidate_ordinal(std::int32_t pg_idx, std::int32_t per_task) {
  if (pg_idx < 0 || per_task <= 0) { invalidate_all(); return; }
  std::int32_t ord = pg_idx / per_task;
  if (ord >= 0 && ord < kNumSlots) g_slots[ord].valid.store(false, std::memory_order_release);
}

void consume_dirty_prims(std::uint8_t* scene) {
  if (!scene) return;
  std::int32_t per_task = *g_prims_per_task;
  if (per_task < 1) per_task = 1;

  std::uintptr_t pg_data = rd_ptr(scene + 0x1b0);
  std::int32_t pg_num = rd_i32(scene + 0x1b8);
  std::int32_t pg_bits = rd_i32(scene + 0x1d8);

  if (scene != g_rt_last_scene || pg_data != g_rt_last_pg_data || per_task != g_rt_last_per_task) {
    g_rt_last_scene = scene;
    g_rt_last_pg_data = pg_data;
    g_rt_last_pg_num = pg_num;
    g_rt_last_pg_bits = pg_bits;
    g_rt_last_per_task = per_task;
    invalidate_all();
    return;
  }

  auto inval_range = [&](std::int32_t a, std::int32_t b) {
    std::int32_t lo = a < b ? a : b;
    std::int32_t hi = a > b ? a : b;
    std::int32_t o0 = lo > 0 ? (lo - 1) / per_task : 0;
    std::int32_t o1 = hi / per_task;
    if (o1 >= kNumSlots) o1 = kNumSlots - 1;
    for (std::int32_t o = o0; o <= o1; ++o) g_slots[o].valid.store(false, std::memory_order_release);
  };
  if (pg_num != g_rt_last_pg_num) { inval_range(pg_num, g_rt_last_pg_num); g_rt_last_pg_num = pg_num; }
  if (pg_bits != g_rt_last_pg_bits) { inval_range(pg_bits, g_rt_last_pg_bits); g_rt_last_pg_bits = pg_bits; }

  std::int32_t dirty_num = rd_i32(scene + 0x188);
  if (dirty_num > 0) {
    if (dirty_num > 512) { invalidate_all(); return; }
    const auto* idx = reinterpret_cast<const std::int32_t*>(rd_ptr(scene + 0x180));
    if (!idx) { invalidate_all(); return; }
    for (std::int32_t i = 0; i < dirty_num; ++i) invalidate_ordinal(idx[i], per_task);
  }
}

void hook_upd_prims(void* scene, void* origins, std::uint8_t ortho, float detail,
                    float max_dist, void* vf, std::uint8_t add_translucent) {
  consume_dirty_prims(static_cast<std::uint8_t*>(scene));
  g_orig_upd_prims(scene, origins, ortho, detail, max_dist, vf, add_translucent);
  consume_dirty_prims(static_cast<std::uint8_t*>(scene));
}

void hook_upd_cb_call(void* gb, void* temps, void* vf, void* scene) {
  if (g_rt_last_scene) consume_dirty_prims(g_rt_last_scene);
  g_orig_upd_cb(gb, temps, vf, scene);
}

inline float box_dist_sq_sse2(const float* bmin, const float* bmax, const double* origins, std::int32_t nv) {
  __m128d min_xy = _mm_cvtps_pd(_mm_loadl_pi(_mm_setzero_ps(), reinterpret_cast<const __m64*>(bmin)));
  __m128d max_xy = _mm_cvtps_pd(_mm_loadl_pi(_mm_setzero_ps(), reinterpret_cast<const __m64*>(bmax)));
  double min_z = bmin[2], max_z = bmax[2];
  __m128d v_zero = _mm_setzero_pd();

  float best = FLT_MAX;
  for (std::int32_t v = 0; v < nv; ++v) {
    const double* p = origins + static_cast<std::size_t>(v) * 3u;
    __m128d p_xy = _mm_loadu_pd(p);
    __m128d d_xy = _mm_max_pd(_mm_max_pd(_mm_sub_pd(min_xy, p_xy), _mm_sub_pd(p_xy, max_xy)), v_zero);
    __m128d sq_xy = _mm_mul_pd(d_xy, d_xy);
    double pz = p[2];
    double dz = pz < min_z ? (pz - min_z) : (pz > max_z ? (pz - max_z) : 0.0);
    double dsq = _mm_cvtsd_f64(sq_xy) + _mm_cvtsd_f64(_mm_unpackhi_pd(sq_xy, sq_xy)) + dz * dz;
    if (dsq < static_cast<double>(best)) best = static_cast<float>(dsq);
  }
  return best;
}

double scan_prim_packet(std::uint8_t* task, bool compute_margin) {
  const auto* pg_arr = *reinterpret_cast<const std::uint8_t* const*>(task + 0x20);
  std::int32_t start = *reinterpret_cast<const std::int32_t*>(task + 0x6c);
  if (start < 0) start = 0;
  std::int32_t count = *reinterpret_cast<const std::int32_t*>(task + 0x70);
  std::int32_t max_num = *reinterpret_cast<const std::int32_t*>(pg_arr + 0x08);
  std::int32_t end = start + count;
  if (end > max_num) end = max_num;
  std::int32_t num_bits = *reinterpret_cast<const std::int32_t*>(pg_arr + 0x28);
  if (end > num_bits) end = num_bits;
  if (start >= end) return 1e7;

  const auto* pg_data = *reinterpret_cast<const std::uint8_t* const*>(pg_arr + 0x00);
  const auto* alloc_bits = *reinterpret_cast<const std::uint32_t* const*>(pg_arr + 0x20);
  if (!alloc_bits) alloc_bits = reinterpret_cast<const std::uint32_t*>(pg_arr + 0x10);

  const auto* origins = *reinterpret_cast<const double* const*>(task + 0x58);
  if (!origins) origins = reinterpret_cast<const double*>(task + 0x28);
  std::int32_t nv = *reinterpret_cast<const std::int32_t*>(task + 0x60);

  const float max_dist = *reinterpret_cast<const float*>(task + 0x78);
  const float max_dist_sq = max_dist * max_dist;
  const float texel_density = *reinterpret_cast<const float*>(task + 0x7c);
  const float min_card_res = static_cast<float>(*reinterpret_cast<const std::int32_t*>(task + 0x80));
  const float ff_max_dist_sq = *reinterpret_cast<const float*>(task + 0x84);
  const double ff_max_dist = ff_max_dist_sq > 0.0f ? std::sqrt(static_cast<double>(ff_max_dist_sq)) : 0.0;
  const float ff_texel_density = *reinterpret_cast<const float*>(task + 0x88);
  const float emissive_min_res = *reinterpret_cast<const float*>(task + 0x8c);
  const std::uint8_t add_translucent = *(task + 0x90);

  double r_safe = compute_margin ? 1e7 : 0.0;
  bool track = compute_margin && (nv > 0);

  std::int32_t w_start = start >> 5;
  std::int32_t w_end = (end + 31) >> 5;

  for (std::int32_t wi = w_start; wi < w_end; ++wi) {
    std::uint32_t w = alloc_bits[wi];
    if (!w) continue;
    std::int32_t base_idx = wi << 5;
    if (base_idx < start) w &= (~0u << static_cast<unsigned>(start - base_idx));
    if (base_idx + 32 > end) {
      std::int32_t rem = end - base_idx;
      if (rem < 32) w &= (1u << static_cast<unsigned>(rem)) - 1u;
    }

    while (w) {
      int bit = __builtin_ctz(w);
      w &= w - 1u;
      std::int32_t idx = base_idx + bit;
      const std::uint8_t* pg = pg_data + static_cast<std::size_t>(idx) * 0x50u;
      if (w) {
        int next_idx = base_idx + __builtin_ctz(w);
        _mm_prefetch(reinterpret_cast<const char*>(pg_data + static_cast<std::size_t>(next_idx) * 0x50u), _MM_HINT_T0);
      }

      std::int32_t mc_idx = *reinterpret_cast<const std::int32_t*>(pg + 0x1c);
      std::uint8_t valid_mc = *(pg + 0x44);
      std::uint8_t opaque = *(pg + 0x49);

      if (mc_idx < 0 && (!valid_mc || (!opaque && !add_translucent))) continue;

      if (!opaque && !add_translucent) {
        std::int32_t old_n = *reinterpret_cast<std::int32_t*>(task + 0x18);
        std::int32_t new_n = old_n + 1;
        *reinterpret_cast<std::int32_t*>(task + 0x18) = new_n;
        if (new_n > *reinterpret_cast<std::int32_t*>(task + 0x1c)) g_fn_grow_removes(task + 0x10, old_n);
        (*reinterpret_cast<std::int32_t**>(task + 0x10))[old_n] = idx;
        track = false;
        continue;
      }

      const auto* bmin = reinterpret_cast<const float*>(pg + 0x24);
      const auto* bmax = reinterpret_cast<const float*>(pg + 0x30);
      std::uint8_t far_field = *(pg + 0x45);
      float card_max_dist_sq = far_field ? ff_max_dist_sq : max_dist_sq;
      float dist_sq = (nv > 0) ? box_dist_sq_sse2(bmin, bmax, origins, nv) : FLT_MAX;

      bool should_have = false;
      float max_ext = 0.0f, req_res = 0.0f;
      bool computed_ext = false;

      if (dist_sq <= card_max_dist_sq) {
        float ex = (bmax[0] - bmin[0]) * 0.5f;
        float ey = (bmax[1] - bmin[1]) * 0.5f;
        float ez = (bmax[2] - bmin[2]) * 0.5f;
        max_ext = ex > ey ? ex : ey;
        if (ez > max_ext) max_ext = ez;
        computed_ext = true;

        float max_res = far_field
                            ? (max_ext * ff_texel_density)
                            : ((texel_density * max_ext) / std::sqrt(dist_sq > 1.0f ? dist_sq : 1.0f) + 0.01f);
        req_res = *(pg + 0x47) ? emissive_min_res : min_card_res;
        should_have = (max_res >= req_res);
      }

      if (should_have) {
        if (mc_idx == -1 && valid_mc) {
          std::int32_t old_n = *reinterpret_cast<std::int32_t*>(task + 0x08);
          std::int32_t new_n = old_n + 1;
          *reinterpret_cast<std::int32_t*>(task + 0x08) = new_n;
          if (new_n > *reinterpret_cast<std::int32_t*>(task + 0x0c)) g_fn_grow_adds(task + 0x00, old_n);
          (*reinterpret_cast<MeshCardsAdd**>(task + 0x00))[old_n] = {idx, dist_sq};
          track = false;
          continue;
        }
      } else if (mc_idx >= 0) {
        std::int32_t old_n = *reinterpret_cast<std::int32_t*>(task + 0x18);
        std::int32_t new_n = old_n + 1;
        *reinterpret_cast<std::int32_t*>(task + 0x18) = new_n;
        if (new_n > *reinterpret_cast<std::int32_t*>(task + 0x1c)) g_fn_grow_removes(task + 0x10, old_n);
        (*reinterpret_cast<std::int32_t**>(task + 0x10))[old_n] = idx;
        track = false;
        continue;
      }

      if (track && r_safe > 4.0) {
        double dist = std::sqrt(static_cast<double>(dist_sq));
        double margin = 1e7;
        if (far_field) {
          if (!computed_ext) {
            float ex = (bmax[0] - bmin[0]) * 0.5f, ey = (bmax[1] - bmin[1]) * 0.5f, ez = (bmax[2] - bmin[2]) * 0.5f;
            max_ext = ex > ey ? ex : ey;
            if (ez > max_ext) max_ext = ez;
            req_res = *(pg + 0x47) ? emissive_min_res : min_card_res;
          }
          if (max_ext * ff_texel_density >= req_res) {
            margin = should_have ? (ff_max_dist - dist) : (dist - ff_max_dist);
          }
        } else if (!should_have && (dist - static_cast<double>(max_dist)) >= r_safe) {
          margin = dist - static_cast<double>(max_dist);
        } else {
          if (!computed_ext) {
            float ex = (bmax[0] - bmin[0]) * 0.5f, ey = (bmax[1] - bmin[1]) * 0.5f, ez = (bmax[2] - bmin[2]) * 0.5f;
            max_ext = ex > ey ? ex : ey;
            if (ez > max_ext) max_ext = ez;
            req_res = *(pg + 0x47) ? emissive_min_res : min_card_res;
          }
          double rhs = static_cast<double>(req_res) - 0.01;
          double d_res = (rhs <= 0.0) ? 1e30 : ((static_cast<double>(texel_density) * static_cast<double>(max_ext)) / rhs);
          if (d_res >= 1.0) {
            double d_t = (static_cast<double>(max_dist) < d_res) ? static_cast<double>(max_dist) : d_res;
            margin = should_have ? (d_t - dist) : (dist - d_t);
          }
        }
        if (margin < 0.0) margin = 0.0;
        if (margin < r_safe) r_safe = margin;
      }
    }
  }
  if (!track) return 0.0;
  return r_safe > 4.0 ? (r_safe - 4.0) : 0.0;
}

void hook_lumen_prim_task(std::uint8_t* task) {
  if (g_bad.load(std::memory_order_relaxed) || rd_i32(task + 0x08) != 0 || rd_i32(task + 0x18) != 0) {
    g_st_nonempty.fetch_add(1, std::memory_order_relaxed);
    scan_prim_packet(task, false);
    return;
  }

  std::int32_t start = rd_i32(task + 0x6c), count = rd_i32(task + 0x70), nv = rd_i32(task + 0x60);
  std::uintptr_t pg_arr = rd_ptr(task + 0x20);
  if (!pg_arr || start < 0 || count <= 0 || nv <= 0 || nv > kMaxViews || (start % count) != 0) {
    scan_prim_packet(task, false);
    return;
  }
  std::int32_t ord = start / count;
  if (ord < 0 || ord >= kNumSlots) {
    scan_prim_packet(task, false);
    return;
  }

  std::uintptr_t views_ptr = rd_ptr(task + 0x58);
  if (!views_ptr) views_ptr = reinterpret_cast<std::uintptr_t>(task + 0x28);
  double cur_origins[kMaxViews][3]{};
  std::memcpy(cur_origins, reinterpret_cast<const void*>(views_ptr), static_cast<std::size_t>(nv) * 24u);

  std::uint32_t mxcsr = _mm_getcsr() & 0xffc0u;
  std::uint8_t cur_scalars[28]{};
  std::memcpy(cur_scalars, task + 0x78, 25);

  std::uintptr_t pg_data = rd_ptr(reinterpret_cast<const void*>(pg_arr));
  std::int32_t pg_num = rd_i32(reinterpret_cast<const void*>(pg_arr + 0x08));
  std::int32_t pg_bits = rd_i32(reinterpret_cast<const void*>(pg_arr + 0x28));

  PrimMarginSlot& s = g_slots[ord];
  if (!TryAcquireSRWLockExclusive(&s.lock)) {
    scan_prim_packet(task, false);
    return;
  }

  std::int32_t min_num = s.pg_num < pg_num ? s.pg_num : pg_num;
  std::int32_t min_bits = s.pg_bits < pg_bits ? s.pg_bits : pg_bits;
  std::int64_t pkt_end = static_cast<std::int64_t>(start) + count;
  bool tail_safe = (s.pg_num == pg_num || pkt_end <= min_num) &&
                   (s.pg_bits == pg_bits || pkt_end <= min_bits);

  if (s.valid.load(std::memory_order_acquire) &&
      s.pg_arr == pg_arr && s.pg_data == pg_data && tail_safe &&
      s.start == start && s.count == count && s.mxcsr == mxcsr && s.nv == nv &&
      std::memcmp(s.scalars, cur_scalars, 25) == 0) {
    bool exact = (std::memcmp(s.origins, cur_origins, static_cast<std::size_t>(nv) * 24u) == 0);
    bool within = exact;
    if (!within && s.safe_radius > 0.0) {
      double max_disp_sq = 0.0;
      for (std::int32_t i = 0; i < nv; ++i) {
        double dx = cur_origins[i][0] - s.origins[i][0];
        double dy = cur_origins[i][1] - s.origins[i][1];
        double dz = cur_origins[i][2] - s.origins[i][2];
        double dsq = dx * dx + dy * dy + dz * dz;
        if (dsq > max_disp_sq) max_disp_sq = dsq;
      }
      if (max_disp_sq < s.safe_radius * s.safe_radius) within = true;
    }
    if (within) {
      if (g_validate_hits.load(std::memory_order_relaxed)) {
        g_orig_prim_task(task);
        if (rd_i32(task + 0x08) != 0 || rd_i32(task + 0x18) != 0) {
          s.valid.store(false, std::memory_order_release);
          if (!g_bad.exchange(true, std::memory_order_acq_rel)) {
            log_msg(kTag, "VALIDATION MISMATCH ord=%d exact=%d safe_r=%.1f: disabled",
                    ord, exact ? 1 : 0, s.safe_radius);
          }
        }
      }
      if (exact) g_st_hits_exact.fetch_add(1, std::memory_order_relaxed);
      else g_st_hits_margin.fetch_add(1, std::memory_order_relaxed);
      ReleaseSRWLockExclusive(&s.lock);
      return;
    }
  }

  s.valid.store(false, std::memory_order_release);
  g_st_misses.fetch_add(1, std::memory_order_relaxed);
  double sr = scan_prim_packet(task, true);

  if (rd_i32(task + 0x08) == 0 && rd_i32(task + 0x18) == 0) {
    s.pg_arr = pg_arr;
    s.pg_data = pg_data;
    s.pg_num = pg_num;
    s.pg_bits = pg_bits;
    s.start = start;
    s.count = count;
    s.mxcsr = mxcsr;
    s.nv = nv;
    std::memcpy(s.scalars, cur_scalars, 25);
    std::memcpy(s.origins, cur_origins, static_cast<std::size_t>(nv) * 24u);
    s.safe_radius = sr;
    s.valid.store(true, std::memory_order_release);
  }
  ReleaseSRWLockExclusive(&s.lock);
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t f_task = find_unique(kTag, kPatLumenPrimTask);
  std::uintptr_t grow = find_unique(kTag, kPatLumenPrimGrow);
  std::uintptr_t f_up = find_unique(kTag, kPatUpdPrims);
  std::uintptr_t f_cb = find_unique(kTag, kPatUpdCbCall);
  if (!f_task || !grow || !f_up || !f_cb) return false;

  std::uintptr_t cb_call = f_cb + 0x17;
  std::uintptr_t ppt = rel32_target(f_up + 0x23);

  if (grow < f_task || grow - f_task > 0x350 ||
      !match_bytes(grow + 16, "e8") || !match_bytes(grow + 67, "e8") ||
      !match_bytes(cb_call, "e8") || !in_data(ppt)) {
    log_msg(kTag, "linkage check failed");
    return false;
  }

  g_fn_grow_adds = reinterpret_cast<GrowArrFn>(rel32_target(grow + 17));
  g_fn_grow_removes = reinterpret_cast<GrowArrFn>(rel32_target(grow + 68));
  g_orig_upd_cb = reinterpret_cast<UpdCbFn>(rel32_target(cb_call + 1));
  g_prims_per_task = reinterpret_cast<const std::int32_t*>(ppt);

  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, f_task, 0x140);
  if (!cave) return false;

  absjump(cave + 0x00, reinterpret_cast<const void*>(&hook_lumen_prim_task));
  std::memcpy(cave + 0x20, reinterpret_cast<const void*>(f_task), 8);
  absjump(cave + 0x28, reinterpret_cast<const void*>(f_task + 8));
  g_orig_prim_task = reinterpret_cast<PrimTaskFn>(cave + 0x20);

  absjump(cave + 0x60, reinterpret_cast<const void*>(&hook_upd_prims));
  std::memcpy(cave + 0x80, reinterpret_cast<const void*>(f_up), 7);
  absjump(cave + 0x87, reinterpret_cast<const void*>(f_up + 7));
  g_orig_upd_prims = reinterpret_cast<UpdPrimsFn>(cave + 0x80);

  absjump(cave + 0xc0, reinterpret_cast<const void*>(&hook_upd_cb_call));
  if (!NearCodeSlab::seal_rx(cave, 0x140)) return false;

  auto make_jmp_nops = [&](std::uintptr_t site, void* dst, std::size_t n, AtomicPatch8& out) {
    auto dst_addr = reinterpret_cast<std::uintptr_t>(dst);
    if (!fits_rel32(site + 5, dst_addr)) return false;
    auto d = static_cast<std::int32_t>(static_cast<std::int64_t>(dst_addr) - static_cast<std::int64_t>(site + 5));
    std::uint8_t b[8]{0xe9, 0, 0, 0, 0, 0x90, 0x90, 0x90};
    std::memcpy(b + 1, &d, 4);
    return prepare_inline8(site, std::span<const std::uint8_t>(b, n), out);
  };

  if (!make_jmp_nops(f_task, cave + 0x00, 8, g_patch_task) ||
      !make_jmp_nops(f_up, cave + 0x60, 7, g_patch_up) ||
      !prepare_call_redirect(cb_call + 1, cave + 0xc0, g_patch_cb)) {
    log_msg(kTag, "patch preparation failed");
    return false;
  }

  for (auto& s : g_slots) InitializeSRWLock(&s.lock);
  g_ready = 1;
  log_msg(kTag, "ready task=%p upd_prims=%p cb_call=%p",
          reinterpret_cast<void*>(f_task), reinterpret_cast<void*>(f_up), reinterpret_cast<void*>(cb_call));
  return true;
}

void poll_config() {
  g_validate_hits.store(config_int("LumenPrimFast", "ValidateHits", 0) != 0, std::memory_order_relaxed);
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    invalidate_all();
    PatchTransaction tx;
    if (!tx.apply(kTag, g_patch_up) || !tx.apply(kTag, g_patch_cb) || !tx.apply(kTag, g_patch_task)) return 0;
    tx.commit();
    return 1;
  }
  restore_patch8(kTag, g_patch_task);
  restore_patch8(kTag, g_patch_cb);
  restore_patch8(kTag, g_patch_up);
  return 0;
}

void report_stats(FILE* f) {
  if (g_ready <= 0) return;
  std::fprintf(f, "[LumenPrimFast]\nExactHits=%lld\nMarginHits=%lld\nMisses=%lld\nNonEmpty=%lld\nBad=%d\n",
               static_cast<long long>(g_st_hits_exact.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_hits_margin.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_misses.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_nonempty.load(std::memory_order_relaxed)),
               g_bad.load(std::memory_order_relaxed) ? 1 : 0);
}

Patch g_patch{
    PatchMeta{
        .key = "LumenPrimFast",
        .subsystem = "Lumen",
        .summary = "O(1) dirty-tracked margin cache and SSE2 scan for Lumen primitive surface updates",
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

void register_lumen_prim_fast() { register_patch(&g_patch); }

} // namespace ep::patches
