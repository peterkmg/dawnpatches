// LumenCardMarginCache: O(1) dirty-tracked triangle-inequality safety-margin cache for empty
// FLumenSurfaceCacheUpdateMeshCardsTask::AnyThreadTask packets, with software prefetching on
// margin computation misses to hide DRAM latency across FLumenCard arrays.

#include "runtime/build_profile.hpp"
#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <xmmintrin.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "LumenCardMarginCache";

constexpr std::string_view kPatCardTask =
    "4C 8B DC 57 41 54 48 81 EC 18 01 00 00 4C 63 A1 B8 00 00 00 48 8B F9 48 8B 41 60 "
    "8B 91 BC 00 00 00 41 03 D4 44 89 A4 24 38 01 00 00 44 8B 40 08 41 3B D0 49 8B C4 "
    "44 0F 4C C2 4D 63 C8 4D 3B E1";
constexpr std::string_view kPatUpdMeshCards =
    "4C 8B DC 55 53 56 41 56 41 57 49 8D 6B 98 48 81 EC 40 01 00 00 48 8B 05 ?? ?? ?? ?? "
    "48 33 C4 48 89 45 00 48 8B 85 A8 00 00 00 41 BF 01 00 00 00 44 39 3D ?? ?? ?? ?? "
    "4C 8B F1 48 8B B5 A0 00 00";
constexpr std::string_view kPatUpdCardBuf =
    "40 53 55 56 57 41 54 41 55 41 56 41 57 48 81 EC 18 02 00 00 48 8B 05 ?? ?? ?? ?? "
    "48 33 C4 48 89 84 24 00 02 00 00 4C 8B 79 18 4C 8D 35 ?? ?? ?? ?? 4C 8B E1 "
    "48 89 4C 24 40 8B 0D ?? ?? ?? ?? B8";

constexpr int kNumSlots = 128;
constexpr int kMaxViews = 4;

struct MarginSlot {
  SRWLOCK lock;
  std::atomic<bool> valid;
  std::uintptr_t meshcards_arr;
  std::uintptr_t cards_arr;
  std::uintptr_t meshcards_data;
  std::uintptr_t cards_data;
  std::int32_t meshcards_num;
  std::int32_t meshcards_bits;
  std::int32_t start;
  std::int32_t count;
  std::uint32_t mxcsr;
  std::int32_t nv;
  std::uint8_t scalars[36];
  std::uint8_t globals[32];
  double origins[kMaxViews][3];
  double safe_radius;
};

using CardTaskFn = void (*)(std::uint8_t* c);
using UpdMeshCardsFn = void (*)(void* scene, void* fb, void* origins, std::uint8_t ortho,
                                float detail, float max_dist, void* reqs, void* vf);
using UpdCardBufFn = void (*)(void* gb, void* temps, void* vf, void* scene);

MarginSlot g_slots[kNumSlots]{};
AtomicPatch8 g_patch_task{}, g_patch_upd_mc{}, g_patch_upd_cb{};
CardTaskFn g_orig_task = nullptr;
UpdMeshCardsFn g_orig_upd_mc = nullptr;
UpdCardBufFn g_orig_upd_cb = nullptr;

const std::uint8_t* g_globals = nullptr;
const std::int32_t* g_fast_mode = nullptr;
const std::int32_t* g_mc_per_task = nullptr;

std::uint8_t* g_rt_last_scene = nullptr;
std::uintptr_t g_rt_last_mc_data = 0, g_rt_last_cards_data = 0;
std::int32_t g_rt_last_mc_num = 0, g_rt_last_mc_bits = 0, g_rt_last_per_task = 0;

std::atomic<bool> g_validate_hits{false};
std::atomic<bool> g_bad{false};
std::atomic<std::int64_t> g_st_hits_exact{0}, g_st_hits_margin{0}, g_st_misses{0};
std::atomic<std::int64_t> g_st_nonempty{0}, g_st_invalidations{0}, g_st_full_inval{0};
int g_ready = 0;

inline std::int32_t rd_i32(const void* p) { std::int32_t v = 0; std::memcpy(&v, p, 4); return v; }
inline float rd_f32(const void* p) { float v = 0; std::memcpy(&v, p, 4); return v; }
inline double rd_f64(const void* p) { double v = 0; std::memcpy(&v, p, 8); return v; }
inline std::uintptr_t rd_ptr(const void* p) { std::uintptr_t v = 0; std::memcpy(&v, p, 8); return v; }

void absjump(std::uint8_t* p, const void* to) {
  p[0] = 0xff; p[1] = 0x25; std::memset(p + 2, 0, 4); std::memcpy(p + 6, &to, 8);
}

void invalidate_all() {
  for (auto& s : g_slots) s.valid.store(false, std::memory_order_release);
  g_st_full_inval.fetch_add(1, std::memory_order_relaxed);
}

void invalidate_ordinal(std::int32_t mc_idx, std::int32_t per_task) {
  if (mc_idx < 0 || per_task <= 0) { invalidate_all(); return; }
  std::int32_t ord = mc_idx / per_task;
  if (ord >= 0 && ord < kNumSlots) {
    g_slots[ord].valid.store(false, std::memory_order_release);
    g_st_invalidations.fetch_add(1, std::memory_order_relaxed);
  }
}

void consume_dirty_lists(std::uint8_t* scene) {
  if (!scene) return;
  std::int32_t per_task = *g_mc_per_task;
  if (per_task < 1) per_task = 1;

  std::uintptr_t cards_data = rd_ptr(scene + 0x08);
  std::int32_t cards_num = rd_i32(scene + 0x10);
  std::int32_t cards_bits = rd_i32(scene + 0x30);
  std::uintptr_t mc_data = rd_ptr(scene + 0x3b0);
  std::int32_t mc_num = rd_i32(scene + 0x3b8);
  std::int32_t mc_bits = rd_i32(scene + 0x3d8);

  if (scene != g_rt_last_scene || mc_data != g_rt_last_mc_data || cards_data != g_rt_last_cards_data ||
      per_task != g_rt_last_per_task) {
    g_rt_last_scene = scene;
    g_rt_last_mc_data = mc_data;
    g_rt_last_cards_data = cards_data;
    g_rt_last_mc_num = mc_num;
    g_rt_last_mc_bits = mc_bits;
    g_rt_last_per_task = per_task;
    invalidate_all();
    return;
  }

  auto invalidate_range = [&](std::int32_t a, std::int32_t b) {
    std::int32_t lo = a < b ? a : b;
    std::int32_t hi = a > b ? a : b;
    std::int32_t o0 = lo > 0 ? (lo - 1) / per_task : 0;
    std::int32_t o1 = hi / per_task;
    if (o1 >= kNumSlots) o1 = kNumSlots - 1;
    for (std::int32_t o = o0; o <= o1; ++o) {
      g_slots[o].valid.store(false, std::memory_order_release);
      g_st_invalidations.fetch_add(1, std::memory_order_relaxed);
    }
  };
  if (mc_num != g_rt_last_mc_num) { invalidate_range(mc_num, g_rt_last_mc_num); g_rt_last_mc_num = mc_num; }
  if (mc_bits != g_rt_last_mc_bits) { invalidate_range(mc_bits, g_rt_last_mc_bits); g_rt_last_mc_bits = mc_bits; }

  std::int32_t dirty_mc_num = rd_i32(scene + 0x388);
  if (dirty_mc_num > 0) {
    if (dirty_mc_num > 256) { invalidate_all(); return; }
    const auto* idx = reinterpret_cast<const std::int32_t*>(rd_ptr(scene + 0x380));
    if (!idx) { invalidate_all(); return; }
    for (std::int32_t i = 0; i < dirty_mc_num; ++i) invalidate_ordinal(idx[i], per_task);
  }

  std::int32_t dirty_c_num = rd_i32(scene + 0x118);
  if (dirty_c_num > 0) {
    if (dirty_c_num > 512) { invalidate_all(); return; }
    const auto* idx = reinterpret_cast<const std::int32_t*>(rd_ptr(scene + 0x110));
    if (!idx || !cards_data) { invalidate_all(); return; }
    std::uintptr_t c_bm = rd_ptr(scene + 0x28);
    if (!c_bm) c_bm = reinterpret_cast<std::uintptr_t>(scene + 0x18);
    for (std::int32_t i = 0; i < dirty_c_num; ++i) {
      std::int32_t ci = idx[i];
      if (ci < 0 || ci >= cards_num || ci >= cards_bits) { invalidate_all(); return; }
      std::uint32_t w = *reinterpret_cast<const std::uint32_t*>(c_bm + static_cast<std::uintptr_t>(ci >> 5) * 4);
      if (!(w & (1u << (ci & 31)))) {
        if (dirty_mc_num <= 0) { invalidate_all(); return; }
        continue;
      }
      std::int32_t mci = rd_i32(reinterpret_cast<const void*>(cards_data + static_cast<std::uintptr_t>(ci) * 0x180 + 0x168));
      invalidate_ordinal(mci, per_task);
    }
  }
}

void hook_upd_mc(void* scene, void* fb, void* origins, std::uint8_t ortho,
                 float detail, float max_dist, void* reqs, void* vf) {
  consume_dirty_lists(static_cast<std::uint8_t*>(scene));
  g_orig_upd_mc(scene, fb, origins, ortho, detail, max_dist, reqs, vf);
}

void hook_upd_cb(void* gb, void* temps, void* vf, void* scene) {
  if (g_rt_last_scene) consume_dirty_lists(g_rt_last_scene);
  g_orig_upd_cb(gb, temps, vf, scene);
}

struct EvalParams {
  float max_dist, texel_scale;
  std::int32_t min_res;
  float ff_max_dist, ff_texel_density, emissive_scale, fixed_debug_res, max_texel_density;
  std::int32_t card_max_res;
  float hf_scale, hf_start, hf_end;
  std::int32_t hf_max_res;
};

inline bool card_is_empty_at(const EvalParams& ep, float max_ext, float res_scale,
                             std::uint8_t b_ff, std::uint8_t b_hf, std::uint8_t b_em,
                             std::uint8_t cur_vis, std::uint8_t cur_res, double raw_d) {
  float vd = static_cast<float>(raw_d);
  if (vd < 100.0f) vd = 100.0f;

  float card_max_d = ep.max_dist;
  float proj = (max_ext * ep.texel_scale * res_scale) / vd;
  float max_cap_f = max_ext * ep.max_texel_density;
  if (proj > max_cap_f) proj = max_cap_f;

  if (b_ff) {
    card_max_d = ep.ff_max_dist;
    proj = max_ext * ep.ff_texel_density * res_scale;
  }

  if (ep.fixed_debug_res > 0.0f) proj = ep.fixed_debug_res;
  else if (b_em && !b_ff) proj *= ep.emissive_scale;

  std::int32_t max_res = ep.card_max_res;
  if (b_hf && !b_ff) {
    float s = ep.hf_scale < 0.0f ? 0.0f : ep.hf_scale;
    float diff = s - 1.0f;
    if (std::fabs(diff) > 1e-4f) {
      float start_d = ep.hf_start > 0.0f ? ep.hf_start : 0.0f;
      float end_d = ep.hf_end > (start_d + 1e-4f) ? ep.hf_end : (start_d + 1e-4f);
      float t = (vd - start_d) / (end_d - start_d);
      if (t > 1.0f) t = 1.0f;
      if (t < 0.0f) t = 0.0f;
      proj *= (1.0f + (1.0f - t) * diff);
    }
    std::int32_t hmax = ep.hf_max_res > 8 ? ep.hf_max_res : 8;
    if (hmax < max_res) max_res = hmax;
  }

  std::int32_t min_req = b_em ? 1 : ep.min_res;
  auto trunc_p = static_cast<std::int32_t>(proj);
  if (trunc_p > max_res) trunc_p = max_res;

  std::uint32_t snapped = 1u;
  if (trunc_p > 1) {
    auto u = static_cast<std::uint32_t>(trunc_p - 1);
    snapped = 1u << (32u - static_cast<unsigned>(__builtin_clz(u)));
  }

  bool b_vis = (vd < card_max_d) && (static_cast<std::int32_t>(snapped) >= min_req);
  if (!b_vis) return cur_vis == 0;

  std::uint32_t clamped = snapped > 8u ? snapped : 8u;
  std::int32_t res_level = 31 - __builtin_clz(clamped);
  return res_level == static_cast<std::int32_t>(cur_res);
}

double obb_min_dist(const std::uint8_t* card, const double (*origins)[3], std::int32_t nv) {
  double cx = rd_f64(card + 0x40), cy = rd_f64(card + 0x48), cz = rd_f64(card + 0x50);
  double ax0 = rd_f64(card + 0x58), ax1 = rd_f64(card + 0x60), ax2 = rd_f64(card + 0x68);
  double ay0 = rd_f64(card + 0x70), ay1 = rd_f64(card + 0x78), ay2 = rd_f64(card + 0x80);
  double az0 = rd_f64(card + 0x88), az1 = rd_f64(card + 0x90), az2 = rd_f64(card + 0x98);
  double ex = rd_f64(card + 0xa0), ey = rd_f64(card + 0xa8), ez = rd_f64(card + 0xb0);
  double best_sq = 1e300;
  for (std::int32_t i = 0; i < nv; ++i) {
    double dx = origins[i][0] - cx, dy = origins[i][1] - cy, dz = origins[i][2] - cz;
    double px = dx * ax0 + dy * ax1 + dz * ax2;
    double py = dx * ay0 + dy * ay1 + dz * ay2;
    double pz = dx * az0 + dy * az1 + dz * az2;
    double qx = px < -ex ? (px + ex) : (px > ex ? (px - ex) : 0.0);
    double qy = py < -ey ? (py + ey) : (py > ey ? (py - ey) : 0.0);
    double qz = pz < -ez ? (pz + ez) : (pz > ez ? (pz - ez) : 0.0);
    double dsq = qx * qx + qy * qy + qz * qz;
    if (dsq < best_sq) best_sq = dsq;
  }
  return std::sqrt(best_sq);
}

double compute_safe_radius(const std::uint8_t* c, const double (*origins)[3], std::int32_t nv) {
  std::uintptr_t gh = rd_ptr(c + 0x60), ch = rd_ptr(c + 0x68);
  if (!gh || !ch) return 0.0;
  std::int32_t start = rd_i32(c + 0xb8), count = rd_i32(c + 0xbc);
  std::int32_t num = rd_i32(reinterpret_cast<const void*>(gh + 8));
  std::int32_t bits = rd_i32(reinterpret_cast<const void*>(gh + 0x28));
  std::uintptr_t gd = rd_ptr(reinterpret_cast<const void*>(gh));
  std::uintptr_t cd = rd_ptr(reinterpret_cast<const void*>(ch));
  std::uintptr_t bm = rd_ptr(reinterpret_cast<const void*>(gh + 0x20));
  if (!bm) bm = gh + 0x10;

  EvalParams ep{};
  ep.max_dist = rd_f32(c + 0xc0);
  ep.texel_scale = rd_f32(c + 0xc4);
  ep.min_res = rd_i32(c + 0xcc);
  ep.ff_max_dist = rd_f32(c + 0xd0);
  ep.ff_texel_density = rd_f32(c + 0xd4);
  ep.emissive_scale = rd_f32(c + 0xd8);
  ep.fixed_debug_res = rd_f32(g_globals + 0);
  ep.max_texel_density = rd_f32(g_globals + 4);
  std::int32_t cmr = rd_i32(g_globals + 8);
  ep.card_max_res = (*g_fast_mode != 0) ? (cmr / 2) : cmr;
  ep.hf_scale = rd_f32(g_globals + 12);
  ep.hf_start = rd_f32(g_globals + 16);
  ep.hf_end = rd_f32(g_globals + 20);
  ep.hf_max_res = rd_i32(g_globals + 24);

  std::int64_t end = static_cast<std::int64_t>(start) + count;
  if (end > num) end = num;

  double r_safe = 1e7;
  for (std::int64_t j = start; j < end && r_safe > 4.0; ++j) {
    if (j >= bits) continue;
    std::uint32_t word = *reinterpret_cast<const std::uint32_t*>(bm + static_cast<std::uintptr_t>(j >> 5) * 4);
    if (!(word & (1u << (j & 31)))) continue;
    if (!gd) return 0.0;
    const auto* g = reinterpret_cast<const std::uint8_t*>(gd + static_cast<std::uintptr_t>(j) * 0x190);
    std::uint8_t b_ff = g[0x14c], b_hf = g[0x14d], b_em = g[0x14f];
    std::int32_t first = rd_i32(g + 0x154), nc = rd_i32(g + 0x158);
    if (nc <= 0) continue;
    if (first < 0 || nc > 4096 || !cd) return 0.0;
    for (std::int32_t k = 0; k < nc && r_safe > 4.0; ++k) {
      if (k + 4 < nc) {
        const auto* pf = reinterpret_cast<const char*>(cd + static_cast<std::uintptr_t>(first + k + 4) * 0x180);
        _mm_prefetch(pf + 0x40, _MM_HINT_T0);
        _mm_prefetch(pf + 0x80, _MM_HINT_T0);
        _mm_prefetch(pf + 0xf0, _MM_HINT_T0);
        _mm_prefetch(pf + 0x170, _MM_HINT_T0);
      }
      const auto* card = reinterpret_cast<const std::uint8_t*>(cd + static_cast<std::uintptr_t>(first + k) * 0x180);
      double ex = rd_f64(card + 0xa0), ey = rd_f64(card + 0xa8);
      auto max_ext = static_cast<float>(ey > ex ? ey : ex);
      float res_scale = rd_f32(card + 0x174);
      std::uint8_t cur_vis = card[0xf4], cur_res = card[0xf8];
      double r0 = obb_min_dist(card, origins, nv);

      if (!card_is_empty_at(ep, max_ext, res_scale, b_ff, b_hf, b_em, cur_vis, cur_res, r0)) return 0.0;

      double lo_d = r0 > r_safe ? (r0 - r_safe) : 0.0;
      double hi_d = r0 + r_safe;
      if (card_is_empty_at(ep, max_ext, res_scale, b_ff, b_hf, b_em, cur_vis, cur_res, lo_d) &&
          card_is_empty_at(ep, max_ext, res_scale, b_ff, b_hf, b_em, cur_vis, cur_res, hi_d)) {
        continue;
      }

      double lo = 0.0, hi = r_safe;
      for (int it = 0; it < 12; ++it) {
        double mid = 0.5 * (lo + hi);
        double d_near = r0 > mid ? (r0 - mid) : 0.0;
        double d_far = r0 + mid;
        if (card_is_empty_at(ep, max_ext, res_scale, b_ff, b_hf, b_em, cur_vis, cur_res, d_near) &&
            card_is_empty_at(ep, max_ext, res_scale, b_ff, b_hf, b_em, cur_vis, cur_res, d_far)) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      r_safe = lo;
    }
  }
  return r_safe > 4.0 ? (r_safe - 4.0) : 0.0;
}

void hook_card_task(std::uint8_t* c) {
  if (g_bad.load(std::memory_order_relaxed) || rd_i32(c + 8) != 0 || rd_i32(c + 0x18) != 0) {
    g_st_nonempty.fetch_add(1, std::memory_order_relaxed);
    g_orig_task(c);
    return;
  }

  std::int32_t start = rd_i32(c + 0xb8), count = rd_i32(c + 0xbc), nv = rd_i32(c + 0xa8);
  std::uintptr_t gh = rd_ptr(c + 0x60), ch = rd_ptr(c + 0x68);
  if (!gh || !ch || start < 0 || count <= 0 || nv <= 0 || nv > kMaxViews || (start % count) != 0) {
    g_orig_task(c);
    return;
  }
  std::int32_t ord = start / count;
  if (ord < 0 || ord >= kNumSlots) {
    g_orig_task(c);
    return;
  }

  std::uintptr_t views_ptr = rd_ptr(c + 0xa0);
  if (!views_ptr) views_ptr = reinterpret_cast<std::uintptr_t>(c + 0x70);
  double cur_origins[kMaxViews][3]{};
  std::memcpy(cur_origins, reinterpret_cast<const void*>(views_ptr), static_cast<std::size_t>(nv) * 24);

  std::uint32_t mxcsr = _mm_getcsr() & 0xffc0u;
  std::uint8_t cur_globals[32]{};
  std::memcpy(cur_globals, g_globals, 28);
  std::memcpy(cur_globals + 28, g_fast_mode, 4);

  std::uintptr_t mc_data = rd_ptr(reinterpret_cast<const void*>(gh));
  std::uintptr_t cards_data = rd_ptr(reinterpret_cast<const void*>(ch));
  std::int32_t mc_num = rd_i32(reinterpret_cast<const void*>(gh + 8));
  std::int32_t mc_bits = rd_i32(reinterpret_cast<const void*>(gh + 0x28));

  MarginSlot& s = g_slots[ord];
  if (!TryAcquireSRWLockExclusive(&s.lock)) {
    g_orig_task(c);
    return;
  }

  std::int32_t min_num = s.meshcards_num < mc_num ? s.meshcards_num : mc_num;
  std::int32_t min_bits = s.meshcards_bits < mc_bits ? s.meshcards_bits : mc_bits;
  std::int64_t pkt_end = static_cast<std::int64_t>(start) + count;
  bool tail_safe = (s.meshcards_num == mc_num || pkt_end <= min_num) &&
                   (s.meshcards_bits == mc_bits || pkt_end <= min_bits);

  if (s.valid.load(std::memory_order_acquire) &&
      s.meshcards_arr == gh && s.cards_arr == ch &&
      s.meshcards_data == mc_data && s.cards_data == cards_data && tail_safe &&
      s.start == start && s.count == count && s.mxcsr == mxcsr && s.nv == nv &&
      std::memcmp(s.scalars, c + 0xb8, 36) == 0 && std::memcmp(s.globals, cur_globals, 32) == 0) {
    bool exact = (std::memcmp(s.origins, cur_origins, static_cast<std::size_t>(nv) * 24) == 0);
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
        std::uint8_t before[0x60];
        std::memcpy(before, c, sizeof(before));
        g_orig_task(c);
        if (std::memcmp(before, c, sizeof(before)) != 0) {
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
  g_orig_task(c);

  if (rd_i32(c + 8) == 0 && rd_i32(c + 0x18) == 0) {
    double sr = compute_safe_radius(c, cur_origins, nv);
    s.meshcards_arr = gh;
    s.cards_arr = ch;
    s.meshcards_data = mc_data;
    s.cards_data = cards_data;
    s.meshcards_num = mc_num;
    s.meshcards_bits = mc_bits;
    s.start = start;
    s.count = count;
    s.mxcsr = mxcsr;
    s.nv = nv;
    std::memcpy(s.scalars, c + 0xb8, 36);
    std::memcpy(s.globals, cur_globals, 32);
    std::memcpy(s.origins, cur_origins, static_cast<std::size_t>(nv) * 24);
    s.safe_radius = sr;
    s.valid.store(true, std::memory_order_release);
  }
  ReleaseSRWLockExclusive(&s.lock);
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t f_task = find_unique(kTag, kPatCardTask);
  std::uintptr_t f_mc = find_unique(kTag, kPatUpdMeshCards);
  std::uintptr_t f_cb = find_unique(kTag, kPatUpdCardBuf);
  if (!f_task || !f_mc || !f_cb) return false;

  std::uintptr_t g = rel32_target(f_task + 0x3ca);
  std::uintptr_t fm = rel32_target(f_task + 0x3f1) + 1;
  std::uintptr_t mpt = rel32_target(f_mc + 0x33);
  if (rel32_target(f_task + 0x392) != g + 4 ||
      rel32_target(f_task + 0x3fa) != g + 8 ||
      rel32_target(f_task + 0x428) != g + 12 ||
      rel32_target(f_task + 0x445) != g + 16 ||
      rel32_target(f_task + 0x45f) != g + 20 ||
      rel32_target(f_task + 0x499) != g + 24 ||
      !in_data(g) || !in_data(fm) || !in_data(mpt)) {
    log_msg(kTag, "globals linkage mismatch");
    return false;
  }

  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, f_task, 0x140);
  if (!cave) return false;

  absjump(cave + 0x00, reinterpret_cast<const void*>(&hook_card_task));
  std::memcpy(cave + 0x20, reinterpret_cast<const void*>(f_task), 6);
  absjump(cave + 0x26, reinterpret_cast<const void*>(f_task + 6));
  g_orig_task = reinterpret_cast<CardTaskFn>(cave + 0x20);

  absjump(cave + 0x60, reinterpret_cast<const void*>(&hook_upd_mc));
  std::memcpy(cave + 0x80, reinterpret_cast<const void*>(f_mc), 6);
  absjump(cave + 0x86, reinterpret_cast<const void*>(f_mc + 6));
  g_orig_upd_mc = reinterpret_cast<UpdMeshCardsFn>(cave + 0x80);

  absjump(cave + 0xc0, reinterpret_cast<const void*>(&hook_upd_cb));
  std::memcpy(cave + 0xe0, reinterpret_cast<const void*>(f_cb), 5);
  absjump(cave + 0xe5, reinterpret_cast<const void*>(f_cb + 5));
  g_orig_upd_cb = reinterpret_cast<UpdCardBufFn>(cave + 0xe0);

  if (!NearCodeSlab::seal_rx(cave, 0x140)) return false;

  if (!prepare_jmp5(f_task, cave + 0x00, g_patch_task) ||
      !prepare_jmp5(f_mc, cave + 0x60, g_patch_upd_mc) ||
      !prepare_jmp5(f_cb, cave + 0xc0, g_patch_upd_cb)) {
    log_msg(kTag, "jmp5 preparation failed");
    return false;
  }

  for (auto& s : g_slots) InitializeSRWLock(&s.lock);
  g_globals = reinterpret_cast<const std::uint8_t*>(g);
  g_fast_mode = reinterpret_cast<const std::int32_t*>(fm);
  g_mc_per_task = reinterpret_cast<const std::int32_t*>(mpt);

  g_ready = 1;
  log_msg(kTag, "ready task=%p upd_mc=%p upd_cb=%p",
          reinterpret_cast<void*>(f_task), reinterpret_cast<void*>(f_mc), reinterpret_cast<void*>(f_cb));
  return true;
}

void poll_config() {
  g_validate_hits.store(config_int("LumenCardMarginCache", "ValidateHits", 0) != 0, std::memory_order_relaxed);
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    invalidate_all();
    PatchTransaction tx;
    if (!tx.apply(kTag, g_patch_upd_mc) || !tx.apply(kTag, g_patch_upd_cb) || !tx.apply(kTag, g_patch_task)) {
      return 0;
    }
    tx.commit();
    return 1;
  }
  restore_patch8(kTag, g_patch_task);
  restore_patch8(kTag, g_patch_upd_cb);
  restore_patch8(kTag, g_patch_upd_mc);
  return 0;
}

void report_stats(FILE* f) {
  if (g_ready <= 0) return;
  std::fprintf(f, "[LumenCardMarginCache]\nExactHits=%lld\nMarginHits=%lld\nMisses=%lld\nNonEmpty=%lld\nBad=%d\n",
               static_cast<long long>(g_st_hits_exact.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_hits_margin.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_misses.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_nonempty.load(std::memory_order_relaxed)),
               g_bad.load(std::memory_order_relaxed) ? 1 : 0);
}

Patch g_patch{
    PatchMeta{
        .key = "LumenCardMarginCache",
        .subsystem = "Lumen",
        .summary = "O(1) dirty-tracked triangle-inequality safety-margin cache for Lumen MeshCards updates",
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

void register_lumen_card_margin_cache() { register_patch(&g_patch); }

} // namespace ep::patches
