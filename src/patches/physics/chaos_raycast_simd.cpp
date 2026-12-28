// ChaosRaycastSIMD: 128-bit SSE2 branchless BVH raycast traversal for Chaos::TAABBTree::QueryImp<Raycast>.
// Replaces stock ~85-instruction double-to-float round-trip slab test and 4.8 KB __chkstk frame with
// pure IEEE-754 double SSE2 slab testing, hoisted filters, early cache-line-0 rejection, and prefetching.

#include "engine/cloth_chaos_lumen.hpp"
#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <xmmintrin.h>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "ChaosRaycastSIMD";

constexpr std::string_view kPatRaycastEntry =
    "40 55 53 56 57 41 54 41 55 41 56 41 57 b8 08 13 00 00 e8 ?? ?? ?? ?? 48 2b e0";

using ChaosRaycastFn = std::uint8_t (*)(const ue::FChaosAABBTreeView* tree, const double* start,
                                        std::uint8_t* cur_data, const double* half_extents,
                                        const double* query_bounds, void* visitor_wrap,
                                        const double* dir, const double* inv_dir, const std::uint8_t* b_parallel);
using VisitRaycastFn = std::uint8_t (*)(void* visitor, const void* payload, std::uint8_t* cur_data);
using GetFilterFn = const std::uint32_t* (*)(void* visitor);
using ShouldIgnoreFn = std::uint8_t (*)(void* visitor, const void* payload);

struct RayNodeEntry {
  std::int32_t node_idx;
  std::int32_t pad;
  double toi;
};

int g_ready = 0;
AtomicPatch8 g_patch_entry{};
ChaosRaycastFn g_orig_raycast = nullptr;
std::uintptr_t g_devirt_thunk = 0, g_devirt_target = 0;

std::atomic<bool> g_cfg_stats{false};
std::atomic<std::int64_t> g_st_calls{0}, g_st_dirty_fb{0}, g_st_nodes{0}, g_st_leaves{0}, g_st_visits{0};

__attribute__((noinline))
RayNodeEntry* grow_stack(RayNodeEntry* cur, RayNodeEntry* inline_buf, int& cap, int count) {
  int new_cap = cap * 2;
  auto* buf = static_cast<RayNodeEntry*>(HeapAlloc(GetProcessHeap(), 0, static_cast<std::size_t>(new_cap) * sizeof(RayNodeEntry)));
  if (!buf) return nullptr;
  std::memcpy(buf, cur, static_cast<std::size_t>(count) * sizeof(RayNodeEntry));
  if (cur != inline_buf) HeapFree(GetProcessHeap(), 0, cur);
  cap = new_cap;
  return buf;
}

__attribute__((noinline))
void free_stack(RayNodeEntry* cur, RayNodeEntry* inline_buf) {
  if (cur != inline_buf) HeapFree(GetProcessHeap(), 0, cur);
}

std::uint8_t chaos_raycast_simd(const ue::FChaosAABBTreeView* tree, const double* start,
                                std::uint8_t* cur_data, const double* half_extents,
                                const double* query_bounds, void* visitor_wrap,
                                const double* dir, const double* inv_dir, const std::uint8_t* b_parallel) {
  const bool do_stats = g_cfg_stats.load(std::memory_order_relaxed);
  if (do_stats) g_st_calls.fetch_add(1, std::memory_order_relaxed);

  if (!tree->dirty_tree && tree->dirty_num > 0) {
    if (do_stats) g_st_dirty_fb.fetch_add(1, std::memory_order_relaxed);
    return g_orig_raycast(tree, start, cur_data, half_extents, query_bounds, visitor_wrap, dir, inv_dir, b_parallel);
  }

  void* visitor = *static_cast<void* const*>(visitor_wrap);
  void* const* vtbl = *static_cast<void* const* const*>(visitor);
  auto vf = reinterpret_cast<std::uintptr_t>(vtbl[2]);
  if (vf == g_devirt_thunk) vf = g_devirt_target;
  const auto visit_fn = reinterpret_cast<VisitRaycastFn>(vf);
  const auto get_query_fn = reinterpret_cast<GetFilterFn>(vtbl[4]);
  const auto get_sim_fn = reinterpret_cast<GetFilterFn>(vtbl[5]);
  const auto fn_should_ignore = reinterpret_cast<ShouldIgnoreFn>(vtbl[6]);
  const bool ignore_noop = ue::chaos::is_noop_false_fn(reinterpret_cast<const void*>(fn_should_ignore));

  const std::uint32_t* query_data = get_query_fn(visitor);
  const std::uint32_t* sim_data = query_data ? nullptr : get_sim_fn(visitor);
  const std::uint32_t q_bit = (query_data && query_data[0] != 0)
                                  ? (1u << ((query_data[3] >> 21) & 0x1fu))
                                  : 0u;

  const double dx = dir[0], dy = dir[1], dz = dir[2];
  const int par_x = (dx < 0.0 ? -dx : dx) < 1e-8;
  const int par_y = (dy < 0.0 ? -dy : dy) < 1e-8;
  const int par_z = (dz < 0.0 ? -dz : dz) < 1e-8;
  const double inv_x = par_x ? 0.0 : (1.0 / dx);
  const double inv_y = par_y ? 0.0 : (1.0 / dy);
  const double inv_z = par_z ? 0.0 : (1.0 / dz);

  const __m128d v_zero = _mm_setzero_pd();
  const __m128d v_dblmax = _mm_set1_pd(1.7976931348623157e+308);
  const __m128d v_start_xy = _mm_loadu_pd(start);
  const double start_z = start[2];
  const __m128d v_inv_xy = _mm_set_pd(inv_y, inv_x);
  const __m128d v_pm_xy = _mm_castsi128_pd(_mm_set_epi64x(par_y ? -1LL : 0LL, par_x ? -1LL : 0LL));

  if (tree->global_num > 0) {
    const ue::FChaosBvhElem* elem = tree->global_data;
    const ue::FChaosBvhElem* end = elem + tree->global_num;
    double cur_len = *reinterpret_cast<const double*>(cur_data + 0x20);
    for (; elem != end; ++elem) {
      if (ue::chaos::elem_filter_reject(elem, q_bit, sim_data)) continue;
      double toi = 0.0;
      if (ue::chaos::sse2_slab_test(elem->bmin, elem->bmax, v_start_xy, v_start_xy, v_inv_xy, v_pm_xy,
                                    v_zero, v_dblmax, start_z, start_z, inv_z, par_z, cur_len, toi)) {
        std::uint8_t payload_copy[56];
        std::memcpy(payload_copy, elem->payload, 56);
        if (!ignore_noop && fn_should_ignore(visitor, payload_copy)) continue;
        if (!visit_fn(visitor, payload_copy, cur_data)) return 0;
        cur_len = *reinterpret_cast<const double*>(cur_data + 0x20);
      }
    }
  }

  if (tree->dirty_tree) {
    if (!chaos_raycast_simd(tree->dirty_tree, start, cur_data, half_extents, query_bounds,
                            visitor_wrap, dir, inv_dir, b_parallel)) {
      return 0;
    }
  }

  std::int32_t root_idx = 0;
  if (tree->has_root_override != 0) {
    root_idx = tree->root_override;
    if (root_idx == -1) return 1;
  } else if (tree->nodes_num == 0) {
    return 1;
  }

  RayNodeEntry inline_stack[64];
  RayNodeEntry* stack = inline_stack;
  int stack_cap = 64;
  int stack_num = 1;
  stack[0] = {root_idx, 0, 0.0};

  const ue::FChaosBvhNode* const nodes_data = tree->nodes_data;
  const ue::FChaosBvhLeaf* const leaves_data = tree->leaves_data;
  double cur_len = *reinterpret_cast<const double*>(cur_data + 0x20);

  std::uint8_t ret = 1;
  std::int64_t loc_nodes = 0, loc_leaves = 0, loc_visits = 0;

  while (stack_num > 0) {
    --stack_num;
    const double entry_toi = stack[stack_num].toi;
    const std::int32_t node_idx = stack[stack_num].node_idx;
    if (entry_toi > cur_len) continue;

    if (do_stats) loc_nodes++;
    const ue::FChaosBvhNode* node = nodes_data + node_idx;

    if ((node->flags & 1u) != 0) {
      if (do_stats) loc_leaves++;
      const ue::FChaosBvhLeaf* leaf = leaves_data + node->child0;
      if (leaf->elems_num > 0) {
        const ue::FChaosBvhElem* elem = leaf->elems_data;
        const ue::FChaosBvhElem* end = elem + leaf->elems_num;
        bool stop = false;
        for (; elem != end; ++elem) {
          if (ue::chaos::elem_filter_reject(elem, q_bit, sim_data)) continue;
          double toi = 0.0;
          if (ue::chaos::sse2_slab_test(elem->bmin, elem->bmax, v_start_xy, v_start_xy, v_inv_xy, v_pm_xy,
                                        v_zero, v_dblmax, start_z, start_z, inv_z, par_z, cur_len, toi)) {
            std::uint8_t payload_copy[56];
            std::memcpy(payload_copy, elem->payload, 56);
            if (!ignore_noop && fn_should_ignore(visitor, payload_copy)) continue;
            if (do_stats) loc_visits++;
            if (!visit_fn(visitor, payload_copy, cur_data)) {
              ret = 0;
              stop = true;
              break;
            }
            cur_len = *reinterpret_cast<const double*>(cur_data + 0x20);
          }
        }
        if (stop) break;
      }
      continue;
    }

    double toi0 = 0.0, toi1 = 0.0;
    bool hit0 = ue::chaos::sse2_slab_test(node->bmin0, node->bmax0, v_start_xy, v_start_xy, v_inv_xy, v_pm_xy,
                                          v_zero, v_dblmax, start_z, start_z, inv_z, par_z, cur_len, toi0);
    bool hit1 = ue::chaos::sse2_slab_test(node->bmin1, node->bmax1, v_start_xy, v_start_xy, v_inv_xy, v_pm_xy,
                                          v_zero, v_dblmax, start_z, start_z, inv_z, par_z, cur_len, toi1);
    if (hit0 || hit1) {
      if (__builtin_expect(stack_num + 2 > stack_cap, 0)) {
        RayNodeEntry* nb = grow_stack(stack, inline_stack, stack_cap, stack_num);
        if (!nb) {
          free_stack(stack, inline_stack);
          return g_orig_raycast(tree, start, cur_data, half_extents, query_bounds, visitor_wrap, dir, inv_dir, b_parallel);
        }
        stack = nb;
      }
      std::int32_t c0 = node->child0;
      std::int32_t c1 = node->child1;
      std::int32_t next_top = 0;
      if (hit0 && hit1) {
        if (toi1 > toi0) {
          stack[stack_num++] = {c1, 0, toi1};
          stack[stack_num++] = {c0, 0, toi0};
          next_top = c0;
        } else {
          stack[stack_num++] = {c0, 0, toi0};
          stack[stack_num++] = {c1, 0, toi1};
          next_top = c1;
        }
      } else if (hit0) {
        stack[stack_num++] = {c0, 0, toi0};
        next_top = c0;
      } else {
        stack[stack_num++] = {c1, 0, toi1};
        next_top = c1;
      }
      const char* pf = reinterpret_cast<const char*>(nodes_data + next_top);
      _mm_prefetch(pf, _MM_HINT_T0);
      _mm_prefetch(pf + 64, _MM_HINT_T0);
    }
  }

  if (do_stats) {
    g_st_nodes.fetch_add(loc_nodes, std::memory_order_relaxed);
    g_st_leaves.fetch_add(loc_leaves, std::memory_order_relaxed);
    g_st_visits.fetch_add(loc_visits, std::memory_order_relaxed);
  }
  if (__builtin_expect(stack != inline_stack, 0)) free_stack(stack, inline_stack);
  return ret;
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t site = find_unique(kTag, kPatRaycastEntry);
  if (!site) return false;

  std::uintptr_t leaf_check = find_unique_in(site + 0x9c0, 0x80,
      "48 63 43 60 48 8d 0c c0 49 8b 45 20 4c 8b 74 c8 30 48 63 44 c8 38");
  std::uintptr_t devirt = find_unique_in(site + 0xc60, 0x80,
      "48 8d 05 ?? ?? ?? ?? 4c 3b c8 0f 85 ?? ?? ?? ?? e8 ?? ?? ?? ??");
  bool has_self_call = false;
  for (std::size_t off = 0xd80; off <= 0xe40; ++off) {
    if (*reinterpret_cast<const std::uint8_t*>(site + off) == 0xe8 && rel32_target(site + off + 1) == site) {
      has_self_call = true;
      break;
    }
  }

  if (!match_bytes(site + 0x97, "48 8b 99 10 01 00 00") ||
      !match_bytes(site + 0xc6, "48 63 81 18 01 00 00") ||
      !match_bytes(site + 0x31e, "49 8b 8d c8 00 00 00") ||
      !match_bytes(site + 0x37b, "41 39 75 40") ||
      !match_bytes(site + 0x3a0, "41 38 75 48") ||
      !match_bytes(site + 0x3aa, "41 8b 4d 4c") ||
      !match_bytes(site + 0x4d7, "48 6b d9 70 49 03 5d 10 f6 43 6c 01") ||
      !leaf_check || !devirt || !has_self_call) {
    log_msg(kTag, "layout cross-check failed at %p", reinterpret_cast<void*>(site));
    return false;
  }

  g_devirt_thunk = rel32_target(devirt + 3);
  g_devirt_target = rel32_target(devirt + 17);

  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, site, 64);
  if (!cave) return false;

  auto fn_addr = reinterpret_cast<std::uintptr_t>(&chaos_raycast_simd);
  cave[0] = 0x48; cave[1] = 0xb8;
  std::memcpy(cave + 2, &fn_addr, 8);
  cave[10] = 0xff; cave[11] = 0xe0;

  std::memcpy(cave + 16, reinterpret_cast<const void*>(site), 7);
  auto back_next = reinterpret_cast<std::uintptr_t>(cave + 16 + 7 + 5);
  if (!fits_rel32(back_next, site + 7)) return false;
  auto back32 = static_cast<std::int32_t>(static_cast<std::int64_t>(site + 7) - static_cast<std::int64_t>(back_next));
  cave[16 + 7] = 0xe9;
  std::memcpy(cave + 16 + 8, &back32, 4);
  if (!NearCodeSlab::seal_rx(cave, 64)) return false;

  g_orig_raycast = reinterpret_cast<ChaosRaycastFn>(cave + 16);

  auto cave_addr = reinterpret_cast<std::uintptr_t>(cave);
  if (!fits_rel32(site + 5, cave_addr)) return false;
  auto fwd32 = static_cast<std::int32_t>(static_cast<std::int64_t>(cave_addr) - static_cast<std::int64_t>(site + 5));
  std::uint8_t jmp[7]{0xe9, 0, 0, 0, 0, 0x90, 0x90};
  std::memcpy(jmp + 1, &fwd32, 4);
  if (!prepare_inline8(site, jmp, g_patch_entry)) return false;

  g_ready = 1;
  log_msg(kTag, "ready entry=%p", reinterpret_cast<void*>(site));
  return true;
}

void poll_config() {
  g_cfg_stats.store(config_int("ChaosRaycastSIMD", "Stats", 0) != 0, std::memory_order_relaxed);
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) return apply_patch8(kTag, g_patch_entry) ? 1 : 0;
  restore_patch8(kTag, g_patch_entry);
  return 0;
}

void report_stats(FILE* f) {
  if (!g_cfg_stats.load(std::memory_order_relaxed)) return;
  std::fprintf(f, "[ChaosRaycastSIMD]\nCalls=%lld\nDirtyFallback=%lld\nNodes=%lld\nLeaves=%lld\nVisitCalls=%lld\n",
               static_cast<long long>(g_st_calls.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_dirty_fb.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_nodes.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_leaves.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_visits.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = "ChaosRaycastSIMD",
        .subsystem = "Physics",
        .summary = "128-bit SSE2 branchless BVH raycast traversal eliminating float round-trips and __chkstk",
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

void register_chaos_raycast_simd() { register_patch(&g_patch); }

} // namespace ep::patches
