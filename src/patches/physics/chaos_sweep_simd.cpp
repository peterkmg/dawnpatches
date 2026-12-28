// ChaosSweepSIMD: 128-bit SSE2 branchless BVH sweep traversal for Chaos::TAABBTree::QueryImp<Sweep>.
// Eliminates scalar 3-axis branched slab loops, hoists QueryData/SimData, elides no-op ShouldIgnore
// virtual calls, rejects leaf elements on cache line 0 before touching AABB/Payload, and prefetches children.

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

constexpr const char* kTag = "ChaosSweepSIMD";

constexpr std::string_view kPatSweepEntry =
    "40 55 53 56 57 41 54 41 55 41 56 41 57 48 8d ac 24 18 ee ff ff b8 e8 12 00 00 e8 ?? ?? ?? ?? 48 2b e0";

using ChaosSweepFn = std::uint8_t (*)(const ue::FChaosAABBTreeView* tree, const double* start,
                                      std::uint8_t* cur_data, const double* half_extents,
                                      const double* query_bounds, void* visitor_wrap,
                                      const double* dir, const double* inv_dir, const std::uint8_t* b_parallel);
using VisitSweepFn = std::uint8_t (*)(void* visitor, const void* payload, std::uint8_t* cur_data);
using GetFilterFn = const std::uint32_t* (*)(void* visitor);
using ShouldIgnoreFn = std::uint8_t (*)(void* visitor, const void* payload);

struct NodeQueueEntry {
  std::int32_t node_idx;
  std::int32_t pad;
  double toi;
};

int g_ready = 0;
AtomicPatch8 g_patch_entry{};
ChaosSweepFn g_orig_sweep = nullptr;
std::uintptr_t g_devirt_thunk1 = 0, g_devirt_target1 = 0;
std::uintptr_t g_devirt_thunk2 = 0, g_devirt_target2 = 0;

std::atomic<bool> g_cfg_stats{false};
std::atomic<std::int64_t> g_st_calls{0}, g_st_dirty_fb{0}, g_st_nodes{0}, g_st_leaves{0}, g_st_visits{0};

__attribute__((noinline))
NodeQueueEntry* grow_stack(NodeQueueEntry* cur, NodeQueueEntry* inline_buf, int& cap, int count) {
  int new_cap = cap * 2;
  auto* buf = static_cast<NodeQueueEntry*>(HeapAlloc(GetProcessHeap(), 0, static_cast<std::size_t>(new_cap) * sizeof(NodeQueueEntry)));
  if (!buf) return nullptr;
  std::memcpy(buf, cur, static_cast<std::size_t>(count) * sizeof(NodeQueueEntry));
  if (cur != inline_buf) HeapFree(GetProcessHeap(), 0, cur);
  cap = new_cap;
  return buf;
}

__attribute__((noinline))
void free_stack(NodeQueueEntry* cur, NodeQueueEntry* inline_buf) {
  if (cur != inline_buf) HeapFree(GetProcessHeap(), 0, cur);
}

std::uint8_t chaos_sweep_simd(const ue::FChaosAABBTreeView* tree, const double* start,
                              std::uint8_t* cur_data, const double* half_extents,
                              const double* query_bounds, void* visitor_wrap,
                              const double* dir, const double* inv_dir, const std::uint8_t* b_parallel) {
  const bool do_stats = g_cfg_stats.load(std::memory_order_relaxed);
  if (do_stats) g_st_calls.fetch_add(1, std::memory_order_relaxed);

  if (!tree->dirty_tree && tree->dirty_num > 0) {
    if (do_stats) g_st_dirty_fb.fetch_add(1, std::memory_order_relaxed);
    return g_orig_sweep(tree, start, cur_data, half_extents, query_bounds, visitor_wrap, dir, inv_dir, b_parallel);
  }

  void* visitor = *static_cast<void* const*>(visitor_wrap);
  void* const* vtbl = *static_cast<void* const* const*>(visitor);
  auto vf = reinterpret_cast<std::uintptr_t>(vtbl[3]);
  if (vf == g_devirt_thunk1) vf = g_devirt_target1;
  else if (vf == g_devirt_thunk2) vf = g_devirt_target2;
  const auto visit_fn = reinterpret_cast<VisitSweepFn>(vf);
  const auto get_query_fn = reinterpret_cast<GetFilterFn>(vtbl[4]);
  const auto get_sim_fn = reinterpret_cast<GetFilterFn>(vtbl[5]);
  const auto fn_should_ignore = reinterpret_cast<ShouldIgnoreFn>(vtbl[6]);
  const bool ignore_noop = ue::chaos::is_noop_false_fn(reinterpret_cast<const void*>(fn_should_ignore));

  const std::uint32_t* query_data = get_query_fn(visitor);
  const std::uint32_t* sim_data = query_data ? nullptr : get_sim_fn(visitor);
  const std::uint32_t q_bit = (query_data && query_data[0] != 0)
                                  ? (1u << ((query_data[3] >> 21) & 0x1fu))
                                  : 0u;

  const __m128d v_zero = _mm_setzero_pd();
  const __m128d v_dblmax = _mm_set1_pd(1.7976931348623157e+308);
  const __m128d v_start = _mm_loadu_pd(start);
  const __m128d v_hext = _mm_loadu_pd(half_extents);
  const __m128d v_sp_xy = _mm_add_pd(v_start, v_hext);
  const __m128d v_sm_xy = _mm_sub_pd(v_start, v_hext);
  const double sp_z = start[2] + half_extents[2];
  const double sm_z = start[2] - half_extents[2];
  const int par_z = b_parallel[2] != 0;
  const double inv_z = par_z ? 0.0 : inv_dir[2];
  const __m128d v_inv_xy = _mm_set_pd(b_parallel[1] ? 0.0 : inv_dir[1], b_parallel[0] ? 0.0 : inv_dir[0]);
  const __m128d v_pm_xy = _mm_castsi128_pd(_mm_set_epi64x(b_parallel[1] ? -1LL : 0LL, b_parallel[0] ? -1LL : 0LL));

  if (tree->global_num > 0) {
    const ue::FChaosBvhElem* elem = tree->global_data;
    const ue::FChaosBvhElem* end = elem + tree->global_num;
    double cur_len = *reinterpret_cast<const double*>(cur_data + 0x20);
    for (; elem != end; ++elem) {
      if (ue::chaos::elem_filter_reject(elem, q_bit, sim_data)) continue;
      double toi = 0.0;
      if (ue::chaos::sse2_slab_test(elem->bmin, elem->bmax, v_sp_xy, v_sm_xy, v_inv_xy, v_pm_xy,
                                    v_zero, v_dblmax, sp_z, sm_z, inv_z, par_z, cur_len, toi)) {
        std::uint8_t payload_copy[56];
        std::memcpy(payload_copy, elem->payload, 56);
        if (!ignore_noop && fn_should_ignore(visitor, payload_copy)) continue;
        if (!visit_fn(visitor, payload_copy, cur_data)) return 0;
        cur_len = *reinterpret_cast<const double*>(cur_data + 0x20);
      }
    }
  }

  if (tree->dirty_tree) {
    if (!chaos_sweep_simd(tree->dirty_tree, start, cur_data, half_extents, query_bounds,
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

  NodeQueueEntry inline_stack[256];
  NodeQueueEntry* stack = inline_stack;
  int stack_cap = 256;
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
          if (ue::chaos::sse2_slab_test(elem->bmin, elem->bmax, v_sp_xy, v_sm_xy, v_inv_xy, v_pm_xy,
                                        v_zero, v_dblmax, sp_z, sm_z, inv_z, par_z, cur_len, toi)) {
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
    bool hit0 = ue::chaos::sse2_slab_test(node->bmin0, node->bmax0, v_sp_xy, v_sm_xy, v_inv_xy, v_pm_xy,
                                          v_zero, v_dblmax, sp_z, sm_z, inv_z, par_z, cur_len, toi0);
    bool hit1 = ue::chaos::sse2_slab_test(node->bmin1, node->bmax1, v_sp_xy, v_sm_xy, v_inv_xy, v_pm_xy,
                                          v_zero, v_dblmax, sp_z, sm_z, inv_z, par_z, cur_len, toi1);
    if (hit0 || hit1) {
      if (__builtin_expect(stack_num + 2 > stack_cap, 0)) {
        NodeQueueEntry* nb = grow_stack(stack, inline_stack, stack_cap, stack_num);
        if (!nb) {
          free_stack(stack, inline_stack);
          return g_orig_sweep(tree, start, cur_data, half_extents, query_bounds, visitor_wrap, dir, inv_dir, b_parallel);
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

  std::uintptr_t site = find_unique(kTag, kPatSweepEntry);
  if (!site) return false;

  std::uintptr_t leaf_check = find_unique_in(site + 0x900, 0x100,
      "48 63 43 60 48 8d 0c c0 49 8b 42 20 48 8b 5c c8 30 48 63 44 c8 38");
  std::uintptr_t devirt2 = find_unique_in(site + 0xbc0, 0x40,
      "48 8d 05 ?? ?? ?? ?? 4c 3b c8 0f 85 ?? ?? ?? ?? e8 ?? ?? ?? ??");

  if (!match_bytes(site + 0x7b, "48 8b 99 10 01 00 00") ||
      !match_bytes(site + 0xb5, "48 63 81 18 01 00 00") ||
      !match_bytes(site + 0x174, "49 8b 8a c8 00 00 00") ||
      !match_bytes(site + 0x1b0, "e8 ?? ?? ?? ??") ||
      !match_bytes(site + 0x33b, "48 8d 05 ?? ?? ?? ??") ||
      !match_bytes(site + 0x34b, "e8 ?? ?? ?? ??") ||
      !match_bytes(site + 0x387, "41 83 7a 40 00") ||
      !match_bytes(site + 0x3fa, "45 38 72 48") ||
      !match_bytes(site + 0x404, "41 8b 42 4c") ||
      !match_bytes(site + 0x4a4, "48 6b d9 70 49 03 5a 10 f6 43 6c 01") ||
      !leaf_check || !devirt2 ||
      rel32_target(site + 0x1b1) != site) {
    log_msg(kTag, "layout cross-check failed at %p", reinterpret_cast<void*>(site));
    return false;
  }

  g_devirt_thunk1 = rel32_target(site + 0x33e);
  g_devirt_target1 = rel32_target(site + 0x34c);
  g_devirt_thunk2 = rel32_target(devirt2 + 3);
  g_devirt_target2 = rel32_target(devirt2 + 17);

  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, site, 64);
  if (!cave) return false;

  auto fn_addr = reinterpret_cast<std::uintptr_t>(&chaos_sweep_simd);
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

  g_orig_sweep = reinterpret_cast<ChaosSweepFn>(cave + 16);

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
  g_cfg_stats.store(config_int("ChaosSweepSIMD", "Stats", 0) != 0, std::memory_order_relaxed);
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) return apply_patch8(kTag, g_patch_entry) ? 1 : 0;
  restore_patch8(kTag, g_patch_entry);
  return 0;
}

void report_stats(FILE* f) {
  if (!g_cfg_stats.load(std::memory_order_relaxed)) return;
  std::fprintf(f, "[ChaosSweepSIMD]\nCalls=%lld\nDirtyFallback=%lld\nNodes=%lld\nLeaves=%lld\nVisitCalls=%lld\n",
               static_cast<long long>(g_st_calls.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_dirty_fb.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_nodes.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_leaves.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_visits.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = "ChaosSweepSIMD",
        .subsystem = "Physics",
        .summary = "128-bit SSE2 branchless BVH sweep traversal with early mask filtering and prefetching",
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

void register_chaos_sweep_simd() { register_patch(&g_patch); }

} // namespace ep::patches
