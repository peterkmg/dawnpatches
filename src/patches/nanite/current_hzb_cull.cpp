// NaniteCurrentHZBCull: current-frame Nanite-only FurthestHZB occlusion culling for non-Nanite draws.
// Reorders the main RenderPrepassAndVelocity pass so Nanite VisBuffer64 rasterization builds a pure
// current-frame Nanite-only FurthestHZB before BeginDeferredCulling runs, while preserving the exact
// stock depth/velocity/stencil merge order (RenderPrePass -> RenderVelocities -> EmitDepthTargets).
// Zero 1-frame camera-turn lag and zero self-occlusion.

#include "engine/nanite.hpp"
#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ep::patches {

namespace {

constexpr const char* kTag = "NaniteCurrentHZBCull";

constexpr std::string_view kPatBdcEntry =
    "40 53 55 57 48 83 ec 40 48 89 74 24 60 49 8b d8 48 63 71 48 48 8b ea 48 8b f9 39 71 08 0f 84";
constexpr std::string_view kPatRenderBdc =
    "4c 8b 43 08 49 8b d5 49 81 c0 e8 2e 00 00 48 8b ce e8 ?? ?? ?? ?? 83 bb c0 03 00 00 00 7e 1b";
constexpr std::string_view kPatRpvEntry =
    "48 89 5c 24 10 48 89 6c 24 18 56 57 41 56 48 83 ec 60 48 8b 01 33 f6 49 8b e9 48 89 b4 24 80 00";
constexpr std::string_view kPatMainRpv =
    "48 8d 8d 50 09 00 00 48 89 b5 d8 00 00 00 48 c7 85 e0 00 00 00 00 00 00 00 e8 ?? ?? ?? ?? 48 63";
constexpr std::string_view kPatEmitDepth =
    "40 55 53 57 41 54 41 55 41 56 41 57 48 8d ac 24 40 ff ff ff 48 81 ec c0 01 00 00 48 8b 05";
constexpr std::string_view kPatCdcRegExt =
    "48 8b 42 28 48 8d 14 c8 48 8b ce e8 ?? ?? ?? ?? 48 8b d8 48 85 c0 74 6f e8 ?? ?? ?? ?? 84 c0 74";
constexpr std::string_view kChkIsOccEntry =
    "48 89 5c 24 08 57 48 83 ec 20 48 8b 3d ?? ?? ?? ?? e8 ?? ?? ?? ?? bb 04 00 00 00 84 c0 75 0d";
constexpr std::string_view kPatBuildHzb =
    "48 8d 0d ?? ?? ?? ?? 48 89 4c 24 30 49 8b 4f 08 66 89 44 24 28 89 54 24 20 48 8b d3 e8";

using BdcFn = void (*)(void* mgr, void* gb, void* gpuscene);
using RpvFn = void (*)(void* lambda, void* in_views, void* nanite_vis, void* raster_results, void* primary_views);
using EmitDepthFn = void (*)(void* gb, void* scene, void* view, std::uint8_t b_draw_in_one,
                             void* raster_results, void* scene_depth, void* velocity_buf);
using RegExtFn = void* (*)(void* gb, void* pooled_rt_ptr, std::uint32_t flags);
using IsOccFn = std::uint8_t (*)();
using ClearDsFn = void (*)(void* gb, void* depth_tex, std::uint8_t depth_load, std::uint8_t stencil_load);
using RenderPrepassFn = void (*)(void* renderer, void* gb, const ue::FArrayViewRaw* views, void* depth_tex,
                                 void* mgr, void** out_first_stage);
using RenderVelFn = void (*)(void* renderer, void* gb, const ue::FArrayViewRaw* views, void* scene_tex,
                             std::uint32_t vel_pass, std::uint8_t b_force_vel);
using WaitTaskFn = void (*)(void* task);
using RenderNaniteFn = void (*)(void* renderer, void* gb, void* in_views, void* scene_tex,
                                std::uint8_t b_early_depth, void* nanite_vis, void* raster_results,
                                void* primary_views);
using ResolveDepthFn = void (*)(void* gb, const ue::FArrayViewRaw* views, const ue::FDepthMsaaPair* depth);
using CreateStUbFn = void* (*)(void* gb, void* scene_tex, std::uint32_t feature_level, std::uint32_t setup_mode);
using BuildHzbFn = void (*)(void* gb, void* scene_depth, void* vis_buf64, const std::int32_t* view_rect,
                            std::uint32_t feature_level, std::uint16_t shader_platform, const std::uint16_t* name,
                            void** out_hzb, std::uint8_t pixel_format, void* async_params);
using CreateStructBufFn = void* (*)(void* gb, const std::uint16_t* name, std::uint32_t bytes_per_element,
                                    std::uint32_t num_elements, const void* initial_data,
                                    std::uint64_t initial_data_size, std::uint8_t initial_data_flags);
using IsImmModeFn = std::uint8_t (*)();
using CreateDeferredCtxFn = void* (*)(void* gb, void* gpuscene, void* mgr);

AtomicPatch8 g_patch_bdc{}, g_patch_rpv{}, g_patch_emit{}, g_patch_cdc{}, g_patch_isocc{};
std::uintptr_t g_ret_render_bdc = 0;
std::uintptr_t g_ret_main_rpv = 0;

BdcFn g_orig_bdc = nullptr;
RpvFn g_orig_rpv = nullptr;
EmitDepthFn g_orig_emit = nullptr;
RegExtFn g_orig_reg_ext = nullptr;
IsOccFn g_orig_isocc = nullptr;
ClearDsFn g_fn_clear_ds = nullptr;
RenderPrepassFn g_fn_render_prepass = nullptr;
RenderVelFn g_fn_render_vel = nullptr;
WaitTaskFn g_fn_wait_nanite_bins = nullptr;
RenderNaniteFn g_fn_render_nanite = nullptr;
ResolveDepthFn g_fn_resolve_depth = nullptr;
CreateStUbFn g_fn_create_st_ub = nullptr;
BuildHzbFn g_fn_build_hzb = nullptr;
CreateStructBufFn g_fn_create_structured_buffer = nullptr;
IsImmModeFn g_fn_is_immediate_mode = nullptr;
CreateDeferredCtxFn g_fn_create_deferred_context = nullptr;
const std::uint16_t* g_culling_views_name = nullptr;
const std::int32_t* g_allow_batched_ptr = nullptr;

int g_ready = 0;
std::atomic<bool> g_enabled{false};
std::atomic<std::int32_t> g_bdc_entered{0};
std::atomic<std::int32_t> g_in_flight{0};
std::atomic<bool> g_cfg_stats{false};
std::atomic<std::int32_t> g_cfg_min_draws{64};

std::atomic<std::int64_t> g_st_frames_reordered{0};
std::atomic<std::int64_t> g_st_hzb_injected{0};
std::atomic<std::int64_t> g_st_skipped_low_draws{0};
std::atomic<std::int64_t> g_st_fallback_other_caller{0};
std::atomic<std::int64_t> g_st_fallback_precond{0};
std::atomic<std::int64_t> g_st_fallback_no_hzb{0};
std::atomic<std::int64_t> g_st_early_flush{0};

constexpr std::size_t kPackedViewSize = 0x380;
constexpr std::int32_t kMaxSnapshotViews = 16;

struct PendingBdc {
  bool active = false;
  void* mgr = nullptr;
  void* gb = nullptr;
  void* gpuscene = nullptr;
  std::int32_t snap_num_views = 0;
  alignas(16) std::uint8_t view0[kPackedViewSize]{};
};

struct DeferredEmit {
  bool captured = false;
  void* gb = nullptr;
  void* scene = nullptr;
  void* view = nullptr;
  std::uint8_t b_draw_in_one = 0;
  void* raster_results = nullptr;
  void* scene_depth = nullptr;
  void* velocity_buf = nullptr;
};

thread_local PendingBdc tls_pending{};
thread_local std::vector<std::uint8_t> tls_snap_extra{};
thread_local bool tls_defer_emit = false;
thread_local DeferredEmit tls_emit{};
thread_local void* tls_current_hzb = nullptr;
thread_local bool tls_hzb_used = false;
thread_local bool tls_force_occ = false;

constexpr std::uint16_t kHzbName[] = {
    'N', 'a', 'n', 'i', 't', 'e', '.', 'C', 'u', 'r', 'r', 'e', 'n', 't', 'H', 'Z', 'B', 0
};

// Runs only the CreateDeferredContext half of BeginDeferredCulling without touching
// mgr->CullingViews (+0x50) or mgr->NumRegisteredViews (+0x48), which background shadow
// tasks (AllocateViews / RegisterView) mutate concurrently after EndInitViews.
void run_create_deferred_context(void* mgr, void* gb, void* gpuscene) {
  auto* m = static_cast<std::uint8_t*>(mgr);
  auto* gs = static_cast<const std::uint8_t*>(gpuscene);
  if (*(gs + 0x37c) == 0) return;
  if (*g_allow_batched_ptr == 0) return;
  if (g_fn_is_immediate_mode() != 0) return;
  std::int32_t num_instances = (*(gs + 0x300) != 0)
                                   ? *reinterpret_cast<const std::int32_t*>(gs + 0x238)
                                   : *reinterpret_cast<const std::int32_t*>(gs + 0x234);
  if (num_instances == 0) return;
  if (*reinterpret_cast<const std::int32_t*>(m + 0x08) <= 0) return;
  void* ctx = g_fn_create_deferred_context(gb, gpuscene, mgr);
  *reinterpret_cast<void**>(m + 0x38) = ctx;
}

// Captures a private copy of mgr->CullingViews and uploads the stock buffer at the original
// BeginDeferredCulling site (before EndInitViews triggers async shadow AllocateViews).
bool capture_and_flush_views_at_bdc(void* mgr, void* gb) {
  auto* m = static_cast<std::uint8_t*>(mgr);
  std::int32_t num_reg = *reinterpret_cast<const std::int32_t*>(m + 0x48);
  std::int32_t cur_uploaded = *reinterpret_cast<const std::int32_t*>(m + 0x08);
  const auto* cv_data = *reinterpret_cast<const std::uint8_t* const*>(m + 0x50);
  std::int32_t cv_num = *reinterpret_cast<const std::int32_t*>(m + 0x58);
  if (num_reg <= 0 || !cv_data || cv_num < num_reg) return false;

  if (cur_uploaded != num_reg) {
    void* stock_buf = g_fn_create_structured_buffer(
        gb, g_culling_views_name, static_cast<std::uint32_t>(kPackedViewSize),
        static_cast<std::uint32_t>(num_reg), cv_data,
        static_cast<std::uint64_t>(num_reg) * kPackedViewSize, 0);
    *reinterpret_cast<void**>(m + 0x00) = stock_buf;
    *reinterpret_cast<std::int32_t*>(m + 0x08) = num_reg;
  }

  if (num_reg == 1) {
    std::memcpy(tls_pending.view0, cv_data, kPackedViewSize);
    tls_pending.snap_num_views = 1;
  } else if (num_reg <= kMaxSnapshotViews) {
    tls_snap_extra.resize(static_cast<std::size_t>(num_reg) * kPackedViewSize);
    std::memcpy(tls_snap_extra.data(), cv_data, tls_snap_extra.size());
    tls_pending.snap_num_views = num_reg;
  } else {
    tls_pending.snap_num_views = 0;
  }
  return true;
}

void flush_pending_if_any(bool count_early) {
  if (!tls_pending.active) return;
  void* mgr = tls_pending.mgr;
  void* gb = tls_pending.gb;
  void* gs = tls_pending.gpuscene;
  tls_pending.active = false;
  tls_pending.snap_num_views = 0;
  if (count_early && g_cfg_stats.load(std::memory_order_relaxed)) {
    g_st_early_flush.fetch_add(1, std::memory_order_relaxed);
  }
  run_create_deferred_context(mgr, gb, gs);
  g_in_flight.fetch_sub(1, std::memory_order_release);
}

void hook_bdc(void* mgr, void* gb, void* gpuscene) {
  auto ret = reinterpret_cast<std::uintptr_t>(__builtin_return_address(0));
  g_bdc_entered.fetch_add(1, std::memory_order_acq_rel);
  if (ret == g_ret_render_bdc && g_enabled.load(std::memory_order_acquire)) {
    if (tls_pending.active) flush_pending_if_any(true);
    if (capture_and_flush_views_at_bdc(mgr, gb)) {
      tls_pending.active = true;
      tls_pending.mgr = mgr;
      tls_pending.gb = gb;
      tls_pending.gpuscene = gpuscene;
      g_in_flight.fetch_add(1, std::memory_order_acq_rel);
      g_bdc_entered.fetch_sub(1, std::memory_order_release);
      return;
    }
    g_bdc_entered.fetch_sub(1, std::memory_order_release);
    g_orig_bdc(mgr, gb, gpuscene);
    return;
  }
  g_bdc_entered.fetch_sub(1, std::memory_order_release);
  if (tls_pending.active) flush_pending_if_any(true);
  g_orig_bdc(mgr, gb, gpuscene);
}

void hook_emit_depth(void* gb, void* scene, void* view, std::uint8_t b_draw_in_one,
                     void* raster_results, void* scene_depth, void* velocity_buf) {
  if (tls_defer_emit && !tls_emit.captured) {
    tls_emit = {true, gb, scene, view, b_draw_in_one, raster_results, scene_depth, velocity_buf};
    return;
  }
  g_orig_emit(gb, scene, view, b_draw_in_one, raster_results, scene_depth, velocity_buf);
}

void* hook_cdc_reg_ext(void* gb, void* pooled_rt_ptr, std::uint32_t flags) {
  if (tls_current_hzb && !tls_hzb_used) {
    tls_hzb_used = true;
    tls_force_occ = true;
    if (g_cfg_stats.load(std::memory_order_relaxed)) {
      g_st_hzb_injected.fetch_add(1, std::memory_order_relaxed);
    }
    return tls_current_hzb;
  }
  return g_orig_reg_ext(gb, pooled_rt_ptr, flags);
}

std::uint8_t hook_is_occ() {
  if (tls_force_occ) {
    tls_force_occ = false;
    return 1;
  }
  return g_orig_isocc();
}

void patch_packed_view_current(std::uint8_t* pv) {
  std::memcpy(pv + 0x180, pv + 0x080, 0x100);
  std::memcpy(pv + 0x2c0, pv + 0x2b0, 12);
  std::memcpy(pv + 0x2d0, pv + 0x320, 12);
  std::int32_t vr[4]{};
  std::memcpy(vr, pv + 0x280, 16);
  std::int32_t hr[4] = {0, 0, vr[2] - vr[0], vr[3] - vr[1]};
  std::memcpy(pv + 0x350, hr, 16);
}

void run_deferred_context_with_current_hzb(std::uint8_t* mgr, void* gb, void* gs,
                                           void* cur_hzb, std::int32_t snap_num) {
  void* patched_views_buf = nullptr;
  if (cur_hzb && snap_num >= 1) {
    std::uint8_t* snap_ptr = (snap_num == 1) ? tls_pending.view0 : tls_snap_extra.data();
    patch_packed_view_current(snap_ptr);
    patched_views_buf = g_fn_create_structured_buffer(
        gb, g_culling_views_name, static_cast<std::uint32_t>(kPackedViewSize),
        static_cast<std::uint32_t>(snap_num), snap_ptr,
        static_cast<std::uint64_t>(snap_num) * kPackedViewSize, 0);
  }

  if (cur_hzb && patched_views_buf) {
    tls_current_hzb = cur_hzb;
    tls_hzb_used = false;
    tls_force_occ = false;
    void* saved_views_buf = *reinterpret_cast<void**>(mgr + 0x00);
    *reinterpret_cast<void**>(mgr + 0x00) = patched_views_buf;
    run_create_deferred_context(mgr, gb, gs);
    *reinterpret_cast<void**>(mgr + 0x00) = saved_views_buf;
  } else {
    if (g_cfg_stats.load(std::memory_order_relaxed)) {
      g_st_fallback_no_hzb.fetch_add(1, std::memory_order_relaxed);
    }
    run_create_deferred_context(mgr, gb, gs);
  }
  tls_current_hzb = nullptr;
  tls_hzb_used = false;
  tls_force_occ = false;
}

void hook_rpv(void* lambda_ptr, void* in_views, void* nanite_vis, void* raster_results, void* primary_views) {
  auto ret = reinterpret_cast<std::uintptr_t>(__builtin_return_address(0));
  auto* lam = static_cast<ue::FRenderPrepassLambda*>(lambda_ptr);
  std::uint8_t* renderer = lam->renderer;
  void* gb = lam->graph_builder;
  std::uint8_t* scene_tex = lam->scene_textures;
  std::uint8_t* mgr = lam->culling_mgr;

  if (ret != g_ret_main_rpv || !tls_pending.active) {
    if (tls_pending.active) flush_pending_if_any(false);
    if (g_cfg_stats.load(std::memory_order_relaxed)) g_st_fallback_other_caller.fetch_add(1, std::memory_order_relaxed);
    g_orig_rpv(lambda_ptr, in_views, nanite_vis, raster_results, primary_views);
    return;
  }

  std::int32_t num_views = *reinterpret_cast<const std::int32_t*>(static_cast<const std::uint8_t*>(in_views) + 8);
  auto* scene = *reinterpret_cast<ue::FSceneNaniteView* const*>(renderer + 0x08);
  std::uint32_t ez_mode = scene ? scene->early_z_pass_mode : 0;

  if (tls_pending.gb != gb || tls_pending.mgr != mgr ||
      !lam->needs_prepass || !*lam->needs_prepass ||
      !lam->should_vel || !*lam->should_vel ||
      !lam->render_out_mode || *lam->render_out_mode != 2 ||
      !lam->nanite_enabled || !*lam->nanite_enabled ||
      ez_mode != 5 || num_views != 1) {
    flush_pending_if_any(false);
    if (g_cfg_stats.load(std::memory_order_relaxed)) g_st_fallback_precond.fetch_add(1, std::memory_order_relaxed);
    g_orig_rpv(lambda_ptr, in_views, nanite_vis, raster_results, primary_views);
    return;
  }

  auto* view0 = *static_cast<std::uint8_t* const*>(in_views);
  std::int32_t vel_draws = view0 ? *reinterpret_cast<const std::int32_t*>(view0 + 0x68cc) : 0;
  if (vel_draws < g_cfg_min_draws.load(std::memory_order_relaxed)) {
    flush_pending_if_any(false);
    if (g_cfg_stats.load(std::memory_order_relaxed)) g_st_skipped_low_draws.fetch_add(1, std::memory_order_relaxed);
    g_orig_rpv(lambda_ptr, in_views, nanite_vis, raster_results, primary_views);
    return;
  }

  void* gs = tls_pending.gpuscene;
  std::int32_t snap_num = tls_pending.snap_num_views;
  tls_pending.active = false;
  tls_pending.snap_num_views = 0;

  std::uint16_t m_stencil = *reinterpret_cast<const std::uint16_t*>(renderer + 0xd76);
  std::uint8_t b_stencil = *(renderer + 0xd75);
  std::uint8_t stencil_load = (m_stencil == 1 || b_stencil == 0) ? 2 : 1;
  void* scene_depth = *reinterpret_cast<void* const*>(scene_tex + 0x198);
  g_fn_clear_ds(gb, scene_depth, 2, stencil_load);

  if (scene->nanite_bins_task) g_fn_wait_nanite_bins(scene->nanite_bins_task);

  tls_emit.captured = false;
  tls_defer_emit = true;
  g_fn_render_nanite(renderer, gb, in_views, scene_tex, *lam->early_done,
                     nanite_vis, raster_results, primary_views);
  tls_defer_emit = false;

  void* cur_hzb = nullptr;
  if (tls_emit.captured && tls_emit.raster_results && tls_emit.view && snap_num >= 1) {
    void* vis64 = *reinterpret_cast<void* const*>(static_cast<const std::uint8_t*>(tls_emit.raster_results) + 0x48);
    std::int32_t prev_hzb_num = *reinterpret_cast<const std::int32_t*>(mgr + 0x30);
    if (vis64 && prev_hzb_num >= 1) {
      std::int32_t vrect[4]{};
      std::memcpy(vrect, static_cast<const std::uint8_t*>(tls_emit.view) + 0x2740, 16);
      auto feat_lvl = *reinterpret_cast<const std::uint32_t*>(renderer + 0x884);
      auto shad_plt = *reinterpret_cast<const std::uint16_t*>(renderer + 0x888);
      g_fn_build_hzb(gb, scene_depth, vis64, vrect, feat_lvl, shad_plt,
                     kHzbName, &cur_hzb, 0x15, nullptr);
    }
  }

  run_deferred_context_with_current_hzb(mgr, gb, gs, cur_hzb, snap_num);
  g_in_flight.fetch_sub(1, std::memory_order_release);

  ue::FArrayViewRaw av{*static_cast<void* const*>(in_views), num_views, 0};
  void* first_stage_depth = nullptr;
  g_fn_render_prepass(renderer, gb, &av, scene_depth, mgr, &first_stage_depth);

  av.data = *static_cast<void* const*>(in_views);
  av.num = *reinterpret_cast<const std::int32_t*>(static_cast<const std::uint8_t*>(in_views) + 8);
  g_fn_render_vel(renderer, gb, &av, scene_tex, 0, *lam->force_vel);

  if (tls_emit.captured) {
    tls_emit.captured = false;
    g_orig_emit(tls_emit.gb, tls_emit.scene, tls_emit.view, tls_emit.b_draw_in_one,
                tls_emit.raster_results, tls_emit.scene_depth, tls_emit.velocity_buf);
  }

  if (first_stage_depth) {
    *reinterpret_cast<void**>(scene_tex + 0x1b0) = first_stage_depth;
    *reinterpret_cast<void**>(scene_tex + 0x1b8) = first_stage_depth;
    av.data = *static_cast<void* const*>(in_views);
    av.num = *reinterpret_cast<const std::int32_t*>(static_cast<const std::uint8_t*>(in_views) + 8);
    ue::FDepthMsaaPair pd{first_stage_depth, first_stage_depth};
    g_fn_resolve_depth(gb, &av, &pd);
  } else {
    std::memcpy(scene_tex + 0x1b0, scene_tex + 0x198, 16);
  }
  *reinterpret_cast<std::uint32_t*>(scene_tex + 0x180) = 2;
  void* ub = g_fn_create_st_ub(gb, scene_tex, *reinterpret_cast<const std::uint32_t*>(renderer + 0x884), 2);
  *reinterpret_cast<void**>(scene_tex + 0x170) = ub;

  av.data = *static_cast<void* const*>(in_views);
  av.num = *reinterpret_cast<const std::int32_t*>(static_cast<const std::uint8_t*>(in_views) + 8);
  ue::FDepthMsaaPair dd{};
  std::memcpy(&dd, scene_tex + 0x198, 16);
  g_fn_resolve_depth(gb, &av, &dd);

  if (g_cfg_stats.load(std::memory_order_relaxed)) {
    g_st_frames_reordered.fetch_add(1, std::memory_order_relaxed);
  }
}

bool make_entry_hook(std::uintptr_t site, std::size_t steal_len, const void* target_fn,
                     std::uint8_t* cave, AtomicPatch8& out_patch, void** out_tramp) {
  if (steal_len < 5 || steal_len > 8) return false;
  auto fn_addr = reinterpret_cast<std::uintptr_t>(target_fn);
  cave[0] = 0x48;
  cave[1] = 0xb8;
  std::memcpy(cave + 2, &fn_addr, 8);
  cave[10] = 0xff;
  cave[11] = 0xe0;

  std::memcpy(cave + 16, reinterpret_cast<const void*>(site), steal_len);
  auto back_next = reinterpret_cast<std::uintptr_t>(cave + 16 + steal_len + 5);
  if (!fits_rel32(back_next, site + steal_len)) return false;
  auto back32 = static_cast<std::int32_t>(static_cast<std::int64_t>(site + steal_len) - static_cast<std::int64_t>(back_next));
  cave[16 + steal_len] = 0xe9;
  std::memcpy(cave + 16 + steal_len + 1, &back32, 4);
  *out_tramp = cave + 16;

  auto cave_addr = reinterpret_cast<std::uintptr_t>(cave);
  if (!fits_rel32(site + 5, cave_addr)) return false;
  auto fwd32 = static_cast<std::int32_t>(static_cast<std::int64_t>(cave_addr) - static_cast<std::int64_t>(site + 5));
  std::uint8_t bytes[8]{};
  bytes[0] = 0xe9;
  std::memcpy(bytes + 1, &fwd32, 4);
  for (std::size_t i = 5; i < steal_len; ++i) bytes[i] = 0x90;
  return prepare_inline8(site, std::span<const std::uint8_t>(bytes, steal_len), out_patch);
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t s_bdc = find_unique(kTag, kPatBdcEntry);
  std::uintptr_t s_rbdc = find_unique(kTag, kPatRenderBdc);
  std::uintptr_t s_rpv = find_unique(kTag, kPatRpvEntry);
  std::uintptr_t s_mrpv = find_unique(kTag, kPatMainRpv);
  std::uintptr_t s_emit = find_unique(kTag, kPatEmitDepth);
  std::uintptr_t s_cdc = find_unique(kTag, kPatCdcRegExt);
  std::uintptr_t s_hzb = find_unique(kTag, kPatBuildHzb);
  if (!s_bdc || !s_rbdc || !s_rpv || !s_mrpv || !s_emit || !s_cdc || !s_hzb) return false;

  std::uintptr_t s_occ = rel32_target(s_cdc + 0x19);
  if (!match_bytes(s_occ, kChkIsOccEntry)) {
    log_msg(kTag, "IsOcclusionCullingEnabled prologue check failed at %p", reinterpret_cast<void*>(s_occ));
    return false;
  }

  if (rel32_target(s_rbdc + 0x12) != s_bdc || rel32_target(s_mrpv + 0x1a) != s_rpv) {
    log_msg(kTag, "call-target cross-check failed");
    return false;
  }

  if (!match_bytes(s_bdc + 0x5f, "48 8d 15 ?? ?? ?? ??") ||
      !match_bytes(s_bdc + 0x69, "41 b8 80 03 00 00") ||
      !match_bytes(s_bdc + 0xa1, "e8 ?? ?? ?? ??") ||
      !match_bytes(s_bdc + 0xb6, "80 bb 7c 03 00 00 00") ||
      !match_bytes(s_bdc + 0xc4, "83 3d ?? ?? ?? ?? 00") ||
      !match_bytes(s_bdc + 0xcd, "e8 ?? ?? ?? ??") ||
      !match_bytes(s_bdc + 0xd6, "38 83 00 03 00 00 74 08 8b 83 38 02 00 00 eb 06 8b 83 34 02 00 00") ||
      !match_bytes(s_bdc + 0xf0, "8b 47 48 85 c0") ||
      !match_bytes(s_bdc + 0x100, "e8 ?? ?? ?? ??") ||
      !match_bytes(s_bdc + 0x105, "48 89 47 38")) {
    log_msg(kTag, "BeginDeferredCulling layout cross-check failed");
    return false;
  }
  g_culling_views_name = reinterpret_cast<const std::uint16_t*>(rel32_target(s_bdc + 0x62));
  if (g_culling_views_name[0] != 'I' || g_culling_views_name[1] != 'n' ||
      g_culling_views_name[2] != 's' || g_culling_views_name[3] != 't') {
    log_msg(kTag, "CullingViews buffer name cross-check failed");
    return false;
  }
  g_fn_create_structured_buffer = reinterpret_cast<CreateStructBufFn>(rel32_target(s_bdc + 0xa2));
  g_allow_batched_ptr = reinterpret_cast<const std::int32_t*>(rel32_target(s_bdc + 0xc6) + 1);
  g_fn_is_immediate_mode = reinterpret_cast<IsImmModeFn>(rel32_target(s_bdc + 0xce));
  g_fn_create_deferred_context = reinterpret_cast<CreateDeferredCtxFn>(rel32_target(s_bdc + 0x101));

  if (!match_bytes(s_rpv + 0x56, "e8 ?? ?? ?? ??") ||
      !match_bytes(s_rpv + 0xab, "e8 ?? ?? ?? ??") ||
      !match_bytes(s_rpv + 0x11b, "e8 ?? ?? ?? ??") ||
      !match_bytes(s_rpv + 0x133, "e8 ?? ?? ?? ??") ||
      !match_bytes(s_rpv + 0x177, "e8 ?? ?? ?? ??") ||
      !match_bytes(s_rpv + 0x1cb, "e8 ?? ?? ?? ??") ||
      !match_bytes(s_rpv + 0x207, "e8 ?? ?? ?? ??") ||
      !match_bytes(s_rpv + 0x24f, "e8 ?? ?? ?? ??") ||
      rel32_target(s_rpv + 0x1cc) != rel32_target(s_rpv + 0x250)) {
    log_msg(kTag, "RPV internal call cross-check failed");
    return false;
  }

  g_fn_clear_ds = reinterpret_cast<ClearDsFn>(rel32_target(s_rpv + 0x57));
  g_fn_render_prepass = reinterpret_cast<RenderPrepassFn>(rel32_target(s_rpv + 0xac));
  g_fn_render_vel = reinterpret_cast<RenderVelFn>(rel32_target(s_rpv + 0x11c));
  if (!match_bytes(reinterpret_cast<std::uintptr_t>(g_fn_render_vel) + 0x7c, "ba 40 65 00 00") ||
      !match_bytes(reinterpret_cast<std::uintptr_t>(g_fn_render_vel) + 0x137, "8b b0 8c 03 00 00")) {
    log_msg(kTag, "Velocity MaxNumDraws offset cross-check failed");
    return false;
  }
  g_fn_wait_nanite_bins = reinterpret_cast<WaitTaskFn>(rel32_target(s_rpv + 0x134));
  g_fn_render_nanite = reinterpret_cast<RenderNaniteFn>(rel32_target(s_rpv + 0x178));
  g_fn_resolve_depth = reinterpret_cast<ResolveDepthFn>(rel32_target(s_rpv + 0x1cc));
  g_fn_create_st_ub = reinterpret_cast<CreateStUbFn>(rel32_target(s_rpv + 0x208));
  g_fn_build_hzb = reinterpret_cast<BuildHzbFn>(rel32_target(s_hzb + 0x1d));

  std::uintptr_t cdc_call = s_cdc + 0x0b;
  g_orig_reg_ext = reinterpret_cast<RegExtFn>(rel32_target(cdc_call + 1));
  g_ret_render_bdc = s_rbdc + 0x16;
  g_ret_main_rpv = s_mrpv + 0x1e;

  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, s_bdc, 256);
  if (!cave) return false;

  void *tr_bdc = nullptr, *tr_rpv = nullptr, *tr_emit = nullptr, *tr_occ = nullptr;
  if (!make_entry_hook(s_bdc, 8, reinterpret_cast<const void*>(&hook_bdc), cave + 0, g_patch_bdc, &tr_bdc) ||
      !make_entry_hook(s_rpv, 5, reinterpret_cast<const void*>(&hook_rpv), cave + 48, g_patch_rpv, &tr_rpv) ||
      !make_entry_hook(s_emit, 8, reinterpret_cast<const void*>(&hook_emit_depth), cave + 96, g_patch_emit, &tr_emit) ||
      !make_entry_hook(s_occ, 5, reinterpret_cast<const void*>(&hook_is_occ), cave + 144, g_patch_isocc, &tr_occ)) {
    log_msg(kTag, "entry trampoline build failed");
    return false;
  }
  g_orig_bdc = reinterpret_cast<BdcFn>(tr_bdc);
  g_orig_rpv = reinterpret_cast<RpvFn>(tr_rpv);
  g_orig_emit = reinterpret_cast<EmitDepthFn>(tr_emit);
  g_orig_isocc = reinterpret_cast<IsOccFn>(tr_occ);

  std::uint8_t* cdc_stub = cave + 192;
  auto reg_addr = reinterpret_cast<std::uintptr_t>(&hook_cdc_reg_ext);
  cdc_stub[0] = 0x48;
  cdc_stub[1] = 0xb8;
  std::memcpy(cdc_stub + 2, &reg_addr, 8);
  cdc_stub[10] = 0xff;
  cdc_stub[11] = 0xe0;

  if (!NearCodeSlab::seal_rx(cave, 256)) return false;
  if (!prepare_call_redirect(cdc_call + 1, cdc_stub, g_patch_cdc)) {
    log_msg(kTag, "cdc call redirect failed");
    return false;
  }

  g_ready = 1;
  log_msg(kTag, "ready bdc=%p rpv=%p emit=%p cdc=%p occ=%p hzb=%p",
          reinterpret_cast<void*>(s_bdc), reinterpret_cast<void*>(s_rpv),
          reinterpret_cast<void*>(s_emit), reinterpret_cast<void*>(cdc_call),
          reinterpret_cast<void*>(s_occ), reinterpret_cast<void*>(g_fn_build_hzb));
  return true;
}

void poll_config() {
  g_cfg_stats.store(config_int("NaniteCurrentHZBCull", "Stats", 0) != 0, std::memory_order_relaxed);
  int md = config_int("NaniteCurrentHZBCull", "MinDraws", 64);
  g_cfg_min_draws.store(md < 0 ? 0 : md, std::memory_order_relaxed);
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    PatchTransaction tx;
    if (!tx.apply(kTag, g_patch_isocc) || !tx.apply(kTag, g_patch_cdc) ||
        !tx.apply(kTag, g_patch_emit) || !tx.apply(kTag, g_patch_rpv)) {
      return 0;
    }
    g_enabled.store(true, std::memory_order_release);
    if (!tx.apply(kTag, g_patch_bdc)) {
      g_enabled.store(false, std::memory_order_release);
      return 0;
    }
    tx.commit();
    return 1;
  }
  g_enabled.store(false, std::memory_order_release);
  if (!restore_patch8(kTag, g_patch_bdc)) return -1;
  for (int i = 0; i < 50 && (g_bdc_entered.load(std::memory_order_acquire) != 0 ||
                             g_in_flight.load(std::memory_order_acquire) != 0); ++i) {
    Sleep(1);
  }
  if (g_bdc_entered.load(std::memory_order_acquire) != 0 ||
      g_in_flight.load(std::memory_order_acquire) != 0) {
    // Keep downstream hooks intact while deferred BeginDeferredCulling work is still in flight.
    log_msg(kTag, "deferring hook teardown while %d frame(s) remain in flight",
            g_in_flight.load(std::memory_order_acquire));
    return -1;
  }
  bool ok = restore_patch8(kTag, g_patch_rpv);
  ok = restore_patch8(kTag, g_patch_emit) && ok;
  ok = restore_patch8(kTag, g_patch_cdc) && ok;
  ok = restore_patch8(kTag, g_patch_isocc) && ok;
  return ok ? 0 : 1;
}

void report_stats(FILE* f) {
  if (!g_cfg_stats.load(std::memory_order_relaxed)) return;
  std::fprintf(f,
               "[NaniteCurrentHZBCull]\nFramesReordered=%lld\nHZBInjected=%lld\n"
               "SkippedLowDraws=%lld\nFallbackOtherCaller=%lld\nFallbackPrecond=%lld\n"
               "FallbackNoHZB=%lld\nEarlyFlush=%lld\n",
               static_cast<long long>(g_st_frames_reordered.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_hzb_injected.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_skipped_low_draws.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_fallback_other_caller.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_fallback_precond.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_fallback_no_hzb.load(std::memory_order_relaxed)),
               static_cast<long long>(g_st_early_flush.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = "NaniteCurrentHZBCull",
        .subsystem = "Nanite",
        .summary = "Build current-frame Nanite-only FurthestHZB before non-Nanite instance culling",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_on = true,
    },
    set_enabled,
    poll_config,
    report_stats,
};

} // namespace

void register_nanite_current_hzb_cull() { register_patch(&g_patch); }

// Unit-test harness verifying that NaniteCurrentHZBCull snapshots CullingViews at
// BeginDeferredCulling, never mutates mgr->CullingViews (even after async AllocateViews
// reallocates and frees the old buffer), and restores CullingIntermediate.CullingViews.
bool test_nanite_current_hzb_cull_snapshot() {
  struct StubState {
    int csb_calls = 0;
    int cdc_calls = 0;
    void* last_cdc_views_buf = nullptr;
    std::int32_t last_cdc_num_views = -1;
    std::uint8_t upload_bytes[2][kPackedViewSize]{};
    std::uint32_t upload_num[2]{};
    std::uint8_t upload_flags[2]{};
    int token_stock = 0x1111;
    int token_patched = 0x2222;
    int token_ctx = 0x3333;
  };
  static StubState s_st;
  s_st = {};
  static std::int32_t s_allow = 1;

  auto saved_csb = g_fn_create_structured_buffer;
  auto saved_imm = g_fn_is_immediate_mode;
  auto saved_cdc = g_fn_create_deferred_context;
  auto saved_name = g_culling_views_name;
  auto saved_allow = g_allow_batched_ptr;

  g_culling_views_name = kHzbName;
  g_allow_batched_ptr = &s_allow;
  g_fn_is_immediate_mode = +[]() -> std::uint8_t { return 0; };
  g_fn_create_structured_buffer = +[](void*, const std::uint16_t*, std::uint32_t elem_sz,
                                      std::uint32_t num_el, const void* data,
                                      std::uint64_t total_sz, std::uint8_t flags) -> void* {
    if (elem_sz != kPackedViewSize || total_sz != static_cast<std::uint64_t>(num_el) * kPackedViewSize) {
      return nullptr;
    }
    int idx = s_st.csb_calls++;
    if (idx < 2) {
      s_st.upload_num[idx] = num_el;
      s_st.upload_flags[idx] = flags;
      if (num_el >= 1 && data) std::memcpy(s_st.upload_bytes[idx], data, kPackedViewSize);
    }
    return idx == 0 ? static_cast<void*>(&s_st.token_stock) : static_cast<void*>(&s_st.token_patched);
  };
  g_fn_create_deferred_context = +[](void*, void*, void* mgr) -> void* {
    auto* m = static_cast<const std::uint8_t*>(mgr);
    ++s_st.cdc_calls;
    s_st.last_cdc_views_buf = *reinterpret_cast<void* const*>(m + 0x00);
    s_st.last_cdc_num_views = *reinterpret_cast<const std::int32_t*>(m + 0x08);
    return &s_st.token_ctx;
  };

  alignas(16) std::uint8_t mgr[0x80]{};
  alignas(16) std::uint8_t gpuscene[0x400]{};
  gpuscene[0x37c] = 1; // bIsEnabled
  *reinterpret_cast<std::int32_t*>(gpuscene + 0x234) = 42; // NumInstances

  // Simulate initial CullingViews allocation (4 * 0x380 -> 3,632 B Binned2 block)
  alignas(16) std::uint8_t old_buf[kPackedViewSize]{};
  for (std::size_t i = 0; i < kPackedViewSize; ++i) old_buf[i] = static_cast<std::uint8_t>((i * 7 + 3) & 0xff);
  std::int32_t rect[4] = {10, 20, 1930, 1100};
  std::memcpy(old_buf + 0x280, rect, 16);

  *reinterpret_cast<std::int32_t*>(mgr + 0x48) = 1; // NumRegisteredViews
  *reinterpret_cast<std::uint8_t**>(mgr + 0x50) = old_buf;
  *reinterpret_cast<std::int32_t*>(mgr + 0x58) = 1;

  bool ok = capture_and_flush_views_at_bdc(mgr, reinterpret_cast<void*>(0x1000));
  ok = ok && s_st.csb_calls == 1 && s_st.upload_num[0] == 1 && s_st.upload_flags[0] == 0;
  ok = ok && (*reinterpret_cast<void**>(mgr + 0x00) == &s_st.token_stock);
  ok = ok && (*reinterpret_cast<std::int32_t*>(mgr + 0x08) == 1);

  // Simulate async shadow AllocateViews reallocating mgr->CullingViews to new_buf,
  // incrementing NumRegisteredViews, AND another thread reusing old_buf for OneFrameIdTable!
  alignas(16) std::uint8_t new_buf[kPackedViewSize]{};
  std::memcpy(new_buf, old_buf, kPackedViewSize);
  alignas(16) std::uint8_t reused_sentinel[kPackedViewSize]{};
  std::memset(reused_sentinel, 0xa5, kPackedViewSize);
  std::memcpy(old_buf, reused_sentinel, kPackedViewSize);
  *reinterpret_cast<std::uint8_t**>(mgr + 0x50) = new_buf;
  *reinterpret_cast<std::int32_t*>(mgr + 0x48) = 7; // shadow workers bumped NumRegisteredViews
  *reinterpret_cast<std::int32_t*>(mgr + 0x58) = 12;

  int fake_hzb = 1;
  run_deferred_context_with_current_hzb(mgr, reinterpret_cast<void*>(0x1000), gpuscene, &fake_hzb, 1);

  // 1. Reused old_buf (OneFrameIdTable) MUST be 100% untouched
  ok = ok && (std::memcmp(old_buf, reused_sentinel, kPackedViewSize) == 0);
  // 2. Reallocated new_buf (mgr->CullingViews) MUST be 100% untouched (stock PrevViewMatrices preserved)
  ok = ok && (std::memcmp(new_buf, s_st.upload_bytes[0], kPackedViewSize) == 0);
  // 3. Patched buffer was uploaded with current-frame matrices and passed to CreateDeferredContext
  ok = ok && s_st.csb_calls == 2 && s_st.upload_num[1] == 1 && s_st.upload_flags[1] == 0;
  ok = ok && (std::memcmp(s_st.upload_bytes[1] + 0x180, s_st.upload_bytes[0] + 0x080, 0x100) == 0);
  std::int32_t expected_hr[4] = {0, 0, 1920, 1080};
  ok = ok && (std::memcmp(s_st.upload_bytes[1] + 0x350, expected_hr, 16) == 0);
  ok = ok && s_st.cdc_calls == 1 && s_st.last_cdc_views_buf == &s_st.token_patched && s_st.last_cdc_num_views == 1;
  // 4. mgr->CullingIntermediate.CullingViews restored to stock_buf and DeferredContext written
  ok = ok && (*reinterpret_cast<void**>(mgr + 0x00) == &s_st.token_stock);
  ok = ok && (*reinterpret_cast<void**>(mgr + 0x38) == &s_st.token_ctx);

  // 5. Fallback path (no HZB) uses stock_buf without calling CreateStructuredBuffer or touching mgr+0x50
  *reinterpret_cast<void**>(mgr + 0x38) = nullptr;
  run_deferred_context_with_current_hzb(mgr, reinterpret_cast<void*>(0x1000), gpuscene, nullptr, 1);
  ok = ok && s_st.csb_calls == 2 && s_st.cdc_calls == 2 && s_st.last_cdc_views_buf == &s_st.token_stock;
  ok = ok && (std::memcmp(old_buf, reused_sentinel, kPackedViewSize) == 0);
  ok = ok && (std::memcmp(new_buf, s_st.upload_bytes[0], kPackedViewSize) == 0);

  tls_pending = {};
  tls_snap_extra.clear();
  g_fn_create_structured_buffer = saved_csb;
  g_fn_is_immediate_mode = saved_imm;
  g_fn_create_deferred_context = saved_cdc;
  g_culling_views_name = saved_name;
  g_allow_batched_ptr = saved_allow;
  return ok;
}

} // namespace ep::patches
