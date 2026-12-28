// NaniteRasterBatch: deduplicate per-bin PSO/pass/view state and guard PSO validation in Nanite
// DispatchSW and DispatchHW non-bundle loops.
// Structural pattern + prologue + vtable verification supports both GOG 1.2.1 and Steam 1.2.1
// without hardcoded build RVAs, while folding skipped PSO bind counts atomically into FPipelineStateStats.

#include "engine/nanite.hpp"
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

constexpr const char* kTag = "NaniteRasterBatch";

struct NaniteRuntime {
  void* (*get_shader_slow)(void* resource, std::int32_t idx, std::uint8_t critical) = nullptr;
  void (*set_cs_pso)(void* cmdlist, void* shader_rhi) = nullptr;
  std::uint32_t (*check_pso_cache)(void* shader_rhi) = nullptr;
  void (*check_cs_pso_cache)(void* shader_rhi, std::uint32_t result, const void* mat_proxy, std::int32_t pso_idx) = nullptr;
  std::uint8_t (*is_full_validation)() = nullptr;
  void (*check_full_pso)(const void* pso_init, std::uint32_t res, const void* mat_proxy,
                         const void* vf_type, const void* unused, std::int32_t pso_idx) = nullptr;
  void (*set_gfx_pso)(void* cmdlist, const void* pso_init, std::uint32_t stencil_ref,
                      std::uint32_t apply_rt, std::uint8_t use_collector) = nullptr;
  ue::FBatchedShaderParams* (*get_scratch_params)(void* cmdlist) = nullptr;
  const void* (*get_pass_meta)() = nullptr;
  void (*set_shader_params)(ue::FBatchedShaderParams* bp, const void* shader, const void* meta, const void* params) = nullptr;
  void (*set_view_params)(const void* shader, ue::FBatchedShaderParams* bp, const void* view, const void* view_ub) = nullptr;
  void (*set_mat_params)(const void* shader, ue::FBatchedShaderParams* bp, const void* mat_proxy,
                         const void* material, const void* scene) = nullptr;
  void (*alloc_cmd_grow)(void* cmdlist, std::uint32_t bytes) = nullptr;
  void (*collect_uavs_to_unset)(ue::TArray<std::uint32_t>* unbinds, const void* shader) = nullptr;
  void (*resize_unbind_array)(ue::TArray<std::uint32_t>* unbinds, std::int32_t new_max) = nullptr;

  void* vt_set_cs_pso = nullptr;
  void* vt_set_gfx_pso = nullptr;
  void* vt_root_constants = nullptr;
  void* vt_batched_cs = nullptr;
  void* vt_batched_gfx = nullptr;
  void* vt_dispatch_indirect_cs = nullptr;
  void* vt_draw_prim_indirect = nullptr;
  void* vt_dispatch_indirect_ms = nullptr;
  void* vt_unbind_cs = nullptr;

  const volatile std::uint8_t* g_root_constants = nullptr;
  const volatile std::uint8_t* g_needs_unbind_uavs = nullptr;
  const volatile std::int32_t* g_pso_validation = nullptr;
  void* const* g_cm_cw = nullptr;
  void* const* g_cm_none = nullptr;
  const void* g_nanite_vf_type = nullptr;
};

NaniteRuntime g_rt{};
std::atomic<bool> g_cfg_stats{false};
std::atomic<std::int64_t> g_sw_bins{0}, g_sw_reused{0}, g_sw_mat_skip{0}, g_sw_val_skip{0};
std::atomic<std::int64_t> g_sw_unbind_skip{0}, g_sw_pso_tracked{0}, g_sw_fallback{0};
std::atomic<std::int64_t> g_hw_bins{0}, g_hw_reused{0}, g_hw_vs_skip{0}, g_hw_ps_skip{0};
std::atomic<std::int64_t> g_hw_pso_tracked{0}, g_hw_fallback{0};

inline void stat_inc(std::atomic<std::int64_t>& s) {
  if (g_cfg_stats.load(std::memory_order_relaxed)) s.fetch_add(1, std::memory_order_relaxed);
}

inline void* rhi_alloc_cmd(ue::FRHICmdListRaw* cl, std::size_t size) {
  std::uintptr_t cur = (cl->cur + 7u) & ~std::uintptr_t(7u);
  if (cur + size > cl->end) {
    g_rt.alloc_cmd_grow(cl, static_cast<std::uint32_t>(size + 8u));
    cur = (cl->cur + 7u) & ~std::uintptr_t(7u);
  }
  cl->cur = cur + size;
  cl->num_commands += 1u;
  void** tail = cl->command_link;
  *tail = reinterpret_cast<void*>(cur);
  auto* next_slot = reinterpret_cast<void**>(cur + 8);
  *next_slot = nullptr;
  cl->command_link = next_slot;
  return reinterpret_cast<void*>(cur);
}

inline void* rhi_alloc_bytes_align2(ue::FRHICmdListRaw* cl, std::size_t bytes) {
  std::uintptr_t cur = (cl->cur + 1u) & ~std::uintptr_t(1u);
  if (cur + bytes > cl->end) {
    g_rt.alloc_cmd_grow(cl, static_cast<std::uint32_t>(bytes + 2u));
    cur = (cl->cur + 1u) & ~std::uintptr_t(1u);
  }
  cl->cur = cur + bytes;
  return reinterpret_cast<void*>(cur);
}

inline void* resolve_shader_rhi(const ue::FShaderRefRaw* ref) {
  const auto* shader = static_cast<const std::uint8_t*>(ref->shader);
  if (!shader || !ref->shader_map) return nullptr;
  const auto* map = static_cast<const std::uint8_t*>(ref->shader_map);
  void* res = *reinterpret_cast<void* const*>(map + 8);
  std::int32_t idx = *reinterpret_cast<const std::int32_t*>(shader + 0xd4);
  void* const* arr = *reinterpret_cast<void* const* const*>(static_cast<const std::uint8_t*>(res) + 0x40);
  void* rhi = arr[idx];
  if (!rhi) rhi = g_rt.get_shader_slow(res, idx, 1);
  return rhi;
}

inline void emit_root_constants(ue::FRHICmdListRaw* cl, const void* params) {
  auto* cmd = static_cast<ue::FRHICmdRootConstants*>(rhi_alloc_cmd(cl, sizeof(ue::FRHICmdRootConstants)));
  cmd->vt = g_rt.vt_root_constants;
  std::memcpy(cmd->constants, static_cast<const std::uint8_t*>(params) + 0x50, 16);
}

inline void emit_indirect(ue::FRHICmdListRaw* cl, void* vtable, void* indirect_buf, std::uint32_t offset) {
  auto* cmd = static_cast<ue::FRHICmdIndirect*>(rhi_alloc_cmd(cl, sizeof(ue::FRHICmdIndirect)));
  cmd->vt = vtable;
  cmd->indirect_buf = indirect_buf;
  cmd->offset = offset;
}

inline void emit_unset_uavs(ue::FRHICmdListRaw* cl, const void* shader, void* shader_rhi) {
  if (!*g_rt.g_needs_unbind_uavs || !shader || !shader_rhi) return;
  auto* arr = &cl->scratch_unbinds;
  if (arr->num > 0) {
    std::int32_t max_val = arr->max;
    arr->num = 0;
    if (max_val < 0) g_rt.resize_unbind_array(arr, 0);
  }
  g_rt.collect_uavs_to_unset(arr, shader);
  std::int32_t count = arr->num;
  if (count <= 0) return;
  if (*g_rt.g_needs_unbind_uavs && arr->data != nullptr) {
    auto* cmd = static_cast<ue::FRHICmdShaderUnbinds*>(rhi_alloc_cmd(cl, sizeof(ue::FRHICmdShaderUnbinds)));
    std::size_t bytes = static_cast<std::size_t>(count) * 4u;
    void* dst = rhi_alloc_bytes_align2(cl, bytes);
    std::memcpy(dst, arr->data, bytes);
    cmd->vt = g_rt.vt_unbind_cs;
    cmd->shader = shader_rhi;
    cmd->unbinds_ptr = dst;
    cmd->unbinds_num = count;
    cmd->pad = 0;
  }
  std::int32_t max_val = arr->max;
  arr->num = 0;
  if (max_val < 0) g_rt.resize_unbind_array(arr, 0);
}

inline void flush_batched_params(ue::FRHICmdListRaw* cl, void* vtable, void* shader_rhi, ue::FBatchedShaderParams* bp) {
  if (bp->bindless_num + bp->res_num + bp->params_num <= 0) return;
  auto* cmd = static_cast<ue::FRHICmdBatchedParams*>(rhi_alloc_cmd(cl, sizeof(ue::FRHICmdBatchedParams)));
  cmd->vt = vtable;
  cmd->shader = shader_rhi;
  std::memcpy(&cmd->params_data_ptr, &bp->params_data_ptr, 64);
  std::memset(&bp->params_data_ptr, 0, 64);
}

inline bool shader_rhi_is_non_bindless(const void* shader_rhi, bool is_compute) {
  if (!shader_rhi) return false;
  if (is_compute) {
    auto* s = static_cast<const ue::FD3D12ComputeShaderView*>(shader_rhi);
    return s->frequency == 5u && (s->usage_flags & 0x06u) == 0u;
  }
  auto* s = static_cast<const ue::FD3D12GraphicsShaderView*>(shader_rhi);
  return s->frequency <= 4u && (s->usage_flags & 0x06u) == 0u;
}

inline bool inspect_emitted_pso(void** tail_before, void** tail_after, const void* expected_vt, void** stats_out) {
  *stats_out = nullptr;
  if (!tail_after || tail_after == tail_before) return false;
  const auto* cmd = reinterpret_cast<const std::uint8_t*>(tail_after) - 8;
  if (*reinterpret_cast<void* const*>(cmd) != expected_vt) return false;
  const auto* pso = *reinterpret_cast<const std::uint8_t* const*>(cmd + 0x10);
  if (!pso) return false;
  *stats_out = *reinterpret_cast<void* const*>(pso + 8);
  return true;
}

inline void flush_pso_bind_count(void* stats, std::int64_t skipped_binds) {
  if (stats && skipped_binds > 0) {
    __atomic_add_fetch(reinterpret_cast<volatile std::int64_t*>(static_cast<std::uint8_t*>(stats) + 0x18),
                       skipped_binds, __ATOMIC_RELAXED);
  }
}

int sw_loop(void* ctx, void* cmdlist_ptr, void* list_ptr, void* view,
            std::int32_t pso_idx, void* params, std::uint8_t patches) {
  if (!*g_rt.g_root_constants) {
    stat_inc(g_sw_fallback);
    return 0;
  }
  auto* list = static_cast<const ue::FDispatchListRaw*>(list_ptr);
  if (list->num <= 0) return 1;

  auto* cl = static_cast<ue::FRHICmdListRaw*>(cmdlist_ptr);
  const auto* passes_base = *reinterpret_cast<const std::uint8_t* const*>(static_cast<const std::uint8_t*>(ctx) + 0x30);
  const void* pass_meta = g_rt.get_pass_meta();
  const auto* view_family = *reinterpret_cast<const std::uint8_t* const*>(static_cast<const std::uint8_t*>(view) + 0x08);
  const void* scene = *reinterpret_cast<const void* const*>(view_family + 0x40);
  const void* view_ub = static_cast<const std::uint8_t*>(view) + 0x18;
  const auto* indirect_rdg = *reinterpret_cast<const std::uint8_t* const*>(static_cast<const std::uint8_t*>(params) + 0xe0);
  void* indirect_buf = *reinterpret_cast<void* const*>(indirect_rdg + 0x10);
  bool needs_unbind = *g_rt.g_needs_unbind_uavs != 0;

  const void* prev_shader = nullptr;
  void* prev_rhi = nullptr;
  const void* prev_mat_proxy = nullptr;
  const void* prev_mat = nullptr;
  void* prev_pso_stats = nullptr;
  std::int64_t run_skipped_binds = 0;
  bool can_reuse = false;
  bool uav_pending = false;

  for (std::int32_t i = 0; i < list->num; ++i) {
    stat_inc(g_sw_bins);
    const std::uint8_t* pass = passes_base + static_cast<std::size_t>(list->data[i]) * 0xc0u;
    std::uint32_t raster_bin = *reinterpret_cast<const std::uint32_t*>(pass + 0xb8);
    std::uint32_t indirect_off = *reinterpret_cast<const std::uint32_t*>(pass + 0xb4);
    auto* pass_data = reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(params) + 0x50);
    pass_data[0] = raster_bin;
    pass_data[1] = 0;
    pass_data[2] = 0;
    pass_data[3] = 0;

    const auto* ref = reinterpret_cast<const ue::FShaderRefRaw*>(pass + (patches ? 0x40u : 0x30u));
    const void* shader = ref->shader;
    void* shader_rhi = resolve_shader_rhi(ref);
    const void* mat_proxy = *reinterpret_cast<const void* const*>(pass + 0x88);
    const void* material = *reinterpret_cast<const void* const*>(pass + 0xa0);

    std::int32_t val_mode = *g_rt.g_pso_validation;
    bool reuse_this = can_reuse && shader && shader_rhi && shader == prev_shader && shader_rhi == prev_rhi;

    if (!reuse_this) {
      flush_pso_bind_count(prev_pso_stats, run_skipped_binds);
      run_skipped_binds = 0;
      prev_pso_stats = nullptr;
      if (uav_pending) {
        emit_unset_uavs(cl, prev_shader, prev_rhi);
        uav_pending = false;
      }
      void** tail_before = cl->command_link;
      g_rt.set_cs_pso(cl, shader_rhi);
      void** tail_after = cl->command_link;
      void* pso_stats = nullptr;
      bool pso_ok = inspect_emitted_pso(tail_before, tail_after, g_rt.vt_set_cs_pso, &pso_stats);
      if (pso_stats) stat_inc(g_sw_pso_tracked);

      if (val_mode) {
        std::uint32_t res = g_rt.check_pso_cache(shader_rhi);
        g_rt.check_cs_pso_cache(shader_rhi, res, mat_proxy, pso_idx);
      } else {
        stat_inc(g_sw_val_skip);
      }
      emit_root_constants(cl, params);

      ue::FBatchedShaderParams* bp = g_rt.get_scratch_params(cl);
      g_rt.set_shader_params(bp, shader, pass_meta, params);
      bool pass_safe = (bp->params_num == 0 && bp->bindless_num == 0);
      g_rt.set_view_params(shader, bp, view, view_ub);
      g_rt.set_mat_params(shader, bp, mat_proxy, material, scene);
      bool all_safe = pso_ok && pass_safe &&
                      (bp->params_num == 0 && bp->bindless_num == 0) &&
                      shader_rhi_is_non_bindless(shader_rhi, true);
      flush_batched_params(cl, g_rt.vt_batched_cs, shader_rhi, bp);
      emit_indirect(cl, g_rt.vt_dispatch_indirect_cs, indirect_buf, indirect_off);

      if (needs_unbind) {
        if (all_safe) uav_pending = true;
        else emit_unset_uavs(cl, shader, shader_rhi);
      }

      prev_shader = shader;
      prev_rhi = shader_rhi;
      prev_mat_proxy = mat_proxy;
      prev_mat = material;
      prev_pso_stats = all_safe ? pso_stats : nullptr;
      can_reuse = all_safe;
    } else {
      stat_inc(g_sw_reused);
      run_skipped_binds++;
      if (uav_pending) stat_inc(g_sw_unbind_skip);
      if (val_mode) {
        std::uint32_t res = g_rt.check_pso_cache(shader_rhi);
        g_rt.check_cs_pso_cache(shader_rhi, res, mat_proxy, pso_idx);
      } else {
        stat_inc(g_sw_val_skip);
      }
      emit_root_constants(cl, params);

      if (mat_proxy != nullptr && mat_proxy == prev_mat_proxy && material == prev_mat) {
        stat_inc(g_sw_mat_skip);
      } else {
        ue::FBatchedShaderParams* bp = g_rt.get_scratch_params(cl);
        g_rt.set_mat_params(shader, bp, mat_proxy, material, scene);
        if (bp->params_num != 0 || bp->bindless_num != 0) can_reuse = false;
        flush_batched_params(cl, g_rt.vt_batched_cs, shader_rhi, bp);
        prev_mat_proxy = mat_proxy;
        prev_mat = material;
      }
      emit_indirect(cl, g_rt.vt_dispatch_indirect_cs, indirect_buf, indirect_off);
    }
  }
  flush_pso_bind_count(prev_pso_stats, run_skipped_binds);
  if (uav_pending) emit_unset_uavs(cl, prev_shader, prev_rhi);
  return 1;
}

int hw_loop(void* ctx, void* cmdlist_ptr, void* list_ptr, void* view, void* pso_init,
            void* params, std::int32_t pso_idx, std::uint8_t hw_path) {
  if (!*g_rt.g_root_constants) {
    stat_inc(g_hw_fallback);
    return 0;
  }
  auto* list = static_cast<const ue::FDispatchListRaw*>(list_ptr);
  if (list->num <= 0) return 1;

  auto* cl = static_cast<ue::FRHICmdListRaw*>(cmdlist_ptr);
  const auto* passes_base = *reinterpret_cast<const std::uint8_t* const*>(static_cast<const std::uint8_t*>(ctx) + 0x30);
  const void* pass_meta = g_rt.get_pass_meta();
  const auto* view_family = *reinterpret_cast<const std::uint8_t* const*>(static_cast<const std::uint8_t*>(view) + 0x08);
  const void* scene = *reinterpret_cast<const void* const*>(view_family + 0x40);
  const void* view_ub = static_cast<const std::uint8_t*>(view) + 0x18;
  const auto* indirect_rdg = *reinterpret_cast<const std::uint8_t* const*>(static_cast<const std::uint8_t*>(params) + 0xe0);
  void* indirect_buf = *reinterpret_cast<void* const*>(indirect_rdg + 0x10);
  bool is_mesh = static_cast<std::uint8_t>(hw_path - 2u) <= 2u;
  void* indirect_vt = is_mesh ? g_rt.vt_dispatch_indirect_ms : g_rt.vt_draw_prim_indirect;

  std::uint8_t prev_two_sided = 0xffu;
  const void* prev_vs = nullptr;
  void* prev_vs_rhi = nullptr;
  const void* prev_ps = nullptr;
  void* prev_ps_rhi = nullptr;
  const void* prev_v_proxy = nullptr;
  const void* prev_v_mat = nullptr;
  const void* prev_p_proxy = nullptr;
  const void* prev_p_mat = nullptr;
  void* prev_pso_stats = nullptr;
  std::int64_t run_skipped_binds = 0;
  bool can_reuse = false;

  for (std::int32_t i = 0; i < list->num; ++i) {
    stat_inc(g_hw_bins);
    const std::uint8_t* pass = passes_base + static_cast<std::size_t>(list->data[i]) * 0xc0u;
    std::uint32_t raster_bin = *reinterpret_cast<const std::uint32_t*>(pass + 0xb8);
    std::uint32_t indirect_off = *reinterpret_cast<const std::uint32_t*>(pass + 0xb4) + 0x10u;
    auto* pass_data = reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(params) + 0x50);
    pass_data[0] = raster_bin;
    pass_data[1] = 0;
    pass_data[2] = 0;
    pass_data[3] = 0;

    std::uint8_t two_sided = *(pass + 0x68) & 1u;
    const auto* vs_ref = reinterpret_cast<const ue::FShaderRefRaw*>(pass + (is_mesh ? 0x20u : 0x10u));
    const auto* ps_ref = reinterpret_cast<const ue::FShaderRefRaw*>(pass);
    const void* vs_shader = vs_ref->shader;
    void* vs_rhi = resolve_shader_rhi(vs_ref);
    const void* ps_shader = ps_ref->shader;
    void* ps_rhi = resolve_shader_rhi(ps_ref);

    const void* v_proxy = *reinterpret_cast<const void* const*>(pass + 0x78);
    const void* v_mat = *reinterpret_cast<const void* const*>(pass + 0x90);
    const void* p_proxy = *reinterpret_cast<const void* const*>(pass + 0x80);
    const void* p_mat = *reinterpret_cast<const void* const*>(pass + 0x98);

    bool full_val = (*g_rt.g_pso_validation != 0) && g_rt.is_full_validation();
    bool reuse_this = can_reuse && !full_val && two_sided == prev_two_sided &&
                      vs_shader && vs_rhi && ps_shader && ps_rhi &&
                      vs_shader == prev_vs && vs_rhi == prev_vs_rhi &&
                      ps_shader == prev_ps && ps_rhi == prev_ps_rhi;

    if (!reuse_this) {
      flush_pso_bind_count(prev_pso_stats, run_skipped_binds);
      run_skipped_binds = 0;
      prev_pso_stats = nullptr;

      auto* pso_bytes = static_cast<std::uint8_t*>(pso_init);
      *reinterpret_cast<void**>(pso_bytes + 0x38) = two_sided ? *g_rt.g_cm_none : *g_rt.g_cm_cw;
      *reinterpret_cast<void**>(pso_bytes + (is_mesh ? 0x18u : 0x08u)) = vs_rhi;
      *reinterpret_cast<void**>(pso_bytes + 0x10) = ps_rhi;
      if (full_val) {
        const void* raster_mat = *reinterpret_cast<const void* const*>(pass + 0x50);
        g_rt.check_full_pso(pso_init, 0, raster_mat, g_rt.g_nanite_vf_type, nullptr, pso_idx);
      }
      void** tail_before = cl->command_link;
      g_rt.set_gfx_pso(cl, pso_init, 0, 1, 1);
      void** tail_after = cl->command_link;
      void* pso_stats = nullptr;
      bool pso_ok = inspect_emitted_pso(tail_before, tail_after, g_rt.vt_set_gfx_pso, &pso_stats);
      if (pso_stats) stat_inc(g_hw_pso_tracked);

      ue::FBatchedShaderParams* bp_vs = g_rt.get_scratch_params(cl);
      g_rt.set_shader_params(bp_vs, vs_shader, pass_meta, params);
      bool vs_safe = (bp_vs->params_num == 0 && bp_vs->bindless_num == 0);
      g_rt.set_view_params(vs_shader, bp_vs, view, view_ub);
      g_rt.set_mat_params(vs_shader, bp_vs, v_proxy, v_mat, scene);
      vs_safe = vs_safe && (bp_vs->params_num == 0 && bp_vs->bindless_num == 0) &&
                shader_rhi_is_non_bindless(vs_rhi, false);
      flush_batched_params(cl, g_rt.vt_batched_gfx, vs_rhi, bp_vs);

      ue::FBatchedShaderParams* bp_ps = g_rt.get_scratch_params(cl);
      g_rt.set_shader_params(bp_ps, ps_shader, pass_meta, params);
      bool ps_safe = (bp_ps->params_num == 0 && bp_ps->bindless_num == 0);
      g_rt.set_view_params(ps_shader, bp_ps, view, view_ub);
      g_rt.set_mat_params(ps_shader, bp_ps, p_proxy, p_mat, scene);
      ps_safe = ps_safe && (bp_ps->params_num == 0 && bp_ps->bindless_num == 0) &&
                shader_rhi_is_non_bindless(ps_rhi, false);
      flush_batched_params(cl, g_rt.vt_batched_gfx, ps_rhi, bp_ps);

      emit_root_constants(cl, params);
      emit_indirect(cl, indirect_vt, indirect_buf, indirect_off);

      prev_two_sided = two_sided;
      prev_vs = vs_shader;
      prev_vs_rhi = vs_rhi;
      prev_ps = ps_shader;
      prev_ps_rhi = ps_rhi;
      prev_v_proxy = v_proxy;
      prev_v_mat = v_mat;
      prev_p_proxy = p_proxy;
      prev_p_mat = p_mat;
      can_reuse = pso_ok && vs_safe && ps_safe;
      prev_pso_stats = can_reuse ? pso_stats : nullptr;
    } else {
      stat_inc(g_hw_reused);
      run_skipped_binds++;
      if (v_proxy != nullptr && v_proxy == prev_v_proxy && v_mat == prev_v_mat) {
        stat_inc(g_hw_vs_skip);
      } else {
        ue::FBatchedShaderParams* bp_vs = g_rt.get_scratch_params(cl);
        g_rt.set_mat_params(vs_shader, bp_vs, v_proxy, v_mat, scene);
        if (bp_vs->params_num != 0 || bp_vs->bindless_num != 0) can_reuse = false;
        flush_batched_params(cl, g_rt.vt_batched_gfx, vs_rhi, bp_vs);
        prev_v_proxy = v_proxy;
        prev_v_mat = v_mat;
      }

      if (p_proxy != nullptr && p_proxy == prev_p_proxy && p_mat == prev_p_mat) {
        stat_inc(g_hw_ps_skip);
      } else {
        ue::FBatchedShaderParams* bp_ps = g_rt.get_scratch_params(cl);
        g_rt.set_mat_params(ps_shader, bp_ps, p_proxy, p_mat, scene);
        if (bp_ps->params_num != 0 || bp_ps->bindless_num != 0) can_reuse = false;
        flush_batched_params(cl, g_rt.vt_batched_gfx, ps_rhi, bp_ps);
        prev_p_proxy = p_proxy;
        prev_p_mat = p_mat;
      }

      emit_root_constants(cl, params);
      emit_indirect(cl, indirect_vt, indirect_buf, indirect_off);
    }
  }
  flush_pso_bind_count(prev_pso_stats, run_skipped_binds);
  return 1;
}

// Wildcarded rel32 patterns matching both GOG 1.2.1 and Steam 1.2.1 with full structural verification.
constexpr std::string_view kPatSwBr =
    "0F 95 44 24 30 4C 89 7C 24 50 85 C0 0F 8E ?? ?? ?? ?? 48 83 79 60 00 48 89 B4 24 60 01 00 00 "
    "0F 84 ?? ?? ?? ?? 33";
constexpr std::string_view kPatSwCalls =
    "49 8B D4 48 8B CB E8 ?? ?? ?? ?? 49 8B CC E8 ?? ?? ?? ?? 44 8B 8D C0 00 00 00 8B D0 "
    "4C 8B 87 88 00 00 00 49 8B CC E8 ?? ?? ?? ?? 40 38 35 ?? ?? ?? ?? 74 5C";
constexpr std::string_view kPatSwHelper =
    "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 57 48 83 EC 30 49 8B F1 49 8B D8 48 8B FA 48 8B E9 "
    "E8 ?? ?? ?? ?? 48 8B 17 4C 8B CB 4C 8B C0 48 8B CD E8 ?? ?? ?? ?? 48 8B 44 24 60 4C 8D 4E 18 "
    "48 8B 3F 4C 8B C6 48 8B D5 48 8B CF 48 8B 18 E8 ?? ?? ?? ?? 48 8B 46 08 4C 8B C3 4C 8B 4C 24 68 "
    "48 8B CF 48 8B 50 40 48 89 54 24 60 48 8B D5 48 8B 5C 24 40 48 8B 6C 24 48 48 8B 74 24 50 "
    "48 83 C4 30 5F E9 ?? ?? ?? ??";
constexpr std::string_view kPatSwTail =
    "48 8D 41 08 49 89 45 00 48 89 30 48 8D 05 ?? ?? ?? ?? 48 89 01 48 8B 44 24 40 48 89 41 10 89 79 18 "
    "40 38 35 ?? ?? ?? ?? 0F 84 26 01 00 00";
constexpr std::string_view kPatSwEpi =
    "4C 8B AC 24 58 01 00 00 48 8B B4 24 60 01 00 00 48 8B 4D 40 48 33 CC E8 ?? ?? ?? ?? "
    "48 81 C4 68 01 00 00 41 5F 41 5E 41 5C 5F 5B 5D C3";
constexpr std::string_view kPatHwBr =
    "48 C7 45 28 00 00 00 00 C7 45 30 01 00 00 00 4C 89 45 38 48 89 4D A8 44 89 75 C0 "
    "0F 84 ?? ?? ?? ?? BA 08 00 00 00 4C 89 45 40";
constexpr std::string_view kPatHwCalls =
    "E8 ?? ?? ?? ?? E8 ?? ?? ?? ?? 84 C0 74 28 8B 85 40 02 00 00 4C 8D 0D ?? ?? ?? ?? "
    "4C 8B 43 50 48 8D 4C 24 68 89 44 24 28 33 D2 33 C0 48 89 44 24 20 E8 ?? ?? ?? ?? 41 B9 01 00 00 00";
constexpr std::string_view kPatChkEmit =
    "48 8B C4 48 89 58 08 48 89 68 18 48 89 70 20 89 50 10 57 41 56 41 57 48 83 EC 30 "
    "8B 15 ?? ?? ?? ?? 33 DB 45 8B F1 49 8B F8 4C 8B F9 85 D2 74 05 83 FA 01 74 42 "
    "E8 ?? ?? ?? ?? 84 C0 74 39 E8 ?? ?? ?? ?? 84 C0 74 30 49 8B CF E8 ?? ?? ?? ?? "
    "48 8D 4C 24 58 45 33 C9 48 89 4C 24 20 45 8B C6 48 8D 0D ?? ?? ?? ?? 48 8B D0 E8 ?? ?? ?? ?? "
    "8B 6C 24 58 40 8A F0 EB 05 8B";
constexpr std::string_view kPatChkMode = "8B 0D ?? ?? ?? ?? 85 C9 0F 85 ?? ?? ?? ?? 32 C0 C3";

AtomicPatch8 g_patch_sw{}, g_patch_hw{};
int g_ready = 0;

bool check_site_rel32(std::uintptr_t site, std::string_view hex, std::size_t disp_off,
                      std::intptr_t extra, std::uintptr_t& out) {
  if (!in_text(site) || !match_bytes(site, hex)) return false;
  out = static_cast<std::uintptr_t>(static_cast<std::intptr_t>(rel32_target(site + disp_off)) + extra);
  return true;
}

bool check_code(std::uintptr_t addr, std::string_view prologue_hex) {
  return in_text(addr) && match_bytes(addr, prologue_hex);
}

bool check_vtable_slot0(std::uintptr_t vt, std::string_view expected_exec_prologue) {
  if (!in_rdata(vt) || (vt & 7u) != 0) return false;
  std::uintptr_t slot0 = *reinterpret_cast<const std::uintptr_t*>(vt);
  const auto& img = target_image();
  if (img.is_mapped_fixture && img.base != img.opt_image_base &&
      slot0 >= img.opt_image_base && slot0 < img.opt_image_base + img.size_of_image) {
    slot0 = img.base + (slot0 - img.opt_image_base);
  }
  if (!in_text(slot0)) return false;
  if (!expected_exec_prologue.empty() && !match_bytes(slot0, expected_exec_prologue)) return false;
  return true;
}

bool write_rel32_jmp(std::uint8_t* at, std::uintptr_t target) {
  auto next = reinterpret_cast<std::uintptr_t>(at + 5);
  if (!fits_rel32(next, target)) return false;
  at[0] = 0xe9;
  auto rel = static_cast<std::int32_t>(static_cast<std::int64_t>(target) - static_cast<std::int64_t>(next));
  std::memcpy(at + 1, &rel, 4);
  return true;
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t sw_br = find_unique(kTag, kPatSwBr);
  std::uintptr_t sw_calls = find_unique(kTag, kPatSwCalls);
  std::uintptr_t sw_helper = find_unique(kTag, kPatSwHelper);
  std::uintptr_t sw_tail = find_unique(kTag, kPatSwTail);
  std::uintptr_t sw_epi = find_unique(kTag, kPatSwEpi);
  std::uintptr_t hw_br = find_unique(kTag, kPatHwBr);
  std::uintptr_t hw_calls = find_unique(kTag, kPatHwCalls);
  std::uintptr_t chk_emit = find_unique(kTag, kPatChkEmit);
  if (!sw_br || !sw_calls || !sw_helper || !sw_tail || !sw_epi || !hw_br || !hw_calls || !chk_emit) return false;

  std::uintptr_t chk_mode = rel32_target(chk_emit + 0x3f);
  if (!in_text(chk_mode) || !match_bytes(chk_mode, kPatChkMode)) {
    log_msg(kTag, "chk_mode prologue check failed");
    return false;
  }

  std::uintptr_t sw_je_disp = sw_br + 33;
  std::uintptr_t sw_native = rel32_target(sw_je_disp);
  std::uintptr_t sw_end_check = rel32_target(sw_br + 14);
  std::uintptr_t sw_epilogue = sw_epi + 8;

  std::uintptr_t hw_je_disp = hw_br + 0x1d;
  std::uintptr_t hw_native = rel32_target(hw_je_disp);
  std::uintptr_t hw_epilogue = 0;

  if (sw_calls - sw_native != 0xac || sw_tail - sw_calls != 0x25f ||
      sw_epi + 16 != sw_end_check || hw_calls - hw_native != 0x84 ||
      !check_code(sw_native, "49 8B 08 48 89 4C 24 48 48 8D 04 81 48 89 44 24") ||
      !check_code(sw_epilogue, "48 8B B4 24 60 01 00 00 48 8B 4D 40 48 33 CC E8") ||
      !check_site_rel32(hw_native, "4D 8B 75 00 49 63 45 08 4D 8D 24 86 4D 3B F4 0F 84 ?? ?? ?? ??", 17, 0, hw_epilogue) ||
      !check_code(hw_epilogue, "48 8B CE E8 ?? ?? ?? ?? 48 8B 8D 68 01 00 00 4C")) {
    log_msg(kTag, "dispatch loop layout differs");
    return false;
  }

  std::uintptr_t fn_set_cs_pso = rel32_target(sw_calls + 7);
  std::uintptr_t fn_check_pso = rel32_target(sw_calls + 15);
  std::uintptr_t fn_check_cs_pso = rel32_target(sw_calls + 39);
  std::uintptr_t g_root_sw = rel32_target(sw_calls + 46);
  std::uintptr_t fn_alloc_cmd = 0, vt_root_sw = 0, fn_shader_slow = 0, fn_scratch = 0;
  std::uintptr_t sw_helper_target = 0, vt_batched_cs = 0;

  if (!check_site_rel32(sw_calls + 0x4e, "48 8B CB E8 ?? ?? ?? ??", 4, 0, fn_alloc_cmd) ||
      !check_site_rel32(sw_calls + 0x82, "48 8D 05 ?? ?? ?? ?? 48 89 01", 3, 0, vt_root_sw) ||
      !check_site_rel32(sw_calls + 0xc4, "41 B0 01 E8 ?? ?? ?? ?? 4C 8B F8", 4, 0, fn_shader_slow) ||
      !check_site_rel32(sw_calls + 0xd7, "48 8B CB E8 ?? ?? ?? ??", 4, 0, fn_scratch) ||
      !check_site_rel32(sw_calls + 0x105, "49 8B CD E8 ?? ?? ?? ??", 4, 0, sw_helper_target) ||
      !check_site_rel32(sw_calls + 0x1c3, "48 8D 05 ?? ?? ?? ?? 0F 10 44 24 70", 3, 0, vt_batched_cs)) {
    log_msg(kTag, "SW instruction site check failed");
    return false;
  }

  std::uintptr_t fn_pass_meta = rel32_target(sw_helper + 0x21);
  std::uintptr_t fn_set_params = rel32_target(sw_helper + 0x32);
  std::uintptr_t fn_set_view = rel32_target(sw_helper + 0x4f);
  std::uintptr_t fn_set_mat = rel32_target(sw_helper + 0x83);

  std::uintptr_t vt_disp_cs = rel32_target(sw_tail + 0x0e);
  std::uintptr_t g_unbind = rel32_target(sw_tail + 0x24);
  std::uintptr_t fn_resize_unbind = 0, fn_resize_unbind2 = 0, fn_collect_uavs = 0, fn_collect_uavs_body = 0, vt_unbind_cs = 0;
  if (!match_bytes(sw_tail + 0x2e, "39 B3 98 00 00 00 7E 18 48 8D 8B 90 00 00 00") ||
      !check_site_rel32(sw_tail + 0x47, "33 D2 E8 ?? ?? ?? ??", 3, 0, fn_resize_unbind) ||
      !check_site_rel32(sw_tail + 0x58, "49 8B CF E8 ?? ?? ?? ??", 4, 0, fn_collect_uavs) ||
      !check_site_rel32(sw_tail + 0x120, "48 8D 05 ?? ?? ?? ?? 4C 89 75 F0", 3, 0, vt_unbind_cs) ||
      !check_site_rel32(sw_tail + 0x14c, "49 8B CF E8 ?? ?? ?? ??", 4, 0, fn_resize_unbind2)) {
    log_msg(kTag, "SW unbind site check failed");
    return false;
  }

  std::uintptr_t fn_full_val = 0;
  std::uintptr_t g_pso_val = rel32_target(chk_mode + 2);
  if (!check_site_rel32(chk_emit + 0x7c, "E8 ?? ?? ?? ?? 84 C0 74 34", 1, 0, fn_full_val)) {
    log_msg(kTag, "PSO validation site check failed");
    return false;
  }

  std::uintptr_t g_cm_cw = 0, g_cm_none = 0;
  std::uintptr_t fn_full_val_hw = rel32_target(hw_calls + 6);
  std::uintptr_t g_vf_type = rel32_target(hw_calls + 0x17);
  std::uintptr_t fn_check_full = rel32_target(hw_calls + 0x32);
  std::uintptr_t fn_set_gfx_pso = 0, fn_hw_helper = 0, vt_batched_gfx = 0;
  std::uintptr_t g_root_hw = 0, vt_root_hw = 0, vt_draw_prim = 0, vt_disp_ms = 0;

  if (!check_site_rel32(hw_calls - 0x23, "48 8B 05 ?? ?? ?? ?? EB 07", 3, 0, g_cm_cw) ||
      !check_site_rel32(hw_calls - 0x1a, "48 8B 05 ?? ?? ?? ?? 0F B6 BD 38 02", 3, 0, g_cm_none) ||
      !check_site_rel32(hw_calls + 0x48, "68 48 8B CE E8 ?? ?? ?? ?? 48", 5, 0, fn_set_gfx_pso) ||
      !check_site_rel32(hw_calls + 0x7a, "8D 53 10 E8 ?? ?? ?? ?? EB", 4, 0, fn_hw_helper) ||
      !check_site_rel32(hw_calls + 0xb6, "80 3D ?? ?? ?? ?? 00 74 5E", 2, 1, g_root_hw) ||
      !check_site_rel32(hw_calls + 0x10f, "48 8D 05 ?? ?? ?? ?? 48 89 01", 3, 0, vt_root_hw) ||
      !check_site_rel32(hw_calls + 0x18a, "48 8D 05 ?? ?? ?? ?? EB 44 48", 3, 0, vt_draw_prim) ||
      !check_site_rel32(hw_calls + 0x1d0, "48 8D 05 ?? ?? ?? ?? 89 59 18", 3, 0, vt_disp_ms)) {
    log_msg(kTag, "HW instruction site check failed");
    return false;
  }

  if (!check_code(fn_set_cs_pso, "40 55 53 56 57 41 54 41 55 41 56 41 57 48 8B EC") ||
      !check_code(fn_check_pso, "48 8B C4 48 89 58 08 48 89 68 10 48 89 70 18 48") ||
      !check_code(fn_check_cs_pso, "48 8B C4 48 89 58 08 48 89 68 18 48 89 70 20 89") ||
      !check_code(fn_alloc_cmd, "48 89 5C 24 08 57 48 83 EC 20 83 C2 10 48 8B F9") ||
      !check_code(fn_shader_slow, "48 8B C4 48 89 58 08 48 89 68 10 48 89 70 18 48") ||
      !check_code(fn_scratch, "48 8B C4 48 89 58 08 48 89 68 10 48 89 70 18 48") ||
      !check_code(fn_pass_meta, "40 53 48 81 EC 80 00 00 00 8B 0D ?? ?? ?? ?? 65") ||
      !check_code(fn_set_params, "48 89 5C 24 08 4C 89 4C 24 20 48 89 54 24 10 55") ||
      !check_code(fn_set_view, "48 89 5C 24 10 48 89 6C 24 20 56 57 41 55 41 56") ||
      !check_code(fn_set_mat, "4C 89 4C 24 20 48 89 4C 24 08 55 57 41 54 41 55") ||
      !check_code(fn_full_val, "8B 15 ?? ?? ?? ?? 33 C9 85 D2 74 05 83 FA 01 74") ||
      !check_code(fn_check_full, "40 53 55 56 57 41 54 41 56 41 57 48 81 EC 30 01") ||
      !check_code(fn_set_gfx_pso, "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 57") ||
      !check_code(fn_hw_helper, "48 89 5C 24 08 48 89 74 24 10 48 89 7C 24 18 55 41 54 41 55 41 56 41 57") ||
      !check_site_rel32(fn_collect_uavs, "48 83 C2 10 E9 ?? ?? ?? ??", 5, 0, fn_collect_uavs_body) ||
      !check_code(fn_collect_uavs_body, "48 8B C4 48 89 58 08 48 89 68 10 48 89 70 18 48") ||
      !check_code(fn_resize_unbind, "40 53 48 83 EC 30 8B C2 48 8B D9 85 D2 74 05 E8")) {
    log_msg(kTag, "derived callee prologue check failed");
    return false;
  }

  std::uintptr_t vt_set_cs_pso = 0, vt_set_gfx_pso = 0;
  if (!check_site_rel32(fn_hw_helper + 0x17a, "48 8D 05 ?? ?? ?? ?? 0F 10 45 C0 48 89 02", 3, 0, vt_batched_gfx) ||
      !check_site_rel32(fn_set_cs_pso + 0x378, "48 8D 05 ?? ?? ?? ?? 48 89 01 48 89 59 10", 3, 0, vt_set_cs_pso) ||
      !check_site_rel32(fn_set_gfx_pso + 0x89, "48 8D 05 ?? ?? ?? ?? 48 89 01 8A 44 24 50 88 41 1C", 3, 0, vt_set_gfx_pso)) {
    log_msg(kTag, "nested helper/PSO vtable site check failed");
    return false;
  }

  if (fn_check_cs_pso != chk_emit || sw_helper_target != sw_helper ||
      fn_full_val_hw != fn_full_val || g_root_hw != g_root_sw ||
      vt_root_hw != vt_root_sw || fn_resize_unbind2 != fn_resize_unbind) {
    log_msg(kTag, "cross-checked call/global linkage mismatch");
    return false;
  }

  // Verify every vtable slot0 points to the exact expected ExecuteAndDestruct prologue.
  constexpr std::string_view kExecCsPso =
      "4C 8B CA 48 8B 51 10 4C 8B 42 08 4D 85 C0 74 20 48 8B 05 ?? ?? ?? ?? 49 87 40 08 F0 49 FF 40 18";
  constexpr std::string_view kExecGfxPso =
      "48 8B 41 10 4C 8B D1 4C 8B 48 08 4C 8B 58 30 4D 85 C9 74 20 48 8B 05 ?? ?? ?? ?? 49 87 41 08 F0 49 FF 41 18";
  constexpr std::string_view kExecUnbind =
      "48 83 EC 38 4C 8B 4A 40 0F 10 41 18 48 8B 51 10";
  constexpr std::string_view kExecRoot =
      "4C 8B 42 40 48 8D 51 10 49 8B 00 4C 8B 48 50 48";
  constexpr std::string_view kExecBatchedCs =
      "40 55 48 8D 6C 24 A9 48 81 EC C0 00 00 00 4C 8B";
  constexpr std::string_view kExecBatchedGfx =
      "4C 8B DC 48 83 EC 78 4C 8B D1 4D 8D 4B D8 48 8B";
  constexpr std::string_view kExecDispCs =
      "4C 8B C9 48 8B 4A 40 48 8B 01 45 8B 41 18 49 8B";
  constexpr std::string_view kExecDrawPrim =
      "4C 8B C9 48 8B 4A 38 48 8B 01 45 8B 41 18 49 8B";
  constexpr std::string_view kExecDispMs =
      "E9 ?? ?? ?? ?? CC CC CC";

  if (!in_data(g_root_sw) || !in_data(g_unbind) || !in_data(g_pso_val) || (g_pso_val & 3u) != 0 ||
      !in_data(g_cm_cw) || !in_data(g_cm_none) || !in_data(g_vf_type) ||
      !check_vtable_slot0(vt_set_cs_pso, kExecCsPso) ||
      !check_vtable_slot0(vt_set_gfx_pso, kExecGfxPso) ||
      !check_vtable_slot0(vt_unbind_cs, kExecUnbind) ||
      !check_vtable_slot0(vt_root_sw, kExecRoot) ||
      !check_vtable_slot0(vt_batched_cs, kExecBatchedCs) ||
      !check_vtable_slot0(vt_batched_gfx, kExecBatchedGfx) ||
      !check_vtable_slot0(vt_disp_cs, kExecDispCs) ||
      !check_vtable_slot0(vt_draw_prim, kExecDrawPrim) ||
      !check_vtable_slot0(vt_disp_ms, kExecDispMs)) {
    log_msg(kTag, "global/vtable storage check failed");
    return false;
  }

  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, sw_br, 256);
  if (!cave) return false;

  std::uint8_t* sw_c = cave;
  constexpr std::uint8_t kSwBody[] = {
      0x48, 0x83, 0xEC, 0x40,
      0x8B, 0x85, 0xC0, 0x00, 0x00, 0x00,
      0x89, 0x44, 0x24, 0x20,
      0x4C, 0x89, 0x7C, 0x24, 0x28,
      0x0F, 0xB6, 0x85, 0xD0, 0x00, 0x00, 0x00,
      0x89, 0x44, 0x24, 0x30,
      0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0,
      0xFF, 0xD0,
      0x48, 0x83, 0xC4, 0x40,
      0x85, 0xC0,
      0x75, 0x15,
      0x49, 0x8B, 0xCE,
      0x48, 0x8B, 0xD3,
      0x4C, 0x8B, 0xC7,
      0x4D, 0x8B, 0xCC,
      0x48, 0x63, 0x47, 0x08,
      0xE9, 0, 0, 0, 0,
      0xE9, 0, 0, 0, 0,
  };
  std::memcpy(sw_c, kSwBody, sizeof(kSwBody));
  auto sw_fn = reinterpret_cast<std::uintptr_t>(&sw_loop);
  std::memcpy(sw_c + 32, &sw_fn, 8);
  if (!write_rel32_jmp(sw_c + sizeof(kSwBody) - 10, sw_native) ||
      !write_rel32_jmp(sw_c + sizeof(kSwBody) - 5, sw_epilogue)) {
    return false;
  }

  std::uint8_t* hw_c = cave + 128;
  constexpr std::uint8_t kHwBody[] = {
      0x48, 0x83, 0xEC, 0x40,
      0x48, 0x8B, 0xCF,
      0x48, 0x8B, 0xD6,
      0x4D, 0x8B, 0xC5,
      0x4C, 0x8B, 0x8C, 0x24, 0x80, 0x00, 0x00, 0x00,
      0x48, 0x8D, 0x84, 0x24, 0xA8, 0x00, 0x00, 0x00,
      0x48, 0x89, 0x44, 0x24, 0x20,
      0x4C, 0x89, 0x7C, 0x24, 0x28,
      0x8B, 0x85, 0x40, 0x02, 0x00, 0x00,
      0x89, 0x44, 0x24, 0x30,
      0x0F, 0xB6, 0x85, 0x38, 0x02, 0x00, 0x00,
      0x89, 0x44, 0x24, 0x38,
      0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0,
      0xFF, 0xD0,
      0x48, 0x83, 0xC4, 0x40,
      0x85, 0xC0,
      0x75, 0x08,
      0x45, 0x33, 0xC0,
      0xE9, 0, 0, 0, 0,
      0xE9, 0, 0, 0, 0,
  };
  std::memcpy(hw_c, kHwBody, sizeof(kHwBody));
  auto hw_fn = reinterpret_cast<std::uintptr_t>(&hw_loop);
  std::memcpy(hw_c + 62, &hw_fn, 8);
  if (!write_rel32_jmp(hw_c + sizeof(kHwBody) - 10, hw_native) ||
      !write_rel32_jmp(hw_c + sizeof(kHwBody) - 5, hw_epilogue)) {
    return false;
  }

  if (!NearCodeSlab::seal_rx(cave, 256)) return false;

  auto sw_c_addr = reinterpret_cast<std::uintptr_t>(sw_c);
  auto hw_c_addr = reinterpret_cast<std::uintptr_t>(hw_c);
  if (!fits_rel32(sw_je_disp + 4, sw_c_addr) || !fits_rel32(hw_je_disp + 4, hw_c_addr)) return false;
  auto sw_rel = static_cast<std::int32_t>(static_cast<std::int64_t>(sw_c_addr) - static_cast<std::int64_t>(sw_je_disp + 4));
  auto hw_rel = static_cast<std::int32_t>(static_cast<std::int64_t>(hw_c_addr) - static_cast<std::int64_t>(hw_je_disp + 4));
  std::uint8_t sw_b[4]{}, hw_b[4]{};
  std::memcpy(sw_b, &sw_rel, 4);
  std::memcpy(hw_b, &hw_rel, 4);
  if (!prepare_inline8(sw_je_disp, sw_b, g_patch_sw) || !prepare_inline8(hw_je_disp, hw_b, g_patch_hw)) return false;

  g_rt.get_shader_slow = reinterpret_cast<decltype(g_rt.get_shader_slow)>(fn_shader_slow);
  g_rt.set_cs_pso = reinterpret_cast<decltype(g_rt.set_cs_pso)>(fn_set_cs_pso);
  g_rt.check_pso_cache = reinterpret_cast<decltype(g_rt.check_pso_cache)>(fn_check_pso);
  g_rt.check_cs_pso_cache = reinterpret_cast<decltype(g_rt.check_cs_pso_cache)>(fn_check_cs_pso);
  g_rt.is_full_validation = reinterpret_cast<decltype(g_rt.is_full_validation)>(fn_full_val);
  g_rt.check_full_pso = reinterpret_cast<decltype(g_rt.check_full_pso)>(fn_check_full);
  g_rt.set_gfx_pso = reinterpret_cast<decltype(g_rt.set_gfx_pso)>(fn_set_gfx_pso);
  g_rt.get_scratch_params = reinterpret_cast<decltype(g_rt.get_scratch_params)>(fn_scratch);
  g_rt.get_pass_meta = reinterpret_cast<decltype(g_rt.get_pass_meta)>(fn_pass_meta);
  g_rt.set_shader_params = reinterpret_cast<decltype(g_rt.set_shader_params)>(fn_set_params);
  g_rt.set_view_params = reinterpret_cast<decltype(g_rt.set_view_params)>(fn_set_view);
  g_rt.set_mat_params = reinterpret_cast<decltype(g_rt.set_mat_params)>(fn_set_mat);
  g_rt.alloc_cmd_grow = reinterpret_cast<decltype(g_rt.alloc_cmd_grow)>(fn_alloc_cmd);
  g_rt.collect_uavs_to_unset = reinterpret_cast<decltype(g_rt.collect_uavs_to_unset)>(fn_collect_uavs);
  g_rt.resize_unbind_array = reinterpret_cast<decltype(g_rt.resize_unbind_array)>(fn_resize_unbind);
  g_rt.vt_set_cs_pso = reinterpret_cast<void*>(vt_set_cs_pso);
  g_rt.vt_set_gfx_pso = reinterpret_cast<void*>(vt_set_gfx_pso);
  g_rt.vt_root_constants = reinterpret_cast<void*>(vt_root_sw);
  g_rt.vt_batched_cs = reinterpret_cast<void*>(vt_batched_cs);
  g_rt.vt_batched_gfx = reinterpret_cast<void*>(vt_batched_gfx);
  g_rt.vt_dispatch_indirect_cs = reinterpret_cast<void*>(vt_disp_cs);
  g_rt.vt_draw_prim_indirect = reinterpret_cast<void*>(vt_draw_prim);
  g_rt.vt_dispatch_indirect_ms = reinterpret_cast<void*>(vt_disp_ms);
  g_rt.vt_unbind_cs = reinterpret_cast<void*>(vt_unbind_cs);
  g_rt.g_root_constants = reinterpret_cast<const volatile std::uint8_t*>(g_root_sw);
  g_rt.g_needs_unbind_uavs = reinterpret_cast<const volatile std::uint8_t*>(g_unbind);
  g_rt.g_pso_validation = reinterpret_cast<const volatile std::int32_t*>(g_pso_val);
  g_rt.g_cm_cw = reinterpret_cast<void* const*>(g_cm_cw);
  g_rt.g_cm_none = reinterpret_cast<void* const*>(g_cm_none);
  g_rt.g_nanite_vf_type = reinterpret_cast<const void*>(g_vf_type);

  g_ready = 1;
  log_msg(kTag, "ready sw=%p hw=%p", reinterpret_cast<void*>(sw_je_disp), reinterpret_cast<void*>(hw_je_disp));
  return true;
}

void poll_config() {
  g_cfg_stats.store(config_int("NaniteRasterBatch", "Stats", 0) != 0, std::memory_order_relaxed);
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    PatchTransaction tx;
    if (!tx.apply(kTag, g_patch_sw) || !tx.apply(kTag, g_patch_hw)) return 0;
    tx.commit();
    return 1;
  }
  restore_patch8(kTag, g_patch_hw);
  restore_patch8(kTag, g_patch_sw);
  return 0;
}

void report_stats(FILE* f) {
  if (!g_cfg_stats.load(std::memory_order_relaxed)) return;
  std::fprintf(f,
               "[NaniteRasterBatch]\nSwBins=%lld\nSwReused=%lld\nSwMatSkip=%lld\nSwValSkip=%lld\n"
               "SwUnbindSkip=%lld\nSwPsoTracked=%lld\nSwFallback=%lld\n"
               "HwBins=%lld\nHwReused=%lld\nHwVsSkip=%lld\nHwPsSkip=%lld\nHwPsoTracked=%lld\nHwFallback=%lld\n",
               static_cast<long long>(g_sw_bins.load(std::memory_order_relaxed)),
               static_cast<long long>(g_sw_reused.load(std::memory_order_relaxed)),
               static_cast<long long>(g_sw_mat_skip.load(std::memory_order_relaxed)),
               static_cast<long long>(g_sw_val_skip.load(std::memory_order_relaxed)),
               static_cast<long long>(g_sw_unbind_skip.load(std::memory_order_relaxed)),
               static_cast<long long>(g_sw_pso_tracked.load(std::memory_order_relaxed)),
               static_cast<long long>(g_sw_fallback.load(std::memory_order_relaxed)),
               static_cast<long long>(g_hw_bins.load(std::memory_order_relaxed)),
               static_cast<long long>(g_hw_reused.load(std::memory_order_relaxed)),
               static_cast<long long>(g_hw_vs_skip.load(std::memory_order_relaxed)),
               static_cast<long long>(g_hw_ps_skip.load(std::memory_order_relaxed)),
               static_cast<long long>(g_hw_pso_tracked.load(std::memory_order_relaxed)),
               static_cast<long long>(g_hw_fallback.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = "NaniteRasterBatch",
        .subsystem = "Nanite",
        .summary = "Deduplicate same-PSO Nanite SW/HW raster bin state binds and guard PSO validation",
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

void register_nanite_raster_batch() { register_patch(&g_patch); }

} // namespace ep::patches
