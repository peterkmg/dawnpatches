#include "runtime/registry.hpp"

namespace ep::patches {
// Wave 1: D3D12 + GDF + GC
void register_alloc_info_key();
void register_compute_pso_cache();
void register_scatter_upload_keep_cap();
void register_d3d12_pool_retention();
void register_d3d12_large_upload_l0();
void register_srv_residency_dedup();
void register_list_timestamps();
void register_gdf_pending_defer();
void register_noop_ctor();
void register_gc_reference_batch();
void register_gc_mark_atomic();
  void register_gc_incremental_reachability();
  void register_gc_asset_clusters();
  // Wave 2: Nanite + DFShadow + PSOFirstUseGuard
  void register_nanite_persistent_cull();
  void register_nanite_pixel_shade();
  void register_nanite_fixed_bin_merge();
  void register_nanite_current_hzb_cull();
  void register_nanite_raster_batch();
  void register_nanite_visible_bins();
  void register_nanite_upload_two_worker_nt();
  void register_dfshadow_single_pass();
  void register_pso_first_stamp();
  void register_oneframe_pso_init_cap();
  // Wave 3: VirtualTexture + Streaming + Platform/Wine
  void register_vt_direct_update2d();
  void register_vt_residency_simd();
  void register_vt_refault_guard();
  void register_io_scatter_cache();
  void register_io_sync_scatter();
  void register_ak_switch_preload();
  void register_fast_memcpy_erms();
  // Wave 4: Cloth + Physics + Lumen + Animation + Scene + Scheduling
  void register_cloth_worker_writeback();
  void register_cloth_worker_reftolocal();
  void register_cloth_point_normals();
  void register_chaos_sweep_simd();
  void register_chaos_raycast_simd();
  void register_lumen_card_margin_cache();
  void register_lumen_prim_fast();
  void register_skin_lodbones();
  void register_skin_keepcap();
  void register_skin_cscopy();
  void register_ppvolume_aabb();
  void register_hism_inverse();
  void register_material_models();
  void register_rvt_scan();
  void register_worker_spin();
  void register_tick_batch();
  // Wave 5: Runtime DXIL Shaders
  void register_shader_scene_culling_bounds();
  void register_shader_lumen_pow2_div();
  void register_shader_nanite_wpo_loop_lds();
  void register_shader_lumen_gdf_normal_hoist();
  void register_shader_alloca_scalarize();
} // namespace ep::patches

namespace ep {

void register_builtin_patches() {
  using namespace ep::patches;
  // Wave 1: D3D12 + GDF + GC
  register_alloc_info_key();
  register_compute_pso_cache();
  register_scatter_upload_keep_cap();
  register_d3d12_pool_retention();
  register_d3d12_large_upload_l0();
  register_srv_residency_dedup();
  register_list_timestamps();
  register_gdf_pending_defer();
  register_noop_ctor();
  register_gc_reference_batch();
  register_gc_mark_atomic();
  register_gc_incremental_reachability();
  register_gc_asset_clusters();
  // Wave 2: Nanite + DFShadow + PSOFirstUseGuard
  register_nanite_persistent_cull();
  register_nanite_pixel_shade();
  register_nanite_fixed_bin_merge();
  register_nanite_current_hzb_cull();
  register_nanite_raster_batch();
  register_nanite_visible_bins();
  register_nanite_upload_two_worker_nt();
  register_dfshadow_single_pass();
  register_pso_first_stamp();
  register_oneframe_pso_init_cap();
  // Wave 3: VirtualTexture + Streaming + Platform/Wine
  register_vt_direct_update2d();
  register_vt_residency_simd();
  register_vt_refault_guard();
  register_io_scatter_cache();
  register_io_sync_scatter();
  register_ak_switch_preload();
  register_fast_memcpy_erms();
  // Wave 4: Cloth + Physics + Lumen + Animation + Scene + Scheduling
  register_cloth_worker_writeback();
  register_cloth_worker_reftolocal();
  register_cloth_point_normals();
  register_chaos_sweep_simd();
  register_chaos_raycast_simd();
  register_lumen_card_margin_cache();
  register_lumen_prim_fast();
  register_skin_lodbones();
  register_skin_keepcap();
  register_skin_cscopy();
  register_ppvolume_aabb();
  register_hism_inverse();
  register_material_models();
  register_rvt_scan();
  register_worker_spin();
  register_tick_batch();
  // Wave 5: Runtime DXIL Shaders
  register_shader_scene_culling_bounds();
  register_shader_lumen_pow2_div();
  register_shader_nanite_wpo_loop_lds();
  register_shader_lumen_gdf_normal_hoist();
  register_shader_alloca_scalarize();
}

} // namespace ep
