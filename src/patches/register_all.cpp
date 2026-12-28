#include "runtime/registry.hpp"

namespace ep::patches {
// Wave 1: D3D12 + GDF + GC
void register_alloc_info_key();
void register_compute_pso_cache();
void register_scatter_upload_keep_cap();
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
  void register_dfshadow_single_pass();
  void register_pso_first_stamp();
  // Wave 3: VirtualTexture + Streaming + Platform/Wine
  void register_vt_direct_update2d();
  void register_vt_residency_simd();
  void register_vt_refault_guard();
  void register_io_scatter_cache();
  void register_io_sync_scatter();
  void register_fast_memcpy_erms();
} // namespace ep::patches

namespace ep {

void register_builtin_patches() {
  using namespace ep::patches;
  // Wave 1: D3D12 + GDF + GC
  register_alloc_info_key();
  register_compute_pso_cache();
  register_scatter_upload_keep_cap();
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
  register_dfshadow_single_pass();
  register_pso_first_stamp();
  // Wave 3: VirtualTexture + Streaming + Platform/Wine
  register_vt_direct_update2d();
  register_vt_residency_simd();
  register_vt_refault_guard();
  register_io_scatter_cache();
  register_io_sync_scatter();
  register_fast_memcpy_erms();
}

} // namespace ep
