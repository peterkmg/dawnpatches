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
}

} // namespace ep
