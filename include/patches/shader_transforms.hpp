#pragma once
#include "runtime/dxbc.hpp"
#include <cstdint>
#include <span>
#include <vector>

namespace ep::dxil {

// L922 ScreenProbeIntegrateCS: fast power-of-two path for udiv/urem.
bool transform_lumen_pow2_div(std::span<const std::uint8_t> dxbc_in, const PsvQuickInfo& psv,
                              std::vector<std::uint8_t>& dxbc_out);

// L772 SceneCulling ComputeExplicitCellBounds: K-lane parallel chunk walk + fused 6-axis reduction.
// chunk_lanes must be 8 or 16 (default 16 -> 1024 threads, 24 KiB groupshared).
bool transform_scene_culling_bounds(std::span<const std::uint8_t> dxbc_in, const PsvQuickInfo& psv,
                                    std::vector<std::uint8_t>& dxbc_out,
                                    std::uint32_t chunk_lanes = 16);

// L1672 Nanite WPO SW MicropolyRasterize: UE 5.8.4 loop re-roll + workgroup-uniform LDS staging.
bool transform_nanite_wpo_loop_lds(std::span<const std::uint8_t> dxbc_in, const PsvQuickInfo& psv,
                                   std::vector<std::uint8_t>& dxbc_out);

// Lumen GDF 6-tap central-difference normal lookup hoisting + all-valid fast path.
bool transform_lumen_gdf_normal_hoist(std::span<const std::uint8_t> dxbc_in,
                                      const PsvQuickInfo& psv,
                                      std::vector<std::uint8_t>& dxbc_out);

// Lumen tracing cross-block local array alloca -> SSA select scalarizer (eliminates GPU LMEM).
bool transform_alloca_scalarize(std::span<const std::uint8_t> dxbc_in, const PsvQuickInfo& psv,
                                std::vector<std::uint8_t>& dxbc_out);

} // namespace ep::dxil
