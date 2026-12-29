cmake_minimum_required(VERSION 3.25)
project(DawnwalkerEnginePatches VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(EP_BUILD_TESTS "Build offline verification and differential test executables" ON)

if(MSVC)
  add_compile_options(/W4 /O2 /GR- /EHs-c- /MT /utf-8)
  add_compile_definitions(_HAS_EXCEPTIONS=0 NOMINMAX WIN32_LEAN_AND_MEAN)
else()
  # Restricted zero-overhead C++23 for Windows x64 ASI
  add_compile_options(
    -O2 -Wall -Wextra -Wno-missing-field-initializers
    -fno-exceptions -fno-rtti
    -ffunction-sections -fdata-sections
    -msse2 -mno-avx
  )
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)

  # Only explicit FMA intrinsics may round once in the cloth kernel.
  set_source_files_properties(src/patches/cloth/point_normals.cpp PROPERTIES
    COMPILE_OPTIONS "-ffp-contract=off")
  # Keep the Wine copy implementation independent of CRT copy routines.
  set_source_files_properties(src/patches/platform/wine/fast_memcpy_erms.cpp PROPERTIES
    COMPILE_OPTIONS "-fno-builtin-memcpy;-fno-builtin-memmove")
endif()

set(EP_RUNTIME_SOURCES
  src/runtime/log.cpp
  src/runtime/platform.cpp
  src/runtime/build_profile.cpp
  src/runtime/pattern.cpp
  src/runtime/patch.cpp
  src/runtime/config.cpp
  src/runtime/registry.cpp
  src/runtime/diagnostics.cpp
  src/runtime/dxbc.cpp
  src/runtime/dxil_bc.cpp
  src/runtime/dxil_ir.cpp
  src/runtime/shader_hook.cpp
)

set(EP_PATCH_SOURCES
  src/patches/register_all.cpp
  src/patches/d3d12/alloc_info_key.cpp
  src/patches/d3d12/compute_pso_cache.cpp
  src/patches/d3d12/scatter_upload_keep_cap.cpp
  src/patches/d3d12/pool_retention.cpp
  src/patches/d3d12/large_upload_sysram.cpp
  src/patches/d3d12/srv_residency_dedup.cpp
  src/patches/d3d12/list_timestamps.cpp
  src/patches/gdf/pending_defer.cpp
  src/patches/gc/noop_ctor.cpp
  src/patches/gc/reference_batch.cpp
  src/patches/gc/mark_single_atomic.cpp
  src/patches/gc/incremental_reachability.cpp
  src/patches/gc/asset_clusters.cpp
  src/patches/nanite/persistent_cull.cpp
  src/patches/nanite/pixel_shade.cpp
  src/patches/nanite/fixed_bin_merge.cpp
  src/patches/nanite/current_hzb_cull.cpp
  src/patches/nanite/raster_batch.cpp
  src/patches/nanite/visible_bins.cpp
  src/patches/nanite/upload_two_worker_nt.cpp
  src/patches/d3d12/dfshadow_single_pass.cpp
  src/patches/d3d12/pso_first_stamp.cpp
  src/patches/vt/direct_update2d.cpp
  src/patches/vt/residency_simd.cpp
  src/patches/vt/refault_guard.cpp
  src/patches/streaming/io_scatter_cache.cpp
  src/patches/streaming/io_sync_scatter.cpp
  src/patches/streaming/ak_switch_preload.cpp
  src/patches/platform/wine/fast_memcpy_erms.cpp
  src/patches/cloth/worker_writeback.cpp
  src/patches/cloth/worker_reftolocal.cpp
  src/patches/cloth/point_normals.cpp
  src/patches/physics/chaos_sweep_simd.cpp
  src/patches/physics/chaos_raycast_simd.cpp
  src/patches/lumen/card_margin_cache.cpp
  src/patches/lumen/prim_fast.cpp
  src/patches/animation/skin_lodbones.cpp
  src/patches/animation/skin_keepcap.cpp
  src/patches/animation/skin_cscopy.cpp
  src/patches/scene/ppvolume_aabb.cpp
  src/patches/scene/hism_inverse.cpp
  src/patches/scene/material_models.cpp
  src/patches/scene/rvt_scan.cpp
  src/patches/scheduling/worker_spin.cpp
  src/patches/scheduling/tick_batch.cpp
  src/patches/shaders/scene_culling_bounds.cpp
  src/patches/shaders/lumen_pow2_div.cpp
  src/patches/shaders/nanite_wpo_loop_lds.cpp
  src/patches/shaders/lumen_gdf_normal_hoist.cpp
  src/patches/shaders/alloca_scalarize.cpp
)

add_library(ep_core STATIC ${EP_RUNTIME_SOURCES} ${EP_PATCH_SOURCES})
target_include_directories(ep_core PUBLIC include)

add_library(EnginePatches SHARED src/runtime/entry.cpp)
target_compile_definitions(EnginePatches PRIVATE EP_VERSION="${PROJECT_VERSION}")
target_link_libraries(EnginePatches PRIVATE ep_core kernel32 user32)
set_target_properties(EnginePatches PROPERTIES
  PREFIX ""
  SUFFIX ".asi"
  OUTPUT_NAME "EnginePatches"
)

if(MINGW)
  target_link_options(EnginePatches PRIVATE
    -static-libgcc -static-libstdc++
    -Wl,--gc-sections
    -Wl,--enable-stdcall-fixup
    -Wl,--exclude-all-symbols
    ${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/EnginePatches.def
  )
elseif(MSVC)
  target_sources(EnginePatches PRIVATE src/runtime/EnginePatches.def)
endif()

if(EP_BUILD_TESTS)
  add_executable(mapped_image_test tests/mapped_image/main.cpp)
  target_link_libraries(mapped_image_test PRIVATE ep_core kernel32 user32)
  target_compile_definitions(mapped_image_test PRIVATE EP_MAPPED_IMAGE_TEST=1)
  if(MINGW)
    target_link_options(mapped_image_test PRIVATE -static-libgcc -static-libstdc++ -Wl,--gc-sections)
  endif()

  add_executable(unit_tests tests/unit/main.cpp)
  target_link_libraries(unit_tests PRIVATE ep_core kernel32 user32)
  if(MINGW)
    target_link_options(unit_tests PRIVATE -static-libgcc -static-libstdc++ -Wl,--gc-sections)
  endif()
endif()
