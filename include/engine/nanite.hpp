#pragma once
#include "engine/core.hpp"
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ep::ue {

// Verified UE 5.5.4 Nanite, Scene, Renderer, and RHI command list layouts (CL 276474).

struct FD3D12ComputeShaderView {
  std::uint8_t pad0[0x9c];
  std::uint8_t frequency;      // +0x9c (5 = SF_Compute)
  std::uint8_t pad1[0x0b];
  const std::uint8_t* code;    // +0xa8
  std::int32_t code_len;       // +0xb0
  std::uint8_t pad2[0x04];
  std::uint8_t usage_flags;    // +0xb8 (bits 0x06 = bindless resource/sampler)
};
static_assert(std::is_standard_layout_v<FD3D12ComputeShaderView>);
static_assert(offsetof(FD3D12ComputeShaderView, frequency) == 0x9c);
static_assert(offsetof(FD3D12ComputeShaderView, code) == 0xa8);
static_assert(offsetof(FD3D12ComputeShaderView, code_len) == 0xb0);
static_assert(offsetof(FD3D12ComputeShaderView, usage_flags) == 0xb8);

struct FD3D12GraphicsShaderView {
  std::uint8_t pad0[0x9c];
  std::uint8_t frequency;      // +0x9c (0..4)
  std::uint8_t pad1[0x13];
  std::uint8_t usage_flags;    // +0xb0 (bits 0x06 = bindless resource/sampler)
};
static_assert(offsetof(FD3D12GraphicsShaderView, frequency) == 0x9c);
static_assert(offsetof(FD3D12GraphicsShaderView, usage_flags) == 0xb0);

struct FNaniteShadingPipelineView {
  std::uint8_t pad0[0x28];
  const FD3D12ComputeShaderView* compute_shader; // +0x28
  std::uint8_t pad1[0x14];
  std::uint16_t material_flags;                  // +0x44 (bit 0x04 = bNoDerivativeOps)
};
static_assert(offsetof(FNaniteShadingPipelineView, compute_shader) == 0x28);
static_assert(offsetof(FNaniteShadingPipelineView, material_flags) == 0x44);

struct FNaniteRasterPipelineView {
  void* material_proxy;        // +0x00
  std::uint8_t pad0[0x10];
  std::uint8_t flags0;         // +0x18 (bit0=TwoSided, bit1=WPO, bit2=Displacement, bit3=PerPixelEval, bit4=Spline, bit5=Skinned)
  std::uint8_t flags1;         // +0x19 (bit0=HasDispFade, bit1=FixedDispFallback, bit2=CastShadow)
  std::uint8_t pad1[0x06];
};
static_assert(sizeof(FNaniteRasterPipelineView) == 0x20);
static_assert(offsetof(FNaniteRasterPipelineView, flags0) == 0x18);
static_assert(offsetof(FNaniteRasterPipelineView, flags1) == 0x19);

struct FPrimitiveSceneInfoNanite {
  std::uint8_t pad0[0x08];
  const std::uint8_t* proxy;       // +0x08
  std::uint8_t pad1[0x40];
  const std::uint8_t* rb_data;     // +0x50
  std::int32_t rb_num;             // +0x58
  std::int32_t rb_max;             // +0x5c
  std::uint8_t pad2[0x10];
  const std::uint8_t* sb_data;     // +0x70
  std::int32_t sb_num;             // +0x78
  std::int32_t sb_max;             // +0x7c
  std::uint8_t pad3[0xc8];
  const void* scene;               // +0x148
  std::uint8_t pad4[0x08];
  std::int32_t packed_index;       // +0x158
  std::int32_t persistent_index;   // +0x15c
};
static_assert(offsetof(FPrimitiveSceneInfoNanite, proxy) == 0x08);
static_assert(offsetof(FPrimitiveSceneInfoNanite, rb_data) == 0x50);
static_assert(offsetof(FPrimitiveSceneInfoNanite, sb_data) == 0x70);
static_assert(offsetof(FPrimitiveSceneInfoNanite, scene) == 0x148);
static_assert(offsetof(FPrimitiveSceneInfoNanite, packed_index) == 0x158);
static_assert(offsetof(FPrimitiveSceneInfoNanite, persistent_index) == 0x15c);

struct FNaniteVisibilityQueryView {
  std::uint8_t pad0[0x08];
  const std::uint8_t* views_data;  // +0x08
  std::int32_t views_num;          // +0x10
  std::uint8_t pad1[0x04];
  std::uint8_t* rb_vis_data;       // +0x18
  std::int32_t rb_vis_num;         // +0x20
  std::uint8_t pad2[0x04];
  std::uint8_t* sb_vis_data;       // +0x28
  std::int32_t sb_vis_num;         // +0x30
  std::uint8_t pad3[0x04];
  std::uint8_t custom_depth_set[0x118]; // +0x38
  std::uint32_t num_regular_bins;  // +0x150
  std::uint32_t rb_count;          // +0x154
  std::uint32_t sb_count;          // +0x158
  std::uint8_t flags;              // +0x15c
};
static_assert(offsetof(FNaniteVisibilityQueryView, views_data) == 0x08);
static_assert(offsetof(FNaniteVisibilityQueryView, rb_vis_data) == 0x18);
static_assert(offsetof(FNaniteVisibilityQueryView, sb_vis_data) == 0x28);
static_assert(offsetof(FNaniteVisibilityQueryView, custom_depth_set) == 0x38);
static_assert(offsetof(FNaniteVisibilityQueryView, num_regular_bins) == 0x150);
static_assert(offsetof(FNaniteVisibilityQueryView, flags) == 0x15c);

struct FSceneNaniteView {
  std::uint8_t pad0[0x08];
  std::int32_t feature_level;      // +0x08
  std::uint8_t pad1[0x1c4c];
  std::uint8_t raster_pipelines[0x260];  // +0x1c58 (2 * 0x130 passes)
  std::uint8_t shading_pipelines[0x190]; // +0x1eb8
  std::uint8_t nanite_visibility[0x370]; // +0x2048
  void* const* primitives_data;          // +0x23b8
  std::int32_t primitives_num;           // +0x23c0
  std::uint8_t pad2[0x2c];
  void* const* const* bounds_chunks;     // +0x23f0
  std::int32_t bounds_chunks_num;        // +0x23f8
  std::uint8_t pad3[0x04];
  std::int32_t bounds_num;               // +0x2400
  std::uint8_t pad4[0x04];
  const std::uint8_t* flags_data;        // +0x2408
  std::int32_t flags_num;                // +0x2410
  std::uint8_t pad5[0x10c];
  const std::int32_t* p2i_data;          // +0x2520
  std::int32_t p2i_num;                  // +0x2528
  std::uint8_t pad6[0xac];
  std::uint32_t early_z_pass_mode;       // +0x25d8
  std::uint8_t pad7[0x1d54];
  void* nanite_bins_task;                // +0x4330
};
static_assert(offsetof(FSceneNaniteView, feature_level) == 0x08);
static_assert(offsetof(FSceneNaniteView, raster_pipelines) == 0x1c58);
static_assert(offsetof(FSceneNaniteView, shading_pipelines) == 0x1eb8);
static_assert(offsetof(FSceneNaniteView, nanite_visibility) == 0x2048);
static_assert(offsetof(FSceneNaniteView, primitives_data) == 0x23b8);
static_assert(offsetof(FSceneNaniteView, bounds_chunks) == 0x23f0);
static_assert(offsetof(FSceneNaniteView, bounds_num) == 0x2400);
static_assert(offsetof(FSceneNaniteView, flags_data) == 0x2408);
static_assert(offsetof(FSceneNaniteView, p2i_data) == 0x2520);
static_assert(offsetof(FSceneNaniteView, early_z_pass_mode) == 0x25d8);
static_assert(offsetof(FSceneNaniteView, nanite_bins_task) == 0x4330);

struct FRenderPrepassLambda {
  std::uint8_t* renderer;          // +0x00
  void* graph_builder;             // +0x08
  std::uint8_t* scene_textures;    // +0x10
  std::uint8_t* needs_prepass;     // +0x18
  std::uint8_t* culling_mgr;       // +0x20
  std::uint8_t* should_vel;        // +0x28
  std::uint32_t* render_out_mode;  // +0x30
  std::uint8_t* force_vel;         // +0x38
  std::uint8_t* nanite_enabled;    // +0x40
  std::uint8_t* early_done;        // +0x48
};
static_assert(offsetof(FRenderPrepassLambda, early_done) == 0x48);

struct FArrayViewRaw {
  void* data;
  std::int32_t num;
  std::int32_t pad;
};

struct FDepthMsaaPair {
  void* target;
  void* resolve;
};

struct FShaderRefRaw {
  const void* shader;
  const void* shader_map;
};

struct FDispatchListRaw {
  std::int32_t* data;
  std::int32_t num;
};

struct FBatchedShaderParams {
  void* allocator;
  void* params_data_ptr;
  std::int32_t params_data_num;
  std::int32_t pad0;
  void* params_ptr;
  std::int32_t params_num;
  std::int32_t pad1;
  void* res_ptr;
  std::int32_t res_num;
  std::int32_t pad2;
  void* bindless_ptr;
  std::int32_t bindless_num;
  std::int32_t pad3;
};
static_assert(offsetof(FBatchedShaderParams, bindless_num) == 0x40);

struct FRHICmdBatchedParams {
  void* vt;
  void* next;
  void* shader;
  void* params_data_ptr;
  std::int32_t params_data_num;
  std::int32_t pad0;
  void* params_ptr;
  std::int32_t params_num;
  std::int32_t pad1;
  void* res_ptr;
  std::int32_t res_num;
  std::int32_t pad2;
  void* bindless_ptr;
  std::int32_t bindless_num;
  std::int32_t pad3;
};
static_assert(sizeof(FRHICmdBatchedParams) == 0x58);

struct FRHICmdRootConstants {
  void* vt;
  void* next;
  std::uint32_t constants[4];
};
static_assert(sizeof(FRHICmdRootConstants) == 0x20);

struct FRHICmdIndirect {
  void* vt;
  void* next;
  void* indirect_buf;
  std::uint32_t offset;
  std::uint32_t pad;
};
static_assert(sizeof(FRHICmdIndirect) == 0x20);

struct FRHICmdShaderUnbinds {
  void* vt;
  void* next;
  void* shader;
  void* unbinds_ptr;
  std::int32_t unbinds_num;
  std::int32_t pad;
};
static_assert(sizeof(FRHICmdShaderUnbinds) == 0x28);

struct FRHICmdListRaw {
  std::uintptr_t cur;              // +0x00
  std::uintptr_t end;              // +0x08
  std::uint8_t pad0[0x20];
  void** command_link;             // +0x30
  std::uint8_t pad1[0x28];
  std::uint32_t num_commands;      // +0x60
  std::uint8_t pad2[0x2c];
  TArray<std::uint32_t> scratch_unbinds; // +0x90
};
static_assert(offsetof(FRHICmdListRaw, command_link) == 0x30);
static_assert(offsetof(FRHICmdListRaw, num_commands) == 0x60);
static_assert(offsetof(FRHICmdListRaw, scratch_unbinds) == 0x90);

} // namespace ep::ue
