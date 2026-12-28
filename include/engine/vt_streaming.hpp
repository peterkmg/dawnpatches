#pragma once
#include "engine/core.hpp"
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ep::ue {

// Verified UE 5.5.4 Virtual Texture and IoStore streaming layouts (CL 276474).

struct FVtTileEntry {
  std::uint32_t pool_index;
  std::uint32_t tile_handle;
  std::uint32_t frame_submitted;
  std::uint32_t pad0;
  void* rhi_submit_texture;
  std::uint32_t submit_dest_x;
  std::uint32_t submit_dest_y;
  std::uint32_t submit_skip_border_size;
  std::uint32_t pad1;
};
static_assert(std::is_standard_layout_v<FVtTileEntry>);
static_assert(offsetof(FVtTileEntry, rhi_submit_texture) == 0x10);
static_assert(offsetof(FVtTileEntry, submit_skip_border_size) == 0x20);

struct FVtUploadBufExt {
  void* rhi_buffer;
  void* buffer_memory;
  std::uint32_t buffer_offset;
  std::uint32_t stride;
};

struct FUpdateTextureRegion2D {
  std::uint32_t dest_x;
  std::uint32_t dest_y;
  std::int32_t src_x;
  std::int32_t src_y;
  std::uint32_t width;
  std::uint32_t height;
};

struct FVtPoolEntryView {
  std::uint8_t pixel_format;       // +0x00
  std::uint8_t pad0[0x03];
  std::uint32_t tile_size;         // +0x04
  std::uint8_t pad1[0x50];
  FVtTileEntry* pending_data;      // +0x58
  std::int32_t pending_num;        // +0x60
};
static_assert(offsetof(FVtPoolEntryView, tile_size) == 0x04);
static_assert(offsetof(FVtPoolEntryView, pending_data) == 0x58);
static_assert(offsetof(FVtPoolEntryView, pending_num) == 0x60);

struct FTexturePagePoolView {
  std::uint8_t pad0[0x78];
  std::uint32_t pages_num;         // +0x78
  std::uint8_t pad1[0x0c];
  const std::uint32_t* page_last_frame; // +0x88
  const std::uint16_t* free_arr;        // +0x90
};
static_assert(offsetof(FTexturePagePoolView, pages_num) == 0x78);
static_assert(offsetof(FTexturePagePoolView, page_last_frame) == 0x88);
static_assert(offsetof(FTexturePagePoolView, free_arr) == 0x90);

struct FVtPhysicalSpaceView {
  std::uint8_t pad0[0x80];
  const std::uint16_t* free_heap;  // +0x80 (PagePool + 0x38)
  std::uint8_t pad1[0x50];
  const std::uint64_t* pages_data; // +0xd8 (PagePool + 0x90)
  std::int32_t pages_num;          // +0xe0 (PagePool + 0x98)
};
static_assert(offsetof(FVtPhysicalSpaceView, free_heap) == 0x80);
static_assert(offsetof(FVtPhysicalSpaceView, pages_data) == 0xd8);
static_assert(offsetof(FVtPhysicalSpaceView, pages_num) == 0xe0);

struct FIoScatterEntry {
  const void* request;             // +0x00 (points to FFileIoStoreReadRequest*)
  std::uint64_t dst_offset;        // +0x08
  std::uint64_t src_offset;        // +0x10
  std::uint64_t size;              // +0x18
};
static_assert(sizeof(FIoScatterEntry) == 0x20);

struct FIoCompressionCtxView {
  std::uint8_t pad0[0x08];
  std::uint64_t uncomp_buf_size;   // +0x08
  const std::uint8_t* uncomp_buf;  // +0x10
};
static_assert(offsetof(FIoCompressionCtxView, uncomp_buf_size) == 0x08);
static_assert(offsetof(FIoCompressionCtxView, uncomp_buf) == 0x10);

struct FIoCompressedBlockView {
  void* next;                      // +0x00
  std::uint8_t pad0[0x08];
  std::uint64_t comp_method;       // +0x10 (FName)
  std::uint64_t raw_offset;        // +0x18
  std::uint32_t uncomp_size;       // +0x20
  std::uint32_t comp_size;         // +0x24
  std::uint32_t raw_size;          // +0x28
  std::uint8_t pad1[0x0c];
  std::uint8_t raw_blocks_inline[0x10]; // +0x38
  const std::uint8_t* raw_blocks_data;  // +0x48
  std::int32_t raw_blocks_num;          // +0x50
  std::uint8_t pad2[0x04];
  std::uint8_t scatter_inline[0x40];    // +0x58
  const FIoScatterEntry* scatter_data;  // +0x98
  std::int32_t scatter_num;             // +0xa0
  std::uint8_t pad3[0x04];
  const FIoCompressionCtxView* ctx;     // +0xa8
  const std::uint8_t* comp_buf_multi;   // +0xb0
  std::uint8_t enc_key[32];             // +0xb8
  std::uint8_t pad4[0x08];
  const void* sig_hash;                 // +0xe0
  std::uint8_t failed;                  // +0xe8
};
static_assert(offsetof(FIoCompressedBlockView, comp_method) == 0x10);
static_assert(offsetof(FIoCompressedBlockView, raw_blocks_inline) == 0x38);
static_assert(offsetof(FIoCompressedBlockView, raw_blocks_num) == 0x50);
static_assert(offsetof(FIoCompressedBlockView, scatter_inline) == 0x58);
static_assert(offsetof(FIoCompressedBlockView, scatter_data) == 0x98);
static_assert(offsetof(FIoCompressedBlockView, scatter_num) == 0xa0);
static_assert(offsetof(FIoCompressedBlockView, ctx) == 0xa8);
static_assert(offsetof(FIoCompressedBlockView, enc_key) == 0xb8);
static_assert(offsetof(FIoCompressedBlockView, sig_hash) == 0xe0);
static_assert(offsetof(FIoCompressedBlockView, failed) == 0xe8);

} // namespace ep::ue
