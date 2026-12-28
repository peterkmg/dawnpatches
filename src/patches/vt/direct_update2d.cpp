// VTDirectUpdate2D: backport UE 5.8.4's direct RHIUpdateTexture2D upload path into UE 5.5.4
// FVirtualTextureUploadCache::Finalize, eliminating staging texture thrashing, Lock/UnlockTexture2D,
// and double GPU copies. Pre-offsets SourceData with SrcX=0, SrcY=0 to avoid UE 5.5.4's
// D3D12Texture.cpp:1867 SkipBorderSize double-multiply bug.

#include "engine/vt_streaming.hpp"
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

constexpr const char* kTag = "VTDirectUpdate2D";

constexpr std::string_view kPatVtFinalize =
    "4C 8D 0D ?? ?? ?? ?? 49 03 7E 18 48 89 7D 88 44 8B 67 60 44 89 65 80 "
    "45 85 E4 0F 84 ?? ?? ?? ?? 8B 5F 04";

struct VtArrayView {
  const void* data;
  std::int32_t num;
  std::int32_t pad;
};

using FnGetBufExt = void* (*)(void* alloc, ue::FVtUploadBufExt* out, std::uint32_t handle);
using FnFreeTile = void (*)(void* alloc, void* rhicmd, std::uint32_t handle);
using FnTransition = void (*)(void* rhicmd, const VtArrayView* infos, std::uint32_t flags);
using FnArrayGrow = void (*)(void* arr, std::int32_t old_num);
using FnUpdateTex2D = void (*)(void* rhi, void* rhicmd, void* tex, std::uint32_t mip,
                               const ue::FUpdateTextureRegion2D* region, std::uint32_t pitch,
                               const std::uint8_t* src);

int g_ready = 0;
AtomicPatch8 g_patch_je{};
const std::uint8_t* g_pixel_formats = nullptr;
void** g_dynamic_rhi_ptr = nullptr;
FnGetBufExt g_fn_get_buf_ext = nullptr;
FnFreeTile g_fn_free_tile = nullptr;
FnTransition g_fn_transition = nullptr;
FnArrayGrow g_fn_array_grow = nullptr;

std::atomic<std::uint64_t> g_stat_pools{0};
std::atomic<std::uint64_t> g_stat_tiles{0};
std::atomic<std::uint64_t> g_stat_fallbacks{0};

bool emit_rel32(std::uint8_t*& w, std::uintptr_t target) {
  auto next_ip = reinterpret_cast<std::uintptr_t>(w + 4);
  if (!fits_rel32(next_ip, target)) return false;
  auto d = static_cast<std::int32_t>(static_cast<std::int64_t>(target) - static_cast<std::int64_t>(next_ip));
  std::memcpy(w, &d, 4);
  w += 4;
  return true;
}

int vt_direct_upload_pool(std::uint8_t* cache, void* rhicmd, ue::FVtPoolEntryView* pool) {
  std::uint8_t fmt = pool->pixel_format;
  std::uint32_t tile_size = pool->tile_size;
  ue::FVtTileEntry* entries = pool->pending_data;
  std::int32_t batch_count = pool->pending_num;
  if (!entries || batch_count <= 0 || !tile_size || !g_dynamic_rhi_ptr) {
    g_stat_fallbacks.fetch_add(1, std::memory_order_relaxed);
    return 0;
  }
  void* rhi = *g_dynamic_rhi_ptr;
  if (!rhi) {
    g_stat_fallbacks.fetch_add(1, std::memory_order_relaxed);
    return 0;
  }

  const std::uint8_t* pf = g_pixel_formats + static_cast<std::size_t>(fmt) * 48u;
  std::uint32_t bx = *reinterpret_cast<const std::uint32_t*>(pf + 0x0c);
  std::uint32_t by = *reinterpret_cast<const std::uint32_t*>(pf + 0x10);
  std::uint32_t bbytes = *reinterpret_cast<const std::uint32_t*>(pf + 0x18);
  if (!bx || !by || !bbytes || (tile_size % bx) || (tile_size % by)) {
    g_stat_fallbacks.fetch_add(1, std::memory_order_relaxed);
    return 0;
  }

  void* tile_alloc = cache + 0x28;
  for (std::int32_t i = 0; i < batch_count; ++i) {
    const ue::FVtTileEntry& e = entries[i];
    std::uint32_t skip = e.submit_skip_border_size;
    if (!e.rhi_submit_texture || skip * 2 >= tile_size || (skip % bx) || (skip % by)) {
      g_stat_fallbacks.fetch_add(1, std::memory_order_relaxed);
      return 0;
    }
    ue::FVtUploadBufExt buf{};
    g_fn_get_buf_ext(tile_alloc, &buf, e.tile_handle);
    if (buf.rhi_buffer != nullptr || buf.buffer_memory == nullptr || buf.stride == 0) {
      if (buf.rhi_buffer) {
        auto* rc = reinterpret_cast<volatile LONG*>(static_cast<std::uint8_t*>(buf.rhi_buffer) + 8);
        InterlockedDecrement(rc);
      }
      g_stat_fallbacks.fetch_add(1, std::memory_order_relaxed);
      return 0;
    }
  }

  auto** vtbl = *static_cast<void***>(rhi);
  auto fn_update_tex2d = reinterpret_cast<FnUpdateTex2D>(vtbl[0x210 / 8]);
  auto* upd_arr = reinterpret_cast<ue::TArray<void*>*>(cache + 0xc0);

  for (std::int32_t i = 0; i < batch_count; ++i) {
    const ue::FVtTileEntry& e = entries[i];
    void* tex = e.rhi_submit_texture;
    std::uint32_t skip = e.submit_skip_border_size;
    std::uint32_t submit_sz = tile_size - skip * 2;

    bool found = false;
    for (std::int32_t j = 0; j < upd_arr->num; ++j) {
      if (upd_arr->data[j] == tex) {
        found = true;
        break;
      }
    }
    if (!found) {
      std::uint8_t info[64]{};
      *reinterpret_cast<std::uint32_t*>(info + 0x00) = 0xffffffffu;
      *reinterpret_cast<std::uint32_t*>(info + 0x04) = 0xffffffffu;
      *reinterpret_cast<std::uint32_t*>(info + 0x08) = 0xffffffffu;
      *reinterpret_cast<void**>(info + 0x10) = tex;
      info[0x18] = 1; // EType::Texture
      *reinterpret_cast<std::uint32_t*>(info + 0x1c) = 0;       // ERHIAccess::Unknown
      *reinterpret_cast<std::uint32_t*>(info + 0x20) = 0x2000u; // ERHIAccess::CopyDest
      VtArrayView view{info, 1, 0};
      g_fn_transition(rhicmd, &view, 1u); // NoFence

      std::int32_t old_num = upd_arr->num;
      upd_arr->num = old_num + 1;
      if (old_num + 1 > upd_arr->max) g_fn_array_grow(upd_arr, old_num);
      upd_arr->data[old_num] = tex;
    }

    ue::FVtUploadBufExt buf{};
    g_fn_get_buf_ext(tile_alloc, &buf, e.tile_handle);

    std::uint32_t skip_bx = skip / bx;
    std::uint32_t skip_by = skip / by;
    const std::uint8_t* src = static_cast<const std::uint8_t*>(buf.buffer_memory) +
                              static_cast<std::size_t>(buf.buffer_offset) +
                              static_cast<std::size_t>(skip_bx) * bbytes +
                              static_cast<std::size_t>(skip_by) * buf.stride;

    ue::FUpdateTextureRegion2D reg{
        e.submit_dest_x * submit_sz,
        e.submit_dest_y * submit_sz,
        0,
        0,
        submit_sz,
        submit_sz,
    };
    fn_update_tex2d(rhi, rhicmd, tex, 0u, &reg, buf.stride, src);
    g_fn_free_tile(tile_alloc, rhicmd, e.tile_handle);
  }

  pool->pending_num = 0;
  g_stat_pools.fetch_add(1, std::memory_order_relaxed);
  g_stat_tiles.fetch_add(static_cast<std::uint64_t>(batch_count), std::memory_order_relaxed);
  return 1;
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t p = find_unique(kTag, kPatVtFinalize);
  if (!p) return false;

  std::uintptr_t je_at = p + 26;
  std::uintptr_t skip_target = rel32_target(je_at + 2);
  std::uintptr_t next_pool_r9 = skip_target - 7;
  std::uintptr_t fallback_at = je_at + 6;
  if (skip_target <= fallback_at || skip_target - fallback_at > 0x1000) {
    log_msg(kTag, "unexpected skip_target span");
    return false;
  }

  std::uintptr_t pf1 = rel32_target(p + 3);
  if (!match_bytes(next_pool_r9, "4C 8D 0D ?? ?? ?? ?? 8B 45 84") || rel32_target(next_pool_r9 + 3) != pf1) {
    log_msg(kTag, "GPixelFormats cross-check failed");
    return false;
  }

  std::size_t body_len = static_cast<std::size_t>(skip_target - p);
  std::uintptr_t rhi_load = find_unique_in(p, body_len, "48 8B 0D ?? ?? ?? ?? 48 8D 54 24 70");
  std::uintptr_t call_get = find_unique_in(p, body_len, "E8 ?? ?? ?? ?? 44 8B 4C 24 54");
  std::uintptr_t call_free = find_unique_in(p, body_len, "E8 ?? ?? ?? ?? 48 8D 4D E0 E8");
  std::uintptr_t call_trans = find_unique_in(p, body_len, "E8 ?? ?? ?? ?? 4C 63 6F 08");
  std::uintptr_t call_grow = find_unique_in(p, body_len, "E8 ?? ?? ?? ?? 48 8B 45 90");
  if (!rhi_load || !call_get || !call_free || !call_trans || !call_grow) {
    log_msg(kTag, "Finalize helper call layout mismatch");
    return false;
  }

  g_pixel_formats = reinterpret_cast<const std::uint8_t*>(pf1);
  g_dynamic_rhi_ptr = reinterpret_cast<void**>(rel32_target(rhi_load + 3));
  g_fn_get_buf_ext = reinterpret_cast<FnGetBufExt>(rel32_target(call_get + 1));
  g_fn_free_tile = reinterpret_cast<FnFreeTile>(rel32_target(call_free + 1));
  g_fn_transition = reinterpret_cast<FnTransition>(rel32_target(call_trans + 1));
  g_fn_array_grow = reinterpret_cast<FnArrayGrow>(rel32_target(call_grow + 1));

  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, je_at, 128);
  if (!cave) return false;
  std::uint8_t* w = cave;

  *w++ = 0x0f; *w++ = 0x84;
  if (!emit_rel32(w, skip_target)) return false;
  *w++ = 0x41; *w++ = 0x51;                                         // push r9
  *w++ = 0x48; *w++ = 0x83; *w++ = 0xec; *w++ = 0x28;               // sub rsp, 0x28
  *w++ = 0x4c; *w++ = 0x89; *w++ = 0xf1;                            // mov rcx, r14 (cache)
  *w++ = 0x48; *w++ = 0x89; *w++ = 0xf2;                            // mov rdx, rsi (RHICmdList)
  *w++ = 0x49; *w++ = 0x89; *w++ = 0xf8;                            // mov r8, rdi (PoolEntry)
  auto fn_addr = reinterpret_cast<std::uintptr_t>(&vt_direct_upload_pool);
  *w++ = 0x48; *w++ = 0xb8; std::memcpy(w, &fn_addr, 8); w += 8;
  *w++ = 0xff; *w++ = 0xd0;                                         // call rax
  *w++ = 0x48; *w++ = 0x83; *w++ = 0xc4; *w++ = 0x28;               // add rsp, 0x28
  *w++ = 0x41; *w++ = 0x59;                                         // pop r9
  *w++ = 0x85; *w++ = 0xc0;                                         // test eax, eax
  *w++ = 0x0f; *w++ = 0x85;
  if (!emit_rel32(w, next_pool_r9)) return false;
  *w++ = 0xe9;
  if (!emit_rel32(w, fallback_at)) return false;

  if (!NearCodeSlab::seal_rx(cave, static_cast<std::size_t>(w - cave))) return false;

  auto cave_addr = reinterpret_cast<std::uintptr_t>(cave);
  if (!fits_rel32(je_at + 5, cave_addr)) return false;
  auto d_entry = static_cast<std::int32_t>(static_cast<std::int64_t>(cave_addr) - static_cast<std::int64_t>(je_at + 5));
  std::uint8_t jmp[6]{0xe9, 0, 0, 0, 0, 0x90};
  std::memcpy(jmp + 1, &d_entry, 4);
  if (!prepare_inline8(je_at, jmp, g_patch_je)) return false;

  g_ready = 1;
  log_msg(kTag, "ready je=%p skip=%p", reinterpret_cast<void*>(je_at), reinterpret_cast<void*>(skip_target));
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) return apply_patch8(kTag, g_patch_je) ? 1 : 0;
  restore_patch8(kTag, g_patch_je);
  return 0;
}

void report_stats(FILE* f) {
  if (g_ready <= 0) return;
  std::fprintf(f, "[VTDirectUpdate2D]\nPools=%llu\nTiles=%llu\nFallbacks=%llu\n",
               static_cast<unsigned long long>(g_stat_pools.load(std::memory_order_relaxed)),
               static_cast<unsigned long long>(g_stat_tiles.load(std::memory_order_relaxed)),
               static_cast<unsigned long long>(g_stat_fallbacks.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = "VTDirectUpdate2D",
        .subsystem = "VirtualTexture",
        .summary = "Upload VT tiles via direct RHIUpdateTexture2D instead of staging texture thrashing",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_enabled,
    nullptr,
    report_stats,
};

} // namespace

void register_vt_direct_update2d() { register_patch(&g_patch); }

} // namespace ep::patches
