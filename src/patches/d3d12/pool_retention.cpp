#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <cstdint>
#include <cstring>

namespace ep::patches {
namespace {

constexpr const char* kTag = "D3D12PoolRetention";

// Narrow, immediate-only idle retention tuning for the three Nanite/buffer upload pools:
//   - UploadBigBlock (system RAM upload heap): 20 -> 240 frames (~3.0s at 80 FPS)
//   - DefaultBufPool (VRAM buffer pools):      20 -> 120 frames (~1.5s at 80 FPS)
//   - FRDGBufferPool (RDG pooled buffers):     30 -> 120 frames (~1.5s at 80 FPS)
// Texture pools (TexAlloc) and FastAllocator are intentionally left at stock retention
// to keep VRAM and RAM growth tightly bounded on constrained GPUs.
// All three sites patch a single immediate byte in place via aligned 8-byte atomic CAS
// (no caves, no instruction-boundary changes, safe under live toggle).
constexpr std::uint8_t kUploadBigBlockFrames = 240; // 0xF0 (mov edx, imm32 low byte)
constexpr std::uint8_t kDefaultBufPoolFrames = 120; // 0x78 (mov edx, imm32 low byte)
constexpr std::uint8_t kRdgBufPoolFrames = 120;     // 0x78 (cmp ecx, imm8; <= 127 sign-extended)

// 1. FD3D12Adapter::EndFrame -> UploadHeapAllocator::BigBlockAllocator.CleanUpAllocations(20)
constexpr std::string_view kPatUploadBigBlock =
    "48 8D 8F E8 00 00 00 BA 14 00 00 00 E8 ?? ?? ?? ?? "
    "48 8B CB FF 15 ?? ?? ?? ?? "
    "48 8D 8F E8 01 00 00 BA 14 00 00 00";

// 2. FD3D12DynamicRHI::RHIEndFrame -> DefaultBufferPool->CleanUpAllocations(20)
constexpr std::string_view kPatDefaultBufPool =
    "48 8B 0F 48 85 C9 74 0A BA 14 00 00 00 E8 ?? ?? ?? ?? 48 83 C7 08 EB E3";

// Shared FD3D12PoolAllocator::CleanUpAllocations prologue (identical on GOG and Steam 1.2.1)
constexpr std::string_view kPatCleanUpPrologue =
    "48 89 5C 24 10 48 89 6C 24 18 48 89 74 24 20 57 41 54 41 55 41 56 41 57 48 81 EC 60 03 00 00";

// 3. FRDGBufferPool::TickPoolElements -> (FrameCounter - LastUsedFrame) > 30
constexpr std::string_view kPatRdgBufPool =
    "2B 88 9C 00 00 00 41 83 F8 01 74 30 FF C3 48 83 C7 08 3B DA 7C D4";

AtomicPatch8 g_patch_upload{};
AtomicPatch8 g_patch_bufpool{};
AtomicPatch8 g_patch_rdg{};
bool g_prepared = false;
bool g_ready = false;

std::uintptr_t resolve_call_e8(std::uintptr_t call_addr) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(call_addr);
  if (p[0] != 0xE8) return 0;
  std::int32_t rel = 0;
  std::memcpy(&rel, p + 1, 4);
  return call_addr + 5 + static_cast<std::intptr_t>(rel);
}

bool prepare() {
  if (g_prepared) return g_ready;
  g_prepared = true;

  std::uintptr_t p_up = find_unique(kTag, kPatUploadBigBlock);
  std::uintptr_t p_buf = find_unique(kTag, kPatDefaultBufPool);
  std::uintptr_t p_rdg = find_unique(kTag, kPatRdgBufPool);
  if (!p_up || !p_buf || !p_rdg) {
    log_msg(kTag, "signature lookup failed (up=%p buf=%p rdg=%p)",
            reinterpret_cast<void*>(p_up), reinterpret_cast<void*>(p_buf),
            reinterpret_cast<void*>(p_rdg));
    return false;
  }

  // Structural cross-check: both D3D12 pool cleanups must call the exact same verified CleanUpAllocations body
  std::uintptr_t fn_up = resolve_call_e8(p_up + 12);
  std::uintptr_t fn_buf = resolve_call_e8(p_buf + 13);
  if (!fn_up || fn_up != fn_buf || !match_bytes(fn_up, kPatCleanUpPrologue)) {
    log_msg(kTag, "CleanUpAllocations target or prologue mismatch (up=%p buf=%p)",
            reinterpret_cast<void*>(fn_up), reinterpret_cast<void*>(fn_buf));
    return false;
  }

  // Validate exact immediate instruction bytes before patching
  if (!match_bytes(p_up + 7, "BA 14 00 00 00") ||
      !match_bytes(p_buf + 8, "BA 14 00 00 00")) {
    log_msg(kTag, "D3D12 frame lag immediate bytes mismatch");
    return false;
  }

  // Resolve FRDGBufferPool::TickPoolElements `74 30` target -> `83 F9 1E 76 CB`
  std::int8_t je_rel = *reinterpret_cast<const std::int8_t*>(p_rdg + 11);
  std::uintptr_t cmp_site = (p_rdg + 12) + static_cast<std::intptr_t>(je_rel);
  if (!match_bytes(cmp_site, "83 F9 1E 76")) {
    log_msg(kTag, "FRDGBufferPool cmp ecx, 0x1e bytes mismatch at %p",
            reinterpret_cast<void*>(cmp_site));
    return false;
  }
  std::int8_t jbe_rel = *reinterpret_cast<const std::int8_t*>(cmp_site + 4);
  std::uintptr_t jbe_dst = (cmp_site + 5) + static_cast<std::intptr_t>(jbe_rel);
  if (jbe_dst != p_rdg + 12) {
    log_msg(kTag, "FRDGBufferPool jbe target mismatch (%p != %p)",
            reinterpret_cast<void*>(jbe_dst), reinterpret_cast<void*>(p_rdg + 12));
    return false;
  }

  // Single-byte immediate patches inside aligned 8-byte blocks (no instruction boundaries changed)
  static_assert(kRdgBufPoolFrames <= 127, "cmp ecx, imm8 sign-extends imm8");
  constexpr std::uint8_t kUpByte[1] = {kUploadBigBlockFrames};
  constexpr std::uint8_t kBufByte[1] = {kDefaultBufPoolFrames};
  constexpr std::uint8_t kRdgByte[1] = {kRdgBufPoolFrames};
  if (!prepare_inline8(p_up + 8, kUpByte, g_patch_upload) ||
      !prepare_inline8(p_buf + 9, kBufByte, g_patch_bufpool) ||
      !prepare_inline8(cmp_site + 2, kRdgByte, g_patch_rdg)) {
    log_msg(kTag, "inline 8-byte prepare failed");
    return false;
  }
  if (g_patch_upload.width != 8 || g_patch_bufpool.width != 8 || g_patch_rdg.width != 8) {
    log_msg(kTag, "unexpected non-8B CAS width");
    return false;
  }

  g_ready = true;
  return true;
}

int set_d3d12_pool_retention(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    PatchTransaction tx;
    if ((!g_patch_upload.installed && !tx.apply(kTag, g_patch_upload)) ||
        (!g_patch_bufpool.installed && !tx.apply(kTag, g_patch_bufpool)) ||
        (!g_patch_rdg.installed && !tx.apply(kTag, g_patch_rdg))) {
      tx.rollback(kTag);
      bool any_installed =
          g_patch_upload.installed || g_patch_bufpool.installed || g_patch_rdg.installed;
      return any_installed ? -1 : 0;
    }
    tx.commit();
    return 1;
  }
  bool ok = true;
  if (g_patch_rdg.installed) ok &= restore_patch8(kTag, g_patch_rdg);
  if (g_patch_bufpool.installed) ok &= restore_patch8(kTag, g_patch_bufpool);
  if (g_patch_upload.installed) ok &= restore_patch8(kTag, g_patch_upload);
  return ok ? 0 : -1;
}

Patch g_d3d12_pool_retention_patch{
    PatchMeta{
        .key = "D3D12PoolRetention",
        .subsystem = "d3d12",
        .summary = "Extend D3D12 upload/buffer and RDG buffer pool idle retention (20-30 -> 120-240 frames) via immediate-only CAS",
        .section = IniSection::Optional,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = false,
    },
    set_d3d12_pool_retention,
    nullptr,
    nullptr,
};

} // namespace

void register_d3d12_pool_retention() { register_patch(&g_d3d12_pool_retention_patch); }

} // namespace ep::patches
