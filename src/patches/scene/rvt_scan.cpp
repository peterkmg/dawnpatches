// RVTOrderedFlagScan: scan scene primitive RVT membership flags 16 bytes at a time with SSE2
// inside FRuntimeVirtualTextureRender::RenderPages, skipping spans of non-member primitives
// while preserving exact eligibility predicate and primitive order.

#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "RVTOrderedFlagScan";

constexpr std::string_view kPatHead =
    "48 8B C4 44 88 48 20 4C 89 40 18 48 89 48 08 55 53 56 41 56 41 57 48 8D A8 18 FF FF FF "
    "48 81 EC C0 01 00 00 44 8B 4A 08 49 8B D8 48 89 4C 24 28 4C 8B C2 4C 8B F2 0F 29 78 98 B2 18 44 0F 29 90";

constexpr std::uint8_t kKernel[] = {
    0x49, 0x8b, 0x86, 0x70, 0x24, 0x00, 0x00, 0x0f, 0xb6, 0x0c, 0x30, 0xf6, 0xc1, 0x01, 0x74, 0x0f,
    0xd1, 0xe9, 0x84, 0x8d, 0x10, 0x01, 0x00, 0x00, 0x74, 0x05, 0xe9, 0x44, 0x33, 0x22, 0x11, 0x41,
    0x8b, 0x8e, 0xc0, 0x23, 0x00, 0x00, 0x44, 0x29, 0xf9, 0x83, 0xf9, 0x10, 0x7c, 0x7a, 0xf3, 0x0f,
    0x6f, 0x1c, 0x30, 0x0f, 0xb6, 0x8d, 0x10, 0x01, 0x00, 0x00, 0xd1, 0xe1, 0x81, 0xe1, 0xfe, 0x00,
    0x00, 0x00, 0x69, 0xc9, 0x01, 0x01, 0x01, 0x01, 0x66, 0x0f, 0x6e, 0xe1, 0x66, 0x0f, 0x70, 0xe4,
    0x00, 0x66, 0x0f, 0xdb, 0xe3, 0x66, 0x0f, 0xef, 0xed, 0x66, 0x0f, 0x74, 0xe5, 0xb9, 0x01, 0x01,
    0x01, 0x01, 0x66, 0x0f, 0x6e, 0xe9, 0x66, 0x0f, 0x70, 0xed, 0x00, 0x66, 0x0f, 0xdb, 0xdd, 0x66,
    0x0f, 0x74, 0xdd, 0x66, 0x0f, 0xdf, 0xe3, 0x66, 0x0f, 0xd7, 0xcc, 0x85, 0xc9, 0x75, 0x20, 0x48,
    0x83, 0xc6, 0x10, 0x41, 0x83, 0xc7, 0x10, 0x45, 0x3b, 0xbe, 0xc0, 0x23, 0x00, 0x00, 0x7c, 0x8f,
    0x44, 0x89, 0x7c, 0x24, 0x30, 0x48, 0x89, 0x74, 0x24, 0x38, 0xe9, 0x55, 0x44, 0x33, 0x22, 0x0f,
    0xbc, 0xc9, 0x48, 0x01, 0xce, 0x41, 0x01, 0xcf, 0x44, 0x89, 0x7c, 0x24, 0x30, 0x48, 0x89, 0x74,
    0x24, 0x38, 0xe9, 0x66, 0x55, 0x44, 0x33, 0x90, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00,
};

int g_ready = 0;
AtomicPatch8 g_patch_site{};

bool replace_exits(std::uint8_t* p, std::size_t n, std::uintptr_t selected, std::uintptr_t done, std::uintptr_t scalar) {
  unsigned found[3]{};
  constexpr std::uint32_t kMarkers[3] = {0x11223344u, 0x22334455u, 0x33445566u};
  std::uintptr_t targets[3] = {selected, done, scalar};
  for (std::size_t i = 1; i + 4 <= n; ++i) {
    for (unsigned j = 0; j < 3; ++j) {
      std::uint32_t v = 0;
      std::memcpy(&v, p + i, 4);
      if (v != kMarkers[j]) continue;
      if (p[i - 1] != 0xe9 || found[j]++) return false;
      auto next = reinterpret_cast<std::uintptr_t>(p + i + 4);
      if (!fits_rel32(next, targets[j])) return false;
      auto rel = static_cast<std::int32_t>(static_cast<std::int64_t>(targets[j]) - static_cast<std::int64_t>(next));
      std::memcpy(p + i, &rel, 4);
    }
  }
  return found[0] == 1 && found[1] == 1 && found[2] == 1;
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t h = find_unique(kTag, kPatHead);
  if (!h) return false;

  // Structural verification of the primitive flag scan loop header & exit (supports GOG + Steam 1.2.1).
  std::uintptr_t loop_top = h + 0x140;
  std::uintptr_t selected = h + 0x165;
  std::uintptr_t skip_next = h + 0x4d7;
  std::uintptr_t done = h + 0x4f4;
  if (!match_bytes(loop_top,
                   "49 8B 86 70 24 00 00 0F B6 04 06 A8 01 0F 84 ?? ?? ?? ?? "
                   "8B C8 8B 85 10 01 00 00 D1 E9 84 C8 0F 84 ?? ?? ?? ?? 45 8B C7") ||
      !match_bytes(done - 23,
                   "44 89 7C 24 30 48 89 74 24 38 45 3B BE C0 23 00 00 0F 8C ?? ?? ?? ??") ||
      rel32_target(loop_top + 15) != skip_next ||
      rel32_target(loop_top + 33) != skip_next ||
      rel32_target(done - 4) != loop_top) {
    log_msg(kTag, "native loop/frame/ABI check failed");
    return false;
  }

  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, loop_top, sizeof(kKernel));
  if (!cave) return false;
  std::memcpy(cave, kKernel, sizeof(kKernel));
  if (!replace_exits(cave, sizeof(kKernel), selected, done, loop_top + 7) ||
      !NearCodeSlab::seal_rx(cave, sizeof(kKernel))) {
    log_msg(kTag, "kernel branch layout/range differs");
    return false;
  }

  if (!prepare_jmp5(loop_top, cave, g_patch_site)) return false;

  g_ready = 1;
  log_msg(kTag, "ready site=%p selected=%p done=%p",
          reinterpret_cast<void*>(loop_top), reinterpret_cast<void*>(selected), reinterpret_cast<void*>(done));
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) return apply_patch8(kTag, g_patch_site) ? 1 : 0;
  restore_patch8(kTag, g_patch_site);
  return 0;
}

Patch g_patch{
    PatchMeta{
        .key = "RVTOrderedFlagScan",
        .subsystem = "Scene",
        .summary = "Scan scene primitive RVT membership flags 16 bytes at a time with SSE2",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_enabled,
    nullptr,
    nullptr,
};

} // namespace

void register_rvt_scan() { register_patch(&g_patch); }

} // namespace ep::patches
