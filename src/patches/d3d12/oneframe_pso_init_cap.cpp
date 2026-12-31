// OneFramePsoInitCap: allocate 22 slots (one 3,632-byte Binned2 block) on the first insertion
// into a per-pass FGraphicsMinimalPipelineStateSet (OneFrameIdTable.KeyVals) instead of 4.
// Eliminates the 4 -> 22 relocation (720 B -> 3,632 B) that translucency passes hit every frame
// while preserving exact element order, local IDs, shader references and subsequent growth.

#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <cstdint>

namespace ep::patches {

namespace {

constexpr const char* kTag = "OneFramePsoInitCap";

// TArray<FGraphicsMinimalPipelineStateInitializer>::ResizeGrow (stride 0xA0, align 8):
//   +0x20: 83 79 0C 00       cmp dword ptr [rcx+0Ch], 0
//   +0x24: B8 04 00 00 00    mov eax, 4                  <- immediate byte at +0x25 (0x04 -> 0x16)
//   +0x29: 74 11             je short ...
//   +0x2B: 48 8D 04 5B ...   rbx + (3 * rbx) / 8 + 16
//   +0x6A: 41 B9 A0 00 00 00 mov r9d, 0A0h
constexpr std::string_view kGrowPat =
    "48 89 5C 24 08 48 89 74 24 10 57 48 83 EC 30 48 63 59 08 8B F2 48 8B F9 3B DA 0F 8C 81 00 00 00 "
    "83 79 0C 00 B8 04 00 00 00 74 11 48 8D 04 5B 48 C1 E8 03 48 83 C0 10 48 03 C3 EB 07 "
    "48 3B D8 48 0F 47 C3 48 8D 0C 80 BA 08 00 00 00 48 C1 E1 05 E8 ?? ?? ?? ?? "
    "48 8B C8 C7 44 24 20 08 00 00 00 48 B8 CD CC CC CC CC CC CC CC 41 B9 A0 00 00 00 48 F7 E1 "
    "B8 FF FF FF 7F 48 8B CF 48 C1 EA 07 3B DA 0F 4F D0 89 57 0C 44 8B C2 8B D6 E8 ?? ?? ?? ??";

// Sole caller inside TRobinHoodHashTable<FGraphicsMinimalPipelineStateInitializer>::FData::Allocate:
//   +0x14: E8 <rel32>        call GrowKeyVals
//   +0x19: 48 8D 0C BF 48 C1 E1 05  rcx = rdi * 0xA0
constexpr std::string_view kAllocCallPat =
    "48 63 7E 08 8D 47 01 89 46 08 3B 46 0C 76 0A 8B D7 48 8B CE E8 ?? ?? ?? ?? "
    "48 8D 0C BF 48 C1 E1 05 48 8D 54 24 20 48 03 0E E8 ?? ?? ?? ??";

int g_ready = 0;
AtomicPatch8 g_patch_imm{};

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t grow_fn = find_unique(kTag, kGrowPat);
  if (!grow_fn) return false;

  std::uintptr_t alloc_site = find_unique(kTag, kAllocCallPat);
  if (!alloc_site) return false;

  if (rel32_target(alloc_site + 0x15) != grow_fn) {
    log_msg(kTag, "AllocLocalElem call target mismatch (got=%p want=%p)",
            reinterpret_cast<void*>(rel32_target(alloc_site + 0x15)),
            reinterpret_cast<void*>(grow_fn));
    return false;
  }

  std::uintptr_t imm_va = grow_fn + 0x25;
  if (*reinterpret_cast<const std::uint8_t*>(imm_va) != 0x04) {
    log_msg(kTag, "initial capacity immediate mismatch");
    return false;
  }

  constexpr std::uint8_t kCap22[1] = {0x16};
  if (!prepare_inline8(imm_va, kCap22, g_patch_imm)) return false;

  g_ready = 1;
  log_msg(kTag, "ready grow=%p imm=%p (4 -> 22)",
          reinterpret_cast<void*>(grow_fn), reinterpret_cast<void*>(imm_va));
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) return apply_patch8(kTag, g_patch_imm) ? 1 : 0;
  restore_patch8(kTag, g_patch_imm);
  return 0;
}

Patch g_patch{
    PatchMeta{
        .key = "OneFramePsoInitCap",
        .subsystem = "Direct3D 12",
        .summary = "Pre-size per-pass OneFrameIdTable to 22 entries to avoid 4 -> 22 relocation",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_on = true,
    },
    set_enabled,
    nullptr,
    nullptr,
};

} // namespace

void register_oneframe_pso_init_cap() { register_patch(&g_patch); }

} // namespace ep::patches
