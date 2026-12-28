// MaterialRelevanceInlineModels: replace UMaterialInterface::GetRelevance_Concurrent's temporary
// heap-allocated 2-element {1, 4} TArray loop with a stateless inline bitmask check (`mask & 0x12`).

#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "MaterialRelevanceInlineModels";

constexpr std::string_view kPatConst =
    "48 8B 03 4C 8D 0D ?? ?? ?? ?? 41 BA 02 00 00 00 4C 89 AC 24 C0 00 00 00 4C 8D 2D ?? ?? ?? ?? "
    "4C 8D 1D ?? ?? ?? ?? 4C 8B 80 40 02 00 00 ?? 8D 35 ?? ?? ?? ?? 45 8D 62 FF 4D 3B C5 0F 85";
constexpr std::string_view kPatBlock =
    "45 33 C0 44 89 65 B0 41 8B D2 C7 45 B4 04 00 00 00 48 8D 4D C8 48 C7 45 C8 00 00 00 00 44 89 55 "
    "D0 E8 ?? ?? ?? ?? 48 8B 4D C8 48 8B 55 B0 48 89 11 48 8B 55 C8 48 63 45 D0 48 8B CA 4C 8D 0C 82 "
    "49 3B D1 74 2A 44 0F B7 07 8B 01 41 0F A3 C0 0F 83 ?? ?? ?? ?? 48 8B 43 10 48 85 C0 74 11 48 8B "
    "40 28 F6 80 43 02 00 00 08 0F 85 ?? ?? ?? ?? C6 45 A4 00 48 85 D2 0F 85 ?? ?? ?? ?? ?? 8B 06 48 "
    "8B 90 30 04 00 00 48 8D 05";
constexpr std::string_view kPatAllocProlog =
    "48 89 5C 24 08 48 89 74 24 10 57 48 83 EC 30 48 63 DA 41 8B F8 48 8B F1 85 D2 74 71 "
    "48 8B 0D ?? ?? ?? ?? 4C 8B CB 49 C1 E1 02";

int g_ready = 0;
AtomicPatch8 g_patch_jmp{};

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t k = find_unique(kTag, kPatConst);
  std::uintptr_t b = find_unique(kTag, kPatBlock);
  if (!k || !b) return false;

  std::uintptr_t a = rel32_target(b + 34);
  std::uintptr_t l = rel32_target(b + 81);
  std::uintptr_t t = rel32_target(b + 107);
  std::uintptr_t f = rel32_target(b + 120);

  if (b != k + 0x10a ||
      !match_bytes(a, kPatAllocProlog) ||
      !match_bytes(l, "48 83 C1 04 49 3B C9 0F 84 ?? ?? ?? ?? E9 ?? ?? ?? ??") ||
      !match_bytes(t, "C6 45 A4 10 E9 ?? ?? ?? ??") ||
      !match_bytes(f, "48 8B CA E8 ?? ?? ?? ?? E9 ?? ?? ?? ??") ||
      rel32_target(l + 9) != b + 111 || rel32_target(l + 14) != b + 73 ||
      rel32_target(t + 5) != b + 115 || rel32_target(f + 9) != b + 124) {
    log_msg(kTag, "loop/allocation linkage differs");
    return false;
  }

  std::uintptr_t jump = b + 29;
  std::uintptr_t resume = b + 124;

  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, jump, 64);
  if (!cave) return false;

  std::uint8_t code[] = {
      0xc6, 0x45, 0xa4, 0x00,
      0x66, 0xf7, 0x07, 0x12, 0x00,
      0x74, 0x1a,
      0x48, 0x8b, 0x43, 0x10,
      0x48, 0x85, 0xc0,
      0x74, 0x11,
      0x48, 0x8b, 0x40, 0x28,
      0xf6, 0x80, 0x43, 0x02, 0x00, 0x00, 0x08,
      0x74, 0x04,
      0xc6, 0x45, 0xa4, 0x10,
      0xe9, 0, 0, 0, 0
  };
  auto cave_end = reinterpret_cast<std::uintptr_t>(cave + sizeof(code));
  if (!fits_rel32(cave_end, resume)) return false;
  auto rel = static_cast<std::int32_t>(static_cast<std::int64_t>(resume) - static_cast<std::int64_t>(cave_end));
  std::memcpy(code + sizeof(code) - 4, &rel, 4);
  std::memcpy(cave, code, sizeof(code));
  if (!NearCodeSlab::seal_rx(cave, sizeof(code))) return false;

  if (!prepare_jmp5(jump, cave, g_patch_jmp)) return false;

  g_ready = 1;
  log_msg(kTag, "ready jump=%p resume=%p", reinterpret_cast<void*>(jump), reinterpret_cast<void*>(resume));
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) return apply_patch8(kTag, g_patch_jmp) ? 1 : 0;
  restore_patch8(kTag, g_patch_jmp);
  return 0;
}

Patch g_patch{
    PatchMeta{
        .key = "MaterialRelevanceInlineModels",
        .subsystem = "Scene",
        .summary = "Eliminate per-query heap TArray {1,4} allocation in UMaterialInterface::GetRelevance_Concurrent",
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

void register_material_models() { register_patch(&g_patch); }

} // namespace ep::patches
