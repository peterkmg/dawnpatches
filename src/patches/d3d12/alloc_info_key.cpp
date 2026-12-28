#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <cstring>

namespace ep::patches {

namespace {
constexpr std::string_view kPatAllocInfo =
    "48 8D 95 B0 00 00 00 48 8B 01 FF 90 28 06 00 00 49 8B 7E 38 48 8D 8D B0 00 00 00 BA 40 00 00 00 E8 ?? ?? ?? ?? 4C 8D BF 58 13 00 00";

AtomicPatch8 g_patch{};
bool g_prepared = false;

bool prepare() {
  if (g_prepared) return g_patch.block_addr != 0;
  g_prepared = true;

  std::uintptr_t p = find_unique("AllocInfoKeyFix", kPatAllocInfo);
  if (!p) return false;

  std::uintptr_t site = p + 20; // lea rcx, [rbp+0xb0] (7 bytes)
  std::uint8_t stub[] = {
      0xC7, 0x85, 0xB4, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // mov dword ptr [rbp+0xb4], 0 (zero D3D12_RESOURCE_DESC padding)
      0x48, 0x8D, 0x8D, 0xB0, 0x00, 0x00, 0x00,                   // lea rcx, [rbp+0xb0]
      0xE9, 0x00, 0x00, 0x00, 0x00,                               // jmp site + 7
  };

  std::uint8_t* cave = NearCodeSlab::reserve_rw("AllocInfoKeyFix", site, sizeof(stub));
  if (!cave) return false;
  std::uintptr_t next_ip = reinterpret_cast<std::uintptr_t>(cave) + sizeof(stub);
  if (!fits_rel32(next_ip, site + 7)) return false;

  std::int32_t back = static_cast<std::int32_t>(static_cast<std::int64_t>(site + 7) - static_cast<std::int64_t>(next_ip));
  std::memcpy(stub + sizeof(stub) - 4, &back, 4);
  std::memcpy(cave, stub, sizeof(stub));
  if (!NearCodeSlab::seal_rx(cave, sizeof(stub))) return false;

  if (!prepare_jmp5(site, cave, g_patch)) {
    log_msg("AllocInfoKeyFix", "patch site crosses qword boundary");
    return false;
  }
  return true;
}

int set_alloc_info_key(bool enable) {
  if (!prepare()) return 0;
  if (enable) return apply_patch8("AllocInfoKeyFix", g_patch) ? 1 : 0;
  return restore_patch8("AllocInfoKeyFix", g_patch) ? 0 : 1;
}

Patch g_alloc_info_patch{
    PatchMeta{
        .key = "AllocInfoKeyFix",
        .subsystem = "d3d12",
        .summary = "Zero uninitialized D3D12_RESOURCE_DESC padding before hashing in allocation-info cache",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_alloc_info_key,
    nullptr,
    nullptr,
};

} // namespace

void register_alloc_info_key() { register_patch(&g_alloc_info_patch); }

} // namespace ep::patches
