#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"

namespace ep::patches {

namespace {
constexpr std::string_view kPatScatter =
    "8B 48 14 0F AF 48 10 39 4D 60 0F 87 ?? ?? ?? ?? D1 E9 44 3B F1 0F 82 ?? ?? ?? ?? "
    "48 8B 45 40 48 8D 5E 28 48 8B 0B 48 85 C9 0F 84 ?? ?? ?? ?? "
    "8B 51 14 0F AF 51 10 39 55 50 0F 87 ?? ?? ?? ?? D1 EA 3B C2 0F 82";

AtomicPatch8 g_patch1{};
AtomicPatch8 g_patch2{};
bool g_prepared = false;

bool prepare() {
  if (g_prepared) return g_patch1.block_addr != 0;
  g_prepared = true;

  std::uintptr_t p = find_unique("ScatterUploadKeepCap", kPatScatter);
  if (!p) return false;

  std::uintptr_t cmp1 = p + 18; // 44 3b f1 -> clc; nop2
  std::uintptr_t cmp2 = p + 65; // 3b c2    -> clc; nop
  if (!match_bytes(cmp1, "44 3B F1 0F 82") || !match_bytes(cmp2, "3B C2 0F 82")) {
    log_msg("ScatterUploadKeepCap", "shrink compare bytes mismatch");
    return false;
  }

  constexpr std::uint8_t kRep1[3] = {0xF8, 0x66, 0x90};
  constexpr std::uint8_t kRep2[2] = {0xF8, 0x90};
  if (!prepare_inline8(cmp1, kRep1, g_patch1) || !prepare_inline8(cmp2, kRep2, g_patch2) ||
      g_patch1.block_addr == g_patch2.block_addr) {
    log_msg("ScatterUploadKeepCap", "qword layout mismatch");
    return false;
  }
  return true;
}

int set_scatter_upload_keep_cap(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    PatchTransaction tx;
    if (!tx.apply("ScatterUploadKeepCap", g_patch1) || !tx.apply("ScatterUploadKeepCap", g_patch2)) {
      return 0;
    }
    tx.commit();
    return 1;
  }
  bool ok2 = restore_patch8("ScatterUploadKeepCap", g_patch2);
  bool ok1 = restore_patch8("ScatterUploadKeepCap", g_patch1);
  return (ok1 && ok2) ? 0 : 1;
}

Patch g_scatter_cap_patch{
    PatchMeta{
        .key = "ScatterUploadKeepCap",
        .subsystem = "d3d12",
        .summary = "Prevent shrink-reallocation thrashing in FRDGScatterUploadBuffer::Init",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_scatter_upload_keep_cap,
    nullptr,
    nullptr,
};

} // namespace

void register_scatter_upload_keep_cap() { register_patch(&g_scatter_cap_patch); }

} // namespace ep::patches
