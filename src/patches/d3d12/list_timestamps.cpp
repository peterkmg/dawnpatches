#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"

namespace ep::patches {

namespace {
constexpr std::string_view kPatSubmit =
    "4D 85 FF 0F 84 ?? ?? ?? ?? 49 8B 57 68 48 85 D2 74 0C 49 8B 47 60";
constexpr std::string_view kPatContext =
    "4D 85 F6 0F 84 ?? ?? ?? ?? 49 8B 56 68 48 85 D2 74 0C 49 8B 46 60";
constexpr std::string_view kSkipHeads[2] = {"48 8B CF E8", "4D 85 E4 74"};

AtomicPatch8 g_patches[2]{};
bool g_prepared = false;

bool prepare() {
  if (g_prepared) return g_patches[0].block_addr != 0;
  g_prepared = true;

  constexpr std::string_view kPats[2] = {kPatSubmit, kPatContext};
  constexpr std::uint8_t kNopJmp[2] = {0x90, 0xE9};

  AtomicPatch8 tmp[2]{};
  for (int i = 0; i < 2; ++i) {
    std::uintptr_t p = find_unique("ListTimestampsOff", kPats[i]);
    if (!p) return false;
    std::uintptr_t je = p + 3;
    std::uintptr_t target = rel32_target(je + 2);
    if (!match_bytes(target, kSkipHeads[i])) {
      log_msg("ListTimestampsOff", "site %d skip target mismatch", i);
      return false;
    }
    if (!prepare_inline8(je, kNopJmp, tmp[i])) {
      log_msg("ListTimestampsOff", "site %d opcode crosses qword", i);
      return false;
    }
  }
  g_patches[0] = tmp[0];
  g_patches[1] = tmp[1];
  return true;
}

int set_list_timestamps(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    PatchTransaction tx;
    if (!tx.apply("ListTimestampsOff", g_patches[0]) || !tx.apply("ListTimestampsOff", g_patches[1])) {
      return 0;
    }
    tx.commit();
    return 1;
  }
  bool ok1 = restore_patch8("ListTimestampsOff", g_patches[1]);
  bool ok0 = restore_patch8("ListTimestampsOff", g_patches[0]);
  return (ok0 && ok1) ? 0 : 1;
}

Patch g_list_ts_patch{
    PatchMeta{
        .key = "ListTimestampsOff",
        .subsystem = "d3d12",
        .summary = "Skip per-command-list GPU begin/end timestamps (disables Dynamic Resolution and stat gpu)",
        .section = IniSection::Optional,
        .fidelity = Fidelity::Tradeoff,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = false,
    },
    set_list_timestamps,
    nullptr,
    nullptr,
};

} // namespace

void register_list_timestamps() { register_patch(&g_list_ts_patch); }

} // namespace ep::patches
