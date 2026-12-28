#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {
// Wildcarded rel32 displacements for GOG 1.2.1 + Steam 1.2.1 compatibility.
constexpr std::string_view kPatCall =
    "4C 8D 0D ?? ?? ?? ?? 41 B8 40 04 00 00 41 8D 52 10 48 8D 8D 40 0F 00 00 "
    "E8 ?? ?? ?? ?? 4C 8B 1D ?? ?? ?? ?? 4C 8D 85 48 0F 00 00";
constexpr std::string_view kHeadEhVec =
    "4D 85 C0 0F 84 C0 00 00 00 55 56 57 48 83 EC 30 48 89 5C 24 50 49 8B F9";
constexpr std::string_view kBodyNoop = "48 8B C1 C3";

AtomicPatch8 g_patch{};
bool g_prepared = false;

bool prepare() {
  if (g_prepared) return g_patch.block_addr != 0;
  g_prepared = true;

  std::uintptr_t hits[8]{};
  std::size_t n = find_all(kPatCall, hits, 8);
  if (n == 0 || n > 8) {
    log_msg("NoopVectorCtorOff", "pattern found %zu times: disabled", n);
    return false;
  }

  std::uintptr_t noop = rel32_target(hits[0] + 3);
  std::uintptr_t ehvec = rel32_target(hits[0] + 25);
  for (std::size_t i = 1; i < n; ++i) {
    if (rel32_target(hits[i] + 3) != noop || rel32_target(hits[i] + 25) != ehvec) {
      log_msg("NoopVectorCtorOff", "inconsistent targets across %zu call sites", n);
      return false;
    }
  }
  if (!match_bytes(noop, kBodyNoop) || !match_bytes(ehvec, kHeadEhVec) ||
      *reinterpret_cast<const std::uint8_t*>(ehvec + 0xc9) != 0xc3) {
    log_msg("NoopVectorCtorOff", "eh_vector_ctor or noop target mismatch");
    return false;
  }

  std::uintptr_t site = ehvec + 3; // single 6-byte `je ret`
  std::uint8_t* cv = NearCodeSlab::reserve_rw("NoopVectorCtorOff", site, 0x20);
  if (!cv) return false;

  std::uintptr_t jmp_next = reinterpret_cast<std::uintptr_t>(cv) + 0x10;
  if (!fits_rel32(jmp_next, ehvec + 9)) return false;

  std::uint8_t code[0x20] = {
      0x74, 0x0E,                                     // je 0x10 (r8 == 0 -> ret)
      0x4C, 0x3B, 0x0D, 0x0F, 0x00, 0x00, 0x00,       // cmp r9, [rip+0x0f] (qword at 0x18)
      0x74, 0x05,                                     // je 0x10 (r9 == noop -> ret)
      0xE9, 0x00, 0x00, 0x00, 0x00,                   // jmp ehvec + 9
      0xC3, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
      0, 0, 0, 0, 0, 0, 0, 0,
  };
  std::int32_t rel_back = static_cast<std::int32_t>(static_cast<std::int64_t>(ehvec + 9) - static_cast<std::int64_t>(jmp_next));
  std::uint64_t noop64 = static_cast<std::uint64_t>(noop);
  std::memcpy(code + 0x0c, &rel_back, 4);
  std::memcpy(code + 0x18, &noop64, 8);
  std::memcpy(cv, code, sizeof(code));
  if (!NearCodeSlab::seal_rx(cv, sizeof(code))) return false;

  if (!prepare_jmp5(site, cv, g_patch)) {
    log_msg("NoopVectorCtorOff", "patch site crosses qword");
    return false;
  }
  return true;
}

int set_noop_ctor(bool enable) {
  if (!prepare()) return 0;
  if (enable) return apply_patch8("NoopVectorCtorOff", g_patch) ? 1 : 0;
  return restore_patch8("NoopVectorCtorOff", g_patch) ? 0 : 1;
}

Patch g_noop_ctor_patch{
    PatchMeta{
        .key = "NoopVectorCtorOff",
        .subsystem = "gc",
        .summary = "Skip empty eh_vector_constructor_iterator loops for no-op constructors",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_noop_ctor,
    nullptr,
    nullptr,
};

} // namespace

void register_noop_ctor() { register_patch(&g_noop_ctor_patch); }

} // namespace ep::patches
