// PSOFirstUseGuard: avoid failed locked CAS on initialized PSO FirstFrameUsed stamps.
// All 4 graphics/compute PSO getter and ExecuteAndDestruct sites execute an unconditional
// `lock cmpxchg [stats+0], GFrameCounter` against -1 on every bind after `xchg [stats+8]` and
// `lock inc [stats+18]`. Checking `[stats+0] == -1` first after the preceding `lock inc` full
// barrier eliminates failed locked RMW traffic while preserving exact linearization semantics.

#include "runtime/build_profile.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "PSOFirstUseGuard";

// Wildcarded GFrameCounter rel32 displacements so both GOG 1.2.1 and Steam 1.2.1 match cleanly.
constexpr std::string_view kPat0 =
    "48 8B 51 08 4C 8B 41 30 48 85 D2 74 20 48 8B 0D ?? ?? ?? ?? 48 87 4A 08 F0 48 FF 42 18 "
    "48 8B 0D ?? ?? ?? ?? 48 83 C8 FF F0 48 0F B1 0A 49 8B C0 C3";

constexpr std::string_view kPat1 =
    "48 8B 41 10 4C 8B D1 4C 8B 48 08 4C 8B 58 30 4D 85 C9 74 20 48 8B 05 ?? ?? ?? ?? "
    "49 87 41 08 F0 49 FF 41 18 4C 8B 05 ?? ?? ?? ?? 48 83 C8 FF F0 4D 0F B1 01 "
    "48 8B 4A 38 49 8B D3 45 8A 4A 1C 45 8B 42 18 48 8B 01 48 FF A0 A0 01 00 00";

constexpr std::string_view kPat2 =
    "4C 8B CA 48 8B 51 10 4C 8B 42 08 4D 85 C0 74 20 48 8B 05 ?? ?? ?? ?? "
    "49 87 40 08 F0 49 FF 40 18 48 8B 0D ?? ?? ?? ?? 48 83 C8 FF F0 49 0F B1 08 "
    "49 8B 49 40 48 8B 52 40 48 8B 01 48 FF 60 10";

constexpr std::string_view kPat3 =
    "4C 8B 41 08 4D 85 C0 74 20 48 8B 05 ?? ?? ?? ?? 49 87 40 08 F0 49 FF 40 18 "
    "48 8B 15 ?? ?? ?? ?? 48 83 C8 FF F0 49 0F B1 10 48 8B 41 40 C3";

struct SiteSpec {
  std::string_view pat;
  unsigned off;
  unsigned resume_off;
  unsigned disp1;
  unsigned disp2;
  bool skip_load;
  std::uint8_t test[4];
  std::uint8_t cmp[4];
  unsigned testlen;
};

constexpr SiteSpec kSpecs[4] = {
    {kPat0, 40, 45, 16, 32, false, {0xf6, 0xc2, 7, 0}, {0x48, 0x83, 0x3a, 0xff}, 3},
    {kPat1, 47, 52, 23, 39, false, {0x41, 0xf6, 0xc1, 7}, {0x49, 0x83, 0x39, 0xff}, 4},
    {kPat2, 32, 48, 19, 35, true,  {0x41, 0xf6, 0xc0, 7}, {0x49, 0x83, 0x38, 0xff}, 4},
    {kPat3, 36, 41, 12, 28, false, {0x41, 0xf6, 0xc0, 7}, {0x49, 0x83, 0x38, 0xff}, 4},
};

int g_ready = 0;
AtomicPatch8 g_patches[4]{};

bool write_reljmp(std::uint8_t* at, std::uintptr_t dest) {
  auto next = reinterpret_cast<std::uintptr_t>(at + 5);
  if (!fits_rel32(next, dest)) return false;
  at[0] = 0xe9;
  auto r = static_cast<std::int32_t>(static_cast<std::int64_t>(dest) - static_cast<std::int64_t>(next));
  std::memcpy(at + 1, &r, 4);
  return true;
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t fn_addrs[4]{};
  for (unsigned i = 0; i < 4; ++i) {
    fn_addrs[i] = find_unique(kTag, kSpecs[i].pat);
    if (!fn_addrs[i]) return false;
  }

  // Derive GFrameCounter dynamically from site 0 and cross-check all 8 references across sites 0..3.
  std::uintptr_t frame_va = rel32_target(fn_addrs[0] + kSpecs[0].disp1);
  if (!in_data(frame_va) || (frame_va & 7u) != 0) {
    log_msg(kTag, "GFrameCounter address %p outside aligned .data", reinterpret_cast<void*>(frame_va));
    return false;
  }
  for (unsigned i = 0; i < 4; ++i) {
    if (rel32_target(fn_addrs[i] + kSpecs[i].disp1) != frame_va ||
        rel32_target(fn_addrs[i] + kSpecs[i].disp2) != frame_va) {
      log_msg(kTag, "site %u GFrameCounter linkage mismatch", i);
      return false;
    }
  }

  for (unsigned i = 0; i < 4; ++i) {
    const auto& s = kSpecs[i];
    std::uintptr_t p = fn_addrs[i];
    std::uintptr_t cas_site = p + s.off;
    bool use_skip_load = s.skip_load || ((cas_site & 15u) + 5u > 16u);
    std::uintptr_t site = use_skip_load ? (p + s.disp2 - 3u) : cas_site;
    std::uintptr_t cas_bytes_addr = s.skip_load ? (p + 43u) : cas_site;

    std::uint8_t* q = NearCodeSlab::reserve_rw(kTag, site, 64);
    if (!q) return false;
    unsigned n = 0;
    std::memcpy(q + n, s.test, s.testlen);
    n += s.testlen;
    q[n++] = 0x75;
    q[n++] = 6; // jnz slow (unaligned fallback)
    std::memcpy(q + n, s.cmp, 4);
    n += 4;
    if (use_skip_load) {
      q[n++] = 0x75;
      q[n++] = 16; // jne done (skips 7B mov reg,[GFrameCounter] + 4B or + 5B lock cmpxchg)
      std::memcpy(q + n, reinterpret_cast<const void*>(p + s.disp2 - 3u), 3);
      n += 3;
      auto next_ip = reinterpret_cast<std::uintptr_t>(q + n + 4);
      if (!fits_rel32(next_ip, frame_va)) return false;
      auto gr = static_cast<std::int32_t>(static_cast<std::int64_t>(frame_va) - static_cast<std::int64_t>(next_ip));
      std::memcpy(q + n, &gr, 4);
      n += 4;
      q[n++] = 0x48;
      q[n++] = 0x83;
      q[n++] = 0xc8;
      q[n++] = 0xff; // or rax, -1
      std::memcpy(q + n, reinterpret_cast<const void*>(cas_bytes_addr), 5);
      n += 5;
    } else {
      q[n++] = 0x75;
      q[n++] = 5; // jne done (skips 5B lock cmpxchg)
      std::memcpy(q + n, reinterpret_cast<const void*>(cas_bytes_addr), 5);
      n += 5;
    }
    if (!write_reljmp(q + n, p + s.resume_off)) return false;
    n += 5;
    if (!NearCodeSlab::seal_rx(q, n)) return false;

    if (!prepare_jmp5(site, q, g_patches[i])) {
      log_msg(kTag, "site %u jmp5 preparation failed at %p", i, reinterpret_cast<void*>(site));
      return false;
    }
  }

  g_ready = 1;
  log_msg(kTag, "ready GFrameCounter=%p (4 sites)", reinterpret_cast<void*>(frame_va));
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    PatchTransaction tx;
    for (unsigned i = 0; i < 4; ++i) {
      if (!tx.apply(kTag, g_patches[i])) return 0;
    }
    tx.commit();
    return 1;
  }
  for (int i = 3; i >= 0; --i) {
    restore_patch8(kTag, g_patches[i]);
  }
  return 0;
}

Patch g_patch{
    PatchMeta{
        .key = "PSOFirstUseGuard",
        .subsystem = "D3D12",
        .summary = "Skip redundant locked CAS on already-stamped PSO FirstFrameUsed counters",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {.cmpxchg16b = true},
        .default_auto_on = true,
    },
    set_enabled,
    nullptr,
    nullptr,
};

} // namespace

void register_pso_first_stamp() { register_patch(&g_patch); }

} // namespace ep::patches
