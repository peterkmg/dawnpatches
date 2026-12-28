#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {
constexpr std::string_view kPatMark1 =
    "48 8B 53 08 44 8B 0D ?? ?? ?? ?? 0F 10 0B 8B 42 08 41 85 C1 74 28 "
    "45 8B C1 41 F7 D0 0F 0D 4A 08 8B 42 08 8B C8 41 23 C8 F0 0F B1 4A 08 75 F4 "
    "8B 0D ?? ?? ?? ?? F0 09 4A 08 41 85 C1 75 57 33 C9";
constexpr std::string_view kPatMark2 =
    "8B 43 08 44 8B 15 ?? ?? ?? ?? 48 8B 16 4D 8B 1E 41 8B 40 08 0F 10 0B 41 85 C2 74 2C "
    "45 8B CA 41 F7 D1 41 0F 0D 48 08 41 8B 40 08 8B C8 41 23 C9 F0 41 0F B1 48 08 75 F3 "
    "8B 0D ?? ?? ?? ?? F0 41 09 48 08 41 85 C2 75 59";
constexpr std::string_view kHeadWin = "66 0F 7E C8 49 8D 4B 18";

AtomicPatch8 g_patches[2]{};
bool g_prepared = false;

bool prepare() {
  if (g_prepared) return g_patches[0].block_addr != 0;
  g_prepared = true;

  std::uintptr_t p1 = find_unique("GCMarkSingleAtomic", kPatMark1);
  std::uintptr_t p2 = find_unique("GCMarkSingleAtomic", kPatMark2);
  if (!p1 || !p2) return false;

  std::uintptr_t unreach1 = rel32_target(p1 + 7);
  std::uintptr_t reach1 = rel32_target(p1 + 49);
  std::uintptr_t unreach2 = rel32_target(p2 + 6);
  std::uintptr_t reach2 = rel32_target(p2 + 58);

  std::uintptr_t s1 = p1 + 40;
  std::uintptr_t s2 = p2 + 48;
  bool s1_pre = ((s1 & 15u) + 5u > 16u);
  bool s2_pre = ((s2 & 15u) + 5u > 16u);
  if (s1_pre) s1 = p1 + 32; // `8B 42 08` (mov eax, [rdx+8]) immediately after prefetchw
  if (s2_pre) s2 = p2 + 39; // `41 8B 40 08` (mov eax, [r8+8]) immediately after prefetchw

  std::uintptr_t lose1 = p1 + 62;
  std::uintptr_t win1 = lose1 + *reinterpret_cast<const std::int8_t*>(p1 + 61);
  std::uintptr_t lose2 = p2 + 72;
  std::uintptr_t win2 = lose2 + *reinterpret_cast<const std::int8_t*>(p2 + 71);

  if (unreach1 != unreach2 || reach1 != reach2 || !match_bytes(win1, kHeadWin) || !match_bytes(win2, kHeadWin)) {
    log_msg("GCMarkSingleAtomic", "flag globals or enqueue targets mismatch");
    return false;
  }

  std::uint8_t* cv = NearCodeSlab::reserve_rw("GCMarkSingleAtomic", s1, 0x80);
  if (!cv) return false;
  std::uint8_t* c1 = cv;
  std::uint8_t* c2 = cv + 0x40;

  auto rel = [](std::uint8_t* next_ptr, std::uintptr_t dst, std::int32_t& out) -> bool {
    std::uintptr_t next = reinterpret_cast<std::uintptr_t>(next_ptr);
    if (!fits_rel32(next, dst)) return false;
    out = static_cast<std::int32_t>(static_cast<std::int64_t>(dst) - static_cast<std::int64_t>(next));
    return true;
  };

  std::size_t off1 = s1_pre ? 3u : 0u;
  std::size_t off2 = s2_pre ? 4u : 0u;
  std::int32_t d1_reach = 0, d1_win = 0, d1_lose = 0;
  std::int32_t d2_reach = 0, d2_win = 0, d2_lose = 0;
  if (!rel(c1 + off1 + 0x10, reach1, d1_reach) || !rel(c1 + off1 + 0x1c, win1, d1_win) ||
      !rel(c1 + off1 + 0x21, lose1, d1_lose) ||
      !rel(c2 + off2 + 0x10, reach2, d2_reach) || !rel(c2 + off2 + 0x1d, win2, d2_win) ||
      !rel(c2 + off2 + 0x22, lose2, d2_lose)) {
    return false;
  }

  if (s1_pre) {
    c1[0] = 0x8B;
    c1[1] = 0x42;
    c1[2] = 0x08; // mov eax, [rdx+8]
  }
  std::uint8_t k1[0x21] = {
      0x41, 0x85, 0xC1, 0x74, 0x17, 0x8B, 0xC8, 0x41, 0x23, 0xC8,
      0x0B, 0x0D, 0, 0, 0, 0,
      0xF0, 0x0F, 0xB1, 0x4A, 0x08, 0x75, 0xE9,
      0xE9, 0, 0, 0, 0,
      0xE9, 0, 0, 0, 0,
  };
  std::memcpy(k1 + 0x0c, &d1_reach, 4);
  std::memcpy(k1 + 0x18, &d1_win, 4);
  std::memcpy(k1 + 0x1d, &d1_lose, 4);
  std::memcpy(c1 + off1, k1, sizeof(k1));

  if (s2_pre) {
    c2[0] = 0x41;
    c2[1] = 0x8B;
    c2[2] = 0x40;
    c2[3] = 0x08; // mov eax, [r8+8]
  }
  std::uint8_t k2[0x22] = {
      0x41, 0x85, 0xC2, 0x74, 0x18, 0x8B, 0xC8, 0x41, 0x23, 0xC9,
      0x0B, 0x0D, 0, 0, 0, 0,
      0xF0, 0x41, 0x0F, 0xB1, 0x48, 0x08, 0x75, 0xE8,
      0xE9, 0, 0, 0, 0,
      0xE9, 0, 0, 0, 0,
  };
  std::memcpy(k2 + 0x0c, &d2_reach, 4);
  std::memcpy(k2 + 0x19, &d2_win, 4);
  std::memcpy(k2 + 0x1e, &d2_lose, 4);
  std::memcpy(c2 + off2, k2, sizeof(k2));

  if (!NearCodeSlab::seal_rx(cv, 0x80)) return false;

  if (!prepare_jmp5(s1, c1, g_patches[0]) || !prepare_jmp5(s2, c2, g_patches[1])) {
    log_msg("GCMarkSingleAtomic", "patch alignment mismatch");
    return false;
  }
  return true;
}

int set_gc_mark_atomic(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    PatchTransaction tx;
    if (!tx.apply("GCMarkSingleAtomic", g_patches[0]) || !tx.apply("GCMarkSingleAtomic", g_patches[1])) {
      return 0;
    }
    tx.commit();
    return 1;
  }
  bool ok1 = restore_patch8("GCMarkSingleAtomic", g_patches[1]);
  bool ok0 = restore_patch8("GCMarkSingleAtomic", g_patches[0]);
  return (ok0 && ok1) ? 0 : 1;
}

Patch g_gc_mark_patch{
    PatchMeta{
        .key = "GCMarkSingleAtomic",
        .subsystem = "gc",
        .summary = "Fuse MarkAsReachableInterlocked_ForGC two locked atomics into one CAS",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = true,
    },
    set_gc_mark_atomic,
    nullptr,
    nullptr,
};

} // namespace

void register_gc_mark_atomic() { register_patch(&g_gc_mark_patch); }

} // namespace ep::patches
