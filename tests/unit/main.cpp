#include "runtime/config.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/platform.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <cstdio>
#include <cstring>

namespace ep {
void register_builtin_patches();
}

namespace {
int g_fails = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_fails;
  }
}

void test_pattern_parser() {
  constexpr auto p1 = ep::parse_pattern("48 8B ?? 10 ? E8");
  static_assert(p1.valid && p1.length == 6);
  static_assert(p1.bytes[0] == 0x48 && p1.mask[0] == 1);
  static_assert(p1.mask[2] == 0 && p1.mask[4] == 0);
  static_assert(p1.bytes[5] == 0xe8 && p1.mask[5] == 1);

  constexpr auto bad = ep::parse_pattern("48 GG");
  static_assert(!bad.valid);

  alignas(16) std::uint8_t buf[32]{
      0x90, 0x48, 0x8b, 0xaa, 0x10, 0xbb, 0xe8, 0x01, 0x02, 0x03, 0x04, 0xc3};
  auto hit = ep::find_unique_in(reinterpret_cast<std::uintptr_t>(buf), sizeof(buf), "48 8B ?? 10 ? E8");
  check(hit == reinterpret_cast<std::uintptr_t>(buf + 1), "find_unique_in exact match");
  check(ep::match_bytes(hit, "48 8B ?? 10 ?? E8"), "match_bytes wildcard");
}

void test_patch_transactions() {
  auto* mem = static_cast<std::uint8_t*>(
      VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
  check(mem != nullptr, "VirtualAlloc test page");
  if (!mem) return;
  std::memset(mem, 0x90, 64);

  ep::AtomicPatch8 p1{}, p2{}, overlap{};
  std::uint8_t b1[2]{0xeb, 0x05};
  std::uint8_t b2[2]{0x31, 0xc0};
  check(ep::prepare_inline8(reinterpret_cast<std::uintptr_t>(mem + 0), b1, p1), "prepare_inline8 p1");
  check(ep::prepare_inline8(reinterpret_cast<std::uintptr_t>(mem + 8), b2, p2), "prepare_inline8 p2");
  check(ep::prepare_inline8(reinterpret_cast<std::uintptr_t>(mem + 2), b2, overlap), "prepare_inline8 overlap");

  // Commit transaction succeeds and restores cleanly
  {
    ep::PatchTransaction tx;
    check(tx.apply("test", p1), "tx apply p1");
    check(tx.apply("test", p2), "tx apply p2");
    check(!tx.apply("test", overlap), "tx rejects overlapping block");
    tx.commit();
  }
  check(mem[0] == 0xeb && mem[1] == 0x05 && mem[8] == 0x31 && mem[9] == 0xc0, "tx committed bytes");
  check(ep::restore_patch8("test", p2), "restore p2");
  check(ep::restore_patch8("test", p1), "restore p1");
  check(mem[0] == 0x90 && mem[8] == 0x90, "restored original bytes");

  // Uncommitted transaction rolls back automatically
  {
    ep::PatchTransaction tx;
    check(tx.apply("test", p1), "tx2 apply p1");
    check(mem[0] == 0xeb, "tx2 wrote p1");
  }
  check(mem[0] == 0x90 && !p1.installed, "tx2 auto-rolled back p1");

  // W^X near slab test
  std::uint8_t stub[4]{0xb8, 0x2a, 0x00, 0x00};
  void* cave = ep::NearCodeSlab::emit("test", reinterpret_cast<std::uintptr_t>(mem), stub);
  check(cave != nullptr, "NearCodeSlab emit");
  if (cave) {
    MEMORY_BASIC_INFORMATION mbi{};
    VirtualQuery(cave, &mbi, sizeof(mbi));
    check(mbi.Protect == PAGE_EXECUTE_READ, "NearCodeSlab sealed as PAGE_EXECUTE_READ (W^X)");
  }

  VirtualFree(mem, 0, MEM_RELEASE);
}

void test_platform_and_eligibility() {
  ep::detect_platform();
  const auto& plat = ep::platform();
  check(plat.logical_cores >= 1, "logical_cores >= 1");
  check(plat.cpu.sse2, "x64 SSE2 detected");

  ep::PatchMeta wine_only{};
  wine_only.platform = ep::PlatformScope::WineOnly;
  check(ep::is_patch_eligible(wine_only) == plat.is_wine, "WineOnly eligibility matches runtime");
}
} // namespace

int main() {
  test_pattern_parser();
  test_patch_transactions();
  test_platform_and_eligibility();
  if (g_fails == 0) {
    std::printf("PASS: all unit tests succeeded\n");
    return 0;
  }
  std::fprintf(stderr, "FAIL: %d unit test failure(s)\n", g_fails);
  return 1;
}
