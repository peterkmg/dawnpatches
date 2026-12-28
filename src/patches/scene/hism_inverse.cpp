// HISMInverseCache: exact 128-byte matrix-value + MXCSR cache for HISM dynamic gather inverse calls.
// Caches only successful finite inverses with exact byte-for-byte input & MXCSR equality and restores
// sticky FP exception flags. Placed in [Optional] (default off), matching the verified default profile.

#include "runtime/build_profile.hpp"
#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <xmmintrin.h>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "HISMInverseCache";

constexpr std::string_view kPatSite =
    "48 8B D1 48 8D 8D 10 02 00 00 E8 ?? ?? ?? ?? 44 8B 4D E8 45 33 DB 0F 28 BD 10 02 00 00 "
    "44 0F 28 85 20 02 00 00 44 0F 28 9D 30 02 00 00 44 0F 28 A5 40 02 00 00 44 0F 28 AD 50 02 00 00 "
    "44 0F 28 B5 60 02 00 00 44 0F 28 BD 70 02 00 00 0F 28 B5 80 02 00 00 41 8B CB 0F 29 B5 00 02 00 00 89 4C";

constexpr std::string_view kPatHead =
    "48 8B C4 48 89 58 08 57 48 81 EC 40 01 00 00 F2 0F 10 6A 58 48 8B DA F2 0F 10 62 78 0F 28 C5 "
    "F2 0F 10 52 70 48 8B F9 F2 0F 10 5A 38 F2 0F 10 4A 18 F2 0F 59 C2 0F 29 70 E8 F2 0F 10 72 30 "
    "0F 29 78 D8 F2 0F 10 7A 50 44 0F 29 40 C8 F2 44 0F 10 42 10 44 0F 29 48 B8 44 0F 28 CE 44 0F 29 50 A8";

struct Slot {
  SRWLOCK lock;
  unsigned valid, control, flags;
  std::uint64_t result;
  std::uint8_t input[128];
  std::uint8_t output[128];
};

Slot g_slots[1024]{};
std::atomic<bool> g_validate_hits{false};
std::atomic<bool> g_collect_stats{false};
std::atomic<std::int64_t> g_diag[8]{};

using InverseFn = std::uint64_t (*)(void*, const void*);
InverseFn g_inverse = nullptr;
AtomicPatch8 g_patch_call{};
int g_ready = 0;

inline void note(unsigned i) {
  if (g_collect_stats.load(std::memory_order_relaxed)) g_diag[i].fetch_add(1, std::memory_order_relaxed);
}

std::uint64_t cached_inverse(void* out, const void* input) {
  note(0);
  if (g_diag[3].load(std::memory_order_relaxed) != 0) return g_inverse(out, input);
  unsigned before = _mm_getcsr();
  if ((before & 0x1f80u) != 0x1f80u) { note(4); return g_inverse(out, input); }
  auto out_u = reinterpret_cast<std::uintptr_t>(out);
  auto in_u = reinterpret_cast<std::uintptr_t>(input);
  if (out_u < in_u + 128 && in_u < out_u + 128) { note(5); return g_inverse(out, input); }

  alignas(16) std::uint64_t key[16];
  std::memcpy(key, input, 128);
  std::uint64_t h = key[0] ^ key[5] ^ key[10] ^ key[12] ^ key[13] ^ key[14] ^ key[15];
  h ^= h >> 32;
  h *= 0x9e3779b97f4a7c15ULL;
  Slot& s = g_slots[(h >> 32) & 1023];
  if (!TryAcquireSRWLockExclusive(&s.lock)) {
    _mm_setcsr(before);
    return g_inverse(out, input);
  }
  if (s.valid && s.control == before && std::memcmp(s.input, key, 128) == 0) {
    note(1);
    if (g_validate_hits.load(std::memory_order_relaxed)) {
      _mm_setcsr(before);
      std::uint64_t native = g_inverse(out, key);
      unsigned native_flags = _mm_getcsr();
      g_diag[2].fetch_add(1, std::memory_order_relaxed);
      if ((native & 255) != (s.result & 255) || std::memcmp(out, s.output, 128) != 0 ||
          native_flags != (before | s.flags)) {
        g_diag[3].fetch_add(1, std::memory_order_relaxed);
        s.valid = 0;
      }
      ReleaseSRWLockExclusive(&s.lock);
      _mm_setcsr(native_flags);
      return native;
    }
    std::memcpy(out, s.output, 128);
    std::uint64_t res = s.result;
    unsigned flags = s.flags;
    ReleaseSRWLockExclusive(&s.lock);
    _mm_setcsr(before | flags);
    return res;
  }

  _mm_setcsr(before);
  std::uint64_t result = g_inverse(out, key);
  unsigned after = _mm_getcsr();
  s.valid = 0;
  if ((result & 255) != 1) note(6);
  if ((result & 255) == 1 && std::memcmp(key, input, 128) == 0) {
    std::memcpy(s.input, key, 128);
    std::memcpy(s.output, out, 128);
    s.control = before;
    s.flags = after & 63u;
    s.result = result;
    s.valid = 1;
  }
  ReleaseSRWLockExclusive(&s.lock);
  _mm_setcsr(after);
  return result;
}

bool check_rdata_qword(std::uintptr_t p, std::uint64_t expected) {
  return in_rdata(p) && *reinterpret_cast<const std::uint64_t*>(p) == expected;
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t s = find_unique(kTag, kPatSite);
  std::uintptr_t b = find_unique(kTag, kPatHead);
  if (!s || !b) return false;

  if (rel32_target(s + 11) != b ||
      !match_bytes(b + 0x206, "F2 0F 10 05 ?? ?? ?? ??") ||
      !match_bytes(b + 0x3c9, "F2 0F 10 1D ?? ?? ?? ??") ||
      !check_rdata_qword(rel32_target(b + 0x20a), 0x3ff0000000000000ULL) ||
      !check_rdata_qword(rel32_target(b + 0x3cd), 0x8000000000000000ULL)) {
    log_msg(kTag, "inverse call or constants verification failed");
    return false;
  }

  // Patch at s+0 (mod8=3 on both GOG and Steam 1.2.1 -> single 8-byte atomic write)
  // instead of s+11 (mod16=14, which straddles a 16-byte boundary).
  // Cave replays `mov rdx, rcx; lea rcx, [rbp+0x210]`, calls cached_inverse with identical
  // stack alignment and shadow space, then jumps to s+15.
  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, s, 48);
  if (!cave) return false;
  std::uint8_t code[] = {
      0x48, 0x8B, 0xD1,                         // mov rdx, rcx
      0x48, 0x8D, 0x8D, 0x10, 0x02, 0x00, 0x00, // lea rcx, [rbp+0x210]
      0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0,       // mov rax, &cached_inverse
      0xFF, 0xD0,                               // call rax
      0xE9, 0, 0, 0, 0                          // jmp s + 15
  };
  auto fn = reinterpret_cast<std::uintptr_t>(&cached_inverse);
  std::memcpy(code + 12, &fn, 8);
  auto cave_end = reinterpret_cast<std::uintptr_t>(cave + sizeof(code));
  if (!fits_rel32(cave_end, s + 15)) return false;
  auto back = static_cast<std::int32_t>(static_cast<std::int64_t>(s + 15) - static_cast<std::int64_t>(cave_end));
  std::memcpy(code + sizeof(code) - 4, &back, 4);
  std::memcpy(cave, code, sizeof(code));
  if (!NearCodeSlab::seal_rx(cave, sizeof(code)) || !prepare_jmp5(s, cave, g_patch_call)) return false;

  for (auto& sl : g_slots) InitializeSRWLock(&sl.lock);
  g_inverse = reinterpret_cast<InverseFn>(b);
  g_ready = 1;
  log_msg(kTag, "ready site=%p inverse=%p", reinterpret_cast<void*>(s), reinterpret_cast<void*>(b));
  return true;
}

void poll_config() {
  bool val = config_int("HISMInverseCache", "ValidateHits", 0) != 0;
  bool stats = config_int("HISMInverseCache", "Stats", 0) != 0;
  g_validate_hits.store(val, std::memory_order_relaxed);
  g_collect_stats.store(stats || val, std::memory_order_relaxed);
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) return apply_patch8(kTag, g_patch_call) ? 1 : 0;
  restore_patch8(kTag, g_patch_call);
  return 0;
}

Patch g_patch{
    PatchMeta{
        .key = "HISMInverseCache",
        .subsystem = "Scene",
        .summary = "Exact 128-byte matrix-value + MXCSR cache for HISM dynamic gather inverses",
        .section = IniSection::Optional,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = false,
    },
    set_enabled,
    poll_config,
    nullptr,
};

} // namespace

void register_hism_inverse() { register_patch(&g_patch); }

} // namespace ep::patches
