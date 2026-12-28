// FastMemcpyERMS (Wine/Proton only, ERMS-capable CPUs): replaces Dawnwalker.exe's VCRUNTIME140.dll
// memcpy and memmove IAT slots with a pure 128-bit SSE2 + hardware ERMS (rep movsb) + 64B-aligned
// SSE2 non-temporal (movntdq + sfence) implementation.
// Resolves both IAT slots directly from the PE Import Directory (works across GOG 1.2.1, Steam 1.2.1,
// and future builds without .text signatures), validates live VCRUNTIME140 exports before swapping,
// and never activates on native Windows.

#include "runtime/build_profile.hpp"
#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <emmintrin.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "FastMemcpyERMS";

using u16_u = std::uint16_t __attribute__((aligned(1), may_alias));
using u32_u = std::uint32_t __attribute__((aligned(1), may_alias));
using u64_u = std::uint64_t __attribute__((aligned(1), may_alias));

std::atomic<std::int32_t> g_nt_threshold{131072};
int g_ready = 0;
IatPatch g_iat_mc{};
IatPatch g_iat_mm{};

inline void copy_1_to_64(std::uint8_t* d, const std::uint8_t* s, std::size_t n) {
  if (n >= 16) {
    if (n > 32) {
      __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
      __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16));
      __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + n - 32));
      __m128i e = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + n - 16));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(d), a);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 16), b);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(d + n - 32), c);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(d + n - 16), e);
      return;
    }
    __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
    __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + n - 16));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d), a);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + n - 16), b);
    return;
  }
  if (n >= 8) {
    std::uint64_t a = *reinterpret_cast<const u64_u*>(s);
    std::uint64_t b = *reinterpret_cast<const u64_u*>(s + n - 8);
    *reinterpret_cast<u64_u*>(d) = a;
    *reinterpret_cast<u64_u*>(d + n - 8) = b;
    return;
  }
  if (n >= 4) {
    std::uint32_t a = *reinterpret_cast<const u32_u*>(s);
    std::uint32_t b = *reinterpret_cast<const u32_u*>(s + n - 4);
    *reinterpret_cast<u32_u*>(d) = a;
    *reinterpret_cast<u32_u*>(d + n - 4) = b;
    return;
  }
  if (n >= 2) {
    std::uint16_t a = *reinterpret_cast<const u16_u*>(s);
    std::uint8_t b = s[n - 1];
    *reinterpret_cast<u16_u*>(d) = a;
    d[n - 1] = b;
    return;
  }
  if (n == 1) d[0] = s[0];
}

__attribute__((noinline, optimize("no-tree-loop-distribute-patterns")))
void* copy_backward(void* dst, const void* src, std::size_t n) {
  auto* d = static_cast<std::uint8_t*>(dst) + n;
  const auto* s = static_cast<const std::uint8_t*>(src) + n;
  std::size_t rem = n;
  while (rem >= 64) {
    s -= 64;
    d -= 64;
    rem -= 64;
    __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
    __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16));
    __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32));
    __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d), v0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 16), v1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 32), v2);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 48), v3);
  }
  if (rem) copy_1_to_64(static_cast<std::uint8_t*>(dst), static_cast<const std::uint8_t*>(src), rem);
  return dst;
}

__attribute__((noinline, optimize("no-tree-loop-distribute-patterns")))
void* copy_large(void* dst, const void* src, std::size_t n) {
  auto du = reinterpret_cast<std::uintptr_t>(dst);
  auto su = reinterpret_cast<std::uintptr_t>(src);
  if (du - su < n) return copy_backward(dst, src, n);

  auto nt = static_cast<std::size_t>(static_cast<std::uint32_t>(g_nt_threshold.load(std::memory_order_relaxed)));
  if (nt && n >= nt && (su - du >= n)) {
    auto* d = static_cast<std::uint8_t*>(dst);
    const auto* s = static_cast<const std::uint8_t*>(src);
    std::size_t rem = n;
    std::size_t head = (64u - (du & 63u)) & 63u;
    if (head) {
      copy_1_to_64(d, s, head);
      d += head;
      s += head;
      rem -= head;
    }
    while (rem >= 64) {
      __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
      __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16));
      __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32));
      __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48));
      _mm_stream_si128(reinterpret_cast<__m128i*>(d), v0);
      _mm_stream_si128(reinterpret_cast<__m128i*>(d + 16), v1);
      _mm_stream_si128(reinterpret_cast<__m128i*>(d + 32), v2);
      _mm_stream_si128(reinterpret_cast<__m128i*>(d + 48), v3);
      s += 64;
      d += 64;
      rem -= 64;
    }
    _mm_sfence();
    if (rem) copy_1_to_64(d, s, rem);
    return dst;
  }

  void* di = dst;
  const void* si = src;
  std::size_t cnt = n;
  __asm__ volatile("rep movsb" : "+D"(di), "+S"(si), "+c"(cnt) : : "memory");
  return dst;
}

__attribute__((noinline, optimize("no-tree-loop-distribute-patterns")))
void* fast_memcpy_erms(void* dst, const void* src, std::size_t n) {
  if (n <= 64) {
    if (n == 0 || dst == src) return dst;
    copy_1_to_64(static_cast<std::uint8_t*>(dst), static_cast<const std::uint8_t*>(src), n);
    return dst;
  }
  if (n <= 256) {
    if (dst == src) return dst;
    if (reinterpret_cast<std::uintptr_t>(dst) - reinterpret_cast<std::uintptr_t>(src) < n) {
      return copy_backward(dst, src, n);
    }
    auto* d = static_cast<std::uint8_t*>(dst);
    const auto* s = static_cast<const std::uint8_t*>(src);
    std::size_t rem = n;
    do {
      __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
      __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16));
      __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 32));
      __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 48));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(d), v0);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 16), v1);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 32), v2);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(d + 48), v3);
      s += 64;
      d += 64;
      rem -= 64;
    } while (rem > 64);
    copy_1_to_64(d, s, rem);
    return dst;
  }
  if (dst == src) return dst;
  return copy_large(dst, src, n);
}

__attribute__((optimize("no-tree-loop-distribute-patterns")))
void ref_memmove(std::uint8_t* d, const std::uint8_t* s, std::size_t n) {
  if (d < s) {
    for (std::size_t i = 0; i < n; ++i) d[i] = s[i];
  } else if (d > s) {
    for (std::size_t i = n; i > 0; --i) d[i - 1] = s[i - 1];
  }
}

bool self_test() {
  constexpr std::size_t kBufSz = 262144 + 4096;
  constexpr std::size_t kPad = 64;
  auto* src_buf = static_cast<std::uint8_t*>(std::malloc(kBufSz));
  auto* dst_buf = static_cast<std::uint8_t*>(std::malloc(kBufSz));
  auto* ref_buf = static_cast<std::uint8_t*>(std::malloc(kBufSz));
  if (!src_buf || !dst_buf || !ref_buf) {
    std::free(src_buf);
    std::free(dst_buf);
    std::free(ref_buf);
    return false;
  }

  for (std::size_t i = 0; i < kBufSz; ++i) src_buf[i] = static_cast<std::uint8_t>((i * 131u + 17u) ^ (i >> 7));
  std::int32_t saved_nt = g_nt_threshold.exchange(65536, std::memory_order_relaxed);
  bool ok = true;

  constexpr std::size_t kAligns[] = {0, 1, 3, 7, 15, 16, 31, 63};
  for (std::size_t n = 0; n <= 260 && ok; ++n) {
    std::size_t da = kAligns[n & 7u];
    std::size_t sa = kAligns[(n * 3u) & 7u];
    std::memset(dst_buf, 0xA5, kPad * 2 + n + 64);
    std::memset(ref_buf, 0xA5, kPad * 2 + n + 64);
    ref_memmove(ref_buf + kPad + da, src_buf + kPad + sa, n);
    void* ret = fast_memcpy_erms(dst_buf + kPad + da, src_buf + kPad + sa, n);
    if (ret != dst_buf + kPad + da || std::memcmp(dst_buf, ref_buf, kPad * 2 + n + 64) != 0) ok = false;
  }

  constexpr std::size_t kBig[] = {255, 256, 257, 511, 512, 4096, 65535, 65536, 65537, 131072, 131153};
  for (std::size_t n : kBig) {
    if (!ok) break;
    for (std::size_t ai = 0; ai < 5 && ok; ++ai) {
      std::size_t da = kAligns[ai];
      std::size_t sa = kAligns[(ai + 2) & 7u];
      std::size_t span = kPad * 2 + n + 64;
      std::memset(dst_buf, 0x5A, span);
      std::memset(ref_buf, 0x5A, span);
      ref_memmove(ref_buf + kPad + da, src_buf + kPad + sa, n);
      void* ret = fast_memcpy_erms(dst_buf + kPad + da, src_buf + kPad + sa, n);
      if (ret != dst_buf + kPad + da || std::memcmp(dst_buf, ref_buf, span) != 0) ok = false;
    }
  }

  constexpr std::size_t kOvSizes[] = {1, 2, 7, 15, 16, 17, 32, 63, 64, 65, 128, 255, 256, 257, 4096, 70000};
  constexpr std::size_t kOvDeltas[] = {1, 3, 15, 16, 31, 63, 64, 128};
  for (std::size_t n : kOvSizes) {
    for (std::size_t delta : kOvDeltas) {
      if (!ok || delta >= n) continue;
      std::size_t span = kPad * 2 + n + delta + 64;
      std::memcpy(dst_buf, src_buf, span);
      std::memcpy(ref_buf, src_buf, span);
      ref_memmove(ref_buf + kPad + delta, ref_buf + kPad, n);
      if (fast_memcpy_erms(dst_buf + kPad + delta, dst_buf + kPad, n) != dst_buf + kPad + delta ||
          std::memcmp(dst_buf, ref_buf, span) != 0) {
        ok = false;
      }
      std::memcpy(dst_buf, src_buf, span);
      std::memcpy(ref_buf, src_buf, span);
      ref_memmove(ref_buf + kPad, ref_buf + kPad + delta, n);
      if (fast_memcpy_erms(dst_buf + kPad, dst_buf + kPad + delta, n) != dst_buf + kPad ||
          std::memcmp(dst_buf, ref_buf, span) != 0) {
        ok = false;
      }
    }
  }

  g_nt_threshold.store(saved_nt, std::memory_order_relaxed);
  std::free(src_buf);
  std::free(dst_buf);
  std::free(ref_buf);
  return ok;
}

bool find_vcruntime_iats(void**& out_mc, void**& out_mm) {
  out_mc = nullptr;
  out_mm = nullptr;
  const auto& img = target_image();
  auto* base = reinterpret_cast<std::uint8_t*>(img.base);
  const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
  const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
  std::size_t img_size = img.size_of_image;

  IMAGE_DATA_DIRECTORY dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
  if (!dir.VirtualAddress || dir.VirtualAddress >= img_size) return false;

  const auto* desc = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(base + dir.VirtualAddress);
  for (; desc->Name; ++desc) {
    if (desc->Name >= img_size) continue;
    const char* dll = reinterpret_cast<const char*>(base + desc->Name);
    if (_stricmp(dll, "VCRUNTIME140.dll") != 0) continue;
    if (!desc->OriginalFirstThunk || !desc->FirstThunk) continue;
    if (desc->OriginalFirstThunk >= img_size || desc->FirstThunk >= img_size) continue;

    const auto* oft = reinterpret_cast<const IMAGE_THUNK_DATA64*>(base + desc->OriginalFirstThunk);
    auto* ft = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + desc->FirstThunk);
    for (std::size_t i = 0; oft[i].u1.AddressOfData; ++i) {
      if (oft[i].u1.Ordinal & IMAGE_ORDINAL_FLAG64) continue;
      auto nrva = static_cast<std::size_t>(oft[i].u1.AddressOfData);
      if (nrva + 2 >= img_size) continue;
      const char* fn = reinterpret_cast<const char*>(reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base + nrva)->Name);
      if (std::strcmp(fn, "memcpy") == 0) out_mc = reinterpret_cast<void**>(&ft[i]);
      else if (std::strcmp(fn, "memmove") == 0) out_mm = reinterpret_cast<void**>(&ft[i]);
    }
  }
  return out_mc && out_mm;
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  void** slot_mc = nullptr;
  void** slot_mm = nullptr;
  if (!find_vcruntime_iats(slot_mc, slot_mm)) {
    log_msg(kTag, "VCRUNTIME140.dll memcpy/memmove IAT slots not found");
    return false;
  }

  auto mc_addr = reinterpret_cast<std::uintptr_t>(slot_mc);
  auto mm_addr = reinterpret_cast<std::uintptr_t>(slot_mm);
  if ((mc_addr & 7u) != 0 || (mm_addr & 7u) != 0 || !in_rdata(mc_addr) || !in_rdata(mm_addr)) {
    log_msg(kTag, "IAT slots outside aligned .rdata");
    return false;
  }

  void* cur_mc = *slot_mc;
  void* cur_mm = *slot_mm;
  if (!target_image().is_mapped_fixture) {
    HMODULE vc = GetModuleHandleA("VCRUNTIME140.dll");
    if (!vc) {
      log_msg(kTag, "VCRUNTIME140.dll not loaded");
      return false;
    }
    void* exp_mc = reinterpret_cast<void*>(GetProcAddress(vc, "memcpy"));
    void* exp_mm = reinterpret_cast<void*>(GetProcAddress(vc, "memmove"));
    if (!exp_mc || !exp_mm || cur_mc != exp_mc || cur_mm != exp_mm) {
      log_msg(kTag, "live IAT target mismatch (mc=%p exp=%p, mm=%p exp=%p)", cur_mc, exp_mc, cur_mm, exp_mm);
      return false;
    }
  }

  if (!self_test()) {
    log_msg(kTag, "self-test failed");
    return false;
  }

  g_iat_mc = {slot_mc, cur_mc, reinterpret_cast<void*>(&fast_memcpy_erms), false};
  g_iat_mm = {slot_mm, cur_mm, reinterpret_cast<void*>(&fast_memcpy_erms), false};
  g_ready = 1;
  log_msg(kTag, "ready iat_mc=%p iat_mm=%p nt_thresh=%d",
          static_cast<void*>(slot_mc), static_cast<void*>(slot_mm),
          g_nt_threshold.load(std::memory_order_relaxed));
  return true;
}

void poll_config() {
  int nt = config_int("FastMemcpyERMS", "NtThreshold", 131072);
  if (nt < 0) nt = 0;
  else if (nt > 0 && nt < 16384) nt = 16384;
  g_nt_threshold.store(nt, std::memory_order_relaxed);
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    PatchTransaction tx;
    if (!tx.apply_iat(kTag, g_iat_mc) || !tx.apply_iat(kTag, g_iat_mm)) return 0;
    tx.commit();
    return 1;
  }
  restore_iat_patch(kTag, g_iat_mm);
  restore_iat_patch(kTag, g_iat_mc);
  return 0;
}

void report_stats(FILE* f) {
  if (g_ready <= 0) return;
  std::fprintf(f, "[FastMemcpyERMS]\nMemcpyIatPatched=%d\nMemmoveIatPatched=%d\nNtThreshold=%d\n",
               g_iat_mc.installed ? 1 : 0, g_iat_mm.installed ? 1 : 0,
               g_nt_threshold.load(std::memory_order_relaxed));
}

Patch g_patch{
    PatchMeta{
        .key = "FastMemcpyERMS",
        .subsystem = "Platform/Wine",
        .summary = "Replace Wine VCRUNTIME140 memcpy/memmove IAT with SSE2 + ERMS + aligned NT stores",
        .section = IniSection::Platform,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::WineOnly,
        .gpu = GpuScope::Any,
        .cpu_req = {.erms = true},
        .default_auto_on = true,
    },
    set_enabled,
    poll_config,
    report_stats,
};

} // namespace

void register_fast_memcpy_erms() { register_patch(&g_patch); }

} // namespace ep::patches
