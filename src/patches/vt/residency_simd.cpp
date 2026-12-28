// VTResidencySIMD: SSE2 8-pages-per-iteration vectorization of FVirtualTextureSystem::UpdateResidencyTracking.
// Hoists pool array pointers and processes 8 physical pages per iteration with SSE2 comparisons and
// 256-byte popcount LUT, producing bit-exact counts validated by an automated startup self-test.

#include "engine/vt_streaming.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <emmintrin.h>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "VTResidencySIMD";

constexpr std::string_view kPatVtResLoop =
    "44 2b d9 41 8b d4 3b e9 45 0f 46 dc 45 3b d0 76 41 44 8b 4b 78 41 0f b7 c0 41 3b c1 73 2a "
    "8b c8 48 8b 83 90 00 00 00 66 44 39 3c 48 74 1a 48 8b 83 88 00 00 00 8b 0c 88 8d 42 01 "
    "c1 e9 04 41 3b cb 0f 46 c2 8b d0 eb 02 ff c2 41 ff c0 45 3b c2 72 c3";

constexpr std::array<std::uint8_t, 256> make_pop8_lut() {
  std::array<std::uint8_t, 256> lut{};
  for (int m = 0; m < 256; ++m) {
    std::uint8_t c = 0;
    for (int b = 0; b < 8; ++b) c += static_cast<std::uint8_t>((m >> b) & 1);
    lut[static_cast<std::size_t>(m)] = c;
  }
  return lut;
}

constexpr auto kPop8Lut = make_pop8_lut();

int g_ready = 0;
AtomicPatch8 g_patch_site{};

std::uint32_t count_resident_core(const std::uint16_t* free_arr, const std::uint32_t* frame_arr,
                                  std::uint32_t pages_num, std::uint32_t num_pages, std::uint32_t min_frame) {
  if (num_pages <= 1u) return 0u;
  if (num_pages > 65536u) {
    std::uint32_t cnt = 0;
    for (std::uint32_t i = 1u; i < num_pages; ++i) {
      std::uint32_t idx = i & 0xffffu;
      if (idx >= pages_num || free_arr[idx] == 0xffffu || (frame_arr[idx] >> 4) > min_frame) cnt++;
    }
    return cnt;
  }

  std::uint32_t limit = (num_pages < pages_num) ? num_pages : pages_num;
  if (limit < 1u) limit = 1u;
  std::uint32_t cnt = num_pages - limit;
  if (limit <= 1u) return cnt;

  const __m128i v_ffff = _mm_set1_epi16(static_cast<short>(0xffff));
  const __m128i v_sign = _mm_set1_epi32(static_cast<int>(0x80000000u));
  const __m128i v_thresh = _mm_set1_epi32(static_cast<int>(min_frame ^ 0x80000000u));
  const __m128i v_zero = _mm_setzero_si128();

  std::uint32_t i = 1u;
  for (; i + 8u <= limit; i += 8u) {
    __m128i vf = _mm_cmpeq_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(free_arr + i)), v_ffff);
    __m128i a0 = _mm_srli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(frame_arr + i)), 4);
    __m128i a1 = _mm_srli_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(frame_arr + i + 4u)), 4);
    __m128i g0 = _mm_cmpgt_epi32(_mm_xor_si128(a0, v_sign), v_thresh);
    __m128i g1 = _mm_cmpgt_epi32(_mm_xor_si128(a1, v_sign), v_thresh);
    __m128i g16 = _mm_packs_epi32(g0, g1);
    __m128i hit16 = _mm_or_si128(vf, g16);
    int mask = _mm_movemask_epi8(_mm_packs_epi16(hit16, v_zero));
    cnt += kPop8Lut[static_cast<std::size_t>(mask & 0xff)];
  }
  for (; i < limit; ++i) {
    if (free_arr[i] == 0xffffu || (frame_arr[i] >> 4) > min_frame) cnt++;
  }
  return cnt;
}

std::uint32_t hook_count_resident(const ue::FTexturePagePoolView* pool, std::uint32_t num_pages, std::uint32_t min_frame) {
  if (num_pages <= 1u) return 0u;
  return count_resident_core(pool->free_arr, pool->page_last_frame, pool->pages_num, num_pages, min_frame);
}

bool self_test() {
  std::uint16_t free_arr[64]{};
  std::uint32_t frame_arr[64]{};
  for (int i = 0; i < 64; ++i) {
    free_arr[i] = (i % 5 == 0) ? 0xffffu : static_cast<std::uint16_t>(i);
    frame_arr[i] = (static_cast<std::uint32_t>(i * 37) << 4) | static_cast<std::uint32_t>(i & 15);
  }
  constexpr std::uint32_t kMins[] = {0u, 100u, 500u, 0x0fffffffu, 0x7fffffffu, 0xffffffffu};
  constexpr std::uint32_t kNums[] = {0u, 1u, 2u, 8u, 9u, 10u, 17u, 33u, 64u};
  constexpr std::uint32_t kPnums[] = {0u, 1u, 12u, 64u};
  for (std::uint32_t mf : kMins) {
    for (std::uint32_t np : kNums) {
      for (std::uint32_t pn : kPnums) {
        std::uint32_t ref = 0;
        for (std::uint32_t i = 1u; i < np; ++i) {
          if (i >= pn || free_arr[i] == 0xffffu || (frame_arr[i] >> 4) > mf) ref++;
        }
        if (count_resident_core(free_arr, frame_arr, pn, np, mf) != ref) return false;
      }
    }
  }
  return true;
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  if (!self_test()) {
    log_msg(kTag, "self-test failed");
    return false;
  }

  std::uintptr_t m = find_unique(kTag, kPatVtResLoop);
  if (!m) return false;

  std::uintptr_t site = m + 12;
  std::uintptr_t exit_va = site + 0x46;
  if (!match_bytes(site, "45 3b d0 76 41 44 8b 4b 78") ||
      !match_bytes(exit_va, "f3 0f 10 83 54 02 00 00")) {
    log_msg(kTag, "unexpected site/exit bytes at %p", reinterpret_cast<void*>(site));
    return false;
  }

  std::uint8_t* cave = NearCodeSlab::reserve_rw(kTag, site, 64);
  if (!cave) return false;

  std::uint8_t code[] = {
      0x48, 0x89, 0xd9,                         // mov rcx, rbx
      0x44, 0x89, 0xd2,                         // mov edx, r10d
      0x45, 0x89, 0xd8,                         // mov r8d, r11d
      0x48, 0x83, 0xec, 0x20,                   // sub rsp, 0x20
      0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0,       // mov rax, &hook_count_resident
      0xff, 0xd0,                               // call rax
      0x48, 0x83, 0xc4, 0x20,                   // add rsp, 0x20
      0x89, 0xc2,                               // mov edx, eax
      0xe9, 0, 0, 0, 0                          // jmp exit_va
  };
  auto fn_addr = reinterpret_cast<std::uintptr_t>(&hook_count_resident);
  std::memcpy(code + 15, &fn_addr, 8);
  auto cave_end = reinterpret_cast<std::uintptr_t>(cave + sizeof(code));
  if (!fits_rel32(cave_end, exit_va)) return false;
  auto ret_d32 = static_cast<std::int32_t>(static_cast<std::int64_t>(exit_va) - static_cast<std::int64_t>(cave_end));
  std::memcpy(code + sizeof(code) - 4, &ret_d32, 4);
  std::memcpy(cave, code, sizeof(code));
  if (!NearCodeSlab::seal_rx(cave, sizeof(code))) return false;

  auto cave_addr = reinterpret_cast<std::uintptr_t>(cave);
  if (!fits_rel32(site + 5, cave_addr)) return false;
  auto jmp_d32 = static_cast<std::int32_t>(static_cast<std::int64_t>(cave_addr) - static_cast<std::int64_t>(site + 5));
  std::uint8_t jmp[8]{0xe9, 0, 0, 0, 0, 0x90, 0x90, 0x90};
  std::memcpy(jmp + 1, &jmp_d32, 4);
  if (!prepare_inline8(site, jmp, g_patch_site)) return false;

  g_ready = 1;
  log_msg(kTag, "ready site=%p exit=%p", reinterpret_cast<void*>(site), reinterpret_cast<void*>(exit_va));
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) return apply_patch8(kTag, g_patch_site) ? 1 : 0;
  restore_patch8(kTag, g_patch_site);
  return 0;
}

Patch g_patch{
    PatchMeta{
        .key = "VTResidencySIMD",
        .subsystem = "VirtualTexture",
        .summary = "Vectorize VT residency page-count scan 8 pages per iteration with SSE2",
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

void register_vt_residency_simd() { register_patch(&g_patch); }

} // namespace ep::patches
