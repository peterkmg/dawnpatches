// IoScatterBlockCache: pre-AES, pre-Oodle exact-byte direct-scatter block cache at FFileIoStore::ScatterBlock.
// Eliminates redundant FAES::DecryptData + OodleLZ_Decompress + 256 KiB copy on repeated VT tile reads
// from the same .ucas block, using exact 32-byte EncryptionKey + full AVX2 raw-byte equality on every hit
// and non-temporal streaming writes on misses.
// Upgraded with RAM-headroom adaptive cache sizing (128 / 256 / 512 / 1024 / 2048 MiB) and configurable CacheSizeMiB.

#include "engine/vt_streaming.hpp"
#include "runtime/build_profile.hpp"
#include "runtime/config.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/platform.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <immintrin.h>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace ep::patches {

namespace {

constexpr const char* kTag = "IoScatterBlockCache";

constexpr std::string_view kPatSyncCall =
    "EB 19 45 33 C0 48 8B D3 49 8B CC E8 ?? ?? ?? ?? 48 8B D3 49 8B CC E8 ?? ?? ?? ?? 49";
constexpr std::string_view kPatAsyncCall =
    "F0 FF 05 ?? ?? ?? ?? 48 8B 91 B0 00 00 00 41 B0 01 48 8B 89 A8 00 00 00 E8 ?? ?? ?? ?? F0 FF 0D ?? ?? ?? ??";

constexpr std::string_view kChkProlog =
    "48 89 5C 24 18 55 56 57 41 54 41 55 41 56 41 57 48 8D 6C 24 D0 48 81 EC 30 01 00 00";
constexpr std::string_view kChkCtxAsync =
    "4C 8B A2 A8 00 00 00 41 B9 01 00 00 00 45 8A E8 44 88";
constexpr std::string_view kChkRawBlocks =
    "44 39 4A 50 0F 8F CC 03 00 00 48 8B 4A 48 48 8D 42 38 4C 8B 72 18 48 85 C9 48 0F 44 C8 "
    "48 8B 01 4C 2B 70 18 48 8B 40 30 4C 03 70 08";
constexpr std::string_view kChkEncComp =
    "4C 8D 87 B8 00 00 00 33 C0 41 83 3C 80 00 0F 85 ?? ?? ?? ?? 49 03 C1 48 83 F8 08 7C EC "
    "48 83 7F 10 00 0F 84";
constexpr std::string_view kChkOodle105 =
    "BA 05 01 00 00 48 8D 4C 24 7C E8 ?? ?? ?? ?? 83 64 24 78 00 8B 08 89 4C 24 74 48 3B";
constexpr std::string_view kChkScatter =
    "48 8D 47 58 48 8B 70 40 48 85 F6 48 8B DE 48 0F 44 D8 48 0F 44 F0 48 63 40 48 48 C1 E0 05 48 03 F0 48 3B DE";
constexpr std::string_view kChkAsyncCs =
    "45 84 ED 74 2F 49 8D 9F D8 02 00 00 48 8B CB FF 15 ?? ?? ?? ?? 49 8B 87 00 03 00 00 48 89 07 49 89 BF 00 03";
constexpr std::string_view kChkFailPath =
    "80 3D ?? ?? ?? ?? 00 B9 01 00 00 00 8B C1 40 0F B6 F6 87 05 ?? ?? ?? ?? 0F 44 F1 85";
constexpr std::string_view kPatOodleLen =
    "49 3B FD 74 3C E8 ?? ?? ?? ?? 48 8B 05 ?? ?? ?? ?? 48 85 C0 74 21 44 89";

constexpr std::uint32_t kMaxCacheSets = 1024u;
constexpr std::uint32_t kCacheWays = 4u;
constexpr std::uint32_t kMaxBlockSize = 256u * 1024u;
constexpr std::uint32_t kSlotStride = 512u * 1024u;

using ScatterFn = void (*)(void* self, void* block, std::uint8_t b_is_async);
using FNameFromENameFn = std::uint32_t* (*)(std::uint32_t* out, std::uint32_t ename);

struct CacheEntry {
  std::uint64_t d0, d1, d2, d3;
  std::uint64_t comp_method;
  std::atomic<std::uint64_t> stamp;
  std::uint32_t raw_size;
  std::uint32_t comp_size;
  std::uint32_t uncomp_size;
  std::uint32_t in_len;
  std::uint32_t has_key;
  std::uint32_t valid;
  std::uint8_t enc_key[32];
};

struct CacheSet {
  SRWLOCK lock;
  std::atomic<std::uint64_t> clock;
  CacheEntry e[kCacheWays];
};

struct ThreadScratch {
  std::uint8_t in_copy[kMaxBlockSize];
  std::uint8_t val_copy[kMaxBlockSize];
};

CacheSet g_sets[kMaxCacheSets]{};
std::uint32_t g_set_mask = 0;
std::uint32_t g_slot_count = 0;
std::uint8_t* g_arena = nullptr;
ScatterFn g_orig_scatter = nullptr;
FNameFromENameFn g_fname_ctor = nullptr;
const volatile std::uint8_t* g_fail_on_uncomp_err = nullptr;
const volatile std::int32_t* g_fail_init_guard = nullptr;
const volatile std::uint32_t* g_oodle_fail_latch = nullptr;
std::atomic<std::uint64_t> g_oodle_fname{0};
DWORD g_fls_scratch = FLS_OUT_OF_INDEXES;

AtomicPatch8 g_patches[2]{};
int g_ready = 0;

std::atomic<bool> g_stats{false};
std::atomic<bool> g_validate{false};
std::atomic<bool> g_disabled_mismatch{false};
std::atomic<std::int64_t> g_diag[11]{};

inline void note(int idx, std::int64_t add) {
  if (g_stats.load(std::memory_order_relaxed)) g_diag[idx].fetch_add(add, std::memory_order_relaxed);
}

VOID WINAPI fls_scratch_cleanup(PVOID ptr) {
  if (ptr) VirtualFree(ptr, 0, MEM_RELEASE);
}

ThreadScratch* get_thread_scratch() {
  if (g_fls_scratch == FLS_OUT_OF_INDEXES) return nullptr;
  auto* ts = static_cast<ThreadScratch*>(FlsGetValue(g_fls_scratch));
  if (!ts) {
    ts = static_cast<ThreadScratch*>(VirtualAlloc(nullptr, sizeof(ThreadScratch), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!ts) return nullptr;
    if (!FlsSetValue(g_fls_scratch, ts)) {
      VirtualFree(ts, 0, MEM_RELEASE);
      return nullptr;
    }
  }
  return ts;
}

inline std::uint64_t get_oodle_fname() {
  std::uint64_t v = g_oodle_fname.load(std::memory_order_acquire);
  if (v) return v & ~(1ULL << 63);
  std::uint32_t tmp = 0;
  std::uint32_t* res = g_fname_ctor(&tmp, 0x105u);
  std::uint64_t fn = static_cast<std::uint64_t>(*res);
  g_oodle_fname.store(fn | (1ULL << 63), std::memory_order_release);
  return fn;
}

__attribute__((target("aes,sse4.1,avx2")))
void hash256_aesni(const std::uint8_t* buf, std::size_t len, const std::uint8_t key[32],
                   std::uint64_t comp_method, std::uint32_t raw_size, std::uint32_t comp_size,
                   std::uint32_t uncomp_size, std::uint64_t out[4]) {
  __m128i k0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(key));
  __m128i k1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(key + 16));
  __m128i meta = _mm_set_epi32(static_cast<int>(uncomp_size), static_cast<int>(comp_size),
                               static_cast<int>(raw_size), static_cast<int>(len & 0xffffffffu));
  __m128i cm = _mm_set_epi64x(static_cast<long long>(comp_method),
                              static_cast<long long>(comp_method ^ 0x9e3779b97f4a7c15ULL));

  __m128i s0 = _mm_aesenc_si128(_mm_xor_si128(k0, meta), _mm_set_epi64x(0x243f6a8885a308d3LL, 0x13198a2e03707344LL));
  __m128i s1 = _mm_aesenc_si128(_mm_xor_si128(k1, cm),   _mm_set_epi64x(0xa4093822299f31d0LL, 0x082efa98ec4e6c89LL));
  __m128i s2 = _mm_aesenc_si128(_mm_xor_si128(k0, cm),   _mm_set_epi64x(0x452821e638d01377LL, 0xbe5466cf34e90c6cLL));
  __m128i s3 = _mm_aesenc_si128(_mm_xor_si128(k1, meta), _mm_set_epi64x(0xc0ac29b7c97c50ddLL, 0x3f84d5b5b5470917LL));

  std::size_t i = 0;
  for (; i + 64 <= len; i += 64) {
    s0 = _mm_aesenc_si128(s0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i)));
    s1 = _mm_aesenc_si128(s1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i + 16)));
    s2 = _mm_aesenc_si128(s2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i + 32)));
    s3 = _mm_aesenc_si128(s3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i + 48)));
  }
  for (; i + 16 <= len; i += 16) {
    s0 = _mm_aesenc_si128(s0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(buf + i)));
    s1 = _mm_aesenc_si128(s1, s0);
  }
  if (i < len) {
    std::uint8_t tail[16]{};
    std::memcpy(tail, buf + i, len - i);
    s2 = _mm_aesenc_si128(s2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(tail)));
    s3 = _mm_aesenc_si128(s3, s2);
  }

  __m128i h0 = _mm_xor_si128(s0, s2);
  __m128i h1 = _mm_xor_si128(s1, s3);
  h0 = _mm_aesenc_si128(h0, s1);
  h1 = _mm_aesenc_si128(h1, s2);
  h0 = _mm_aesenc_si128(h0, h1);
  h1 = _mm_aesenc_si128(h1, s0);
  h0 = _mm_aesenc_si128(h0, meta);
  h1 = _mm_aesenc_si128(h1, cm);
  h0 = _mm_aesenc_si128(h0, s3);
  h1 = _mm_aesenc_si128(h1, h0);

  _mm_storeu_si128(reinterpret_cast<__m128i*>(out), h0);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 2), h1);
}

__attribute__((target("avx2")))
bool fast_memeq_avx2(const std::uint8_t* a, const std::uint8_t* b, std::size_t n) {
  std::size_t i = 0;
  for (; i + 128 <= n; i += 128) {
    __m256i c0 = _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
    __m256i c1 = _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32)),
                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32)));
    __m256i c2 = _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 64)),
                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 64)));
    __m256i c3 = _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 96)),
                                   _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 96)));
    __m256i all = _mm256_and_si256(_mm256_and_si256(c0, c1), _mm256_and_si256(c2, c3));
    if (static_cast<unsigned>(_mm256_movemask_epi8(all)) != 0xffffffffu) return false;
  }
  for (; i + 32 <= n; i += 32) {
    __m256i c = _mm256_cmpeq_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
                                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
    if (static_cast<unsigned>(_mm256_movemask_epi8(c)) != 0xffffffffu) return false;
  }
  return i == n ? true : (std::memcmp(a + i, b + i, n - i) == 0);
}

__attribute__((target("avx2")))
void fast_memcpy_avx2(std::uint8_t* dst, const std::uint8_t* src, std::size_t n) {
  std::size_t i = 0;
  for (; i + 128 <= n; i += 128) {
    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
    __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64));
    __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32), v1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64), v2);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96), v3);
  }
  for (; i + 32 <= n; i += 32) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
  }
  if (i < n) std::memcpy(dst + i, src + i, n - i);
}

__attribute__((target("avx2")))
void stream_memcpy_avx2(std::uint8_t* dst, const std::uint8_t* src, std::size_t n) {
  std::size_t i = 0;
  for (; i + 128 <= n; i += 128) {
    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
    __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64));
    __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v0);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32), v1);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64), v2);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96), v3);
  }
  for (; i + 32 <= n; i += 32) {
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
  }
  if (i < n) std::memcpy(dst + i, src + i, n - i);
  _mm_sfence();
}

inline void push_async_block(void* self, ue::FIoCompressedBlockView* block) {
  auto* cs = reinterpret_cast<CRITICAL_SECTION*>(static_cast<std::uint8_t*>(self) + 0x2d8);
  auto** head = reinterpret_cast<void**>(static_cast<std::uint8_t*>(self) + 0x300);
  EnterCriticalSection(cs);
  block->next = *head;
  *head = block;
  LeaveCriticalSection(cs);
}

inline const ue::FIoScatterEntry* get_scatter_entries(const ue::FIoCompressedBlockView* b) {
  return b->scatter_data ? b->scatter_data : reinterpret_cast<const ue::FIoScatterEntry*>(b->scatter_inline);
}

bool scatter_from_buffer(const ue::FIoCompressedBlockView* b, const std::uint8_t* uncomp_buf,
                         std::uint32_t uncomp_size, std::int64_t& bytes_out) {
  const ue::FIoScatterEntry* entries = get_scatter_entries(b);
  std::int32_t sl_num = b->scatter_num;
  if (sl_num < 0 || sl_num > 4096) return false;

  for (std::int32_t i = 0; i < sl_num; ++i) {
    const auto& e = entries[i];
    if (!e.size) continue;
    if (e.src_offset > uncomp_size || e.size > static_cast<std::uint64_t>(uncomp_size) - e.src_offset) return false;
    if (!e.request) return false;
    const auto* disp_req = *static_cast<const std::uint8_t* const*>(e.request);
    if (!disp_req) return false;
    const auto* const* buf_hdr = *reinterpret_cast<const std::uint8_t* const* const*>(disp_req + 0x60);
    if (!buf_hdr || !*buf_hdr) return false;
  }

  std::int64_t total = 0;
  for (std::int32_t i = 0; i < sl_num; ++i) {
    const auto& e = entries[i];
    if (!e.size) continue;
    const auto* disp_req = *static_cast<const std::uint8_t* const*>(e.request);
    auto* const* buf_hdr = *reinterpret_cast<std::uint8_t* const* const*>(disp_req + 0x60);
    fast_memcpy_avx2(*buf_hdr + e.dst_offset, uncomp_buf + e.src_offset, static_cast<std::size_t>(e.size));
    total += static_cast<std::int64_t>(e.size);
  }
  bytes_out = total;
  return true;
}

bool verify_scatter_dests(const ue::FIoCompressedBlockView* b, const std::uint8_t* expected_uncomp) {
  const ue::FIoScatterEntry* entries = get_scatter_entries(b);
  for (std::int32_t i = 0; i < b->scatter_num; ++i) {
    const auto& e = entries[i];
    if (!e.size) continue;
    const auto* disp_req = *static_cast<const std::uint8_t* const*>(e.request);
    const auto* const* buf_hdr = *reinterpret_cast<const std::uint8_t* const* const*>(disp_req + 0x60);
    if (!fast_memeq_avx2(*buf_hdr + e.dst_offset, expected_uncomp + e.src_offset, static_cast<std::size_t>(e.size))) {
      return false;
    }
  }
  return true;
}

bool validate_hit_exact(void* self, ue::FIoCompressedBlockView* b,
                        const std::uint8_t* cached_uncomp, std::uint32_t uncomp_size) {
  bool pre_ok = verify_scatter_dests(b, cached_uncomp);
  // Always replay native scatter so even a pre-check mismatch leaves exact native output in destinations.
  g_orig_scatter(self, b, 0);
  if (!pre_ok || b->failed != 0) return false;
  if (b->ctx) {
    if (!b->ctx->uncomp_buf || b->ctx->uncomp_buf_size < uncomp_size ||
        !fast_memeq_avx2(cached_uncomp, b->ctx->uncomp_buf, uncomp_size)) {
      return false;
    }
  }
  return verify_scatter_dests(b, cached_uncomp);
}

void hook_scatter_block(void* self, void* block_ptr, std::uint8_t b_is_async) {
  note(0, 1);
  if (g_disabled_mismatch.load(std::memory_order_relaxed) || !g_arena) {
    g_orig_scatter(self, block_ptr, b_is_async);
    return;
  }

  auto* b = static_cast<ue::FIoCompressedBlockView*>(block_ptr);
  std::uint64_t comp_method = b->comp_method;
  std::uint32_t uncomp_size = b->uncomp_size;
  std::uint32_t comp_size = b->comp_size;
  std::uint32_t raw_size = b->raw_size;

  if (b->failed || b->sig_hash || comp_method != get_oodle_fname() ||
      uncomp_size == 0 || uncomp_size > kMaxBlockSize ||
      comp_size < 2 || comp_size > kMaxBlockSize ||
      raw_size == 0 || raw_size > kMaxBlockSize) {
    note(6, 1);
    g_orig_scatter(self, block_ptr, b_is_async);
    return;
  }

  const std::uint8_t* comp_buf = nullptr;
  if (b->raw_blocks_num > 1) {
    comp_buf = b->comp_buf_multi;
  } else if (b->raw_blocks_num == 1) {
    const std::uint8_t* rb_arr = b->raw_blocks_data ? b->raw_blocks_data : b->raw_blocks_inline;
    const auto* rb0 = *reinterpret_cast<const std::uint8_t* const*>(rb_arr);
    if (!rb0) { note(6, 1); g_orig_scatter(self, block_ptr, b_is_async); return; }
    std::uint64_t rb_off = *reinterpret_cast<const std::uint64_t*>(rb0 + 0x18);
    const auto* buf_obj = *reinterpret_cast<const std::uint8_t* const*>(rb0 + 0x30);
    if (!buf_obj || b->raw_offset < rb_off) { note(6, 1); g_orig_scatter(self, block_ptr, b_is_async); return; }
    const auto* mem = *reinterpret_cast<const std::uint8_t* const*>(buf_obj + 0x08);
    if (!mem) { note(6, 1); g_orig_scatter(self, block_ptr, b_is_async); return; }
    comp_buf = mem + (b->raw_offset - rb_off);
  } else {
    note(6, 1);
    g_orig_scatter(self, block_ptr, b_is_async);
    return;
  }
  if (!comp_buf) { note(6, 1); g_orig_scatter(self, block_ptr, b_is_async); return; }

  std::uint32_t has_key = 0;
  for (int k = 0; k < 8; ++k) {
    std::uint32_t kw = 0;
    std::memcpy(&kw, b->enc_key + k * 4, 4);
    if (kw != 0) { has_key = 1; break; }
  }
  std::uint32_t in_len = has_key ? (raw_size >= comp_size ? raw_size : comp_size) : comp_size;
  if (in_len < 2 || in_len > kMaxBlockSize) {
    note(6, 1);
    g_orig_scatter(self, block_ptr, b_is_async);
    return;
  }

  note(1, 1);
  std::uint64_t digest[4]{};
  hash256_aesni(comp_buf, in_len, b->enc_key, comp_method, raw_size, comp_size, uncomp_size, digest);

  std::uint32_t set_idx = static_cast<std::uint32_t>(digest[0] & g_set_mask);
  CacheSet& s = g_sets[set_idx];
  bool do_val = g_validate.load(std::memory_order_relaxed);

  AcquireSRWLockShared(&s.lock);
  for (std::uint32_t w = 0; w < kCacheWays; ++w) {
    CacheEntry& e = s.e[w];
    if (e.valid &&
        e.d0 == digest[0] && e.d1 == digest[1] && e.d2 == digest[2] && e.d3 == digest[3] &&
        e.comp_method == comp_method && e.raw_size == raw_size && e.comp_size == comp_size &&
        e.uncomp_size == uncomp_size && e.in_len == in_len && e.has_key == has_key &&
        std::memcmp(e.enc_key, b->enc_key, 32) == 0) {
      const std::uint8_t* slot_base = g_arena + (static_cast<std::size_t>(set_idx) * kCacheWays + w) * kSlotStride;
      const std::uint8_t* slot_in = slot_base;
      const std::uint8_t* slot_out = slot_base + kMaxBlockSize;
      if (!fast_memeq_avx2(slot_in, comp_buf, in_len)) {
        note(10, 1);
        continue;
      }
      ThreadScratch* ts = do_val ? get_thread_scratch() : nullptr;
      if (do_val && !ts) {
        ReleaseSRWLockShared(&s.lock);
        note(6, 1);
        g_orig_scatter(self, block_ptr, b_is_async);
        return;
      }
      std::int64_t scattered = 0;
      bool ok = scatter_from_buffer(b, slot_out, uncomp_size, scattered);
      std::uint64_t clk = s.clock.fetch_add(1, std::memory_order_relaxed) + 1;
      e.stamp.store(clk, std::memory_order_relaxed);
      if (ok && do_val) fast_memcpy_avx2(ts->val_copy, slot_out, uncomp_size);
      ReleaseSRWLockShared(&s.lock);
      if (!ok) {
        note(6, 1);
        g_orig_scatter(self, block_ptr, b_is_async);
        return;
      }
      note(2, 1);
      note(9, scattered);
      if (do_val) {
        bool vok = validate_hit_exact(self, b, ts->val_copy, uncomp_size);
        g_diag[7].fetch_add(1, std::memory_order_relaxed);
        if (!vok) {
          g_diag[8].fetch_add(1, std::memory_order_relaxed);
          g_disabled_mismatch.store(true, std::memory_order_release);
          log_msg(kTag, "VALIDATION MISMATCH raw=%u comp=%u uncomp=%u: cache auto-disabled",
                  raw_size, comp_size, uncomp_size);
        }
      }
      if (b_is_async) push_async_block(self, b);
      return;
    }
  }
  ReleaseSRWLockShared(&s.lock);

  note(3, 1);
  ThreadScratch* ts = has_key ? get_thread_scratch() : nullptr;
  if (has_key && ts) fast_memcpy_avx2(ts->in_copy, comp_buf, in_len);
  const std::uint8_t* raw_src = has_key ? (ts ? ts->in_copy : nullptr) : comp_buf;

  std::uint32_t latch_before = __atomic_load_n(g_oodle_fail_latch, __ATOMIC_ACQUIRE);
  g_orig_scatter(self, block_ptr, 0);
  std::uint32_t latch_after = __atomic_load_n(g_oodle_fail_latch, __ATOMIC_ACQUIRE);

  std::int32_t fail_guard = __atomic_load_n(g_fail_init_guard, __ATOMIC_ACQUIRE);
  bool fail_ok = (!b->failed) &&
                 (latch_after == 0 ||
                  (latch_after == latch_before && fail_guard != 0 && fail_guard != -1 && *g_fail_on_uncomp_err != 0));
  if (raw_src && fail_ok &&
      (comp_buf[0] & 63u) == 12u &&
      ((comp_buf[1] & 127u) == 6u || (comp_buf[1] & 127u) == 10u || (comp_buf[1] & 127u) == 12u)) {
    if (b->ctx && b->ctx->uncomp_buf && b->ctx->uncomp_buf_size >= uncomp_size) {
      if (TryAcquireSRWLockExclusive(&s.lock)) {
        bool exists = false;
        int free_w = -1;
        std::uint32_t lru_w = 0;
        for (std::uint32_t w = 0; w < kCacheWays; ++w) {
          CacheEntry& e = s.e[w];
          if (!e.valid) {
            if (free_w < 0) free_w = static_cast<int>(w);
            continue;
          }
          if (e.d0 == digest[0] && e.d1 == digest[1] && e.d2 == digest[2] && e.d3 == digest[3] &&
              e.in_len == in_len && e.uncomp_size == uncomp_size && e.raw_size == raw_size &&
              e.comp_size == comp_size && e.has_key == has_key && std::memcmp(e.enc_key, b->enc_key, 32) == 0) {
            const std::uint8_t* slot_in = g_arena + (static_cast<std::size_t>(set_idx) * kCacheWays + w) * kSlotStride;
            if (fast_memeq_avx2(slot_in, raw_src, in_len)) {
              exists = true;
              break;
            }
          }
          if (e.stamp.load(std::memory_order_relaxed) < s.e[lru_w].stamp.load(std::memory_order_relaxed)) lru_w = w;
        }
        if (!exists) {
          std::uint32_t victim = (free_w >= 0) ? static_cast<std::uint32_t>(free_w) : lru_w;
          CacheEntry& e = s.e[victim];
          if (e.valid) note(4, 1);
          e.valid = 0;
          std::uint8_t* slot_base = g_arena + (static_cast<std::size_t>(set_idx) * kCacheWays + victim) * kSlotStride;
          stream_memcpy_avx2(slot_base, raw_src, in_len);
          stream_memcpy_avx2(slot_base + kMaxBlockSize, b->ctx->uncomp_buf, uncomp_size);
          e.d0 = digest[0]; e.d1 = digest[1]; e.d2 = digest[2]; e.d3 = digest[3];
          e.comp_method = comp_method;
          e.raw_size = raw_size; e.comp_size = comp_size; e.uncomp_size = uncomp_size;
          e.in_len = in_len; e.has_key = has_key;
          std::memcpy(e.enc_key, b->enc_key, 32);
          e.stamp.store(s.clock.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
          e.valid = 1;
        }
        ReleaseSRWLockExclusive(&s.lock);
      } else {
        note(5, 1);
      }
    }
  }

  if (b_is_async) push_async_block(self, b);
}

std::uint32_t choose_cache_sets() {
  if (target_image().is_mapped_fixture) return 64u;
  int cfg_mib = config_int("IoScatterBlockCache", "CacheSizeMiB", 0);
  if (cfg_mib > 0) {
    if (cfg_mib >= 2048) return 1024u;
    if (cfg_mib >= 1024) return 512u;
    if (cfg_mib >= 512) return 256u;
    if (cfg_mib >= 256) return 128u;
    return 64u;
  }
  const auto& p = platform();
  if (p.total_ram_mib >= 48000 && p.avail_ram_mib >= 16384) return 1024u; // 2048 MiB on >=48 GiB systems with >=16 GiB free
  if (p.total_ram_mib >= 29000 && p.avail_ram_mib >= 8192) return 512u;   // 1024 MiB on 32 GiB systems with >=8 GiB free
  if (p.total_ram_mib >= 29000 && p.avail_ram_mib >= 4096) return 256u;   // 512 MiB fallback
  if (p.total_ram_mib >= 17000 && p.avail_ram_mib >= 2048) return 128u;   // 256 MiB
  return 64u; // 128 MiB on <=16 GiB systems
}

bool prepare() {
  if (g_ready) return g_ready > 0;
  g_ready = -1;

  std::uintptr_t sync_m = find_unique(kTag, kPatSyncCall);
  std::uintptr_t async_m = find_unique(kTag, kPatAsyncCall);
  if (!sync_m || !async_m) return false;

  std::uintptr_t disp[2] = {sync_m + 12, async_m + 25};
  std::uintptr_t t0 = rel32_target(disp[0]);
  std::uintptr_t t1 = rel32_target(disp[1]);
  if (t0 != t1 ||
      !match_bytes(t0 + 0x000, kChkProlog) ||
      !match_bytes(t0 + 0x02a, kChkCtxAsync) ||
      !match_bytes(t0 + 0x049, kChkRawBlocks) ||
      !match_bytes(t0 + 0x090, kChkEncComp) ||
      !match_bytes(t0 + 0x143, kChkOodle105) ||
      !match_bytes(t0 + 0x270, kChkScatter) ||
      !match_bytes(t0 + 0x2c7, kChkAsyncCs)) {
    log_msg(kTag, "ScatterBlock layout check failed");
    return false;
  }

  std::uintptr_t fname_fn = rel32_target(t0 + 0x14d + 1);
  if (!match_bytes(t0 + 0x231, "E8") || !match_bytes(t0 + 0x3bd, "E8") ||
      !match_bytes(t0 + 0x250, "40 84 F6 0F 84")) {
    log_msg(kTag, "Oodle calls or fail branch check failed");
    return false;
  }

  std::uintptr_t oodle_len = find_unique(kTag, kPatOodleLen);
  if (!oodle_len) return false;
  std::uintptr_t expected_oodle = oodle_len - 0x666;
  if (rel32_target(t0 + 0x231 + 1) != expected_oodle ||
      rel32_target(t0 + 0x3bd + 1) != expected_oodle) {
    log_msg(kTag, "OodleLZ_Decompress linkage mismatch");
    return false;
  }

  std::uintptr_t fail_blk = rel32_target(t0 + 0x250 + 5);
  if (!match_bytes(fail_blk + 0x76, kChkFailPath) || !match_bytes(fail_blk + 0x14, "39 05")) {
    log_msg(kTag, "Oodle fail latch layout check failed");
    return false;
  }
  std::uintptr_t fail_guard_addr = rel32_target(fail_blk + 0x14 + 2);
  std::uintptr_t fail_flag_addr = rel32_target(fail_blk + 0x76 + 2) + 1;
  std::uintptr_t fail_latch_addr = rel32_target(fail_blk + 0x88 + 2);
  if ((fail_latch_addr & 3u) != 0 || (fail_guard_addr & 3u) != 0) {
    log_msg(kTag, "fail latch/guard unaligned");
    return false;
  }

  std::uint8_t stub[14]{0xff, 0x25, 0, 0, 0, 0};
  auto fn = reinterpret_cast<std::uintptr_t>(&hook_scatter_block);
  std::memcpy(stub + 6, &fn, 8);
  void* cave = NearCodeSlab::emit(kTag, sync_m, stub);
  if (!cave) return false;

  if (!prepare_call_redirect(disp[0], cave, g_patches[0]) ||
      !prepare_call_redirect(disp[1], cave, g_patches[1])) {
    log_msg(kTag, "call redirect preparation failed");
    return false;
  }

  g_fls_scratch = FlsAlloc(fls_scratch_cleanup);
  if (g_fls_scratch == FLS_OUT_OF_INDEXES) {
    log_msg(kTag, "FlsAlloc failed");
    return false;
  }

  std::uint32_t want_sets = choose_cache_sets();
  while (want_sets >= 64u) {
    g_arena = static_cast<std::uint8_t*>(
        VirtualAlloc(nullptr, static_cast<std::size_t>(want_sets) * kCacheWays * kSlotStride,
                     MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (g_arena) break;
    want_sets >>= 1;
  }
  if (!g_arena) {
    FlsFree(g_fls_scratch);
    g_fls_scratch = FLS_OUT_OF_INDEXES;
    log_msg(kTag, "arena alloc failed");
    return false;
  }
  g_set_mask = want_sets - 1u;
  g_slot_count = want_sets * kCacheWays;
  for (std::uint32_t i = 0; i < want_sets; ++i) InitializeSRWLock(&g_sets[i].lock);

  g_orig_scatter = reinterpret_cast<ScatterFn>(t0);
  g_fname_ctor = reinterpret_cast<FNameFromENameFn>(fname_fn);
  g_fail_on_uncomp_err = reinterpret_cast<const volatile std::uint8_t*>(fail_flag_addr);
  g_fail_init_guard = reinterpret_cast<const volatile std::int32_t*>(fail_guard_addr);
  g_oodle_fail_latch = reinterpret_cast<const volatile std::uint32_t*>(fail_latch_addr);

  g_ready = 1;
  log_msg(kTag, "ready target=%p slots=%u (%u MiB exact)",
          reinterpret_cast<void*>(t0), g_slot_count, g_slot_count / 2u);
  return true;
}

void poll_config() {
  bool stats = config_int("IoScatterBlockCache", "Stats", 0) != 0;
  bool val = config_int("IoScatterBlockCache", "Validate", 0) != 0;
  g_stats.store(stats || val, std::memory_order_relaxed);
  g_validate.store(val, std::memory_order_relaxed);
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    PatchTransaction tx;
    if (!tx.apply(kTag, g_patches[0]) || !tx.apply(kTag, g_patches[1])) return 0;
    tx.commit();
    return 1;
  }
  restore_patch8(kTag, g_patches[1]);
  restore_patch8(kTag, g_patches[0]);
  return 0;
}

void report_stats(FILE* f) {
  if (g_ready <= 0) return;
  std::fprintf(f, "[IoScatterBlockCache]\nSlots=%u\nCacheMiB=%u\nDisabledMismatch=%d\n",
               g_slot_count, g_slot_count / 2u, g_disabled_mismatch.load(std::memory_order_relaxed) ? 1 : 0);
  static constexpr const char* kNames[11] = {
      "Calls", "Eligible", "Hits", "Misses", "Evictions",
      "LockSkip", "Bypass", "Validated", "Mismatches", "ScatterBytesHit", "FalseDigest"
  };
  for (int i = 0; i < 11; ++i) {
    std::fprintf(f, "%s=%lld\n", kNames[i], static_cast<long long>(g_diag[i].load(std::memory_order_relaxed)));
  }
}

Patch g_patch{
    PatchMeta{
        .key = "IoScatterBlockCache",
        .subsystem = "Streaming",
        .summary = "Pre-AES, pre-Oodle exact-byte direct-scatter block cache with adaptive RAM sizing",
        .section = IniSection::General,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {.sse41 = true, .aes = true, .avx2 = true},
        .default_auto_on = true,
    },
    set_enabled,
    poll_config,
    report_stats,
};

} // namespace

void register_io_scatter_cache() { register_patch(&g_patch); }

} // namespace ep::patches
