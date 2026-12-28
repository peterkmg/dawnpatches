#include "runtime/patch.hpp"
#include "runtime/log.hpp"
#include "runtime/pattern.hpp"
#include "runtime/platform.hpp"
#include <windows.h>
#include <cstring>

namespace ep {

namespace {
constexpr std::size_t kMaxActiveBlocks = 512;
struct ActiveSpan {
  std::uintptr_t start = 0;
  std::uintptr_t end = 0;
};
ActiveSpan g_active_spans[kMaxActiveBlocks]{};
std::size_t g_active_count = 0;
CRITICAL_SECTION g_patch_cs;
bool g_patch_cs_ready = false;

void ensure_cs() {
  if (!g_patch_cs_ready) {
    InitializeCriticalSection(&g_patch_cs);
    g_patch_cs_ready = true;
  }
}

bool track_span_locked(std::uintptr_t start, std::size_t len) {
  std::uintptr_t end = start + len;
  for (std::size_t i = 0; i < g_active_count; ++i) {
    if (start < g_active_spans[i].end && end > g_active_spans[i].start) return false;
  }
  if (g_active_count >= kMaxActiveBlocks) return false;
  g_active_spans[g_active_count++] = {start, end};
  return true;
}

void untrack_span_locked(std::uintptr_t start, std::size_t len) {
  std::uintptr_t end = start + len;
  for (std::size_t i = 0; i < g_active_count; ++i) {
    if (g_active_spans[i].start == start && g_active_spans[i].end == end) {
      g_active_spans[i] = g_active_spans[--g_active_count];
      return;
    }
  }
}

bool try_cas16(void* aligned16, const std::uint8_t expected[16], const std::uint8_t desired[16]) {
  std::int64_t new_lo = 0, new_hi = 0;
  std::memcpy(&new_lo, desired, 8);
  std::memcpy(&new_hi, desired + 8, 8);
  alignas(16) std::int64_t cur[2]{};
  std::memcpy(cur, expected, 16);
#if defined(_MSC_VER)
  return _InterlockedCompareExchange128(static_cast<volatile std::int64_t*>(aligned16), new_hi, new_lo, cur) != 0;
#else
  unsigned char ok = 0;
  __asm__ __volatile__(
      "lock cmpxchg16b %1\n\t"
      "setz %0"
      : "=q"(ok), "+m"(*static_cast<volatile std::uint8_t (*)[16]>(aligned16)),
        "+a"(cur[0]), "+d"(cur[1])
      : "b"(new_lo), "c"(new_hi)
      : "cc", "memory");
  return ok != 0;
#endif
}

// W^X near-image slab state
constexpr std::size_t kSlabSize = 64 * 1024;
constexpr std::size_t kPageSize = 4096;
struct Slab {
  std::uint8_t* base = nullptr;
  std::size_t used = 0;
  std::size_t capacity = 0;
};
constexpr std::size_t kMaxSlabs = 32;
Slab g_slabs[kMaxSlabs]{};
std::size_t g_slab_count = 0;

Slab g_data_slabs[8]{};
std::size_t g_data_slab_count = 0;

std::uint8_t* alloc_near_region(std::uintptr_t target, std::size_t bytes) {
  SYSTEM_INFO si{};
  GetSystemInfo(&si);
  std::uintptr_t gran = si.dwAllocationGranularity ? si.dwAllocationGranularity : 65536;
  std::uintptr_t lo = target > 0x40000000ULL ? ((target - 0x40000000ULL) & ~(gran - 1)) : gran;
  std::uintptr_t hi = target + 0x40000000ULL;
  for (std::uintptr_t addr = lo; addr < hi; addr += gran) {
    void* p = VirtualAlloc(reinterpret_cast<void*>(addr), bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (p) return static_cast<std::uint8_t*>(p);
  }
  return nullptr;
}
} // namespace

void reset_patch_registry_for_tests() {
  ensure_cs();
  EnterCriticalSection(&g_patch_cs);
  g_active_count = 0;
  LeaveCriticalSection(&g_patch_cs);
}

bool prepare_inline8(std::uintptr_t site, std::span<const std::uint8_t> new_bytes, AtomicPatch8& out) {
  out = {};
  if (!site || new_bytes.empty() || new_bytes.size() > 16) return false;

  // Prefer single aligned 8-byte atomic store
  std::uintptr_t b8 = site & ~7ULL;
  std::size_t off8 = static_cast<std::size_t>(site - b8);
  if (off8 + new_bytes.size() <= 8) {
    out.block_addr = b8;
    out.width = 8;
    std::memcpy(out.orig.data(), reinterpret_cast<const void*>(b8), 8);
    out.patched = out.orig;
    std::memcpy(out.patched.data() + off8, new_bytes.data(), new_bytes.size());
    return true;
  }

  // Fallback: single aligned 16-byte atomic cmpxchg16b store (works across 8-byte boundaries).
  // Reject writes straddling a 16-byte boundary rather than using a non-atomic memcpy.
  std::uintptr_t b16 = site & ~15ULL;
  std::size_t off16 = static_cast<std::size_t>(site - b16);
  if (off16 + new_bytes.size() <= 16 && platform().cpu.cmpxchg16b) {
    out.block_addr = b16;
    out.width = 16;
    std::memcpy(out.orig.data(), reinterpret_cast<const void*>(b16), 16);
    out.patched = out.orig;
    std::memcpy(out.patched.data() + off16, new_bytes.data(), new_bytes.size());
    return true;
  }

  return false;
}

bool prepare_jmp5(std::uintptr_t site, const void* dst, AtomicPatch8& out) {
  std::uintptr_t dst_addr = reinterpret_cast<std::uintptr_t>(dst);
  if (!fits_rel32(site + 5, dst_addr)) return false;
  std::int32_t rel = static_cast<std::int32_t>(static_cast<std::int64_t>(dst_addr) - static_cast<std::int64_t>(site + 5));
  std::uint8_t jmp[5]{0xe9, 0, 0, 0, 0};
  std::memcpy(jmp + 1, &rel, 4);
  return prepare_inline8(site, jmp, out);
}

bool prepare_call_redirect(std::uintptr_t disp_addr, const void* dst, AtomicPatch8& out) {
  out = {};
  if (!disp_addr || !dst) return false;
  if (*reinterpret_cast<const std::uint8_t*>(disp_addr - 1) != 0xe8) return false;

  std::uintptr_t dst_addr = reinterpret_cast<std::uintptr_t>(dst);
  if (!fits_rel32(disp_addr + 4, dst_addr)) return false;
  std::int32_t rel = static_cast<std::int32_t>(static_cast<std::int64_t>(dst_addr) - static_cast<std::int64_t>(disp_addr + 4));

  // If crossing an 8-byte boundary with identical low bytes, keep 8-byte atomic store
  std::uintptr_t block = (disp_addr + 3) & ~7ULL;
  std::size_t skip = block > disp_addr ? static_cast<std::size_t>(block - disp_addr) : 0;
  if (skip > 0 && std::memcmp(reinterpret_cast<const void*>(disp_addr), &rel, skip) == 0) {
    out.block_addr = block;
    out.width = 8;
    std::memcpy(out.orig.data(), reinterpret_cast<const void*>(block), 8);
    out.patched = out.orig;
    std::memcpy(out.patched.data() + (disp_addr + skip - block),
                reinterpret_cast<const std::uint8_t*>(&rel) + skip, 4 - skip);
    return true;
  }

  std::uint8_t rel_bytes[4]{};
  std::memcpy(rel_bytes, &rel, 4);
  return prepare_inline8(disp_addr, rel_bytes, out);
}

bool apply_patch8(const char* tag, AtomicPatch8& patch) {
  if (patch.installed) return true;
  if (!patch.block_addr || patch.width == 0) return false;

  ensure_cs();
  EnterCriticalSection(&g_patch_cs);

  if (std::memcmp(reinterpret_cast<const void*>(patch.block_addr), patch.orig.data(), patch.width) != 0) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "unexpected bytes at %p (possible foreign hook): skipped",
            reinterpret_cast<void*>(patch.block_addr));
    return false;
  }
  if (!track_span_locked(patch.block_addr, patch.width)) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "overlapping patch span at %p: skipped", reinterpret_cast<void*>(patch.block_addr));
    return false;
  }

  DWORD old_prot = 0;
  if (!VirtualProtect(reinterpret_cast<void*>(patch.block_addr), patch.width, PAGE_EXECUTE_READWRITE, &old_prot)) {
    untrack_span_locked(patch.block_addr, patch.width);
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "VirtualProtect RWX failed at %p (%lu)",
            reinterpret_cast<void*>(patch.block_addr), GetLastError());
    return false;
  }

  bool exchanged = false;
  if (patch.width == 8) {
    LONG64 expected = 0, desired = 0;
    std::memcpy(&expected, patch.orig.data(), 8);
    std::memcpy(&desired, patch.patched.data(), 8);
    exchanged = InterlockedCompareExchange64(reinterpret_cast<volatile LONG64*>(patch.block_addr),
                                             desired, expected) == expected;
  } else if (patch.width == 16) {
    exchanged = try_cas16(reinterpret_cast<void*>(patch.block_addr), patch.orig.data(), patch.patched.data());
  }

  DWORD unused = 0;
  if (!VirtualProtect(reinterpret_cast<void*>(patch.block_addr), patch.width, old_prot, &unused)) {
    log_msg(tag, "VirtualProtect restore failed at %p (%lu)",
            reinterpret_cast<void*>(patch.block_addr), GetLastError());
  }
  if (!exchanged) {
    untrack_span_locked(patch.block_addr, patch.width);
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "atomic CAS mismatch at %p (concurrent foreign modification): skipped",
            reinterpret_cast<void*>(patch.block_addr));
    return false;
  }
  FlushInstructionCache(GetCurrentProcess(), reinterpret_cast<void*>(patch.block_addr), patch.width);
  patch.installed = true;

  LeaveCriticalSection(&g_patch_cs);
  return true;
}

bool restore_patch8(const char* tag, AtomicPatch8& patch) {
  if (!patch.installed) return true;
  ensure_cs();
  EnterCriticalSection(&g_patch_cs);

  if (std::memcmp(reinterpret_cast<const void*>(patch.block_addr), patch.patched.data(), patch.width) != 0) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "cannot restore %p: bytes changed externally", reinterpret_cast<void*>(patch.block_addr));
    return false;
  }

  DWORD old_prot = 0;
  if (!VirtualProtect(reinterpret_cast<void*>(patch.block_addr), patch.width, PAGE_EXECUTE_READWRITE, &old_prot)) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "VirtualProtect RWX failed on restore at %p (%lu)",
            reinterpret_cast<void*>(patch.block_addr), GetLastError());
    return false;
  }

  bool exchanged = false;
  if (patch.width == 8) {
    LONG64 expected = 0, orig_val = 0;
    std::memcpy(&expected, patch.patched.data(), 8);
    std::memcpy(&orig_val, patch.orig.data(), 8);
    exchanged = InterlockedCompareExchange64(reinterpret_cast<volatile LONG64*>(patch.block_addr),
                                             orig_val, expected) == expected;
  } else if (patch.width == 16) {
    exchanged = try_cas16(reinterpret_cast<void*>(patch.block_addr), patch.patched.data(), patch.orig.data());
  }

  DWORD unused = 0;
  if (!VirtualProtect(reinterpret_cast<void*>(patch.block_addr), patch.width, old_prot, &unused)) {
    log_msg(tag, "VirtualProtect restore failed on rollback at %p (%lu)",
            reinterpret_cast<void*>(patch.block_addr), GetLastError());
  }
  if (!exchanged) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "atomic CAS mismatch on restore at %p (concurrent foreign modification)",
            reinterpret_cast<void*>(patch.block_addr));
    return false;
  }
  FlushInstructionCache(GetCurrentProcess(), reinterpret_cast<void*>(patch.block_addr), patch.width);
  untrack_span_locked(patch.block_addr, patch.width);
  patch.installed = false;

  LeaveCriticalSection(&g_patch_cs);
  return true;
}

bool apply_iat_patch(const char* tag, IatPatch& patch) {
  if (patch.installed) return true;
  if (!patch.slot || !patch.orig || !patch.replacement) return false;

  ensure_cs();
  EnterCriticalSection(&g_patch_cs);

  DWORD old_prot = 0;
  if (!VirtualProtect(patch.slot, sizeof(void*), PAGE_READWRITE, &old_prot)) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "IAT VirtualProtect RW failed at %p (%lu)", static_cast<void*>(patch.slot), GetLastError());
    return false;
  }

  void* prev = InterlockedCompareExchangePointer(reinterpret_cast<volatile PVOID*>(patch.slot),
                                                 patch.replacement, patch.orig);
  DWORD unused = 0;
  VirtualProtect(patch.slot, sizeof(void*), old_prot, &unused);

  if (prev != patch.orig) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "IAT slot %p changed externally (got %p, expected %p)",
            static_cast<void*>(patch.slot), prev, patch.orig);
    return false;
  }
  patch.installed = true;
  LeaveCriticalSection(&g_patch_cs);
  return true;
}

bool restore_iat_patch(const char* tag, IatPatch& patch) {
  if (!patch.installed) return true;
  ensure_cs();
  EnterCriticalSection(&g_patch_cs);

  DWORD old_prot = 0;
  if (!VirtualProtect(patch.slot, sizeof(void*), PAGE_READWRITE, &old_prot)) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "IAT VirtualProtect RW failed on restore at %p (%lu)", static_cast<void*>(patch.slot), GetLastError());
    return false;
  }

  void* prev = InterlockedCompareExchangePointer(reinterpret_cast<volatile PVOID*>(patch.slot),
                                                 patch.orig, patch.replacement);
  DWORD unused = 0;
  VirtualProtect(patch.slot, sizeof(void*), old_prot, &unused);

  if (prev != patch.replacement) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "IAT slot %p no longer owned by patch on restore", static_cast<void*>(patch.slot));
    return false;
  }
  patch.installed = false;
  LeaveCriticalSection(&g_patch_cs);
  return true;
}

std::uint8_t* NearCodeSlab::reserve_rw(const char* tag, std::uintptr_t near_addr, std::size_t size, std::size_t align) {
  if (size == 0) return nullptr;
  ensure_cs();
  EnterCriticalSection(&g_patch_cs);

  // Always isolate each cave on its own 4 KiB page boundary so sealed RX pages never revert to RW.
  std::size_t eff_align = align < kPageSize ? kPageSize : align;
  std::size_t page_span = (size + kPageSize - 1) & ~(kPageSize - 1);
  for (std::size_t i = 0; i < g_slab_count; ++i) {
    Slab& s = g_slabs[i];
    std::size_t off = (s.used + (eff_align - 1)) & ~(eff_align - 1);
    if (off + page_span <= s.capacity && fits_rel32(near_addr + 5, reinterpret_cast<std::uintptr_t>(s.base + off))) {
      std::uint8_t* ptr = s.base + off;
      s.used = off + page_span;
      LeaveCriticalSection(&g_patch_cs);
      return ptr;
    }
  }

  if (g_slab_count >= kMaxSlabs) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "NearCodeSlab exhausted");
    return nullptr;
  }

  std::size_t cap = page_span > kSlabSize ? ((page_span + 65535) & ~std::size_t(65535)) : kSlabSize;
  std::uint8_t* base = alloc_near_region(near_addr, cap);
  if (!base) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "NearCodeSlab VirtualAlloc near %p failed", reinterpret_cast<void*>(near_addr));
    return nullptr;
  }

  std::memset(base, 0xcc, cap);
  g_slabs[g_slab_count++] = {base, page_span, cap};
  LeaveCriticalSection(&g_patch_cs);
  return base;
}

bool NearCodeSlab::seal_rx(void* ptr, std::size_t size) {
  if (!ptr || size == 0) return false;
  std::size_t page_span = (size + kPageSize - 1) & ~(kPageSize - 1);
  DWORD old_prot = 0;
  if (!VirtualProtect(ptr, page_span, PAGE_EXECUTE_READ, &old_prot)) return false;
  FlushInstructionCache(GetCurrentProcess(), ptr, page_span);
  return true;
}

void* NearCodeSlab::emit(const char* tag, std::uintptr_t near_addr, std::span<const std::uint8_t> code) {
  std::uint8_t* dst = reserve_rw(tag, near_addr, code.size(), kPageSize);
  if (!dst) return nullptr;
  std::memcpy(dst, code.data(), code.size());
  if (!seal_rx(dst, code.size())) {
    log_msg(tag, "NearCodeSlab seal_rx failed (%lu)", GetLastError());
    return nullptr;
  }
  return dst;
}

void* NearDataSlab::alloc_rw(const char* tag, std::uintptr_t near_addr, std::size_t size, std::size_t align) {
  if (size == 0) return nullptr;
  ensure_cs();
  EnterCriticalSection(&g_patch_cs);

  std::size_t eff_align = align < 16 ? 16 : align;
  for (std::size_t i = 0; i < g_data_slab_count; ++i) {
    Slab& s = g_data_slabs[i];
    std::size_t off = (s.used + (eff_align - 1)) & ~(eff_align - 1);
    if (off + size <= s.capacity && fits_rel32(near_addr + 8, reinterpret_cast<std::uintptr_t>(s.base + off))) {
      void* ptr = s.base + off;
      std::memset(ptr, 0, size);
      s.used = off + size;
      LeaveCriticalSection(&g_patch_cs);
      return ptr;
    }
  }

  if (g_data_slab_count >= 8) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "NearDataSlab exhausted");
    return nullptr;
  }

  std::size_t cap = size > kSlabSize ? ((size + 65535) & ~std::size_t(65535)) : kSlabSize;
  std::uint8_t* base = alloc_near_region(near_addr, cap);
  if (!base) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "NearDataSlab VirtualAlloc near %p failed", reinterpret_cast<void*>(near_addr));
    return nullptr;
  }
  std::memset(base, 0, cap);
  g_data_slabs[g_data_slab_count++] = {base, size, cap};
  LeaveCriticalSection(&g_patch_cs);
  return base;
}

bool PatchTransaction::apply(const char* tag, AtomicPatch8& patch) {
  if (patch.installed) return true;
  if (count8_ >= kMaxOps) return false;
  if (!apply_patch8(tag, patch)) return false;
  ops8_[count8_++] = &patch;
  return true;
}

bool PatchTransaction::apply_iat(const char* tag, IatPatch& patch) {
  if (patch.installed) return true;
  if (count_iat_ >= kMaxOps) return false;
  if (!apply_iat_patch(tag, patch)) return false;
  iats_[count_iat_++] = &patch;
  return true;
}

void PatchTransaction::rollback(const char* tag) {
  for (std::size_t i = count_iat_; i > 0; --i) {
    restore_iat_patch(tag, *iats_[i - 1]);
  }
  count_iat_ = 0;
  for (std::size_t i = count8_; i > 0; --i) {
    restore_patch8(tag, *ops8_[i - 1]);
  }
  count8_ = 0;
}

} // namespace ep
