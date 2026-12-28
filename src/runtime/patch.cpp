#include "runtime/patch.hpp"
#include "runtime/log.hpp"
#include "runtime/pattern.hpp"
#include <windows.h>
#include <cstring>

namespace ep {

namespace {
constexpr std::size_t kMaxActiveBlocks = 512;
std::uintptr_t g_active_blocks[kMaxActiveBlocks]{};
std::size_t g_active_count = 0;
CRITICAL_SECTION g_patch_cs;
bool g_patch_cs_ready = false;

void ensure_cs() {
  if (!g_patch_cs_ready) {
    InitializeCriticalSection(&g_patch_cs);
    g_patch_cs_ready = true;
  }
}

bool track_block_locked(std::uintptr_t block) {
  for (std::size_t i = 0; i < g_active_count; ++i) {
    if (g_active_blocks[i] == block) return false;
  }
  if (g_active_count >= kMaxActiveBlocks) return false;
  g_active_blocks[g_active_count++] = block;
  return true;
}

void untrack_block_locked(std::uintptr_t block) {
  for (std::size_t i = 0; i < g_active_count; ++i) {
    if (g_active_blocks[i] == block) {
      g_active_blocks[i] = g_active_blocks[--g_active_count];
      return;
    }
  }
}

// W^X near-image slab state
constexpr std::size_t kSlabSize = 64 * 1024;
struct Slab {
  std::uint8_t* base = nullptr;
  std::size_t used = 0;
  std::size_t capacity = 0;
};
constexpr std::size_t kMaxSlabs = 16;
Slab g_slabs[kMaxSlabs]{};
std::size_t g_slab_count = 0;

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
  if (!site || new_bytes.empty() || new_bytes.size() > 8) return false;
  std::uintptr_t block = site & ~7ULL;
  std::size_t off = static_cast<std::size_t>(site - block);
  if (off + new_bytes.size() > 8) return false;

  out.block_addr = block;
  std::memcpy(out.orig.data(), reinterpret_cast<const void*>(block), 8);
  out.patched = out.orig;
  std::memcpy(out.patched.data() + off, new_bytes.data(), new_bytes.size());
  return true;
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

  std::uintptr_t block = (disp_addr + 3) & ~7ULL;
  std::size_t skip = block > disp_addr ? static_cast<std::size_t>(block - disp_addr) : 0;
  // Unchanged low bytes before the aligned block must already match the new displacement
  if (skip > 0 && std::memcmp(reinterpret_cast<const void*>(disp_addr), &rel, skip) != 0) {
    return false;
  }

  out.block_addr = block;
  std::memcpy(out.orig.data(), reinterpret_cast<const void*>(block), 8);
  out.patched = out.orig;
  std::memcpy(out.patched.data() + (disp_addr + skip - block),
              reinterpret_cast<const std::uint8_t*>(&rel) + skip, 4 - skip);
  return true;
}

bool apply_patch8(const char* tag, AtomicPatch8& patch) {
  if (patch.installed) return true;
  if (!patch.block_addr) return false;

  ensure_cs();
  EnterCriticalSection(&g_patch_cs);

  if (std::memcmp(reinterpret_cast<const void*>(patch.block_addr), patch.orig.data(), 8) != 0) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "unexpected bytes at %p (possible foreign hook): skipped",
            reinterpret_cast<void*>(patch.block_addr));
    return false;
  }
  if (!track_block_locked(patch.block_addr)) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "overlapping patch block at %p: skipped", reinterpret_cast<void*>(patch.block_addr));
    return false;
  }

  DWORD old_prot = 0;
  if (!VirtualProtect(reinterpret_cast<void*>(patch.block_addr), 8, PAGE_EXECUTE_READWRITE, &old_prot)) {
    untrack_block_locked(patch.block_addr);
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "VirtualProtect RWX failed at %p (%lu)",
            reinterpret_cast<void*>(patch.block_addr), GetLastError());
    return false;
  }

  LONG64 desired = 0;
  std::memcpy(&desired, patch.patched.data(), 8);
  InterlockedExchange64(reinterpret_cast<volatile LONG64*>(patch.block_addr), desired);

  DWORD unused = 0;
  if (!VirtualProtect(reinterpret_cast<void*>(patch.block_addr), 8, old_prot, &unused)) {
    log_msg(tag, "VirtualProtect restore failed at %p (%lu)",
            reinterpret_cast<void*>(patch.block_addr), GetLastError());
  }
  FlushInstructionCache(GetCurrentProcess(), reinterpret_cast<void*>(patch.block_addr), 8);
  patch.installed = true;

  LeaveCriticalSection(&g_patch_cs);
  return true;
}

bool restore_patch8(const char* tag, AtomicPatch8& patch) {
  if (!patch.installed) return true;
  ensure_cs();
  EnterCriticalSection(&g_patch_cs);

  if (std::memcmp(reinterpret_cast<const void*>(patch.block_addr), patch.patched.data(), 8) != 0) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "cannot restore %p: bytes changed externally", reinterpret_cast<void*>(patch.block_addr));
    return false;
  }

  DWORD old_prot = 0;
  if (!VirtualProtect(reinterpret_cast<void*>(patch.block_addr), 8, PAGE_EXECUTE_READWRITE, &old_prot)) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "VirtualProtect RWX failed on restore at %p (%lu)",
            reinterpret_cast<void*>(patch.block_addr), GetLastError());
    return false;
  }

  LONG64 orig_val = 0;
  std::memcpy(&orig_val, patch.orig.data(), 8);
  InterlockedExchange64(reinterpret_cast<volatile LONG64*>(patch.block_addr), orig_val);

  DWORD unused = 0;
  VirtualProtect(reinterpret_cast<void*>(patch.block_addr), 8, old_prot, &unused);
  FlushInstructionCache(GetCurrentProcess(), reinterpret_cast<void*>(patch.block_addr), 8);
  untrack_block_locked(patch.block_addr);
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

  std::size_t aligned_size = (size + 15) & ~std::size_t(15);
  // Look for an existing slab within +-1 GiB with free space
  for (std::size_t i = 0; i < g_slab_count; ++i) {
    Slab& s = g_slabs[i];
    std::size_t off = (s.used + (align - 1)) & ~(align - 1);
    if (off + aligned_size <= s.capacity && fits_rel32(near_addr + 5, reinterpret_cast<std::uintptr_t>(s.base + off))) {
      DWORD old_prot = 0;
      if (!VirtualProtect(s.base + off, aligned_size, PAGE_READWRITE, &old_prot)) {
        LeaveCriticalSection(&g_patch_cs);
        log_msg(tag, "NearCodeSlab VirtualProtect RW failed (%lu)", GetLastError());
        return nullptr;
      }
      std::uint8_t* ptr = s.base + off;
      s.used = off + aligned_size;
      LeaveCriticalSection(&g_patch_cs);
      return ptr;
    }
  }

  if (g_slab_count >= kMaxSlabs) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "NearCodeSlab exhausted");
    return nullptr;
  }

  std::size_t cap = aligned_size > kSlabSize ? ((aligned_size + 65535) & ~std::size_t(65535)) : kSlabSize;
  std::uint8_t* base = alloc_near_region(near_addr, cap);
  if (!base) {
    LeaveCriticalSection(&g_patch_cs);
    log_msg(tag, "NearCodeSlab VirtualAlloc near %p failed", reinterpret_cast<void*>(near_addr));
    return nullptr;
  }

  // Fill with INT3 so accidental jumps outside emitted stubs trap cleanly
  std::memset(base, 0xcc, cap);
  g_slabs[g_slab_count++] = {base, aligned_size, cap};
  LeaveCriticalSection(&g_patch_cs);
  return base;
}

bool NearCodeSlab::seal_rx(void* ptr, std::size_t size) {
  if (!ptr || size == 0) return false;
  DWORD old_prot = 0;
  if (!VirtualProtect(ptr, size, PAGE_EXECUTE_READ, &old_prot)) return false;
  FlushInstructionCache(GetCurrentProcess(), ptr, size);
  return true;
}

void* NearCodeSlab::emit(const char* tag, std::uintptr_t near_addr, std::span<const std::uint8_t> code) {
  std::uint8_t* dst = reserve_rw(tag, near_addr, code.size(), 16);
  if (!dst) return nullptr;
  std::memcpy(dst, code.data(), code.size());
  if (!seal_rx(dst, code.size())) {
    log_msg(tag, "NearCodeSlab seal_rx failed (%lu)", GetLastError());
    return nullptr;
  }
  return dst;
}

bool PatchTransaction::apply(const char* tag, AtomicPatch8& patch) {
  if (count8_ >= kMaxOps) return false;
  if (!apply_patch8(tag, patch)) return false;
  ops8_[count8_++] = &patch;
  return true;
}

bool PatchTransaction::apply_iat(const char* tag, IatPatch& patch) {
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
