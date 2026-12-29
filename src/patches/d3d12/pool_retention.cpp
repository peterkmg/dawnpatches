#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace ep::patches {
namespace {

constexpr const char* kTag = "D3D12PoolRetention";

// Budget-capped idle retention tuning for the three Nanite/buffer upload pools:
//   - UploadBigBlock (upload staging pools): call-redirected wrapper around CleanUpAllocations
//     that retains empty pools up to 7200 frames (~90s at 80 FPS) ONLY while total retained
//     empty pool bytes <= 192 MiB, falling back immediately to stock 20 frames above budget
//     and never modifying frame_lag == 0 teardown calls.
//   - DefaultBufPool (VRAM buffer pools):      20 -> 120 frames (~1.5s at 80 FPS), 1-byte CAS.
//   - FRDGBufferPool (RDG pooled buffers):     30 -> 120 frames (~1.5s at 80 FPS), 1-byte CAS.
// Texture pools (TexAlloc) and FastAllocator remain at stock retention.
constexpr std::uint64_t kUploadBudgetBytes = 192ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kUploadExtendedFrames = 7200ULL;
constexpr std::uint8_t kDefaultBufPoolFrames = 120; // 0x78 (mov edx, imm32 low byte)
constexpr std::uint8_t kRdgBufPoolFrames = 120;     // 0x78 (cmp ecx, imm8; <= 127 sign-extended)

// 1. FD3D12Adapter::EndFrame -> UploadHeapAllocator::BigBlockAllocator.CleanUpAllocations(20)
constexpr std::string_view kPatUploadBigBlock =
    "48 8D 8F E8 00 00 00 BA 14 00 00 00 E8 ?? ?? ?? ?? "
    "48 8B CB FF 15 ?? ?? ?? ?? "
    "48 8D 8F E8 01 00 00 BA 14 00 00 00";

// 2. FD3D12DynamicRHI::RHIEndFrame -> DefaultBufferPool->CleanUpAllocations(20)
constexpr std::string_view kPatDefaultBufPool =
    "48 8B 0F 48 85 C9 74 0A BA 14 00 00 00 E8 ?? ?? ?? ?? 48 83 C7 08 EB E3";

// Shared FD3D12PoolAllocator::CleanUpAllocations prologue (identical on GOG and Steam 1.2.1)
constexpr std::string_view kPatCleanUpPrologue =
    "48 89 5C 24 10 48 89 6C 24 18 48 89 74 24 20 57 41 54 41 55 41 56 41 57 48 81 EC 60 03 00 00";

// 3. FRDGBufferPool::TickPoolElements -> (FrameCounter - LastUsedFrame) > 30
constexpr std::string_view kPatRdgBufPool =
    "2B 88 9C 00 00 00 41 83 F8 01 74 30 FF C3 48 83 C7 08 3B DA 7C D4";

using FnCleanUp = void (*)(void* self, std::uint64_t frame_lag);

AtomicPatch8 g_patch_upload{};
AtomicPatch8 g_patch_bufpool{};
AtomicPatch8 g_patch_rdg{};
FnCleanUp g_orig_cleanup = nullptr;
std::atomic<bool> g_enabled{false};
std::atomic<bool> g_pending_cleanup{false};
std::atomic<std::uint64_t> g_budget_trims{0};
bool g_prepared = false;
bool g_ready = false;

std::uintptr_t resolve_call_e8(std::uintptr_t call_addr) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(call_addr);
  if (p[0] != 0xE8) return 0;
  std::int32_t rel = 0;
  std::memcpy(&rel, p + 1, 4);
  return call_addr + 5 + static_cast<std::intptr_t>(rel);
}

// Compute retained empty-pool bytes inside FD3D12PoolAllocator under its recursive CS (+0x28).
// Verified struct offsets on GOG & Steam 1.2.1:
//   self+0x28 = CRITICAL_SECTION CS
//   self+0x50 = TArray<FRHIMemoryPool*>::Data
//   self+0x58 = TArray<FRHIMemoryPool*>::Num (int32)
//   pool+0x10 = PoolSize (uint64)
//   pool+0x28 = FreeSpace (uint64); empty iff PoolSize == FreeSpace
std::uint64_t measure_empty_pool_bytes(void* self) {
  auto* base = static_cast<std::uint8_t*>(self);
  auto* cs = reinterpret_cast<CRITICAL_SECTION*>(base + 0x28);
  EnterCriticalSection(cs);
  std::uint64_t empty_bytes = 0;
  void* const* pools = nullptr;
  std::int32_t num = 0;
  std::memcpy(&pools, base + 0x50, sizeof(pools));
  std::memcpy(&num, base + 0x58, sizeof(num));
  if (num == 0) {
    LeaveCriticalSection(cs);
    return 0;
  }
  if (!pools || num < 0 || num > 4096) {
    LeaveCriticalSection(cs);
    return UINT64_MAX; // fail closed to stock retention
  }
  for (std::int32_t i = 0; i < num; ++i) {
    const auto* pool = static_cast<const std::uint8_t*>(pools[i]);
    if (!pool) continue;
    std::uint64_t pool_size = 0;
    std::uint64_t free_space = 0;
    std::memcpy(&pool_size, pool + 0x10, sizeof(pool_size));
    std::memcpy(&free_space, pool + 0x28, sizeof(free_space));
    if (pool_size > 0 && pool_size == free_space) {
      if (UINT64_MAX - empty_bytes < pool_size) {
        empty_bytes = UINT64_MAX;
        break;
      }
      empty_bytes += pool_size;
    }
  }
  LeaveCriticalSection(cs);
  return empty_bytes;
}

void hk_cleanup_upload_bigblock(void* self, std::uint64_t frame_lag) {
  std::uint64_t effective_lag = frame_lag;
  if (g_enabled.load(std::memory_order_acquire) && frame_lag > 0 && self) {
    std::uint64_t empty_bytes = measure_empty_pool_bytes(self);
    if (empty_bytes <= kUploadBudgetBytes) {
      effective_lag = kUploadExtendedFrames;
    } else {
      std::uint64_t n = g_budget_trims.fetch_add(1, std::memory_order_relaxed) + 1;
      if (n == 1 || (n & 63) == 0) {
        log_msg(kTag, "UploadBigBlock empty=%.1f MiB > 192 MiB cap; trimming with stock lag=%llu (count=%llu)",
                static_cast<double>(empty_bytes) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(frame_lag),
                static_cast<unsigned long long>(n));
      }
    }
  }
  g_orig_cleanup(self, effective_lag);
}

bool prepare() {
  if (g_prepared) return g_ready;
  g_prepared = true;

  std::uintptr_t p_up = find_unique(kTag, kPatUploadBigBlock);
  std::uintptr_t p_buf = find_unique(kTag, kPatDefaultBufPool);
  std::uintptr_t p_rdg = find_unique(kTag, kPatRdgBufPool);
  if (!p_up || !p_buf || !p_rdg) {
    log_msg(kTag, "signature lookup failed (up=%p buf=%p rdg=%p)",
            reinterpret_cast<void*>(p_up), reinterpret_cast<void*>(p_buf),
            reinterpret_cast<void*>(p_rdg));
    return false;
  }

  // Structural cross-check: both D3D12 pool cleanups must call the exact same verified CleanUpAllocations body
  std::uintptr_t fn_up = resolve_call_e8(p_up + 12);
  std::uintptr_t fn_buf = resolve_call_e8(p_buf + 13);
  if (!fn_up || fn_up != fn_buf || !match_bytes(fn_up, kPatCleanUpPrologue)) {
    log_msg(kTag, "CleanUpAllocations target or prologue mismatch (up=%p buf=%p)",
            reinterpret_cast<void*>(fn_up), reinterpret_cast<void*>(fn_buf));
    return false;
  }

  // Machine-verify every FD3D12PoolAllocator and FD3D12MemoryPool offset read by hk_cleanup_upload_bigblock
  if (!match_bytes(fn_up + 0x31, "48 8D 59 28") || // lea rbx, [rcx+0x28] (CS)
      !match_bytes(fn_up + 0x7B, "44 39 6F 58") || // cmp [rdi+0x58], r13d (Pools.Num)
      !match_bytes(fn_up + 0x89, "48 8B 4F 50") || // mov rcx, [rdi+0x50] (Pools.Data)
      !match_bytes(fn_up + 0x96, "48 8B 46 10") || // mov rax, [rsi+0x10] (PoolSize)
      !match_bytes(fn_up + 0x9A, "48 3B 46 28")) { // cmp rax, [rsi+0x28] (FreeSpace)
    log_msg(kTag, "CleanUpAllocations struct offset verification failed at %p",
            reinterpret_cast<void*>(fn_up));
    return false;
  }

  // Validate exact immediate instruction bytes before patching
  if (!match_bytes(p_up + 7, "BA 14 00 00 00") ||
      !match_bytes(p_buf + 8, "BA 14 00 00 00")) {
    log_msg(kTag, "D3D12 frame lag immediate bytes mismatch");
    return false;
  }

  // Resolve FRDGBufferPool::TickPoolElements `74 30` target -> `83 F9 1E 76 CB`
  std::int8_t je_rel = *reinterpret_cast<const std::int8_t*>(p_rdg + 11);
  std::uintptr_t cmp_site = (p_rdg + 12) + static_cast<std::intptr_t>(je_rel);
  if (!match_bytes(cmp_site, "83 F9 1E 76")) {
    log_msg(kTag, "FRDGBufferPool cmp ecx, 0x1e bytes mismatch at %p",
            reinterpret_cast<void*>(cmp_site));
    return false;
  }
  std::int8_t jbe_rel = *reinterpret_cast<const std::int8_t*>(cmp_site + 4);
  std::uintptr_t jbe_dst = (cmp_site + 5) + static_cast<std::intptr_t>(jbe_rel);
  if (jbe_dst != p_rdg + 12) {
    log_msg(kTag, "FRDGBufferPool jbe target mismatch (%p != %p)",
            reinterpret_cast<void*>(jbe_dst), reinterpret_cast<void*>(p_rdg + 12));
    return false;
  }

  // Emit permanent W^X trampoline stub for UploadBigBlock.CleanUpAllocations
  g_orig_cleanup = reinterpret_cast<FnCleanUp>(fn_up);
  std::uint8_t stub[14]{0xFF, 0x25, 0x00, 0x00, 0x00, 0x00};
  std::uint64_t hk_addr = reinterpret_cast<std::uintptr_t>(&hk_cleanup_upload_bigblock);
  std::memcpy(stub + 6, &hk_addr, 8);
  void* jstub = NearCodeSlab::emit(kTag, p_up + 12, stub);
  if (!jstub) {
    log_msg(kTag, "NearCodeSlab::emit failed for UploadBigBlock stub");
    return false;
  }

  static_assert(kRdgBufPoolFrames <= 127, "cmp ecx, imm8 sign-extends imm8");
  constexpr std::uint8_t kBufByte[1] = {kDefaultBufPoolFrames};
  constexpr std::uint8_t kRdgByte[1] = {kRdgBufPoolFrames};
  if (!prepare_call_redirect(p_up + 13, jstub, g_patch_upload) ||
      !prepare_inline8(p_buf + 9, kBufByte, g_patch_bufpool) ||
      !prepare_inline8(cmp_site + 2, kRdgByte, g_patch_rdg)) {
    log_msg(kTag, "atomic patch prepare failed");
    return false;
  }
  if (g_patch_bufpool.width != 8 || g_patch_rdg.width != 8) {
    log_msg(kTag, "unexpected non-8B CAS width for immediate patches");
    return false;
  }

  g_ready = true;
  return true;
}

bool restore_all_sites() {
  bool ok = true;
  if (g_patch_rdg.installed) ok &= restore_patch8(kTag, g_patch_rdg);
  if (g_patch_bufpool.installed) ok &= restore_patch8(kTag, g_patch_bufpool);
  if (g_patch_upload.installed) ok &= restore_patch8(kTag, g_patch_upload);
  return ok;
}

void poll_pool_retention() {
  if (!g_pending_cleanup.load(std::memory_order_acquire)) return;
  if (restore_all_sites()) {
    g_pending_cleanup.store(false, std::memory_order_release);
  }
}

int set_d3d12_pool_retention(bool enable) {
  if (!prepare()) return 0;
  if (enable) {
    g_pending_cleanup.store(false, std::memory_order_release);
    g_enabled.store(true, std::memory_order_release);
    PatchTransaction tx;
    if ((!g_patch_upload.installed && !tx.apply(kTag, g_patch_upload)) ||
        (!g_patch_bufpool.installed && !tx.apply(kTag, g_patch_bufpool)) ||
        (!g_patch_rdg.installed && !tx.apply(kTag, g_patch_rdg))) {
      g_enabled.store(false, std::memory_order_release);
      tx.rollback(kTag);
      bool any_installed =
          g_patch_upload.installed || g_patch_bufpool.installed || g_patch_rdg.installed;
      if (any_installed) {
        g_pending_cleanup.store(true, std::memory_order_release);
      }
      return any_installed ? -1 : 0;
    }
    tx.commit();
    return 1;
  }
  g_enabled.store(false, std::memory_order_release);
  bool ok = restore_all_sites();
  g_pending_cleanup.store(!ok, std::memory_order_release);
  return ok ? 0 : -1;
}

Patch g_d3d12_pool_retention_patch{
    PatchMeta{
        .key = "D3D12PoolRetention",
        .subsystem = "d3d12",
        .summary = "Budget-capped (<=192 MiB) idle retention for UploadBigBlock (7200f) and DefaultBufPool/RDG (120f)",
        .section = IniSection::Optional,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {.cmpxchg16b = true},
        .default_auto_on = false,
    },
    set_d3d12_pool_retention,
    poll_pool_retention,
    nullptr,
};

} // namespace

void register_d3d12_pool_retention() { register_patch(&g_d3d12_pool_retention_patch); }

} // namespace ep::patches
