// D3D12LargeUploadL0:
// Under ReBAR (resizable BAR) on vkd3d-proton, D3D12_HEAP_TYPE_UPLOAD buffers are placed in
// DEVICE_LOCAL | HOST_VISIBLE VRAM (PCIe BAR). That accelerates small dynamic/constant buffers
// read directly by GPU shaders, but caps CPU write throughput at PCIe BAR speed (~5.3-6.9 GB/s
// on PCIe 3.0 x16), turning 32-64 MiB Nanite.PageUploadBuffer staging copies (which are already
// followed by a GPU CopyBufferRegion into VRAM) into 8-12 ms stalls.
//
// This patch hooks FD3D12MemoryPool::Init's call to FD3D12Adapter::CreateBuffer (aligned 8-byte
// atomic call displacement redirect) to obtain ID3D12Device* and atomically wrap its COM vtable
// slot 27 (ID3D12Device::CreateCommittedResource). Only oversized (> 8 MiB, above the standard
// 8 MiB BigBlockAllocator pool size) pure-buffer D3D12_HEAP_TYPE_UPLOAD allocations such as
// 16-64 MiB Nanite.PageUploadBuffer staging buffers are passed to the driver as
// D3D12_HEAP_TYPE_CUSTOM (CPUPageProperty=WRITE_COMBINE, MemoryPoolPreference=L0), placing them
// in write-combined system RAM (~16.7-19.5 GB/s CPU write) while keeping all <= 8 MiB upload and
// constant pools in ReBAR VRAM and preserving UE's internal FD3D12Resource::HeapType == UPLOAD.

#include "runtime/build_profile.hpp"
#include "runtime/log.hpp"
#include "runtime/patch.hpp"
#include "runtime/pattern.hpp"
#include "runtime/registry.hpp"
#include <windows.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace ep::patches {
namespace {

constexpr const char* kTag = "D3D12LargeUploadL0";
constexpr std::uint64_t kMinLargeUploadBytes = 9ull * 1024ull * 1024ull;  // >= 9 MiB (above 8 MiB BigBlock pool)
constexpr std::size_t kCreateCommittedResourceSlot = 27;                  // ID3D12Device vtable +0xD8

// Unique 54-byte sequence in FD3D12MemoryPool::Init immediately before `call FD3D12Adapter::CreateBuffer`
// (byte-identical on GOG 1.2.1 and Steam 1.2.1):
//   8B 47 78              mov eax, [rdi+0x78]        ; PoolSize
//   48 8D 55 EF           lea rdx, [rbp-0x11]        ; &HeapProps
//   44 8B 4F 1C           mov r9d, [rdi+0x1c]        ; InitialState
//   49 8B CE              mov rcx, r14               ; FD3D12Adapter*
//   44 8B 47 08           mov r8d, [rdi+0x08]        ; GPUMask
//   89 5C 24 48           mov [rsp+0x48], ebx        ; ResourceFlags
//   4C 89 7C 24 38        mov [rsp+0x38], r15        ; &BackingResource
//   48 89 44 24 30        mov [rsp+0x30], rax        ; PoolSize
//   44 89 4C 24 28        mov [rsp+0x28], r9d        ; InitialState
//   C7 44 24 20 01 00 00 00  mov dword [rsp+0x20], 1 ; SingleState
//   E8 ?? ?? ?? ??        call FD3D12Adapter::CreateBuffer
constexpr std::string_view kPatMemPoolCreateBuffer =
    "8B 47 78 48 8D 55 EF 44 8B 4F 1C 49 8B CE 44 8B 47 08 "
    "89 5C 24 48 4C 89 7C 24 38 48 89 44 24 30 44 89 4C 24 28 "
    "C7 44 24 20 01 00 00 00 E8 ?? ?? ?? ?? 85 C0 0F 88";

// Exact 40-byte FD3D12Adapter::CreateBuffer prologue (GOG + Steam 1.2.1).
constexpr std::string_view kPatCreateBufferPrologue =
    "48 89 5C 24 18 55 56 57 48 81 EC F0 00 00 00 "
    "48 8B 05 ?? ?? ?? ?? 48 33 C4 48 89 84 24 E0 00 00 00 "
    "48 8B 9C 24 48 01 00";

struct D3D12HeapProperties {
  std::uint32_t Type;
  std::uint32_t CPUPageProperty;
  std::uint32_t MemoryPoolPreference;
  std::uint32_t CreationNodeMask;
  std::uint32_t VisibleNodeMask;
};
static_assert(sizeof(D3D12HeapProperties) == 20);

struct D3D12ResourceDesc {
  std::uint32_t Dimension;
  std::uint32_t pad0;
  std::uint64_t Alignment;
  std::uint64_t Width;
  std::uint32_t Height;
  std::uint16_t DepthOrArraySize;
  std::uint16_t MipLevels;
  std::uint32_t Format;
  std::uint32_t SampleCount;
  std::uint32_t SampleQuality;
  std::uint32_t Layout;
  std::uint32_t Flags;
};
static_assert(offsetof(D3D12ResourceDesc, Width) == 16);
static_assert(offsetof(D3D12ResourceDesc, Flags) == 48);

using CreateBufferFn = std::int32_t(__fastcall*)(
    std::uint64_t adapter, std::uint64_t heap_props, std::uint64_t gpu_mask, std::uint64_t init_state,
    std::uint64_t state_mode, std::uint64_t def_state, std::uint64_t size, std::uint64_t out_res,
    std::uint64_t name, std::uint64_t flags);

using CreateCommittedResourceFn = std::int32_t(__stdcall*)(
    void* self, const D3D12HeapProperties* heap_props, std::uint32_t heap_flags,
    const D3D12ResourceDesc* desc, std::uint32_t init_state, const void* clear_val,
    const void* riid, void** ppv);

CreateBufferFn g_orig_create_buffer = nullptr;
AtomicPatch8 g_patch_cb{};
IatPatch g_patch_ccr{};
SRWLOCK g_lifecycle_lock = SRWLOCK_INIT;
std::atomic<CreateCommittedResourceFn> g_orig_ccr{nullptr};

bool g_prepared = false;
bool g_ready = false;

std::atomic<bool> g_enabled{false};
std::atomic<bool> g_ccr_hooked{false};
std::atomic<std::uint64_t> g_l0_ok{0};
std::atomic<std::uint64_t> g_l0_bytes{0};
std::atomic<std::uint64_t> g_l0_fallback{0};
std::atomic<std::uint64_t> g_passthrough{0};

std::int32_t __stdcall hk_create_committed_resource(
    void* self, const D3D12HeapProperties* heap_props, std::uint32_t heap_flags,
    const D3D12ResourceDesc* desc, std::uint32_t init_state, const void* clear_val,
    const void* riid, void** ppv) {
  auto orig = g_orig_ccr.load(std::memory_order_acquire);
  if (!orig) return static_cast<std::int32_t>(0x80004005u);
  if (g_enabled.load(std::memory_order_acquire) && heap_props && desc &&
      heap_props->Type == 2u /* D3D12_HEAP_TYPE_UPLOAD */ &&
      desc->Dimension == 1u /* D3D12_RESOURCE_DIMENSION_BUFFER */ &&
      desc->Width >= kMinLargeUploadBytes &&
      (desc->Flags & 0x5u) == 0u /* no RT / UAV */) {
    D3D12HeapProperties l0 = *heap_props;
    l0.Type = 4u;                  // D3D12_HEAP_TYPE_CUSTOM
    l0.CPUPageProperty = 2u;       // D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE
    l0.MemoryPoolPreference = 1u;  // D3D12_MEMORY_POOL_L0 (system RAM)
    std::int32_t hr = orig(self, &l0, heap_flags, desc, init_state, clear_val, riid, ppv);
    if (hr >= 0) {
      auto n = g_l0_ok.fetch_add(1, std::memory_order_relaxed) + 1;
      auto tot = g_l0_bytes.fetch_add(desc->Width, std::memory_order_relaxed) + desc->Width;
      if (n <= 8 || (n & 15) == 0) {
        log_msg(kTag, "L0 redirect #%llu size=%.2f MiB (total=%.2f MiB)",
                static_cast<unsigned long long>(n),
                static_cast<double>(desc->Width) / (1024.0 * 1024.0),
                static_cast<double>(tot) / (1024.0 * 1024.0));
      }
      return hr;
    }
    auto fb = g_l0_fallback.fetch_add(1, std::memory_order_relaxed) + 1;
    if (fb <= 4) {
      log_msg(kTag, "L0 fallback #%llu hr=0x%08x size=%.2f MiB",
              static_cast<unsigned long long>(fb), static_cast<unsigned>(hr),
              static_cast<double>(desc->Width) / (1024.0 * 1024.0));
    }
  }
  g_passthrough.fetch_add(1, std::memory_order_relaxed);
  return orig(self, heap_props, heap_flags, desc, init_state, clear_val, riid, ppv);
}

void try_hook_device_vtable(std::uint64_t adapter) {
  if (g_ccr_hooked.load(std::memory_order_acquire) || !adapter) return;
  void* d3d_dev = *reinterpret_cast<void* const*>(adapter + 8);
  if (!d3d_dev) return;
  void** vtbl = *reinterpret_cast<void***>(d3d_dev);
  if (!vtbl || !vtbl[kCreateCommittedResourceSlot]) return;

  AcquireSRWLockExclusive(&g_lifecycle_lock);
  if (g_enabled.load(std::memory_order_acquire) && !g_patch_ccr.installed) {
    void** slot = &vtbl[kCreateCommittedResourceSlot];
    void* cur = *slot;
    if (cur && cur != reinterpret_cast<void*>(&hk_create_committed_resource)) {
      g_orig_ccr.store(reinterpret_cast<CreateCommittedResourceFn>(cur), std::memory_order_release);
      g_patch_ccr.slot = slot;
      g_patch_ccr.orig = cur;
      g_patch_ccr.replacement = reinterpret_cast<void*>(&hk_create_committed_resource);
      g_patch_ccr.installed = false;
      if (apply_iat_patch(kTag, g_patch_ccr)) {
        g_ccr_hooked.store(true, std::memory_order_release);
        log_msg(kTag, "hooked ID3D12Device::CreateCommittedResource slot=%p orig=%p",
                reinterpret_cast<void*>(g_patch_ccr.slot), g_patch_ccr.orig);
      }
    }
  }
  ReleaseSRWLockExclusive(&g_lifecycle_lock);
}

std::int32_t __fastcall hk_create_buffer(
    std::uint64_t adapter, std::uint64_t heap_props, std::uint64_t gpu_mask, std::uint64_t init_state,
    std::uint64_t state_mode, std::uint64_t def_state, std::uint64_t size, std::uint64_t out_res,
    std::uint64_t name, std::uint64_t flags) {
  if (g_enabled.load(std::memory_order_acquire)) {
    try_hook_device_vtable(adapter);
  }
  return g_orig_create_buffer(adapter, heap_props, gpu_mask, init_state, state_mode, def_state,
                              size, out_res, name, flags);
}

bool prepare() {
  if (g_prepared) return g_ready;
  g_prepared = true;

  std::uintptr_t site = find_unique(kTag, kPatMemPoolCreateBuffer);
  if (!site) return false;

  std::uintptr_t call_site = site + 45;
  if (*reinterpret_cast<const std::uint8_t*>(call_site) != 0xE8) {
    log_msg(kTag, "missing E8 CreateBuffer call at %p", reinterpret_cast<void*>(call_site));
    return false;
  }
  std::uintptr_t cb_target = rel32_target(call_site + 1);
  if (!in_text(cb_target) || !in_text(cb_target + 40) ||
      !match_bytes(cb_target, kPatCreateBufferPrologue)) {
    log_msg(kTag, "CreateBuffer target mismatch at %p", reinterpret_cast<void*>(cb_target));
    return false;
  }
  g_orig_create_buffer = reinterpret_cast<CreateBufferFn>(cb_target);

  std::uint8_t stub[14] = {0xFF, 0x25, 0, 0, 0, 0};
  auto dst = reinterpret_cast<std::uintptr_t>(&hk_create_buffer);
  std::memcpy(stub + 6, &dst, 8);
  void* stub_mem = NearCodeSlab::emit(kTag, call_site, stub);
  if (!stub_mem) return false;

  if (!prepare_call_redirect(call_site + 1, stub_mem, g_patch_cb)) {
    log_msg(kTag, "prepare_call_redirect failed at %p", reinterpret_cast<void*>(call_site + 1));
    return false;
  }
  if (g_patch_cb.width != 8) {
    log_msg(kTag, "unexpected non-8B CAS width (%u)", static_cast<unsigned>(g_patch_cb.width));
    return false;
  }

  g_ready = true;
  return true;
}

int set_enabled(bool enable) {
  if (!prepare()) return 0;
  AcquireSRWLockExclusive(&g_lifecycle_lock);
  if (enable) {
    g_enabled.store(true, std::memory_order_release);
    if (!g_patch_cb.installed && !apply_patch8(kTag, g_patch_cb)) {
      g_enabled.store(false, std::memory_order_release);
      ReleaseSRWLockExclusive(&g_lifecycle_lock);
      return 0;
    }
    if (g_patch_ccr.slot && !g_patch_ccr.installed) {
      if (!apply_iat_patch(kTag, g_patch_ccr)) {
        restore_patch8(kTag, g_patch_cb);
        g_enabled.store(false, std::memory_order_release);
        ReleaseSRWLockExclusive(&g_lifecycle_lock);
        return 0;
      }
      g_ccr_hooked.store(true, std::memory_order_release);
    }
    ReleaseSRWLockExclusive(&g_lifecycle_lock);
    return 1;
  }
  g_enabled.store(false, std::memory_order_release);
  bool ok = true;
  if (g_patch_ccr.installed) {
    if (restore_iat_patch(kTag, g_patch_ccr)) {
      g_ccr_hooked.store(false, std::memory_order_release);
    } else {
      ok = false;
    }
  }
  if (g_patch_cb.installed) ok &= restore_patch8(kTag, g_patch_cb);
  ReleaseSRWLockExclusive(&g_lifecycle_lock);
  return ok ? 0 : -1;
}

void report_stats(FILE* out) {
  std::fprintf(out, "[%s]\nL0Redirected=%llu\nL0TotalMiB=%.2f\nL0Fallbacks=%llu\nPassthrough=%llu\n",
               kTag,
               static_cast<unsigned long long>(g_l0_ok.load(std::memory_order_relaxed)),
               static_cast<double>(g_l0_bytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
               static_cast<unsigned long long>(g_l0_fallback.load(std::memory_order_relaxed)),
               static_cast<unsigned long long>(g_passthrough.load(std::memory_order_relaxed)));
}

Patch g_patch{
    PatchMeta{
        .key = kTag,
        .subsystem = "d3d12",
        .summary = "Place oversized (>8 MiB) D3D12 upload staging buffers in L0 write-combined system RAM instead of PCIe ReBAR",
        .section = IniSection::Optional,
        .fidelity = Fidelity::Lossless,
        .platform = PlatformScope::Universal,
        .gpu = GpuScope::Any,
        .cpu_req = {},
        .default_auto_on = false,
    },
    set_enabled,
    nullptr,
    report_stats,
};

} // namespace

void register_d3d12_large_upload_l0() { register_patch(&g_patch); }

} // namespace ep::patches
